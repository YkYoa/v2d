#!/usr/bin/env python3
"""M3 v5 — phát hiện lại VẬT cho episode mà perception chọn nhầm (vd ep 2: túi xách thay vì vòng hula hoop; ep 6: bàn tròn thay vì bàn ủi).

Perception gốc chỉ dò vật ở frame 0 (vật có thể nằm trên sàn, bị che, hoặc dính với vật khác). Ở đây:
  1. Grounding DINO (bản base) chỉ với object_prompt, trên nhiều frame (mỗi `--every` frame).
  2. Chấm ứng viên: điểm DINO − khoảng cách tâm box tới cổ tay gần nhất (NLF body2d) − phạt box quá to / trùng người.
  3. SAM 2.1 video: prompt box tốt nhất tại frame của nó, lan truyền XUÔI và NGƯỢC.
  4. Ghép: mask cũ (giữ người = 1), xoá vật cũ, vật mới = 2. Thư mục cũ được đổi tên `sam2_v1` (không xoá).

  python redetect_object.py --run outputs/ep02 --prompt "a shiny skinny hula hoop."
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--prompt", required=True)
    ap.add_argument("--every", type=int, default=15); ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--dino", default="IDEA-Research/grounding-dino-base"); ap.add_argument("--sam2", default="facebook/sam2.1-hiera-small")
    ap.add_argument("--w-wrist", type=float, default=0.004, help="phạt / px khoảng cách tới cổ tay")
    ap.add_argument("--min-area", type=float, default=0.0, help="bỏ box nhỏ hơn (đồ nội thất: tránh chỉ lấy mặt bàn)")
    ap.add_argument("--max-area", type=float, default=1.0, help="bỏ box lớn hơn tỉ lệ này của ảnh (vật nhỏ: bàn ủi ~0.02)")
    a = ap.parse_args()
    run = Path(a.run); frames = sorted((run / "frames").glob("*.jpg")); T = len(frames)
    old = run / "sam2_v1" if (run / "sam2_v1").exists() else run / "sam2"
    b2 = np.load(run / "clouds_nlf.npz")["body2d"][:, [15, 16], :2]
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.dino); dino = AutoModelForZeroShotObjectDetection.from_pretrained(a.dino).cuda().eval()
    text = a.prompt.rstrip(".").lower() + " ."
    cands = []
    for i in range(0, T, a.every):
        img = Image.open(frames[i]).convert("RGB"); W, H = img.size
        inp = proc(images=img, text=text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = dino(**inp)
        r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=a.thr, text_threshold=a.thr, target_sizes=[(H, W)])[0]
        lab = cv2.imread(str(old / f"{frames[i].stem}.png"), 0)
        lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST) if lab is not None else np.zeros((H, W), np.uint8)
        pm = lab == 1
        for box, sc in zip(r["boxes"].tolist(), r["scores"].tolist()):
            x0, y0, x1, y1 = box; area = (x1 - x0) * (y1 - y0) / (W * H)
            if area > a.max_area or area < a.min_area:
                continue
            inside = pm[int(y0):int(y1), int(x0):int(x1)].mean() if area > 0 else 1.0     # tỉ lệ box là người
            wr = b2[i]; wr = wr[np.isfinite(wr).all(1)]
            d = np.min(np.hypot(wr[:, 0] - (x0 + x1) / 2, wr[:, 1] - (y0 + y1) / 2)) if len(wr) else 300.0
            cost = -sc + a.w_wrist * d + 2.0 * max(0.0, area - 0.25) + 1.0 * max(0.0, inside - 0.6)
            cands.append((cost, i, box, sc, d, area, inside))
    del dino; torch.cuda.empty_cache()
    cands.sort(key=lambda t: t[0])
    for c in cands[:5]:
        print(f"ứng viên cost {c[0]:.3f} frame {c[1]} box {np.round(c[2]).astype(int).tolist()} score {c[3]:.2f} cổ tay {c[4]:.0f}px diện tích {c[5]:.3f} người {c[6]:.2f}")
    if not cands:
        raise SystemExit("không có ứng viên")
    _, k, box, *_ = cands[0]

    from sam2.sam2_video_predictor import SAM2VideoPredictor
    pred = SAM2VideoPredictor.from_pretrained(a.sam2, device="cuda")
    obj = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = pred.init_state(video_path=str(run / "frames"), offload_video_to_cpu=True, offload_state_to_cpu=True, async_loading_frames=False)
        pred.add_new_points_or_box(st, frame_idx=k, obj_id=2, box=np.array(box, np.float32))
        for rev in (False, True):
            for fi, ids, lg in pred.propagate_in_video(st, start_frame_idx=k, reverse=rev):
                obj[fi] = (lg[0, 0] > 0).cpu().numpy()
    if old.name == "sam2":
        old.rename(run / "sam2_v1"); old = run / "sam2_v1"
    new = run / "sam2"; new.mkdir(exist_ok=True)
    npx = []
    for i, f in enumerate(frames):
        lab = cv2.imread(str(old / f"{f.stem}.png"), 0); m = obj.get(i)
        if lab is None:
            lab = np.zeros(m.shape if m is not None else (1, 1), np.uint8)
        lab = lab.copy(); lab[lab == 2] = 0
        if m is not None:
            if m.shape != lab.shape:
                m = cv2.resize(m.astype(np.uint8), lab.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
            lab[m] = 2; npx.append(int(m.sum()))
        cv2.imwrite(str(new / f"{f.stem}.png"), lab)
    js = json.load(open(old / "objects.json")) if (old / "objects.json").exists() else {}
    js.update({"redetect": {"prompt": a.prompt, "frame": int(k), "box": [float(v) for v in box], "dino": a.dino}})
    json.dump(js, open(new / "objects.json", "w"), indent=1)
    npx = np.array(npx)
    print(f"SAM2 xong: frame prompt {k}; pixel vật trung vị {int(np.median(npx))}, frame có vật {int((npx > 50).sum())}/{T}; "
          f"VRAM đỉnh {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
