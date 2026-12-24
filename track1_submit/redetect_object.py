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
    ap.add_argument("--redo-person", action="store_true",
                    help="dò lại cả NGƯỜI (nhãn 1) khi mask người cũ trống/bị vật đè (vd FORM-HOI ep105): DINO 'a person' → SAM2")
    ap.add_argument("--multi", type=int, default=0, metavar="GAP",
                    help="GAP>0: mồi SAM2 ở NHIỀU frame cách nhau ≥ GAP (vật khuất sau người rồi hiện lại, vd FORM-HOI ep109); nên kèm --redo-person")
    ap.add_argument("--multi-score", type=float, default=0.35, help="điểm DINO tối thiểu của frame mồi phụ")
    a = ap.parse_args()
    run = Path(a.run); frames = sorted((run / "frames").glob("*.jpg")); T = len(frames)
    old = run / "sam2_v1" if (run / "sam2_v1").exists() else run / "sam2"
    if (run / "clouds_nlf.npz").exists():
        b2 = np.load(run / "clouds_nlf.npz")["body2d"][:, [15, 16], :2]
    else:   # không có NLF (vd harness FORM-HOI): cổ tay MediaPipe (pixel frame), bỏ điểm visibility thấp
        mp_ = np.load(run / "mediapipe" / "keypoints2d.npz")["body"][:, [15, 16]]
        b2 = np.where(mp_[..., 2:3] > 0.3, mp_[..., :2], np.nan)
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.dino); dino = AutoModelForZeroShotObjectDetection.from_pretrained(a.dino).cuda().eval()
    text = a.prompt.rstrip(".").lower() + " ."
    cands = []; pbs = {}

    def person_box(img):   # box "a person" điểm cao nhất (DINO), None nếu không thấy
        W_, H_ = img.size; inp_ = proc(images=img, text="a person .", return_tensors="pt").to("cuda")
        with torch.no_grad():
            o_ = dino(**inp_)
        r_ = proc.post_process_grounded_object_detection(o_, inp_.input_ids, threshold=0.25, text_threshold=0.25, target_sizes=[(H_, W_)])[0]
        return r_["boxes"][r_["scores"].argmax()].tolist() if len(r_["scores"]) else None

    def iou(b, c):
        if c is None:
            return 0.0
        ix = max(0.0, min(b[2], c[2]) - max(b[0], c[0])); iy = max(0.0, min(b[3], c[3]) - max(b[1], c[1])); I = ix * iy
        return I / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - I + 1e-9)
    for i in range(0, T, a.every):
        img = Image.open(frames[i]).convert("RGB"); W, H = img.size
        pb_i = person_box(img) if a.redo_person else None; pbs[i] = pb_i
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
            if a.redo_person:   # mask người cũ không tin được → so với box người DINO cùng frame (IoU)
                inside = iou(box, pb_i)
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
    _, k, box, _, _, area0, _ = cands[0]
    pbox = pbs.get(k)
    seeds = [(k, box)]                      # mồi phụ: cỡ box tương tự mồi chính, không trùng người
    if a.multi:
        for c in cands[1:]:
            if c[3] >= a.multi_score and 1 / 3 < c[5] / area0 < 3 and c[6] < 0.6 and all(abs(c[1] - q) >= a.multi for q, _ in seeds):
                seeds.append((c[1], c[2]))
        print("frame mồi:", sorted(q for q, _ in seeds))
    if a.redo_person:
        print(f"người: box {None if pbox is None else np.round(pbox).astype(int).tolist()} tại frame {k}")

    from sam2.sam2_video_predictor import SAM2VideoPredictor
    pred = SAM2VideoPredictor.from_pretrained(a.sam2, device="cuda")
    obj, per = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = pred.init_state(video_path=str(run / "frames"), offload_video_to_cpu=True, offload_state_to_cpu=True, async_loading_frames=False)
        for q, bx in seeds:
            pred.add_new_points_or_box(st, frame_idx=q, obj_id=2, box=np.array(bx, np.float32))
            if pbs.get(q) is not None and (q == k or pbox is not None):
                pred.add_new_points_or_box(st, frame_idx=q, obj_id=1, box=np.array(pbs[q], np.float32))
        for rev in (False, True):
            for fi, ids, lg in pred.propagate_in_video(st, start_frame_idx=k, reverse=rev):
                for j, oid in enumerate(ids):
                    (obj if oid == 2 else per)[fi] = (lg[j, 0] > 0).cpu().numpy()
    if old.name == "sam2":
        old.rename(run / "sam2_v1"); old = run / "sam2_v1"
    new = run / "sam2"; new.mkdir(exist_ok=True)
    npx = []
    for i, f in enumerate(frames):
        lab = cv2.imread(str(old / f"{f.stem}.png"), 0); m = obj.get(i)
        if lab is None:
            lab = np.zeros(m.shape if m is not None else (1, 1), np.uint8)
        lab = lab.copy(); lab[lab == 2] = 0
        if per:   # người dò lại thay toàn bộ nhãn 1 cũ
            lab[:] = 0; pm_ = per.get(i)
            if pm_ is not None:
                if pm_.shape != lab.shape:
                    pm_ = cv2.resize(pm_.astype(np.uint8), lab.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
                lab[pm_] = 1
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
