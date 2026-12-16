#!/usr/bin/env python3
"""M3 v7 — chuẩn bị đầu vào FoundationPose (module v2d_foundation_pose của NVIDIA) cho 1 episode.

Ghi vào <run>/fp/:
  video.mp4            : ghép lại từ frames/*.jpg (đúng thứ tự, cùng độ phân giải với depth/mask)
  depth/%06d.png       : độ sâu MoGe (mét) × thang nền s_t của clouds.npz — mã hoá bằng DepthImage của NVIDIA (uint16 nghịch đảo)
  masks/%06d.png       : mask vật (SAM2 nhãn 2) — mã hoá bằng Mask của NVIDIA
  intrinsics.json      : CameraIntrinsics (fx, fy, cx, cy, width, height) từ clouds.npz
Chạy bằng venv host của NVIDIA (có v2d.common):  /home/hoangpham/v2d/v2dhost/.venv/bin/python prep_fp_inputs.py --run outputs/ep03
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from v2d.common.datatypes import CameraIntrinsics, DepthImage, Mask

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--fps", type=float, default=30.0)
a = ap.parse_args()
run = Path(a.run); out = run / "fp"; (out / "depth").mkdir(parents=True, exist_ok=True); (out / "masks").mkdir(exist_ok=True)
frames = sorted((run / "frames").glob("*.jpg")); c = np.load(run / "clouds.npz"); s = c["scale"]
fx, fy, cx, cy = (float(v) for v in c["intrinsics"]); w, h = (int(v) for v in c["size"])
CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h).save(str(out / "intrinsics.json"))
vw = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
npx = []
for i, f in enumerate(frames):
    im = cv2.imread(str(f)); vw.write(im if im.shape[:2] == (h, w) else cv2.resize(im, (w, h)))
    d = np.load(run / "moge" / f"{f.stem}.npz"); z = d["depth"].astype(np.float32) * float(s[i])
    z[~(d["mask"].astype(bool) & np.isfinite(z))] = 0.0
    if z.shape != (h, w):
        z = cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST)
    # cùng công thức DepthImage.to_pil_image của NVIDIA: pixel = 65535 / (z + 1), uint16 (Pillow mới không nhận mode "I;16")
    cv2.imwrite(str(out / "depth" / f"{i:06d}.png"), (65535.0 / (z + 1.0)).clip(0, 65535).astype(np.uint16))
    lab = cv2.imread(str(run / "sam2" / f"{f.stem}.png"), 0)
    m = np.zeros((h, w), np.float32) if lab is None else (cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST) == 2).astype(np.float32)
    cv2.imwrite(str(out / "masks" / f"{i:06d}.png"), (m * 255).astype(np.uint8)); npx.append(int(m.sum()))
vw.release()
npx = np.array(npx); ref = int(np.argmax(npx[: max(1, min(60, len(npx)))]))
(out / "reference_frame.txt").write_text(str(ref))
print(f"{len(frames)} frame {w}x{h}; pixel vật trung vị {int(np.median(npx))}; frame tham chiếu đề xuất {ref} → {out}")
