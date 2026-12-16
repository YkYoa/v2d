#!/usr/bin/env python3
"""M3 v8 — đầu vào SAM 3D Objects (image-to-mesh) cho 1 episode: ảnh + mask vật + point map MoGe (× thang nền) ở frame tham chiếu.
Frame tham chiếu: <run>/fp/reference_frame.txt (nhiều pixel vật nhất trong 60 frame đầu, do prep_fp_inputs.py ghi) hoặc --ref.
  python sam3d_obj_inputs.py --run outputs/ep03   → <run>/fp/sam3d_in/{image.png, mask.png, points.npy, intrinsics.json, ref.txt}
"""
import argparse, json, shutil
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ref", type=int, default=-1)
a = ap.parse_args(); run = Path(a.run); o = run / "fp" / "sam3d_in"; o.mkdir(parents=True, exist_ok=True)
ref = a.ref if a.ref >= 0 else int((run / "fp" / "reference_frame.txt").read_text())
f = sorted((run / "frames").glob("*.jpg"))[ref]; c = np.load(run / "clouds.npz")
cv2.imwrite(str(o / "image.png"), cv2.imread(str(f)))
shutil.copy(run / "fp" / "masks" / f"{ref:06d}.png", o / "mask.png")
P = np.load(run / "moge" / f"{f.stem}.npz")["points"].astype(np.float32) * float(c["scale"][ref])
np.save(o / "points.npy", P); shutil.copy(run / "fp" / "intrinsics.json", o / "intrinsics.json"); (o / "ref.txt").write_text(str(ref))
print(f"ref {ref}; mask px {(cv2.imread(str(o / 'mask.png'), 0) > 127).sum()} → {o}")
