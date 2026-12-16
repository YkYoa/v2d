#!/usr/bin/env python3
"""M3 v10 — sửa theo kích thước hình chiếu (diag_silhouette): k = sqrt(diện tích chiếu / mask) trung vị của episode.
  --how depth : t' = k·t   (kéo vật dọc tia nhìn, giữ kích thước thật → hình chiếu khớp mask)
  --how scale : s' = s/k   (giữ độ sâu, đổi kích thước vật)
  --how half  : t' = sqrt(k)·t, s' = s/sqrt(k)  (chia đôi)
  python variant_silscale.py --src outputs/var_v9s --k 2:0.19,17:0.53 --how depth -o outputs/var_v10e
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--k", required=True, help="ep:k,ep:k,...")
ap.add_argument("--how", choices=["depth", "scale", "half", "scale_half"], default="depth"); ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
K = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a.k.split(",")}
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); d = dict(np.load(f)); shutil.copy(f.with_name(f.stem + "_object.glb"), out / (f.stem + "_object.glb"))
    if e in K:
        k = K[e]; kt, ks = {"depth": (k, 1.0), "scale": (1.0, 1 / k), "half": (np.sqrt(k), 1 / np.sqrt(k)), "scale_half": (1.0, 1 / np.sqrt(k))}[a.how]
        d["object_translation"] = (d["object_translation"] * kt).astype(np.float32); d["object_scale"] = np.float32(float(d["object_scale"]) * ks)
        print(f"ep {e:2d}: k {k:.2f} → tịnh tiến ×{kt:.2f}, scale ×{ks:.2f}")
    np.savez(out / f.name, **d)
print("→", out)
