#!/usr/bin/env python3
"""M3 v5 probe — giảm nhiễu tư thế ở FRAME CĂN CHỈNH: metric fit Sim(3) chỉ trên thân ở frame chấm đầu tiên f0,
nên rung khung-khung của thân tại f0 làm lệch cả episode. Thay pose[f0] bằng trung bình pose trong [f0−w, f0+w].
  python variant_f0avg.py --src outputs/var_tr4t005 --sample data/track_1_sample_submission.parquet --w 7 -o outputs/var_f0avg
"""
import argparse, shutil
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--sample", required=True); ap.add_argument("--w", type=int, default=7)
ap.add_argument("--all", action="store_true", help="làm mượt mọi frame (cửa sổ trượt) thay vì chỉ f0")
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ids = pd.read_parquet(a.sample, columns=["row_id"])["row_id"].str.split("_", expand=True)
ep, fr = ids[1].astype(int), ids[2].astype(int); first = fr[fr != 999999].groupby(ep[fr != 999999]).min()
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); d = dict(np.load(f)); P = d["pose"].astype(np.float64); f0 = int(first[e])
    win = P[max(0, f0 - a.w): f0 + a.w + 1]
    if np.abs(win[:, 3:6] - P[f0, 3:6]).max() > np.pi / 2:
        print(f"ep {e}: xoay gốc quấn ±π trong cửa sổ, bỏ qua")
    else:
        P[f0] = win.mean(0)
        print(f"ep {e:2d} f0 {f0}: đổi gốc {np.linalg.norm(P[f0, :3] - d['pose'][f0, :3]) * 100:.2f} (đơn vị tham số), xoay {np.degrees(np.abs(P[f0, 3:6] - d['pose'][f0, 3:6]).max()):.2f}°")
    d["pose"] = P.astype(np.float32); np.savez(out / f.name, **d)
    shutil.copy(f.with_name(f.stem + "_object.glb"), out / (f.stem + "_object.glb"))
