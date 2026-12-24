#!/usr/bin/env python3
"""Làm mượt pose của một file fit MHR (vd mhr_fit_s3d.npz của SAM 3D Body, chạy từng frame độc lập) theo thời gian,
giống body_from_fit.py --smooth nhưng chỉ cho 1 thư mục run (không cần episode npz nguồn). Tính lại joints.
  --smooth W : Savitzky–Golay bậc 2, cửa sổ W frame (cột góc pose[:,3:] unwrap trước khi lọc)
  python track1_submit/smooth_fit.py --run outputs/formhoi/ep100_moge --fit mhr_fit_s3d.npz --smooth 9 -o mhr_fit_s3d_sm9.npz
"""
import argparse
from pathlib import Path
import numpy as np, torch
from scipy.signal import savgol_filter

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--fit", required=True); ap.add_argument("--smooth", type=int, default=9)
ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); run = Path(a.run)
dev = "cuda" if torch.cuda.is_available() else "cpu"
mhr = torch.jit.load(a.model, map_location=dev).float().eval()
fit = dict(np.load(run / a.fit)); P = fit["pose"].astype(np.float64); T = len(P)
if a.smooth > 2 and T > a.smooth:
    P[:, 3:] = np.unwrap(P[:, 3:], axis=0)
    P = savgol_filter(P, a.smooth | 1, 2, axis=0, mode="nearest")
flip = np.array([1, -1, -1]) / 100.0; J = []
with torch.no_grad():
    for s in range(0, T, 64):
        n = min(64, T - s)
        prm = torch.tensor(np.concatenate([P[s:s + n], np.broadcast_to(fit["scales"], (n, 68))], 1), dtype=torch.float32, device=dev)
        _, sk = mhr(torch.tensor(fit["shape"], dtype=torch.float32, device=dev)[None].expand(n, -1), prm, torch.zeros(n, 72, device=dev), True)
        J.append(sk[..., :3].cpu().numpy() * flip)
fit["pose"] = P.astype(np.float32); fit["joints"] = np.concatenate(J).astype(np.float32)
np.savez(run / a.out, **fit); print(f"T {T} smooth {a.smooth} → {run / a.out}")
