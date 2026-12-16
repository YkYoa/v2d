#!/usr/bin/env python3
"""M3 v7 — tạo thư mục episode có THÂN lấy từ một file fit (vd mhr_fit_s3d.npz của SAM 3D Body); phần vật giữ của --src
(sau đó variant_transport sẽ thay vật). Tuỳ chọn làm mượt pose theo thời gian (SAM 3D Body chạy từng frame độc lập).
  --smooth W : Savitzky–Golay bậc 2, cửa sổ W frame, trên pose[:, :136] (cột góc được unwrap trước khi lọc)
Cũng ghi lại <run>/<fit-out> với joints tính lại cho pose đã làm mượt (để variant_transport dùng đúng thân).
  python body_from_fit.py --src outputs/track1_episodes_v4 --fit mhr_fit_s3d.npz --smooth 9 --fit-out mhr_fit_s3d_sm9.npz -o outputs/var_s3d_sm9
"""
import argparse, shutil
from pathlib import Path
import numpy as np, torch
from scipy.signal import savgol_filter

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--fit", required=True)
ap.add_argument("--smooth", type=int, default=0); ap.add_argument("--fit-out", default=None)
ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
mhr = torch.jit.load(a.model, map_location="cuda" if torch.cuda.is_available() else "cpu").float().eval()
dev = next(mhr.parameters()).device if list(mhr.parameters()) else ("cuda" if torch.cuda.is_available() else "cpu")
flip = np.array([1, -1, -1]) / 100.0
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); run = Path(a.runs) / f"ep{e:02d}"; d = dict(np.load(f)); T = len(d["pose"])
    fit = dict(np.load(run / a.fit)); P = fit["pose"][:T].astype(np.float64)
    if a.smooth > 2 and T > a.smooth:
        P[:, 3:] = np.unwrap(P[:, 3:], axis=0)
        P = savgol_filter(P, a.smooth | 1, 2, axis=0, mode="nearest")
    d["pose"] = P.astype(np.float32); d["scales"] = fit["scales"]; d["shape"] = fit["shape"]
    np.savez(out / f.name, **d); shutil.copy(f.with_name(f.stem + "_object.glb"), out / (f.stem + "_object.glb"))
    if a.fit_out:
        J = []
        with torch.no_grad():
            for s in range(0, T, 64):
                n = min(64, T - s)
                prm = torch.tensor(np.concatenate([P[s:s + n], np.broadcast_to(fit["scales"], (n, 68))], 1), dtype=torch.float32, device=dev)
                _, sk = mhr(torch.tensor(fit["shape"], device=dev)[None].expand(n, -1), prm, torch.zeros(n, 72, device=dev), True)
                J.append(sk[..., :3].cpu().numpy() * flip)
        fit["joints"] = np.concatenate(J).astype(np.float32); fit["pose"] = d["pose"]; np.savez(run / a.fit_out, **fit)
    print(f"ep {e:2d}: T {T}")
print("→", out)
