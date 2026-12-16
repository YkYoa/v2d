#!/usr/bin/env python3
"""M3 v5 probe — độ sâu thân theo SÀN: chân chạm sàn, nên khớp thấp nhất của thân phải ở độ cao gần như không đổi theo thời gian.

NLF ước lượng độ sâu từng frame độc lập → trôi vài % (ở 3 m là 10–20 cm). Camera Track 1 đứng yên, sàn là mặt phẳng cố định:
  n      = pháp tuyến sàn (RANSAC trên điểm MoGe vùng nền phía dưới ảnh, vài frame) — chỉ cần HƯỚNG, không cần thang
  h_t    = min_j n·J_t,j  (độ cao khớp thấp nhất so với camera, theo n)
  H      = trung vị h_t (giữ độ sâu trung bình; Sim(3) của metric lo phần thang chung)
  δ_t    : dời thân dọc tia nhìn tới khớp thấp nhất f̂ sao cho n·(x_low + δ f̂) = H  → δ = (H − h_t)/(n·f̂), kẹp, lọc trung vị + mượt
Ghi: episode với pose[:, :3] đã chỉnh + `<run>/<fit-out>` (joints dời theo) để chạy lại variant_transport.
  python variant_floor.py --src outputs/track1_episodes_v4 --fit mhr_fit_v4.npz --fit-out mhr_fit_v4floor.npz -o outputs/var_floor
"""
import argparse, shutil
from pathlib import Path
import cv2, numpy as np, torch
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--fit", required=True)
ap.add_argument("--fit-out", required=True); ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt")
ap.add_argument("--max-shift", type=float, default=0.4); ap.add_argument("--med", type=int, default=15); ap.add_argument("--sg", type=int, default=15)
ap.add_argument("--gain", type=float, default=1.0, help="nhân δ (0.5 = sửa một nửa)")
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
model = torch.jit.load(a.model, map_location="cpu").float().eval(); flip = np.array([1, -1, -1]) / 100.0


def pelvis(p):
    with torch.no_grad():
        return model(torch.zeros(1, 45), torch.tensor(np.concatenate([p, np.zeros(68)])[None], dtype=torch.float32),
                     torch.zeros(1, 72), True)[1][0, 1, :3].numpy() * flip


p0 = pelvis(np.zeros(136)); Minv = np.linalg.inv(np.stack([pelvis(np.eye(136)[i]) - p0 for i in range(3)]).T)
rng = np.random.default_rng(0)


def floor_normal(run):
    stems = [p.stem for p in sorted((run / "frames").glob("*.jpg"))]; best_all = []
    for s in stems[:: max(1, len(stems) // 6)][:6]:
        d = np.load(run / "moge" / f"{s}.npz"); P, ok = d["points"], d["mask"]
        lab = cv2.imread(str(run / "sam2" / f"{s}.png"), 0); lab = cv2.resize(lab, ok.shape[::-1], interpolation=cv2.INTER_NEAREST)
        m = ok & (lab == 0) & np.isfinite(P).all(-1); m[: int(ok.shape[0] * 0.62)] = False
        q = P[m]; q = q[rng.choice(len(q), min(15000, len(q)), replace=False)]; best = (0, None)
        for _ in range(300):
            x, y, z = q[rng.choice(len(q), 3, replace=False)]; n = np.cross(y - x, z - x)
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n); k = (np.abs((q - x) @ n) < 0.03).sum()
            if k > best[0]:
                best = (k, n)
        n = best[1]; best_all.append(-n if n[1] > 0 else n)          # camera y hướng xuống → pháp tuyến hướng lên có y < 0
    n = np.median(np.stack(best_all), 0); return n / np.linalg.norm(n)


for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); run = Path(a.runs) / f"ep{e:02d}"; d = dict(np.load(f)); T = len(d["pose"])
    fit = dict(np.load(run / a.fit)); J = fit["joints"][:T].astype(np.float64); n = floor_normal(run)
    hj = J @ n; lo = np.argmin(hj, 1); xl = J[np.arange(T), lo]; h = hj[np.arange(T), lo]; H = np.median(h)
    fh = xl / np.linalg.norm(xl, axis=1, keepdims=True); nf = fh @ n
    delta = np.clip((H - h) / np.where(np.abs(nf) > 0.1, nf, np.sign(nf + 1e-9) * 0.1), -a.max_shift, a.max_shift)
    if T > a.med:
        delta = median_filter(delta, a.med, mode="nearest")
    if T > a.sg:
        delta = savgol_filter(delta, a.sg | 1, 2, mode="nearest")
    delta *= a.gain; dcam = delta[:, None] * fh
    d["pose"] = d["pose"].copy(); d["pose"][:, :3] += (dcam @ Minv.T).astype(np.float32)
    np.savez(out / f.name, **d); shutil.copy(f.with_name(f.stem + "_object.glb"), out / (f.stem + "_object.glb"))
    fit["joints"] = (fit["joints"][:T] + dcam[:, None]).astype(np.float32); fit["pose"] = d["pose"]; np.savez(run / a.fit_out, **fit)
    print(f"ep {e:2d}: n·f̂ trung vị {np.median(nf):+.2f}; độ cao khớp thấp nhất: std trước {np.std(h) * 100:.1f} cm; "
          f"dời |δ| trung vị {np.median(np.abs(delta)) * 100:.1f} cm, p95 {np.percentile(np.abs(delta), 95) * 100:.1f} cm")
print("→", out)
