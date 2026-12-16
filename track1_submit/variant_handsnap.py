#!/usr/bin/env python3
"""M3 v10 — sửa ĐỘ SÂU vật theo bàn tay (ý "depth correction from hand surface" của EgoInfinity), giữ nguyên hình chiếu 2D.

Frame "chạm 2D": khớp bàn tay MHR (chiếu bằng intrinsics của fit) nằm trong / cách mask vật SAM2 (nhãn 2) < --px pixel.
Ở các frame đó tìm tỉ lệ r dọc tia nhìn (t' = r·t, vật giữ hình chiếu) sao cho mặt vật chạm khớp tay gần nhất (cực tiểu khoảng cách,
r ∈ [--rmin, --rmax]). Rồi
  --mode global   : một tỉ lệ cho cả episode = trung vị r các frame chạm (lỗi độ sâu có hệ thống, vd vật mảnh lấy depth nền)
  --mode perframe : r từng frame chạm, nội suy giữa các frame chạm, ngoài cùng giữ 1, làm mượt
--scale-too: nhân cả object_scale với r (vật to/nhỏ theo độ sâu, giữ đúng kích thước hình chiếu — hợp khi thang đo của vật sai cùng depth).
Chỉ nhận episode có ≥ --min-frames frame chạm và khoảng cách trung vị trước sửa > --min-gap (vật đang lệch khỏi tay).
  python variant_handsnap.py --src outputs/var_v9s -o outputs/var_v10s [--episodes 19,28] [--mode global] [--scale-too] [--diag]
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

HANDS = [list(range(42, 65)), list(range(78, 101))]

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--fit", default="mhr_fit_s3d_sm9.npz")
ap.add_argument("-o", "--out", default=None); ap.add_argument("--episodes", default=None)
ap.add_argument("--px", type=float, default=15); ap.add_argument("--rmin", type=float, default=0.5); ap.add_argument("--rmax", type=float, default=2.0)
ap.add_argument("--mode", choices=["global", "perframe"], default="global"); ap.add_argument("--scale-too", action="store_true")
ap.add_argument("--min-frames", type=int, default=20); ap.add_argument("--min-gap", type=float, default=0.05)
ap.add_argument("--step", type=int, default=2); ap.add_argument("--diag", action="store_true")
a = ap.parse_args()
out = None if a.diag else Path(a.out)
if out:
    out.mkdir(parents=True, exist_ok=True)
sel = set(int(x) for x in a.episodes.split(",")) if a.episodes else None
rs = np.exp(np.linspace(np.log(a.rmin), np.log(a.rmax), 61))
np.random.seed(0)
print("ep | frame chạm 2D | d_tay trước (trung vị) | r trung vị [p25 p75] | d_tay sau | áp dụng")
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"; d = dict(np.load(f))
    if out:
        shutil.copy(Path(a.src) / g, out / g)
    if sel is not None and e not in sel:
        if out:
            np.savez(out / f.name, **d)
        continue
    t = d["object_translation"].astype(np.float64); R = d["object_rotation"].astype(np.float64); s = float(d["object_scale"]); T = len(t)
    m = trimesh.load(str(Path(a.src) / g), force="mesh", process=False)
    P = np.asarray(m.sample(600) if len(m.faces) else m.vertices[:: max(1, len(m.vertices) // 600)], np.float64) * s
    run = Path(a.runs) / f"ep{e:02d}"; fit = np.load(run / a.fit); J = fit["joints"].astype(np.float64); fx, fy, cx, cy = fit["intrinsics"]
    frames = sorted((run / "frames").glob("*.jpg")); W, H = cv2.imread(str(frames[0])).shape[1::-1]
    n = min(T, len(J), len(frames)); r_of = np.full(T, np.nan); d0, d1 = [], []
    for i in range(0, n, a.step):
        lab = cv2.imread(str(run / "sam2" / f"{frames[i].stem}.png"), 0)
        if lab is None or not (lab == 2).any():
            continue
        if lab.shape != (H, W):
            lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
        dt = cv2.distanceTransform((lab != 2).astype(np.uint8), cv2.DIST_L2, 3)
        best = None
        for k, idx in enumerate(HANDS):
            q = J[i, idx]
            if (q[:, 2] <= 0.05).any():
                continue
            u = np.clip(fx * q[:, 0] / q[:, 2] + cx, 0, W - 1).astype(int); v = np.clip(fy * q[:, 1] / q[:, 2] + cy, 0, H - 1).astype(int)
            px = float(dt[v, u].min())
            if px < a.px and (best is None or px < best[0]):
                best = (px, k)
        if best is None:
            continue
        q = J[i, HANDS[best[1]]]; Pw = P @ R[i].T + t[i]
        dd = np.array([cKDTree(Pw * r).query(q)[0].min() for r in rs])
        r_of[i] = rs[int(np.argmin(dd))]; d0.append(dd[np.argmin(np.abs(rs - 1))]); d1.append(dd.min())
    ok = np.isfinite(r_of); nc = int(ok.sum()); apply = False
    if nc:
        rc = r_of[ok]; gap = float(np.median(d0)); apply = nc * a.step >= a.min_frames and gap > a.min_gap
        print(f"{e:2d} | {nc * a.step:4d} | {gap:.3f} | {np.median(rc):.2f} [{np.percentile(rc, 25):.2f} {np.percentile(rc, 75):.2f}] | {np.median(d1):.3f} | {'CÓ' if apply else 'không'}")
    else:
        print(f"{e:2d} |    0 |   -   |   -   |   -   | không")
    if out and apply:
        if a.mode == "global":
            ratio = np.full(T, float(np.median(r_of[ok])))
        else:
            idx = np.flatnonzero(ok); ratio = np.interp(np.arange(T), idx, r_of[idx], left=1.0, right=1.0)
            ratio = savgol_filter(ratio, 15, 2, mode="nearest") if T > 15 else ratio
        d["object_translation"] = (t * ratio[:, None]).astype(np.float32)
        if a.scale_too and a.mode == "global":
            d["object_scale"] = np.float32(s * ratio[0])
    if out:
        np.savez(out / f.name, **d)
if out:
    print("→", out)
