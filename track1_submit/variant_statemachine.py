#!/usr/bin/env python3
"""M3 v10 — máy trạng thái vật (ý EgoInfinity / Rice RobotPI Lab), hậu xử lý trên một thư mục episode (vd var_v9s).

Mỗi frame: khoảng cách gần nhất mặt vật ↔ khớp bàn tay MHR (phải 42–64, trái 78–100; khớp lấy từ <run>/<fit>, cùng hệ toạ độ với vật
đã "chở" sang thân), tốc độ tâm vật → trạng thái
  grasped (cầm): d < --g-in (ra khi d > --g-out), đoạn ≥ --min-len frame  → gắn cứng vật vào bàn tay gần nhất:
        T_tay(t) = Kabsch(khớp lòng bàn tay t ← khớp đó ở frame giữa đoạn); pose vật trong hệ tay = trung vị (tịnh tiến) + trung bình
        chordal (xoay) trên cả đoạn; pose mới = T_tay(t) · pose_trong_tay
  static (đứng yên): không cầm, tốc độ < --v-static m/s, đoạn ≥ --min-len  → đóng băng pose = trung vị đoạn
  moving: giữ nguyên.
Tuỳ chọn --depthfix: frame cầm → dời vật dọc tia nhìn để mặt vật chạm lớp khớp tay gần nhất (kẹp ±--depth-clip m), làm mượt.
Cuối cùng SavGol(--sg, 2) trên tịnh tiến các frame đã sửa. Thân người (pose/shape/scales) giữ nguyên → CD-H không đổi.
  python variant_statemachine.py --src outputs/var_v9s -o outputs/var_v10a [--episodes 0,2] [--no-static] [--no-grasp] [--depthfix] [--diag]
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

HANDS = {"right": list(range(42, 65)), "left": list(range(78, 101))}


def kabsch(A, B):
    """R, t: R A + t ≈ B."""
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb); U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(Rs.sum(0)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt


def segments(mask, min_len):
    out, i, T = [], 0, len(mask)
    while i < T:
        if mask[i]:
            j = i
            while j < T and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def hysteresis(d, lo, hi):
    on, out = False, np.zeros(len(d), bool)
    for t, x in enumerate(d):
        on = (x < lo) if not on else (x < hi)
        out[t] = on
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--fit", default="mhr_fit_s3d_sm9.npz")
ap.add_argument("-o", "--out", default=None); ap.add_argument("--episodes", default=None, help="chỉ sửa các episode này (mặc định tất cả)")
ap.add_argument("--g-in", type=float, default=0.03); ap.add_argument("--g-out", type=float, default=0.06)
ap.add_argument("--v-static", type=float, default=0.05); ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--min-len", type=int, default=10); ap.add_argument("--sg", type=int, default=7)
ap.add_argument("--no-static", action="store_true"); ap.add_argument("--no-grasp", action="store_true")
ap.add_argument("--depthfix", action="store_true"); ap.add_argument("--depth-clip", type=float, default=0.10)
ap.add_argument("--max-shift", type=float, default=0.10, help="frame bị dời > ngưỡng (m) thì giữ pose gốc (0 = tắt)")
ap.add_argument("--diag", action="store_true", help="chỉ in thống kê, không ghi")
a = ap.parse_args()
out = None if a.diag else Path(a.out)
if out:
    out.mkdir(parents=True, exist_ok=True)
sel = set(int(x) for x in a.episodes.split(",")) if a.episodes else None
rng = np.random.default_rng(0)
print("ep |  T  | d_tay trung vị / p10 (m) | %cầm | %đứng yên | dời tịnh tiến trung vị / max (cm) sau sửa")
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
    P = (np.asarray(m.sample(800) if len(m.faces) else m.vertices[rng.choice(len(m.vertices), min(800, len(m.vertices)), replace=False)], np.float64)) * s
    J = np.load(Path(a.runs) / f"ep{e:02d}" / a.fit)["joints"].astype(np.float64)
    n = min(T, len(J)); J = J[:n]
    # khoảng cách mặt vật ↔ khớp tay, theo từng tay
    dist = np.full((T, 2), np.inf)
    for i in range(n):
        tree = cKDTree(P @ R[i].T + t[i])
        for k, idx in enumerate(HANDS.values()):
            dist[i, k] = tree.query(J[i, idx])[0].min()
    dmin = dist.min(1); spd = np.r_[0, np.linalg.norm(np.diff(t, axis=0), axis=1)] * a.fps
    spd = np.convolve(spd, np.ones(5) / 5, mode="same")
    grasp = hysteresis(dmin, a.g_in, a.g_out); static = (~grasp) & (spd < a.v_static)
    t2, R2 = t.copy(), R.copy(); touched = np.zeros(T, bool)
    if not a.no_static:
        for i0, i1 in segments(static, a.min_len):
            t2[i0:i1] = np.median(t[i0:i1], 0); R2[i0:i1] = chordal_mean(R[i0:i1]); touched[i0:i1] = True
    if not a.no_grasp:
        for i0, i1 in segments(grasp[:n], a.min_len):
            k = int(np.argmin(dist[i0:i1].mean(0))); idx = HANDS[list(HANDS)[k]]
            # khớp "lòng bàn tay" (gần cổ tay, ít bị gập ngón): cách cổ tay < 8.5 cm ở frame giữa
            mid = (i0 + i1) // 2; palm = [j for j in idx if np.linalg.norm(J[mid, j] - J[mid, idx[0]]) < 0.085]
            ref = J[mid, palm]; loc_t, loc_R = [], []
            Th = [kabsch(ref, J[i, palm]) for i in range(i0, i1)]                       # hệ tay(t) ← hệ tay(mid)
            for (Rh, th), i in zip(Th, range(i0, i1)):
                loc_R.append(Rh.T @ R[i]); loc_t.append(Rh.T @ (t[i] - th))
            Rl, tl = chordal_mean(np.array(loc_R)), np.median(np.array(loc_t), 0)
            for (Rh, th), i in zip(Th, range(i0, i1)):
                R2[i] = Rh @ Rl; t2[i] = Rh @ tl + th; touched[i] = True
    if a.depthfix:
        ratio = np.ones(T)
        for i in np.flatnonzero(grasp[:n]):
            k = int(np.argmin(dist[i])); H = J[i, HANDS[list(HANDS)[k]]]; Pw = P @ R2[i].T + t2[i]
            z = t2[i, 2]; best = (np.inf, 1.0)
            for r in np.linspace(1 - a.depth_clip / max(z, 0.3), 1 + a.depth_clip / max(z, 0.3), 21):  # tỉ lệ dọc tia nhìn
                dd = cKDTree(Pw * r).query(H)[0].min()
                if dd < best[0] - 1e-4:
                    best = (dd, r)
            ratio[i] = best[1]
        ratio = savgol_filter(ratio, 9, 2, mode="nearest") if T > 9 else ratio
        t2 = t2 * ratio[:, None]; touched |= np.abs(ratio - 1) > 1e-4
    if a.max_shift > 0:                                                     # dời quá xa = vật trượt / đổi tay cầm → giữ bản gốc
        far = np.linalg.norm(t2 - t, axis=1) > a.max_shift; t2[far] = t[far]; R2[far] = R[far]; touched &= ~far
    if a.sg > 2 and T > a.sg and touched.any():
        sm = savgol_filter(t2, a.sg | 1, 2, axis=0, mode="nearest"); t2[touched] = sm[touched]
    sh = np.linalg.norm(t2 - t, axis=1) * 100
    fin = np.isfinite(dmin)
    print(f"{e:2d} | {T:4d} | {np.median(dmin[fin]):.3f} / {np.percentile(dmin[fin], 10):.3f} | {grasp.mean() * 100:4.0f} | {static.mean() * 100:4.0f} | "
          f"{np.median(sh):5.1f} / {sh.max():5.1f}")
    if out:
        d["object_translation"] = t2.astype(np.float32); d["object_rotation"] = R2.astype(np.float32); np.savez(out / f.name, **d)
if out:
    print("→", out)
