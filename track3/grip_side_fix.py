#!/usr/bin/env python3
"""Track 3 — sửa ngón cái / ngón khác bị đặt NGƯỢC phía của vật (MediaPipe đoán ngược chiều sâu khi tay bị che) → tay kẹp được vật.
Một luật cho mọi bài, chạy sau hand_contact_fix.py (cần hold_right / hold_left):
  - Mỗi quãng một tay cầm một vật: mask SAM2 bỏ phiếu ngón cái nằm TRƯỚC vật (chỗ đáng lẽ thấy vật nhưng mask không phải vật) hay SAU (mask vẫn là vật).
  - Phiếu trước ≥ 3 và gấp đôi phiếu sau → ngón cái phải chạm mặt quay VỀ camera, ngón khác (cách vật < 4 cm) chạm mặt quay ĐI. Mỗi đầu ngón trượt dọc tia nhìn
    (≤ 7 cm; hình chiếu lên video giữ nguyên) theo đường rẻ nhất cả quãng: phạt sai phía 3, xa mặt vật quá 1 cm 1/cm, trượt 0.5/cm, đổi giữa hai frame 0.6/cm.
    Ngón đã đúng phía và gần vật thì giá 0 → không đổi. Không đủ phiếu → để nguyên.
  m3/.venv/bin/python -W ignore track3/grip_side_fix.py recon_final.npz recon_grip3.npz [ep ...]      (~/v2d, CPU)"""
import json, sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
T3 = Path("outputs/track3"); TIPS = (4, 8, 12, 16, 20); S = np.arange(-28, 29) * .0025


def runs(m, n=5):
    e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n]


def one(e, src, dst):
    d = T3 / f"eval_ep{e}"; r = dict(np.load(d / src, allow_pickle=True)); f0, f1, cx, cy = r["intrinsics"]; W, H = map(int, r["image_size"]); msg = []
    P, C, Rw = r["obj_pos_all"], r["cam_t_wc"].astype(float), r["cam_R_wc"].astype(float); T = len(P)
    for k, n in enumerate(map(str, r["objects"])):
        m = trimesh.load(str(r["mesh_paths_all"][k]).replace("/data2/huyhoang", "/home/hoangpham"), force="mesh"); V, fi = trimesh.sample.sample_surface(m, 40000, seed=0); N = m.face_normals[fi]; tree = cKDTree(V)
        Q = Rot.from_quat(r["obj_wxyz_all"][:, k], scalar_first=True).as_matrix()
        for side in ("right", "left"):
            K = r["kp_" + side].astype(float)
            for a, b in runs(r["hold_" + side][:, k].astype(bool)):
                u = np.array([t for t in range(a, b) if np.isfinite(K[t]).all()]); front = back = 0
                for t in u[r["obj_valid_all"][u, k].astype(bool)]:                                     # ngón cái: bỏ phiếu trước / sau bằng mask
                    Xc = (V @ Q[t].T + P[t, k] - C[t]) @ Rw[t]; q = (K[t][4] - C[t]) @ Rw[t]; c = q[:2] / q[2]
                    if len(cKDTree(Xc[:, :2] / Xc[:, 2:]).query_ball_point(c, 4 / f0)) < 3: continue
                    mk = cv2.imread(str(d / "sam2" / f"{t:06d}.png"), 0); mk = mk if mk.shape == (H, W) else cv2.resize(mk, (W, H), interpolation=0)
                    x, y = int(c[0] * f0 + cx), int(c[1] * f1 + cy); pa = mk[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
                    if pa.size: v = (pa == k + 1).mean(); front += v < .2; back += v > .7
                tag = f"{n} {side[0].upper()} f{a}-{b - 1} trước/sau {front}/{back}"
                if front < 3 or front < 2 * back: msg.append(tag + ": để nguyên"); continue
                info = []
                for j, tip in enumerate(TIPS):
                    x = K[u, tip] - C[u]; ray = x / np.linalg.norm(x, axis=1, keepdims=True); G = K[u, tip][:, None] + ray[:, None] * S[None, :, None]                  # [n, S, 3]
                    loc = np.einsum("tji,tsj->tsi", Q[u], G - P[u, k][:, None]); D, i = tree.query(loc); D *= 100
                    c = np.einsum("tsi,tsi->ts", N[i], np.einsum("tji,tj->ti", Q[u], -ray)[:, None].repeat(len(S), 1)); wrong = (c < 0) if j == 0 else (c > 0)
                    near = D[:, len(S) // 2] < 4                                                                    # ngón duỗi xa vật: không động tới
                    cost = np.where(near[:, None], 3. * wrong + np.maximum(D - 1, 0), 0) + 50 * np.abs(S); J = 60 * np.abs(S[:, None] - S[None]); A = cost[0]; B = []
                    for t in range(1, len(u)): M = A[None] + J; g = M.argmin(1); B.append(g); A = M[np.arange(len(S)), g] + cost[t]
                    pth = [int(A.argmin())]
                    for g in B[::-1]: pth.append(int(g[pth[-1]]))
                    sh = S[pth[::-1]]
                    if j == 0 or np.abs(sh).max() > 0: info.append(f"{('cái', 'trỏ', 'giữa', 'áp út', 'út')[j]} {np.abs(sh[sh != 0]).mean() * 100 if (sh != 0).any() else 0:.1f}cm/{(sh != 0).mean():.0%}")
                    full = np.interp(np.arange(T), np.r_[a - 10, u, b + 9], np.r_[0, sh, 0], left=0, right=0)                                       # vào / ra trong 10 frame
                    for jj, w in ((tip - 2, 1 / 3), (tip - 1, 2 / 3), (tip, 1)): x = K[:, jj] - C; K[:, jj] += x / np.linalg.norm(x, axis=1, keepdims=True) * (full * w)[:, None]
                msg.append(tag + ": trượt " + ", ".join(info))
            r["kp_" + side] = K
    np.savez(d / dst, **r); return f"ep{e}: " + "; ".join(msg)


if __name__ == "__main__":
    src, dst, *E = sys.argv[1:]; E = E or sorted(json.load(open("data/track3_kaggle/roster.json")), key=int)
    with Pool(12) as p: print(*p.imap(partial(one, src=src, dst=dst), E), sep="\n")
