"""Track 3 — sửa độ sâu tay trong recon (một luật cho mọi bài, không đọc đáp án) → recon_grip.npz cạnh file gốc.
   (1) độ sâu tay = phân vị 80 của (độ sâu đo − độ sâu tương đối) trên 21 khớp: khớp bị che chỉ đọc GẦN hơn thật, không bao giờ xa hơn.
   (2) vật đang được nhấc > 3 cm thì tay cầm nó phải chạm nó: trượt tay dọc tia nhìn (hình chiếu lên video giữ nguyên), quy hoạch động cho mượt.
   (3) dự phòng: cả một quãng nhấc mà theo (2) KHÔNG tay nào cầm ở frame nào (vô lý) → tay có 2 ngón gần vật nhất là tay cầm; riêng ngón cái sai độ sâu → trượt
       ngón cái dọc tia nhìn tới mặt vật (≤ 7 cm). Gặp ở cán hình vòng của chổi nhỏ (ep19, ep30); bài khác không đổi.
   Ghi thêm hold_right / hold_left [T, K] để retarget_multi.py --tip-snap kéo đầu ngón robot tới mặt vật.
   m3/.venv/bin/python -W ignore track3/hand_contact_fix.py [ep ...]        (chạy ở ~/v2d trên lab_3, chỉ CPU)"""
import sys, json, os
from functools import partial
from multiprocessing import Pool
from pathlib import Path
import numpy as np, trimesh, cv2
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rt
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "phone_demo"), str(Path(__file__).resolve().parent)]
from hand_depth_test import depths
T3 = Path("outputs/track3"); S = np.arange(-3, 9.01, .25) / 100; TIPS = [8, 12, 16, 20]


def slide(K, C, s):      # đẩy cả bàn tay s mét ra xa camera theo tia nhìn (co giãn quanh camera → hình chiếu không đổi)
    dep = np.linalg.norm(K.mean(-2) - C, axis=-1); return C[..., None, :] + (K - C[..., None, :]) * (1 + s / dep)[..., None, None]


def runs(m, n=5):
    e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= n]


def smooth_path(c, lam=.6):      # c [T, S] cm → chỉ số s mỗi frame; phạt lam cm cho mỗi cm đổi giữa hai frame
    J = lam * np.abs(S[:, None] - S[None]) * 100; A = c[0].copy(); B = []
    for t in range(1, len(c)):
        M = A[None] + J; b = M.argmin(1); B.append(b); A = M[np.arange(len(S)), b] + c[t]
    p = [int(A.argmin())]
    for b in B[::-1]: p.append(int(b[p[-1]]))
    return np.array(p[::-1])


def one(e, src="recon_fixz.npz", dst="recon_grip.npz"):
    import hands_object_from_video as hov
    hov.log = lambda *a, **b: None; d = T3 / f"eval_ep{e}"; r = dict(np.load(d / src, allow_pickle=True)); h = np.load(d / "hands2d.npz")
    uv, hw, _ = hov.assign_sides(h["uv"], h["world"], h["label"], False, int(r["image_size"][0]), "right", False)
    P, C, fx = r["obj_pos_all"], r["cam_t_wc"].astype(float), r["intrinsics"][0]; T, N = P.shape[:2]; msg = []
    trees = [cKDTree(trimesh.load(str(p), force="mesh").sample(15000, seed=0)) for p in r["mesh_paths_all"]]
    Q = [Rt.from_quat(r["obj_wxyz_all"][:, k][:, [1, 2, 3, 0]]) for k in range(N)]
    lift = P[:, :, 2] - P[:1, :, 2] > .03; K1, cost, idx = {}, {}, {}
    for s, side in enumerate(("right", "left")):
        K = r["kp_" + side].astype(float); ok = np.isfinite(K).all((1, 2)); K1[side] = K; r["hold_" + side] = np.zeros((T, N), bool)
        if ok.sum() < 5: continue
        dz = np.full(T, np.nan)
        for i in np.flatnonzero(ok & np.isfinite(uv[:, s]).all((1, 2))):
            D = np.load(d / "depth" / f"{i:06d}.npz")["d"].astype(np.float32) / 1000; D = np.where(D > 0, D, cv2.morphologyEx(D, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
            Z = depths(D, uv[i, s].astype(float), hw[i, s, :, 2].astype(float), fx)
            if Z is not None: dz[i] = np.median(Z["p80"] - Z["cu"])
        g = np.flatnonzero(np.isfinite(dz)); dz = median_filter(np.interp(np.arange(T), g, dz[g]), 9, mode="nearest"); K1[side] = slide(K, C, dz)
        for k in range(N):                                               # giá của từng quãng trượt: ngón cái + 2 ngón gần nhất (cm, chặn 5)
            u = np.flatnonzero(lift[:, k] & ok)
            if len(u) < 5: continue
            L = np.stack([trees[k].query(np.stack([Q[k][i].inv().apply(x - P[i, k]) for i, x in zip(u, slide(K1[side][u], C[u], np.full(len(u), v)))]))[0] for v in S], 1) * 100
            cost[side, k] = np.minimum(L[..., 4], 5) + np.minimum(np.sort(L[..., TIPS], -1)[..., :2].mean(-1), 5) + 5 * np.abs(S); idx[side, k] = u
        msg.append(f"{side[0].upper()} p80 {np.median(dz) * 100:+.1f}")
    for side in ("right", "left"):
        full = np.full((T, N, len(S)), np.inf)
        for k in range(N):
            if (side, k) in cost: full[idx[side, k], k] = cost[side, k]
        near = full.min(-1); ko = near.argmin(1); hold = median_filter((near.min(1) < 2.5).astype(np.uint8), 9, mode="nearest").astype(bool) & np.isfinite(near.min(1)); sh = np.full(T, np.nan)
        for a, b in runs(hold):
            sh[a:b] = S[smooth_path(full[np.arange(a, b), ko[a:b]])]; r["hold_" + side][np.arange(a, b), ko[a:b]] = True
        g = np.flatnonzero(np.isfinite(sh))
        if len(g):
            sh = np.interp(np.arange(T), g, sh[g]); K1[side] = slide(K1[side], C, sh); msg.append(f"{side[0].upper()} cầm {len(g)}f trượt {np.median(sh[g]) * 100:+.1f}")
        r["kp_" + side] = K1[side]
    for k, (a, b_) in [(k, x) for k in range(N) for x in runs(lift[:, k])]:                             # (3) quãng nhấc không ai cầm
        if (r["hold_right"][a:b_, k] | r["hold_left"][a:b_, k]).any(): continue
        loc = lambda x, i: trees[k].query(Q[k][i].inv().apply(x - P[i, k]))[0] * 100; best = None; up = np.arange(a, b_)
        for side in ("right", "left"):
            K = r["kp_" + side].astype(float); u = up[np.isfinite(K[up]).all((1, 2))]
            if len(u) < 5: continue
            c2 = np.median([np.sort(loc(K[i][TIPS], i))[:2].mean() for i in u])
            if c2 < 2.5 and (best is None or c2 < best[0]): best = (c2, side, u)
        if best is None: msg.append(f"{r['objects'][k]} f{a}-{b_ - 1}: nhấc mà không rõ tay nào"); continue
        side, u = best[1:]; K = r["kp_" + side].astype(float); S7 = np.arange(-7, 7.01, .25) / 100; ray = K[u, 4] - C[u]; ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        cc = np.stack([[loc((K[i, 4] + ray[j] * v)[None], i)[0] + 10 * abs(v) for v in S7] for j, i in enumerate(u)]); J = .6 * np.abs(S7[:, None] - S7[None]) * 100; A = cc[0]; B = []
        for t in range(1, len(cc)): M = A[None] + J; b = M.argmin(1); B.append(b); A = M[np.arange(len(S7)), b] + cc[t]
        p = [int(A.argmin())]
        for b in B[::-1]: p.append(int(b[p[-1]]))
        sh = np.interp(np.arange(T), u, S7[p[::-1]]); near = np.interp(np.arange(T), [u[0] - 10, u[0], u[-1], u[-1] + 10], [0, 1, 1, 0])      # vào / ra trong 10 frame
        for j, w in ((2, 1 / 3), (3, 2 / 3), (4, 1)): x = K[:, j] - C; K[:, j] += x / np.linalg.norm(x, axis=1, keepdims=True) * (sh * near * w)[:, None]
        r["kp_" + side] = K; r["hold_" + side][u, k] = True; msg.append(f"{r['objects'][k]} f{a}-{b_ - 1}: dự phòng tay {side} {len(u)}f, ngón cái trượt {np.median(sh[u]) * 100:+.1f}")
    np.savez(d / dst, **r); return f"ep{e}: " + "; ".join(msg)


if __name__ == "__main__":
    f = [x for x in sys.argv[1:] if x.endswith(".npz")]; f += ["recon_fixz.npz", "recon_grip.npz"][len(f):]      # [vào.npz ra.npz] [ep ...]
    E = [x for x in sys.argv[1:] if x.isdigit()] or sorted(json.load(open("data/track3_kaggle/roster.json")), key=int)
    with Pool(12) as p: print(*p.imap(partial(one, src=f[0], dst=f[1]), E), sep="\n")
