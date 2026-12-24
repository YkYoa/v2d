"""Giữ hướng vật ổn định (không đọc GT). Mỗi frame có nhiều hướng ứng viên: hướng CARI4D, hướng của frame ±4/12/30/75, 3 hướng lật 180° quanh trục hộp bao.
   Chi phí = (1 − IoU hình chiếu với mask, bỏ qua chỗ người che) + wd × lệch độ sâu bề mặt so với MoGe / cỡ vật; Viterbi chọn chuỗi rẻ nhất, phạt xoay nhanh (lam).
   Tâm vật giữ nguyên. Chạy sau fix_jumps.py.
   python track1_submit/fix_rot.py --run outputs/t1real/ep11_moge --track track_c4d_s3dreg_fix.npz --glb object_c4d_s3dreg.glb -o track_c4d_s3dreg_rot.npz"""
import argparse
from pathlib import Path
import cv2, numpy as np, trimesh
G = 56; OFF = (0, -4, 4, -12, 12, -30, 30, -75, 75)


def prep(run, glb, s, sam2="sam2"):
    """Điểm bề mặt, tâm, và lưới G×G quanh mask cho từng frame: mask, vùng bỏ qua, độ sâu."""
    run = Path(run); m = trimesh.load(run / glb, force="mesh"); c0 = np.asarray(m.bounds).mean(0); P = (m.sample(2500, seed=0) - c0) * s; B = np.asarray(m.bounding_box_oriented.primitive.transform)[:3, :3]
    z = sorted((run / "moge").glob("*.npz")); d0 = np.load(z[0]); K = next(np.asarray(d0[n], float) for n in ("K", "intrinsics") if n in d0.files); h, w = d0["depth"].shape; K = K if K[0, 2] > 2 else np.diag([w, h, 1.]) @ K
    fr = []
    for f, g in zip(sorted((run / sam2).glob("*.png")), z):
        l = cv2.resize(cv2.imread(str(f), 0), (w, h), interpolation=cv2.INTER_NEAREST); y, x = np.nonzero(l == 2)
        if len(x) < 60: fr.append(None); continue
        e = max(np.ptp(x), np.ptp(y)) * .8 + 4; o = np.array([(x.min() + x.max()) / 2 - e, (y.min() + y.max()) / 2 - e]); q = ((np.arange(G) + .5) / G * 2 * e)
        yy, xx = np.meshgrid(np.round(q + o[1]).astype(int), np.round(q + o[0]).astype(int), indexing="ij"); ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w); yy, xx = yy.clip(0, h - 1), xx.clip(0, w - 1)
        with np.load(g) as n: D = n["depth"][yy, xx].astype(float)
        L = l[yy, xx]; fr.append((o, G / (2 * e), (L == 2) & ok, (L == 1) | ~ok, np.where(np.isfinite(D), D, 0)))
    return P, c0, B, K, fr


def cost(P, K, R, c, f, wd):
    o, k, M, ig, D = f; X = P @ R.T + c; X = X[X[:, 2] > .05]
    if len(X) < 50: return 2.
    u = ((X[:, :2] / X[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2] - o) * k).astype(int); ok = ((u >= 0) & (u < G)).all(1); out = 1 - ok.mean(); Z = np.full(G * G, 9e3); np.minimum.at(Z, u[ok, 1] * G + u[ok, 0], X[ok, 2])
    Z = cv2.erode(Z.reshape(G, G).astype(np.float32), np.ones((3, 3))); S = Z < 8e3; I = (S & M).sum(); v = 1 - I / max(((S | M) & ~ig).sum() + out * M.sum(), 1)
    if not wd or I < 20: return v + wd
    q = (S & M & (D > 0)); dz = Z[q] - D[q]
    return v + wd * min(np.median(np.abs(dz - np.median(dz))) / (np.ptp(P, 0).max() * .25), 1)


def fix(R, t, s, pre, lam=.3, wd=.5, flips=True):
    P, c0, B, K, fr = pre; T = len(R); c = s * np.einsum("tij,j->ti", R, c0) + t
    Fl = [B @ np.diag(d) @ B.T for d in ([1, -1, -1], [-1, 1, -1], [-1, -1, 1])] if flips else []
    C = np.stack([R[np.clip(np.arange(T) + d, 0, T - 1)] for d in OFF] + [R @ F for F in Fl], 1); N = C.shape[1]
    E = np.array([[cost(P, K, C[i, j], c[i], fr[i], wd) if fr[i] is not None else 0. for j in range(N)] for i in range(T)])
    A, bk = E[0].copy(), np.zeros((T, N), int)
    for i in range(1, T):
        tr = np.einsum("aij,bij->ab", C[i - 1], C[i]); ang = np.degrees(np.arccos(((tr - 1) / 2).clip(-1, 1))); W = A[:, None] + lam * ((ang - 8) / 50).clip(0, 1); bk[i] = W.argmin(0); A = W.min(0) + E[i]
    j = [int(A.argmin())]
    for i in range(T - 1, 0, -1): j.append(int(bk[i][j[-1]]))
    j = np.array(j[::-1]); R2 = C[np.arange(T), j]
    return R2, c - s * np.einsum("tij,j->ti", R2, c0), E[:, 0], E[np.arange(T), j], j


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--track", required=True); ap.add_argument("--glb", required=True); ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--lam", type=float, default=.3); ap.add_argument("--wd", type=float, default=.5); a = ap.parse_args(); cv2.setNumThreads(1)
    k = np.load(Path(a.run) / a.track); R, t, s = k["object_rotation"].astype(float), k["object_translation"].astype(float), float(k["object_scale"])
    R2, t2, e0, e1, j = fix(R, t, s, prep(a.run, a.glb, s), a.lam, a.wd); np.savez(Path(a.run) / a.out, object_rotation=R2, object_translation=t2, object_scale=np.float32(s))
    g = lambda R: np.degrees(np.arccos(((np.einsum("tij,tij->t", R[1:], R[:-1]) - 1) / 2).clip(-1, 1)))
    print(f"{Path(a.run).name}: đổi hướng {(j > 0).sum()}/{len(j)} frame, chi phí TB {e0.mean():.3f} → {e1.mean():.3f}, frame quay > 30°: {(g(R) > 30).sum()} → {(g(R2) > 30).sum()}")
