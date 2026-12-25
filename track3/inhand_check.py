"""Track 3 — vật có xoay/trượt BÊN TRONG tay ở động tác mẫu không (người cầm chặt thì gần như không) → dấu hiệu pose vật bị lật/giật.
  m3/.venv/bin/python track3/inhand_check.py [recon_grip.npz]     (~/v2d, CPU, vài giây)
Khung tay = cổ tay + gốc ngón trỏ + gốc ngón út. Xoay tách thành: quanh trục dài của vật | lệch trục dài."""
import sys, numpy as np, trimesh
from scipy.spatial.transform import Rotation as Rt
name = (sys.argv[1:] or ["recon_grip.npz"])[0]
print("ep vật                giây giữ | xoay trong tay so với lúc giữa (độ): quanh trục dài p50 p90 max, lệch trục p50 p90 max | trượt cm p90 | tốc độ xoay vật p99 độ/frame, số bước > 25 độ")
for e in [1, 3, 5, 6, 8, 10, 14, 15, 16, 19, 20, 25, 28, 30, 32, 33, 35, 36, 37, 38]:
    z = np.load(f"/home/hoangpham/v2d/outputs/track3/eval_ep{e}/{name}", allow_pickle=True)
    for k, o in enumerate(z["objects"]):
        R = Rt.from_quat(z["obj_wxyz_all"][:, k][:, [1, 2, 3, 0]]); X = z["obj_pos_all"][:, k]
        V = trimesh.load(z["mesh_paths_all"][k], force="mesh").vertices; ax = np.linalg.svd(V - V.mean(0), full_matrices=False)[2][0]
        st = np.degrees((R[:-1].inv() * R[1:]).magnitude())
        for s in ("right", "left"):
            h = z[f"hold_{s}"][:, k]
            if h.sum() < 15: continue
            K = np.nan_to_num(z[f"kp_{s}"], nan=0.0); h = h & np.isfinite(z[f"kp_{s}"]).all((1, 2)); K[~h] = np.random.default_rng(0).normal(size=(21, 3))
            if h.sum() < 15: continue
            y = K[:, 9] - K[:, 0]; y /= np.linalg.norm(y, axis=1, keepdims=True); n = np.cross(K[:, 5] - K[:, 0], K[:, 17] - K[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)
            H = Rt.from_matrix(np.stack([np.cross(y, n), y, n], -1)); i = np.where(h)[0]; L = H[i].inv() * R[i]; m = L[len(i) // 2]
            m = L[int(np.argmin([(l.inv() * L).magnitude().sum() for l in L]))]
            a = m.apply(ax); b = L.apply(ax); off = np.degrees(np.arccos(np.clip(b @ a, -1, 1))); q = (m.inv() * L).as_quat(); tw = np.degrees(2 * np.arctan2(np.abs(q[:, :3] @ ax), np.abs(q[:, 3])))
            c = H[i].inv().apply(X[i] - K[i, 0]); sl = np.linalg.norm(c - np.median(c, 0), axis=1) * 100; hs = st[np.clip(i[:-1], 0, len(st) - 1)]; p = lambda v, *q: " ".join(f"{np.percentile(v, x):4.0f}" for x in q)
            print(f"{e:<3}{str(o):<18}{s:<6}{h.sum()/20:5.1f} | {p(tw,50,90,100)} , {p(off,50,90,100)} | {np.percentile(sl,90):4.1f} | {np.percentile(hs,99):4.0f} {int((hs>25).sum())}")
