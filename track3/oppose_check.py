#!/usr/bin/env python3
"""Track 3 — tay mẫu có KẸP được vật không: ngón cái và các ngón khác phải ở hai phía đối nhau của vật (khoảng cách chạm nhỏ chưa đủ).
Mỗi frame vật được nhấc (> 3 cm), với tay đang giữ: pháp tuyến mặt vật tại điểm gần đầu ngón cái và gần từng ngón khác (≤ 2.5 cm) → tích vô hướng nhỏ nhất.
≤ −0.5 = hai phía đối nhau (kẹp được); > 0 = cùng một phía. Kèm thứ tự sâu theo camera: ngón cái gần camera hơn ngón khác hay không.
  m3/.venv/bin/python -W ignore track3/oppose_check.py recon_final.npz [--eps 38 19] [--root outputs/track3/eval_ep]"""
import argparse, json
import numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--eps", nargs="*", type=int); ap.add_argument("--root", default="outputs/track3/eval_ep"); a = ap.parse_args()
eps = a.eps or sorted(map(int, json.load(open("data/track3_kaggle/roster.json"))))
for e in eps:
    z = np.load(f"{a.root}{e}/{a.name}", allow_pickle=True); T = len(z["obj_pos_all"]); out = []
    for k, n in enumerate(map(str, z["objects"])):
        m = trimesh.load(str(z["mesh_paths_all"][k]).replace("/data2/huyhoang", "/home/hoangpham"), force="mesh"); P, fi = trimesh.sample.sample_surface(m, 20000, seed=0); N = m.face_normals[fi]; S = cKDTree(P)
        R = Rot.from_quat(z["obj_wxyz_all"][:, k], scalar_first=True).as_matrix(); p = z["obj_pos_all"][:, k]; low = np.array([(P[::20] @ R[t].T + p[t])[:, 2].min() for t in range(T)]); up = low - np.median(np.sort(low)[:max(5, T // 5)]) > 0.03
        for h in ("kp_right", "kp_left"):
            d = []; dz = []
            for t in np.flatnonzero(up):
                K = z[h][t]
                if not np.isfinite(K).all(): continue
                q = (K[[4, 8, 12, 16, 20]] - p[t]) @ R[t]; D, i = S.query(q); near = np.flatnonzero(D[1:] < 0.025) + 1
                if D[0] > 0.025 or not len(near): continue
                d.append((N[i[near]] @ N[i[0]]).min()); c = z["cam_t_wc"][t]; dz.append(np.median(np.linalg.norm(K[[8, 12, 16, 20]][near - 1] - c, axis=1)) - np.linalg.norm(K[4] - c))
            if len(d) >= 0.15 * max(up.sum(), 1) and len(d) >= 5:
                d = np.array(d); dz = np.array(dz) * 100
                out.append(f"{n} {h[3]}: {len(d)}/{up.sum()} frame cầm, đối nhau {100 * (d < -0.5).mean():.0f}%, cùng phía {100 * (d > 0).mean():.0f}%, ngón cái gần camera hơn {100 * (dz > 0).mean():.0f}% (tv {np.median(dz):+.1f} cm)")
    print(f"ep{e}: " + (" | ".join(out) or "không thấy tay cầm"))
