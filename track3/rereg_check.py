#!/usr/bin/env python3
"""Track 3 — đo pose vật SAU dựng (đã lọc + nội suy) với mocap trên clip public, để so FoundationPose có / không bắt lại vật.
So trong hệ camera từng frame (camera của mocap lấy từ ep<E>/recon.npz), nên không phụ thuộc cách căn thế giới. ADD (cốc: ADD-S), AUC ngưỡng 1–9 cm; tách riêng các frame FP bị mất ở bản gốc.
  m3/.venv/bin/python -W ignore track3/rereg_check.py nm rb rr --eps 31 21     (tiền tố thư mục outputs/track3/<tiền tố>_ep<E>)"""
import argparse, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp_prep import DATA, mesh_file  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("pre", nargs="+"); ap.add_argument("--eps", nargs="+", type=int, required=True); a = ap.parse_args()
R_ = lambda q: Rot.from_quat(q, scalar_first=True).as_matrix()
root = Path("outputs/track3"); TH = np.arange(1, 10) / 100; tot = {p: [] for p in a.pre}
for e in a.eps:
    rows = pq.read_table(DATA / f"data/chunk-000/episode_{e:06d}.parquet").column("observation.objects").to_pylist()
    gn = [o["name"] for o in rows[0]]; G = np.array([[o["pose"] for o in r] for r in rows], float); gv = np.array([[o["visible"] for o in r] for r in rows], bool)
    lost0 = None
    for p in a.pre:
        f = root / f"{p}_ep{e}/recon.npz"
        if not f.exists():
            print(f"ep{e} {p}: chưa có"); continue
        z = np.load(f, allow_pickle=True); names = [str(x) for x in z["objects"]]; val = z["obj_valid_all"].astype(bool); T = min(len(val), len(G))
        P = np.concatenate([z["obj_pos_all"], z["obj_wxyz_all"]], -1); m = np.load(root / f"ep{e}/recon.npz", allow_pickle=True)      # camera neo theo mocap, chỉ để đo
        cam = lambda q, t, X: (X - q["cam_t_wc"][t]) @ q["cam_R_wc"][t]                                                              # thế giới → camera frame t
        if lost0 is None:
            lost0 = {n: ~val[:T, k] for k, n in enumerate(names)}
        for k, n in enumerate(names):
            g = gn.index(n); v = np.random.default_rng(0).permutation(np.asarray(trimesh.load(mesh_file(n), force="mesh").vertices))[:1500]; add = np.full(T, np.nan)
            for t in np.flatnonzero(gv[:T, g]):
                A = cam(z, t, v @ R_(P[t, k, 3:]).T + P[t, k, :3]); B = cam(m, t, v @ R_(G[t, g, 3:]).T + G[t, g, :3])
                add[t] = cKDTree(A).query(B)[0].mean() if n in ("beige_cup", "blue_cup") else np.linalg.norm(A - B, axis=1).mean()
            ok = np.isfinite(add); L = lost0.get(n, np.zeros(T, bool)) & ok; au = (add[ok][:, None] < TH).mean(); tot[p].append(au)
            print(f"ep{e} {n:18s} {p}: AUC {au:.3f}, ADD TV {np.median(add[ok]) * 100:.1f} cm | mất bám {100 * (~val[:T, k]).mean():.0f}% | trên {L.sum()} frame bản đầu bị mất: ADD TV {np.median(add[L]) * 100 if L.any() else 0:.1f} cm, AUC {(add[L][:, None] < TH).mean() if L.any() else 0:.3f}")
for p in a.pre:
    print(p, "AUC TB", round(float(np.mean(tot[p])), 3) if tot[p] else None, len(tot[p]), "vật")
