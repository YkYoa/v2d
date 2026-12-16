#!/usr/bin/env python3
"""M3 v5 probe — làm đầy mesh vật bằng cách GỘP point cloud vật của mọi frame về hệ toạ độ mesh (dùng quỹ đạo ICP).

Mesh gốc chỉ là mặt nhìn thấy ở 1 frame. Khi vật xoay trong clip (ghế xoay, bát lật, khối xoay…), các frame khác nhìn thấy mặt khác.
  p_local = R_tᵀ (q_t − t_t)       (q_t: điểm vật frame t trong clouds.npz, cùng thang với quỹ đạo gốc trước khi kẹp độ sâu)
Chỉ dùng frame mà ICP khớp tốt (trung vị khoảng cách tới mesh < --max-res), gom voxel, giữ voxel thấy ở ≥ --min-hits frame,
bỏ voxel đã nằm sát mesh gốc (< --near), mỗi voxel còn lại thành 1 tam giác nhỏ diện tích ≈ voxel² (metric lấy mẫu theo diện tích).
  python variant_fuse.py --src outputs/var_tr4t005 --track outputs/track1_episodes_v2fix -o outputs/var_fuse
"""
import argparse, shutil
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--track", required=True); ap.add_argument("--runs", default="outputs")
ap.add_argument("-o", "--out", required=True); ap.add_argument("--voxel", type=float, default=0.015)
ap.add_argument("--max-res", type=float, default=0.03); ap.add_argument("--min-hits", type=int, default=5)
ap.add_argument("--near", type=float, default=0.02); ap.add_argument("--skip", default="")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
skip = {int(x) for x in a.skip.split(",") if x}
rng = np.random.default_rng(0)
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"; shutil.copy(f, out / f.name)
    m = trimesh.load(str(Path(a.src) / g), force="mesh", process=False); V = np.asarray(m.vertices); F = np.asarray(m.faces)
    if e in skip:
        shutil.copy(Path(a.src) / g, out / g); continue
    d = np.load(Path(a.track) / f.name); R, t = d["object_rotation"], d["object_translation"]
    C = np.load(Path(a.runs) / f"ep{e:02d}" / "clouds.npz")["object"]; T = min(len(R), len(C))
    tree = cKDTree(V); pts, used = [], 0
    for i in range(T):
        q = C[i]; q = q[np.isfinite(q[:, 0])]
        if len(q) < 30:
            continue
        loc = (q - t[i]) @ R[i]
        if np.median(tree.query(loc)[0]) > a.max_res:
            continue
        pts.append(loc); used += 1
    if not pts:
        shutil.copy(Path(a.src) / g, out / g); print(f"ep {e:2d}: không frame nào đủ tốt"); continue
    P = np.concatenate(pts); key = np.floor(P / a.voxel).astype(np.int64)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    cen = np.zeros((len(uk), 3)); np.add.at(cen, inv.ravel(), P); cen /= cnt[:, None]
    keep = (cnt >= max(a.min_hits, int(0.02 * used))) & (tree.query(cen)[0] > a.near); c = cen[keep]
    if len(c):
        side = a.voxel * np.sqrt(4 / np.sqrt(3))                     # tam giác đều diện tích = voxel²
        u = rng.normal(size=(len(c), 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        w = np.cross(u, rng.normal(size=(len(c), 3))); w /= np.linalg.norm(w, axis=1, keepdims=True)
        r = side / np.sqrt(3)
        tri = [c + r * (np.cos(k) * u + np.sin(k) * w) for k in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
        Vs = np.stack(tri, 1).reshape(-1, 3); Fs = np.arange(len(Vs)).reshape(-1, 3) + len(V)
        V2, F2 = np.concatenate([V, Vs]), np.concatenate([F, Fs])
    else:
        V2, F2 = V, F
    trimesh.Trimesh(V2, F2, process=False).export(str(out / g))
    print(f"ep {e:2d}: frame dùng {used}/{T}; voxel mới {len(c)} (mesh gốc {len(V)} đỉnh, diện tích gốc {m.area:.3f} m², thêm {len(c) * a.voxel ** 2:.3f} m²)")
print("→", out)
