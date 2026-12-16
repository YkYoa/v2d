#!/usr/bin/env python3
"""M3 v8 — quỹ đạo FoundationPose + mesh SAM 3D Objects → trường vật của file episode (hệ camera MoGe × thang nền,
cùng hệ với vật v2/v3, nên dùng tiếp variant_transport để chở sang thân SAM 3D Body).
  point_cam(t) = R_t · p + t_t   (p: đỉnh mesh_fp, mét)  → object_rotation = R_t, object_translation = t_t, object_scale = 1
Mesh nộp bài: mesh_fp giảm tiếp còn --faces mặt (cùng hệ toạ độ). In IoU chiếu/mask trên các frame mẫu để kiểm.
  python fp_to_episode.py --src outputs/track1_episodes_v2fix --episodes 3 -o outputs/track1_episodes_fp
  (copy mọi episode của --src sang -o rồi thay vật cho các episode có <run>/fp/poses đủ frame)
"""
import argparse, json, shutil
from pathlib import Path
import cv2, numpy as np, trimesh, fast_simplification
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--episodes", default=None)
ap.add_argument("--faces", type=int, default=4000); ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
sel = {int(x) for x in a.episodes.split(",")} if a.episodes else None
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"; d = dict(np.load(f)); T = len(d["pose"])
    fp = Path(a.runs) / f"ep{e:02d}" / "fp"; poses = sorted((fp / "poses").glob("*.json")) if (fp / "poses").exists() else []
    if (sel is not None and e not in sel) or len(poses) < T:
        shutil.copy(f, out / f.name); shutil.copy(Path(a.src) / g, out / g)
        if sel is None or e in sel:
            print(f"ep {e:2d}: chưa có đủ pose FP ({len(poses)}/{T}), giữ vật cũ")
        continue
    R = np.zeros((T, 3, 3), np.float32); t = np.zeros((T, 3), np.float32)
    for i in range(T):
        p = json.load(open(fp / "poses" / f"{i:06d}.json")); w, x, y, z = p["rotation"]
        R[i] = Rotation.from_quat([x, y, z, w]).as_matrix() * np.array(p["scale"])[None, :]; t[i] = p["translation"]
    m = trimesh.load(str(fp / "mesh_fp.ply"), process=False); V = np.asarray(m.vertices); F = np.asarray(m.faces)
    red = max(0.0, 1.0 - a.faces / len(F))
    V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=red) if red > 0 else (V, F)
    trimesh.Trimesh(V2, F2, process=False).export(str(out / g))
    d["object_rotation"] = R; d["object_translation"] = t; d["object_scale"] = np.float32(1.0); np.savez(out / f.name, **d)
    K = json.load(open(fp / "intrinsics.json")); ious = []
    for i in np.linspace(0, T - 1, 12).astype(int):
        mk = cv2.imread(str(fp / "masks" / f"{i:06d}.png"), 0) > 127
        if mk.sum() < 50:
            continue
        X = V2 @ R[i].T + t[i]; uv = np.stack([K["fx"] * X[:, 0] / X[:, 2] + K["cx"], K["fy"] * X[:, 1] / X[:, 2] + K["cy"]], 1)
        im = np.zeros(mk.shape, np.uint8)
        for fc in F2:
            cv2.fillConvexPoly(im, uv[fc].round().astype(np.int32), 1)
        ious.append((im.astype(bool) & mk).sum() / max(1, (im.astype(bool) | mk).sum()))
    print(f"ep {e:2d}: vật FP; mesh {len(F2)} mặt; IoU chiếu/mask trung vị {np.median(ious):.3f}, min {np.min(ious):.3f} ({len(ious)} frame)")
print("→", out)
