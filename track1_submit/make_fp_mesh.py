#!/usr/bin/env python3
"""M3 v8 — mesh SAM 3D Objects → mesh mét cho FoundationPose / bài nộp: nhân scale của transform.json (giữ hướng chuẩn của mesh),
giảm lưới (fast_simplification) về --faces mặt, chuyển màu đỉnh theo đỉnh gần nhất của lưới gốc.
  python make_fp_mesh.py --dir outputs/ep03/fp --faces 20000 -o mesh_fp.ply
"""
import argparse, json
from pathlib import Path
import numpy as np, trimesh, fast_simplification
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--faces", type=int, default=20000); ap.add_argument("-o", "--out", default="mesh_fp.ply")
a = ap.parse_args(); d = Path(a.dir)
T = json.load(open(d / "sam3d" / "transform.json")); s = np.array(T["scale"], float)
m = trimesh.load(str(d / "sam3d" / "object.glb"), force="mesh"); V = np.asarray(m.vertices, float) * s; F = np.asarray(m.faces)
vis = m.visual.to_color() if hasattr(m.visual, "to_color") else m.visual
col = getattr(vis, "vertex_colors", None)
red = max(0.0, 1.0 - a.faces / len(F))
V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=red) if red > 0 else (V, F)
mm = trimesh.Trimesh(V2, F2, process=False)
if col is not None and len(col) == len(V):
    mm.visual.vertex_colors = col[cKDTree(V).query(V2)[1]]
mm.export(str(d / a.out))
print(f"{len(F)} → {len(F2)} mặt; kích thước {np.round(V2.max(0) - V2.min(0), 3)} m; màu đỉnh: {col is not None} → {d / a.out}")
