#!/usr/bin/env python3
"""M3 v5 probe — mặt sau vật đối xứng: thay lớp sau (lùi 3 cm dọc tia) bằng ẢNH GƯƠNG của mặt trước qua mặt phẳng "đường viền"
(độ sâu phân vị `--pct` của mặt trước dọc hướng nhìn trung bình). Vật lồi nhìn từ trước: mặt nhìn thấy ≈ nửa trước → gương ≈ nửa sau.
Mesh gốc (object_from_depth.surface_mesh): đỉnh = [trước (n); sau (n)], sau = trước + tia·thickness.
  python variant_mirror.py --src outputs/var_tr2 -o outputs/var_tr2m --skip hula_hoop
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np, trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--skip", default="hula_hoop"); ap.add_argument("--only", default=None); ap.add_argument("--pct", type=float, default=90)
ap.add_argument("--min-th", type=float, default=0.03)
ap.add_argument("--uniform", type=float, default=None, help="thay vì gương: lớp sau lùi đều X m dọc tia")
ap.add_argument("--meta", default="data/v2d_challenge/track_1/meta/episodes_metadata.jsonl")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
obj = {json.loads(l)["episode_index"]: json.loads(l)["object"] for l in open(a.meta)}
skip = set(a.skip.split(",")) if a.skip else set(); only = set(a.only.split(",")) if a.only else None
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.with_name(f.stem + "_object.glb"); shutil.copy(f, out / f.name)
    if obj[e] in skip or (only is not None and obj[e] not in only):
        shutil.copy(g, out / g.name); continue
    m = trimesh.load(str(g), force="mesh", process=False); V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
    n = len(V) // 2; Vf, Vb = V[:n], V[n:]; ray = Vb - Vf; th = np.linalg.norm(ray, axis=1, keepdims=True)
    ray = ray / np.maximum(th, 1e-9); rc = ray.mean(0); rc /= np.linalg.norm(rc)
    d = Vf @ rc; dsil = np.percentile(d, a.pct)
    Vb2 = Vf + ray * (a.uniform if a.uniform is not None else np.maximum(2 * (dsil - d), a.min_th)[:, None])
    trimesh.Trimesh(np.concatenate([Vf, Vb2]), F, process=False).export(str(out / g.name))
    print(f"ep {e:2d} {obj[e]:18s} độ dày trung vị {np.median(np.maximum(2*(dsil-d), a.min_th))*100:.1f} cm, max {np.max(2*(dsil-d))*100:.1f} cm")
print("→", out)
