#!/usr/bin/env python3
"""Track 3 (agent B) — adapter tạm: thêm các key NHIỀU VẬT vào recon.npz một vật (ego_recon.py chế độ mocap) từ parquet mocap public,
để retarget_multi.py chạy được trước khi agent A xuất recon nhiều vật. Không dùng cho episode chấm (không có mocap).

Key thêm (hợp đồng chung): objects [K], obj_pos_all [T,K,3], obj_wxyz_all [T,K,4] (w trước), obj_valid_all [T,K], mesh_paths_all [K]
(mesh scan gộp đỉnh + giảm lưới, mét, cùng hệ body với pose), main_index; table_z = đáy thấp nhất các vật ở frame đầu (mặt bàn thật,
không phải đáy vật nằm chồng lên vật khác).
Chạy bằng m3 venv (có fast_simplification):
  m3/.venv/bin/python track3/make_multi_recon.py --recon outputs/track3/ep11/recon.npz --episode 11 --out outputs/track3/ep11/recon_multi.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot

DATA = Path("/home/hoangpham/v2d/data/v2d_challenge/track_3/public")


def mesh_file(nm):
    d = DATA / "mesh" / nm
    for f in (d / f"{nm}.glb", d / f"{nm}_visual.glb"):
        if f.exists():
            return f
    return sorted(d.glob("*.glb"))[0]


def sim_mesh(nm, out_dir, faces):
    import fast_simplification
    import trimesh
    out = Path(out_dir) / f"{nm}_sim.obj"
    if not out.exists():
        m = trimesh.load(str(mesh_file(nm)), force="mesh", process=False)
        mm = trimesh.Trimesh(m.vertices, m.faces, process=True); mm.merge_vertices(merge_tex=True, merge_norm=True)
        v, f = fast_simplification.simplify(np.asarray(mm.vertices, np.float32), np.asarray(mm.faces), target_count=faces)
        trimesh.Trimesh(v, f, process=True).export(out)
    return str(out.resolve())


def fill_invalid(P, valid):
    """Frame vật không thấy (pose = 0) → giữ pose hợp lệ gần nhất (trước, rồi sau)."""
    P = P.copy()
    for k in range(P.shape[1]):
        idx = np.flatnonzero(valid[:, k])
        if not len(idx):
            raise SystemExit(f"vật {k} không có frame hợp lệ")
        near = idx[np.clip(np.searchsorted(idx, np.arange(len(P))), 0, len(idx) - 1)]
        prev = idx[np.clip(np.searchsorted(idx, np.arange(len(P)), side="right") - 1, 0, len(idx) - 1)]
        use = np.where(prev <= np.arange(len(P)), prev, near)
        P[~valid[:, k], k] = P[use[~valid[:, k]], k]
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True); ap.add_argument("--episode", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--faces", type=int, default=4000)
    a = ap.parse_args()
    import trimesh
    r = dict(np.load(a.recon)); T = len(r["obj_pos"])                     # chỉ mảng số / chuỗi, không cần pickle
    rows = pq.read_table(DATA / f"data/chunk-000/episode_{a.episode:06d}.parquet").column("observation.objects").to_pylist()[:T]
    names = [o["name"] for o in rows[0]]
    P = np.array([[o["pose"] for o in rw] for rw in rows], float); valid = np.array([[o["visible"] for o in rw] for rw in rows])
    P = fill_invalid(P, valid)
    meshes = [sim_mesh(nm, Path(a.recon).parent, a.faces) for nm in names]
    main = names.index(str(r["object_name"])) if "object_name" in r and str(r["object_name"]) in names else int(np.argmax(np.ptp(P[:, :, :3], 0).max(1)))
    bottoms = []
    for k, mp in enumerate(meshes):
        v = np.asarray(trimesh.load(mp, force="mesh").vertices)
        bottoms.append(float((v @ Rot.from_quat(P[0, k, 3:7], scalar_first=True).as_matrix().T + P[0, k, :3])[:, 2].min()))
    r.update(objects=np.array(names), obj_pos_all=P[:, :, :3], obj_wxyz_all=P[:, :, 3:7] / np.linalg.norm(P[:, :, 3:7], axis=-1, keepdims=True),
             obj_valid_all=valid, mesh_paths_all=np.array(meshes), main_index=main, table_z=min(bottoms))
    np.savez(a.out, **r)
    print(f"{a.out}: vật {names}, chính {names[main]}, đáy frame đầu {np.round(bottoms, 3)} → table_z {min(bottoms):.3f}")


if __name__ == "__main__":
    main()
