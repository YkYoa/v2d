#!/usr/bin/env python3
"""Track 3 (agent B) — chấm LOCAL quỹ đạo rollout (file episode_XXXXXX.parquet của evaluator chính thức) với mocap của episode PUBLIC,
dùng chính các hàm trong metric_code/track_3/AUC.py (căn cảnh đầu `_align_registered_scene`, đối xứng, AUC / SP-SR / MP-SR / MPPE / RPE).
Xấp xỉ so với host: mesh nộp = mesh scan (đăng ký = đồng nhất), anchor = tâm bề mặt mesh, trục đối xứng: cốc = trục chính khác biệt nhất
(bậc 360), nắp nồi = pháp tuyến (bậc 2), vật khác = không đối xứng.
Bước rollout ↔ frame video: bước phủ đều [0, thời lượng] → frame i ↔ bước i·(n−1)/(T−1) (nội suy; khi fps khai báo = sim.fps và
motion_speed = 1 thì n = T, ánh xạ đồng nhất).
  python track3/submit_local_score.py --traj outputs/track3/submission_test/results/episode_000011.parquet --episode 11 [--objects blue_cup beige_cup]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rot, Slerp

DATA = Path("/home/hoangpham/v2d/data/v2d_challenge/track_3/public")
KIT = Path("/home/hoangpham/v2d/kit/v2d_submission_kit")
AXIAL = {"beige_cup": 360, "blue_cup": 360, "white_pot_lid": 2}


def metric_module():
    spec = importlib.util.spec_from_file_location("t3auc", KIT / "metric_code/track_3/AUC.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def mesh_file(nm):
    d = DATA / "mesh" / nm
    for f in (d / f"{nm}.glb", d / f"{nm}_visual.glb"):
        if f.exists():
            return f
    return sorted(d.glob("*.glb"))[0]


def geometry(nm, M):
    import trimesh
    m = trimesh.load(str(mesh_file(nm)), force="mesh"); V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    anchor, _ = M._surface_moments(V, F)
    pts = M._sample_mesh_surface(V, F, 2000, 0) - anchor
    if nm in AXIAL:
        ev, evec = np.linalg.eigh(np.cov(pts.T))
        if AXIAL[nm] == 360:                                                    # cốc: trị riêng khác biệt nhất
            g = [abs(ev[i] - ev[(i + 1) % 3]) + abs(ev[i] - ev[(i + 2) % 3]) for i in range(3)]; axis = evec[:, int(np.argmax(g))]
        else:                                                                   # nắp: pháp tuyến = trị riêng nhỏ nhất
            axis = evec[:, 0]
        order = AXIAL[nm]
    else:
        axis, order = np.zeros(3), 1
    return anchor, pts, axis, order


def resample(poses, T):
    """poses [n,K,7] (xyz + xyzw) theo bước → [T,K,7] theo frame video."""
    n = len(poses)
    if n == T:
        return poses
    s = np.arange(T) * (n - 1) / (T - 1); out = np.empty((T,) + poses.shape[1:])
    lo = np.floor(s).astype(int).clip(0, n - 1); hi = (lo + 1).clip(0, n - 1); w = (s - lo)[:, None]
    for k in range(poses.shape[1]):
        out[:, k, :3] = (1 - w) * poses[lo, k, :3] + w * poses[hi, k, :3]
        out[:, k, 3:] = Slerp(np.arange(n), Rot.from_quat(poses[:, k, 3:]))(np.clip(s, 0, n - 1)).as_quat()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True); ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--objects", nargs="*", help="tên vật theo thứ tự body của rollout (mặc định: object_body_name)")
    a = ap.parse_args()
    M = metric_module()
    t = pq.read_table(a.traj).to_pandas(); t = t[t.environment_id == 0].sort_values(["step", "object_body_id"])
    B = int(t.object_body_id.max()) + 1; n = int(t.step.max()) + 1
    names = a.objects or [str(x) for x in t[t.step == 0].sort_values("object_body_id").object_body_name]
    cols = [f"achieved_{c}" for c in ("position_x", "position_y", "position_z", "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w")]
    ach = t[cols].to_numpy(float).reshape(n, B, 7)
    rows = pq.read_table(DATA / f"data/chunk-000/episode_{a.episode:06d}.parquet").column("observation.objects").to_pylist()
    rn = [o["name"] for o in rows[0]]; T = len(rows)
    P = np.array([[o["pose"] for o in rw] for rw in rows], float); vis = np.array([[o["visible"] for o in rw] for rw in rows])
    idx = [rn.index(nm) for nm in names]
    ref = np.concatenate([P[:, idx, :3], P[:, idx, 4:7], P[:, idx, 3:4]], -1)  # wxyz → xyzw
    ach = resample(ach, T)
    ok = vis[:, idx].all(1)                                                     # host bỏ frame vật không thấy
    ach, ref = ach[ok][:, None], ref[ok][:, None]                               # [T,1 world,K,7]
    verts, axes, orders = [], [], []
    for k, nm in enumerate(names):
        anchor, pts, axis, order = geometry(nm, M)
        for X in (ach, ref):
            X[:, :, k, :3] += np.einsum("twij,j->twi", M._rotation_matrix(X[:, :, k, 3:]), anchor)
        verts.append(pts); axes.append(axis); orders.append(order)
    ach = M._align_registered_scene(ach, ref, axes)
    res = {m: round(float(M._registered_pose_metric(m, ach, ref, verts, axes, orders)), 4) for m in ("add_auc", "spider_sr", "maniptrans_sr", "mppe_cm", "rpe_cm")}
    res.update(episode=a.episode, objects=names, steps=n, frames=T, frames_scored=int(ok.sum()))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
