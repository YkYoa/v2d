#!/usr/bin/env python3
"""Track 3 — chấm local bằng ĐÚNG hàm của kit (v2dlb.track3_pose): quỹ đạo vật trong recon.npz (vd chế độ --no-mocap,
hoặc quỹ đạo rollout policy) so với mocap của episode public, sau 1 phép căn thế giới theo cảnh đầu (_align_registered_scene).
Trục đối xứng (host giữ bản gốc): cốc = trục ước lượng từ mesh, bậc 360; nắp = pháp tuyến, bậc 2; vật khác: không.
  python t3_score.py --episode 11 --recon outputs/track3/nm_ep11 [--recon2 ...]
  python t3_score.py --episode 11 --traj rollout.npz          # npz có objects, obj_pos_all [T,K,3], obj_wxyz_all [T,K,4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "/home/hoangpham/v2d/m3/kit/v2d_submission_kit")
from fp_prep import DATA, mesh_file  # noqa: E402
from v2dlb.track3_pose import _align_registered_scene, _registered_pose_metric  # noqa: E402

SYM_AXIAL = {"beige_cup", "blue_cup"}; SYM_HALF = {"white_pot_lid"}
METRICS = [("add_auc", "AUC"), ("spider_sr", "SP-SR"), ("maniptrans_sr", "MP-SR"), ("mppe_cm", "MPPE"), ("rpe_cm", "RPE")]


def sym_axis(pts):
    ev, evec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    gaps = [abs(ev[i] - ev[(i + 1) % 3]) + abs(ev[i] - ev[(i + 2) % 3]) for i in range(3)]
    return evec[:, int(np.argmax(gaps))]


def score(episode, names, pos, wxyz, per_object=True):
    import trimesh
    rows = pq.read_table(DATA / f"data/chunk-000/episode_{episode:06d}.parquet").column("observation.objects").to_pylist()
    gnames = [o["name"] for o in rows[0]]; G = np.array([[o["pose"] for o in r] for r in rows], float); V = np.array([[o["visible"] for o in r] for r in rows])
    order = [list(names).index(g) for g in gnames]                             # quỹ đạo theo thứ tự của GT
    T = min(len(G), len(pos)); keep = V[:T].all(1)
    ach = np.concatenate([pos[:T, order], wxyz[:T, order][..., [1, 2, 3, 0]]], -1)[keep][:, None]      # [T,1,K,7] xyzw
    ref = np.concatenate([G[:T, :, :3], G[:T, :, 3:][..., [1, 2, 3, 0]]], -1)[keep][:, None]
    verts, axes, orders = [], [], []
    for g in gnames:
        m = trimesh.load(str(mesh_file(g)), force="mesh"); pts = np.asarray(trimesh.sample.sample_surface(m, 1000, seed=0)[0]); verts.append(pts)
        if g in SYM_AXIAL:
            axes.append(sym_axis(pts)); orders.append(360)
        elif g in SYM_HALF:
            axes.append(sym_axis(pts)); orders.append(2)
        else:
            axes.append(np.zeros(3)); orders.append(1)
    al = _align_registered_scene(ach, ref, axes)
    res = {"frames": int(keep.sum()), "objects": gnames}
    for key, lab in METRICS:
        res[lab] = round(float(_registered_pose_metric(key, al, ref, verts, axes, orders)), 4)
    if per_object and len(gnames) > 1:
        res["per_object"] = {}
        for j, g in enumerate(gnames):
            sub = (al[:, :, [j]], ref[:, :, [j]], [verts[j]], [axes[j]], [orders[j]])
            res["per_object"][g] = {lab: round(float(_registered_pose_metric(key, *sub)), 4) for key, lab in METRICS if key != "rpe_cm"}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, required=True); ap.add_argument("--recon", nargs="*", default=[]); ap.add_argument("--traj", nargs="*", default=[])
    a = ap.parse_args()
    for f in [Path(r) / "recon.npz" for r in a.recon] + [Path(t) for t in a.traj]:
        r = np.load(f, allow_pickle=False)
        res = score(a.episode, [str(x) for x in r["objects"]], r["obj_pos_all"], r["obj_wxyz_all"])
        print(f"ep{a.episode} {f.parent.name if f.name == 'recon.npz' else f.name}: " + json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
