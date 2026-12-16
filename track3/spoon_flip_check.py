#!/usr/bin/env python3
"""Kiểm tra lật 180° của pose FoundationPose (vật không đối xứng, vd wooden_spoon): bước nhảy xoay giữa 2 frame liên tiếp
(hệ camera, pose FP thô) — góc, trục trong hệ vật (so với trục chính của mesh) — và xoay so với frame đầu theo thời gian
(pose đã hậu xử lý, hệ thế giới trong recon.npz).
  python spoon_flip_check.py --ep-dir outputs/track3/eval_ep35 --object wooden_spoon
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp_prep import mesh_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True); ap.add_argument("--object", default="wooden_spoon"); ap.add_argument("--jump", type=float, default=60)
    a = ap.parse_args()
    import trimesh
    ep = Path(a.ep_dir); pd = ep / "fp" / a.object / "poses"; n = len(list(pd.glob("*.json")))
    R = []
    for i in range(n):
        q = json.load(open(pd / f"{i:06d}.json"))["rotation"]; R.append(Rot.from_quat([q[1], q[2], q[3], q[0]]))
    R = Rot.concatenate(R)
    m = trimesh.load(str(mesh_file(a.object)), force="mesh"); V = np.asarray(m.vertices)
    ev, evec = np.linalg.eigh(np.cov((V - V.mean(0)).T)); ax = evec[:, ::-1]           # trục chính: 0 = dài (cán↔lòng), 1 = rộng, 2 = dày (lõm/lồi)
    rel = R[:-1].inv() * R[1:]                                                         # xoay trong hệ vật giữa i−1 → i
    ang = np.degrees(rel.magnitude()); rv = rel.as_rotvec()
    jumps = []
    for i in np.flatnonzero(ang > a.jump):
        axis = rv[i] / (np.linalg.norm(rv[i]) + 1e-12); c = np.abs(axis @ ax)
        jumps.append({"frame": int(i + 1), "deg": round(float(ang[i]), 1), "axis_vs_principal(dài,rộng,dày)": np.round(c, 2).tolist()})
    out = {"episode_dir": str(ep), "frames": n, "step_deg_p50": round(float(np.median(ang)), 2), "step_deg_p99": round(float(np.percentile(ang, 99)), 1),
           "jumps": jumps}
    if (ep / "recon.npz").exists():
        r = np.load(ep / "recon.npz"); k = [str(x) for x in r["objects"]].index(a.object)
        Rw = Rot.from_quat(r["obj_wxyz_all"][:, k], scalar_first=True); d0 = np.degrees((Rw[0].inv() * Rw).magnitude())
        out["world_rot_vs_f0_deg_every_20"] = np.round(d0[::20], 0).astype(int).tolist()
        Rr = Rw[:-1].inv() * Rw[1:]; out["world_step_deg_max"] = round(float(np.degrees(Rr.magnitude()).max()), 1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
