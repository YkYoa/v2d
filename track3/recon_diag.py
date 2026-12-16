#!/usr/bin/env python3
"""Track 3 — chẩn đoán recon.npz episode chấm: khe hở đáy mesh ↔ mặt bàn (frame 0 + nhỏ nhất), độ cao tay, quãng đường, frame hợp lệ.
Bắt lỗi: cảnh lơ lửng (mọi vật cao hơn bàn nhiều ở frame 0) và vật cắm vào bàn (đáy mesh < bàn).
  m3/.venv/bin/python track3/recon_diag.py [ep ...]      (mặc định: 20 ep chấm)
"""
import json
import sys

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot

EPS = sys.argv[1:] or json.load(open("data/track3_kaggle/roster.json"))
_mesh = {}


def low_z(path, pos, wxyz):
    """điểm thấp nhất của mesh theo thời gian (world z)."""
    if path not in _mesh:
        m = trimesh.load(str(path), force="mesh"); v = np.asarray(m.vertices)
        _mesh[path] = v[np.random.default_rng(0).choice(len(v), min(3000, len(v)), replace=False)]
    v = _mesh[path]; R = Rot.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
    return np.einsum("tij,nj->tni", R, v)[..., 2].min(1) + pos[:, 2]


for e in sorted(EPS, key=int):
    r = np.load(f"outputs/track3/eval_ep{e}/recon.npz", allow_pickle=True)
    objs = [str(o) for o in r["objects"]]; P = r["obj_pos_all"]; Q = r["obj_wxyz_all"]; tz = float(r["table_z"])
    hz = np.nanmin(np.concatenate([r["kp_right"][..., 2].ravel(), r["kp_left"][..., 2].ravel()])) - tz
    s = []
    for k, o in enumerate(objs):
        g = low_z(r["mesh_paths_all"][k], P[:, k], Q[:, k]) - tz
        s.append(f"{o[:12]}:gap0={g[0] * 100:+.1f} gapmin={g.min() * 100:+.1f}cm")
    flag = ("NỔI" if min(float(x.split('gap0=')[1].split()[0]) for x in s) > 3 else "") + \
           (" CẮM" if min(float(x.split('gapmin=')[1].rstrip('cm')) for x in s) < -1 else "")
    print(f"ep{int(e):2d} hand_min={hz * 100:+5.1f}cm  " + "  ".join(s) + f"  {flag}")
