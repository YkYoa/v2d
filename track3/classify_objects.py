#!/usr/bin/env python3
"""Track 3 (agent B) — phân loại từng vật của episode chấm: "manipulated" (bị thao tác) hay "resting" (nằm yên) từ recon.npz nhiều vật.
resting = quãng dịch tâm (max khoảng cách tới vị trí frame đầu) < --travel (3 cm) VÀ góc xoay lớn nhất so với frame đầu < --rot (15°).
  python track3/classify_objects.py [--eps 1 3 5 …] [--travel 0.03] [--rot 15]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

W = Path("/home/hoangpham/v2d")
ap = argparse.ArgumentParser(); ap.add_argument("--eps", nargs="*", type=int); ap.add_argument("--travel", type=float, default=0.03)
ap.add_argument("--rot", type=float, default=15.0); ap.add_argument("--root", default=str(W / "outputs/track3")); ap.add_argument("--prefix", default="eval_ep")
a = ap.parse_args()
eps = a.eps or sorted(int(k) for k in json.load(open(W / "data/track3_kaggle/roster.json")))
out = {}
for e in eps:
    r = np.load(Path(a.root) / f"{a.prefix}{e}/recon.npz"); names = [str(n) for n in r["objects"]]
    P = np.asarray(r["obj_pos_all"], float); Q = np.asarray(r["obj_wxyz_all"], float); row = {}
    for k, nm in enumerate(names):
        tr = float(np.linalg.norm(P[:, k] - P[0, k], axis=1).max())
        rot = float(np.degrees((Rot.from_quat(Q[0, k], scalar_first=True).inv() * Rot.from_quat(Q[:, k], scalar_first=True)).magnitude()).max())
        row[nm] = {"travel_cm": round(tr * 100, 1), "rot_deg": round(rot, 1), "class": "resting" if tr < a.travel and rot < a.rot else "manipulated"}
    out[e] = row
    print(f"ep{e:>2}: " + "; ".join(f"{nm} {v['class']} ({v['travel_cm']} cm, {v['rot_deg']}°)" for nm, v in row.items()))
(Path(a.root) / "object_classes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
n2 = sum(1 for row in out.values() if len(row) == 2 and sum(v["class"] == "resting" for v in row.values()) == 1)
print(f"→ {n2}/{len(out)} episode có đúng 1 vật nằm yên + 1 vật bị thao tác; ghi object_classes.json")
