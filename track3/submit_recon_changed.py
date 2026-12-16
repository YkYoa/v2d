#!/usr/bin/env python3
"""Track 3 (agent B) — recon chấm có đổi đáng kể so với BẢN ĐÃ DÙNG ĐỂ TRAIN không (sau các lần hậu xử lý lại của agent A)?
Bản gốc so sánh: --base, hoặc outputs/track3/retrain_base.json {"1": "recon_prev.npz", "8": "recon_prehold.npz"},
mặc định recon_prehold.npz (nếu có) rồi recon_prev.npz.
Luật train lại (main 18/11): với BẤT KỲ vật nào, lệch tâm TB > 1.5 cm HOẶC lệch tâm max > 5 cm HOẶC lệch góc TB > 10°.
Mã thoát 0 = ĐỔI → phải train lại; 1 = không đổi / thiếu bản gốc.
  python track3/submit_recon_changed.py --ep 8 [--base recon_prehold.npz]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

T3 = Path("/home/hoangpham/v2d/outputs/track3")
ap = argparse.ArgumentParser(); ap.add_argument("--ep", type=int, required=True); ap.add_argument("--base")
ap.add_argument("--mean-cm", type=float, default=1.5); ap.add_argument("--max-cm", type=float, default=5.0); ap.add_argument("--rot-deg", type=float, default=10.0)
a = ap.parse_args()
d = T3 / f"eval_ep{a.ep}"
mp = json.load(open(T3 / "retrain_base.json")) if (T3 / "retrain_base.json").exists() else {}
base = a.base or mp.get(str(a.ep)) or next((b for b in ("recon_prehold.npz", "recon_prev.npz") if (d / b).exists()), None)
if not base or not (d / base).exists():
    print(f"ep{a.ep}: không có bản gốc ({base})"); sys.exit(1)
o, n = np.load(d / base), np.load(d / "recon.npz")
po, pn = np.asarray(o["obj_pos_all"], float), np.asarray(n["obj_pos_all"], float)
if po.shape != pn.shape:
    print(f"ep{a.ep}: đổi hình dạng {po.shape} → {pn.shape} (so {base})"); sys.exit(0)
dist = np.linalg.norm(po - pn, axis=-1)                                      # [T,K]
qo, qn = np.asarray(o["obj_wxyz_all"], float), np.asarray(n["obj_wxyz_all"], float)
ang = np.stack([np.degrees((Rot.from_quat(qo[:, k], scalar_first=True).inv() * Rot.from_quat(qn[:, k], scalar_first=True)).magnitude())
                for k in range(po.shape[1])], 1)
mean_cm, max_cm, rot = dist.mean(0) * 100, dist.max(0) * 100, ang.mean(0)
ch = bool((mean_cm > a.mean_cm).any() or (max_cm > a.max_cm).any() or (rot > a.rot_deg).any())
print(f"ep{a.ep} (so {base}): tâm TB {np.round(mean_cm, 2).tolist()} cm, max {np.round(max_cm, 1).tolist()} cm, góc TB {np.round(rot, 1).tolist()}° → {'TRAIN LẠI' if ch else 'giữ'}")
sys.exit(0 if ch else 1)
