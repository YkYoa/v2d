#!/usr/bin/env python3
"""M3 v4 probe — thân v4 (NLF) + vị trí vật TƯƠNG ĐỐI thân của bản khác (vd v3), co giãn theo tỉ lệ độ sâu thân:
  t' = J_new + (t_old − J_old) · (z_new / z_old)      (J = pelvis MHR theo frame; mesh + xoay vật giữ của bản mới)
Để tách: CD-O tệ đi ở v4 là do CÁCH ĐẶT VẬT hay do thân/Sim(3).
  python variant_hybrid.py --new outputs/track1_episodes_v4 --new-fit mhr_fit_v4.npz --old outputs/var_oc30 --old-fit mhr_fit.npz -o outputs/var_hyb
"""
import argparse, shutil
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--new", required=True); ap.add_argument("--new-fit", required=True); ap.add_argument("--old", required=True)
ap.add_argument("--old-fit", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--old-rot", action="store_true")
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for f in sorted(Path(a.new).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); d = dict(np.load(f)); o = np.load(sorted(Path(a.old).glob(f"episode_*{e:03d}.npz"))[0])
    r = Path(a.runs) / f"ep{e:02d}"; n = len(d["object_translation"])
    Jn = np.load(r / a.new_fit)["joints"][:n, 1]; Jo = np.load(r / a.old_fit)["joints"][:n, 1]
    k = (Jn[:, 2] / Jo[:, 2])[:, None]
    d["object_translation"] = (Jn + (o["object_translation"][:n] - Jo) * k).astype(np.float32)
    if a.old_rot:
        d["object_rotation"] = o["object_rotation"][:n]
    np.savez(out / f.name, **d); shutil.copy(f.with_name(f.stem + "_object.glb"), out / (f.stem + "_object.glb"))
print("→", out)
