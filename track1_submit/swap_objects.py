#!/usr/bin/env python3
"""Thay trường vật (object_rotation/translation/scale + mesh glb) của một số episode trong --base bằng bản trong --objsrc; giữ thân của --base.
  python swap_objects.py --base outputs/var_s3d_sm0 --objsrc outputs/var_fpA_t --episodes 3 -o outputs/var_fpA
"""
import argparse, shutil
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--objsrc", required=True)
ap.add_argument("--episodes", required=True); ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); sel = {int(x) for x in a.episodes.split(",") if x}
for f in sorted(Path(a.base).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"; d = dict(np.load(f)); src = Path(a.objsrc)
    if e in sel:
        o = np.load(src / f.name)
        for k in ("object_rotation", "object_translation", "object_scale"):
            d[k] = o[k]
        shutil.copy(src / g, out / g)
    else:
        shutil.copy(Path(a.base) / g, out / g)
    np.savez(out / f.name, **d)
print("→", out, "thay vật:", sorted(sel))
