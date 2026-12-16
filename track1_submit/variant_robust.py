# Lọc thời gian bền vững cho track vật (vd CARI4D đã chở sang thân sm9): tâm vật c(t) → trung vị trượt (--win) →
# frame lệch > --thr m là "văng" → nội suy tâm từ frame tốt hai bên, hướng lấy theo frame tốt gần nhất; rồi savgol (--smooth).
#   python variant_robust.py --src outputs/var_bad_all --base outputs/var_v9s --episodes 2,8,17 --thr 0.15 -o outputs/var_rob
import argparse, shutil, numpy as np, trimesh
from pathlib import Path
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
ap = argparse.ArgumentParser()
for k in ("--src", "--base", "--episodes", "-o"): ap.add_argument(k, required=True)
ap.add_argument("--win", type=int, default=31); ap.add_argument("--thr", type=float, default=0.15); ap.add_argument("--smooth", type=int, default=9)
a = ap.parse_args(); out = Path(a.o); out.mkdir(parents=True, exist_ok=True); sel = {int(x) for x in a.episodes.split(",")}
for f in sorted(Path(a.base).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"
    if e not in sel: shutil.copy(f, out / f.name); shutil.copy(Path(a.base) / g, out / g); continue
    d = dict(np.load(f)); s = dict(np.load(Path(a.src) / f.name))
    V = np.asarray(trimesh.load(str(Path(a.src) / g), force="mesh", process=False).vertices, np.float64) * float(s["object_scale"])
    R = s["object_rotation"].astype(np.float64); t = s["object_translation"].astype(np.float64); T = len(t)
    c = np.einsum("tij,j->ti", R, V.mean(0)) + t
    cm = median_filter(c, size=(min(a.win, T | 1), 1), mode="nearest"); dev = np.linalg.norm(c - cm, axis=1); bad = dev > a.thr
    good = np.flatnonzero(~bad)
    if len(good) >= 2 and bad.any():
        for k in range(3): c[:, k] = np.where(bad, np.interp(np.arange(T), good, c[good, k]), c[:, k])
        near = good[np.abs(np.arange(T)[:, None] - good[None]).argmin(1)]; R = np.where(bad[:, None, None], R[near], R)
    if a.smooth > 2 and T > a.smooth: c = savgol_filter(c, a.smooth, 2, axis=0)
    d["object_rotation"] = R.astype(np.float32); d["object_translation"] = (c - np.einsum("tij,j->ti", R, V.mean(0))).astype(np.float32)
    d["object_scale"] = s["object_scale"]; np.savez(out / f.name, **d); shutil.copy(Path(a.src) / g, out / g)
    print(f"ep {e:2d}: frame văng {bad.sum()}/{T} ({bad.mean()*100:.1f}%), lệch trung vị {np.median(dev)*100:.1f} cm, max {dev.max():.2f} m")
print("→", out)
