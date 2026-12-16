# v8b — vật FoundationPose có "chốt chặn": frame nào tâm vật FP lệch tâm vật cũ (v6, cùng hệ thân) > --max-dev m thì
# dời tâm về vị trí cũ (giữ hướng + mesh FP); sau đó làm mượt quỹ đạo tâm (savgol) và hướng (quaternion savgol).
#   python variant_fpguard.py --base outputs/var_s3d_sm9 --fp outputs/var_v8_t --episodes 0,3,14 --max-dev 0.3 --smooth 9 -o outputs/var_v8b
import argparse, shutil, numpy as np, trimesh
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
ap = argparse.ArgumentParser()
for k in ("--base", "--fp", "--episodes", "-o"): ap.add_argument(k, required=True)
ap.add_argument("--max-dev", type=float, default=0.3); ap.add_argument("--smooth", type=int, default=9)
a = ap.parse_args(); out = Path(a.o); out.mkdir(parents=True, exist_ok=True); sel = {int(x) for x in a.episodes.split(",")}
def load(root, stem):
    d = dict(np.load(Path(root) / f"{stem}.npz")); V = np.asarray(trimesh.load(str(Path(root) / f"{stem}_object.glb"), force="mesh", process=False).vertices, np.float64)
    return d, V
def cent(d, V): return np.einsum("tij,j->ti", d["object_rotation"].astype(np.float64), V.mean(0) * float(d["object_scale"])) + d["object_translation"]
for f in sorted(Path(a.base).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"
    if e not in sel: shutil.copy(f, out / f.name); shutil.copy(Path(a.base) / g, out / g); continue
    dO, VO = load(a.base, f.stem); dF, VF = load(a.fp, f.stem); T = len(dF["pose"])
    cO, cF = cent(dO, VO), cent(dF, VF); dev = np.linalg.norm(cF - cO, axis=1); bad = dev > a.max_dev
    c = np.where(bad[:, None], cO, cF)
    R = dF["object_rotation"].astype(np.float64); sc = np.linalg.norm(R, axis=1).mean(0)   # cột = trục × scale
    if a.smooth > 2 and T > a.smooth:
        c = savgol_filter(c, a.smooth, 2, axis=0)
        q = Rotation.from_matrix(R / sc[None, None, :]).as_quat()
        for i in range(1, T):
            if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
        R = Rotation.from_quat(savgol_filter(q, a.smooth, 2, axis=0)).as_matrix() * sc[None, None, :]
    dF["object_rotation"] = R.astype(np.float32)
    dF["object_translation"] = (c - np.einsum("tij,j->ti", R, VF.mean(0) * float(dF["object_scale"]))).astype(np.float32)
    dF["pose"], dF["scales"], dF["shape"] = dO["pose"], dO["scales"], dO["shape"]          # thân giữ nguyên bản base
    np.savez(out / f.name, **dF); shutil.copy(Path(a.fp) / g, out / g)
    print(f"ep {e:2d}: lệch tâm trung vị {np.median(dev):.3f} m, frame > {a.max_dev} m: {bad.mean()*100:.1f}%")
print("→", out)
