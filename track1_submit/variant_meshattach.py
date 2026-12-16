# v8c — giữ QUỸ ĐẠO vật cũ (base), thay MESH bằng mesh đầy đủ SAM 3D Objects: tại frame tham chiếu của FoundationPose
# (nơi đăng ký tốt nhất) đặt mesh FP vào hệ vật của base → mesh mới gắn cứng vào track cũ. Nếu tâm lệch > --max-dev m
# tại frame đó (vd vòng mảnh bị đặt theo depth nền) thì dời tâm mesh về tâm vật cũ, giữ hướng.
#   python variant_meshattach.py --base outputs/var_s3d_sm9 --fp outputs/var_v8_t --runs outputs --episodes 0,1,2 -o outputs/var_v8c
import argparse, shutil, numpy as np, trimesh
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--base", "--fp", "--episodes", "-o"): ap.add_argument(k, required=True)
ap.add_argument("--runs", default="outputs"); ap.add_argument("--max-dev", type=float, default=0.15)
a = ap.parse_args(); out = Path(a.o); out.mkdir(parents=True, exist_ok=True); sel = {int(x) for x in a.episodes.split(",")}
for f in sorted(Path(a.base).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"; shutil.copy(f, out / f.name)
    if e not in sel: shutil.copy(Path(a.base) / g, out / g); continue
    dB = np.load(f); dF = np.load(Path(a.fp) / f.name)
    VB = np.asarray(trimesh.load(str(Path(a.base) / g), force="mesh", process=False).vertices, np.float64)
    mF = trimesh.load(str(Path(a.fp) / g), force="mesh", process=False); VF = np.asarray(mF.vertices, np.float64)
    r = int(open(Path(a.runs) / f"ep{e:02d}" / "fp" / "reference_frame.txt").read().split()[0])
    XF = (dF["object_rotation"][r].astype(np.float64) @ (VF * float(dF["object_scale"])).T).T + dF["object_translation"][r]
    XB = (dB["object_rotation"][r].astype(np.float64) @ (VB * float(dB["object_scale"])).T).T + dB["object_translation"][r]
    dev = np.linalg.norm(XF.mean(0) - XB.mean(0)); moved = dev > a.max_dev
    if moved: XF = XF - XF.mean(0) + XB.mean(0)
    Rb = dB["object_rotation"][r].astype(np.float64) * float(dB["object_scale"])
    Vn = (np.linalg.inv(Rb) @ (XF - dB["object_translation"][r]).T).T
    trimesh.Trimesh(Vn, np.asarray(mF.faces), process=False).export(str(out / g))
    print(f"ep {e:2d}: frame tham chiếu {r}, lệch tâm {dev:.3f} m{' → dời về tâm cũ' if moved else ''}; cỡ mesh cũ {np.round(np.ptp(XB,0),2)} mới {np.round(np.ptp(XF,0),2)}")
print("→", out)
