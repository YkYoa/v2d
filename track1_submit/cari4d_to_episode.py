# M3 v9 — thay episode bằng kết quả CARI4D (outputs/epXX/cari4d_out/epXX/cari4d_fit.npz, từ cari4d_export.py).
#   --mode both   : người + vật CARI4D (nhất quán với nhau theo đúng pipeline NVIDIA)
#   --mode object : giữ người của base, vật CARI4D chuyển sang thân base bằng Umeyama Sim(3) (khớp CARI4D → khớp base)
#   python cari4d_to_episode.py --base outputs/var_v8a --base-fit mhr_fit_s3d_sm9.npz --episodes 16 --mode both -o outputs/var_c4d16
import argparse, shutil, numpy as np, trimesh, fast_simplification
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--episodes", required=True)
ap.add_argument("--mode", default="both", choices=["both", "object"]); ap.add_argument("--base-fit", default="mhr_fit_s3d_sm9.npz")
ap.add_argument("--faces", type=int, default=4000); ap.add_argument("-o", "--out", required=True); ap.add_argument("--fit-name", default="cari4d_fit.npz")
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); sel = {int(x) for x in a.episodes.split(",")}
def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); S, D = src - ms, dst - md; U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ E @ Vt; s = (sig * np.diag(E)).sum() / S.var(0).sum()
    return s, R, md - s * R @ ms
for f in sorted(Path(a.base).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"; fit = Path(a.runs) / f"ep{e:02d}" / "cari4d_out" / f"ep{e:02d}" / a.fit_name
    if e not in sel or not fit.exists():
        shutil.copy(f, out / f.name); shutil.copy(Path(a.base) / g, out / g)
        if e in sel: print(f"ep {e:2d}: chưa có CARI4D, giữ base")
        continue
    d = dict(np.load(f)); c = np.load(fit); T = len(d["pose"]); assert len(c["pose"]) == T, (len(c["pose"]), T)
    R, t = c["object_R"].astype(np.float64), c["object_t"].astype(np.float64); osc = 1.0
    if a.mode == "both":
        d["pose"], d["scales"], d["shape"] = c["pose"], c["scales"], c["shape"]; info = "người+vật CARI4D"
    else:
        Jb = np.load(Path(a.runs) / f"ep{e:02d}" / a.base_fit)["joints"][:T]; s, Ru, tau = umeyama(c["joints"].reshape(-1, 3), Jb.reshape(-1, 3))
        R = Ru[None] @ R; t = s * t @ Ru.T + tau; osc = s; info = f"vật CARI4D → thân base (s={s:.3f})"
    V, F = c["obj_V"], c["obj_F"]; red = max(0.0, 1.0 - a.faces / len(F))
    V2, F2 = fast_simplification.simplify(V, F, target_reduction=red) if red > 0 else (V, F)
    trimesh.Trimesh(V2, F2, process=False).export(str(out / g))
    d["object_rotation"] = R.astype(np.float32); d["object_translation"] = t.astype(np.float32); d["object_scale"] = np.float32(osc)
    np.savez(out / f.name, **d); print(f"ep {e:2d}: {info}")
print("→", out)
