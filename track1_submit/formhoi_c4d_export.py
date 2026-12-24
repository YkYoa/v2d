"""Kết quả CARI4D (cari4d_fit.npz) → file cho formhoi_eval/formhoi_video, 2 cách:
   both = người + vật CARI4D;  obj = giữ thân SAM3DB sm9, chở vật CARI4D sang bằng Umeyama trên khớp (như bản nộp v9/v10).
   python track1_submit/formhoi_c4d_export.py --fit <seq>/cari4d_fit.npz --run outputs/formhoi/ep107_moge --tag gt"""
import argparse
from pathlib import Path
import numpy as np, trimesh, fast_simplification
ap = argparse.ArgumentParser(); ap.add_argument("--fit", required=True); ap.add_argument("--run", required=True); ap.add_argument("--tag", required=True)
a = ap.parse_args(); run = Path(a.run); c = np.load(a.fit); T = len(c["pose"]); b = np.load(run / "mhr_fit_s3d_sm9.npz")["joints"]
assert len(b) == T, (len(b), T)
def umeyama(x, y):
    mx, my = x.mean(0), y.mean(0); X, Y = x - mx, y - my; U, S, Vt = np.linalg.svd(Y.T @ X / len(x)); E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt; s = (S * np.diag(E)).sum() / X.var(0).sum(); return s, R, my - s * R @ mx
V, F = c["obj_V"], c["obj_F"]
if len(F) > 4000: V, F = fast_simplification.simplify(V, F, target_reduction=1 - 4000 / len(F))
trimesh.Trimesh(V, F, process=False).export(str(run / f"object_c4d_{a.tag}.glb"))
R, t = c["object_R"].astype(np.float64), c["object_t"].astype(np.float64)
np.savez(run / f"mhr_fit_c4d_{a.tag}.npz", pose=c["pose"], scales=c["scales"], shape=c["shape"], joints=c["joints"])
np.savez(run / f"track_c4d_{a.tag}_both.npz", object_rotation=R, object_translation=t, object_scale=np.float32(1))
s, Ru, tau = umeyama(c["joints"].reshape(-1, 3).astype(np.float64), b.reshape(-1, 3).astype(np.float64))
np.savez(run / f"track_c4d_{a.tag}_obj.npz", object_rotation=Ru[None] @ R, object_translation=s * t @ Ru.T + tau, object_scale=np.float32(s))
print(f"{run.name} {a.tag}: T {T}, Umeyama thân CARI4D→sm9 scale {s:.3f}")
