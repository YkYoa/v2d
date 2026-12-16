# So sánh vật giữa 2 bộ episode (cùng hệ thân): khoảng cách tâm, kích thước, rung frame-frame, khoảng cách tới gốc thân.
import argparse, numpy as np, trimesh
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--episodes", required=True)
a = ap.parse_args()
def objpts(d, V, idx):
    s = float(d["object_scale"]); return np.einsum("tij,nj->tni", d["object_rotation"][idx], V * s) + d["object_translation"][idx][:, None]
def load(root, e):
    f = Path(root) / f"episode_{e:06d}.npz"; d = dict(np.load(f)); m = trimesh.load(str(f).replace(".npz", "_object.glb"), force="mesh", process=False)
    return d, np.asarray(m.vertices, np.float64)
print("ep | tâm A-B trung vị/max (m) | cỡ A | cỡ B | rung A/B (cm/frame) | tâm-gốc thân A/B (m)")
for e in map(int, a.episodes.split(",")):
    dA, VA = load(a.a, e); dB, VB = load(a.b, e); T = len(dA["pose"]); idx = np.arange(0, T, max(1, T // 60))
    PA, PB = objpts(dA, VA, idx), objpts(dB, VB, idx); cA, cB = PA.mean(1), PB.mean(1)
    dist = np.linalg.norm(cA - cB, axis=1); ext = lambda P: np.ptp(P[0], 0)
    jA = np.median(np.linalg.norm(np.diff(objpts(dA, VA, np.arange(T)).mean(1), axis=0), axis=1)) * 100
    jB = np.median(np.linalg.norm(np.diff(objpts(dB, VB, np.arange(T)).mean(1), axis=0), axis=1)) * 100
    rA = np.median(np.linalg.norm(cA - dA["pose"][idx, :3] / 10, axis=1)); rB = np.median(np.linalg.norm(cB - dB["pose"][idx, :3] / 10, axis=1))
    print(f"{e:2d} | {np.median(dist):.3f}/{dist.max():.3f} | {np.round(ext(PA),2)} | {np.round(ext(PB),2)} | {jA:.2f}/{jB:.2f} | {rA:.2f}/{rB:.2f}")
