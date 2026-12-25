"""Track 3 — nhìn xem thìa dựng có đúng MẶT không: mỗi ô = ảnh gốc | thìa dựng tô 2 mặt (đỏ = phía +trục dày, xanh dương = phía −), chấm vàng = đầu lòng thìa.
  m3/.venv/bin/python track3/spoon_side_view.py EP OUT.jpg [số ô] [recon_grip.npz]"""
import sys, cv2, glob, numpy as np, trimesh, fast_simplification
from scipy.spatial.transform import Rotation as Rt
ep, out = sys.argv[1:3]; n = int((sys.argv[3:] or [16])[0]); name = (sys.argv[4:] or ["recon_grip.npz"])[0]
D = f"/home/hoangpham/v2d/outputs/track3/eval_ep{ep}"; z = np.load(f"{D}/{name}", allow_pickle=True); k = list(z["objects"]).index("wooden_spoon")
m = trimesh.load(z["mesh_paths_all"][k], force="mesh"); V, F = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces), target_count=1500)
c = V.mean(0); ax = np.linalg.svd(V - c, full_matrices=False)[2]; u = (V - c) @ ax[0]; w = (V - c) @ ax[1]
sg = 1 if np.ptp(w[u > np.percentile(u, 80)]) > np.ptp(w[u < np.percentile(u, 20)]) else -1; tip = c + ax[0] * sg * np.abs(u).max() * .9
N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) @ ax[2] > 0
fx, fy, cx, cy = z["intrinsics"]; X = z["obj_pos_all"][:, k]; R = Rt.from_quat(z["obj_wxyz_all"][:, k][:, [1, 2, 3, 0]]).as_matrix()
up = np.where(X[:, 2] - X[0, 2] > .03)[0]; T = np.r_[0, np.linspace(up[0], up[-1], n - 1).astype(int)]; fr = sorted(glob.glob(f"{D}/frames/*.jpg")); cells = []
for t in T:
    pj = lambda P: (lambda q: (np.stack([fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy], -1), q[:, 2]))((P - z["cam_t_wc"][t]) @ z["cam_R_wc"][t])
    im = cv2.imread(fr[t]); ov = im.copy(); p, d = pj(V @ R[t].T + X[t])
    for f in np.argsort(-d[F].mean(1)): cv2.fillConvexPoly(ov, p[F[f]].astype(np.int32), (60, 60, 230) if N[f] else (230, 120, 40))
    q = pj((R[t] @ tip + X[t])[None])[0][0].astype(int); cv2.circle(ov, tuple(int(v) for v in q), 6, (0, 255, 255), -1)
    s = 130; a, b = p.mean(0).astype(int); P = [cv2.copyMakeBorder(i, s, s, s, s, cv2.BORDER_CONSTANT) for i in (im, cv2.addWeighted(ov, .75, im, .25, 0))]
    a, b = np.clip(a, 0, im.shape[1]), np.clip(b, 0, im.shape[0]); g = np.hstack([cv2.resize(i[b:b + 2 * s, a:a + 2 * s], (240, 240)) for i in P]); cv2.putText(g, f"f{t}", (5, 22), 0, .7, (255, 255, 255), 2); cells.append(g)
while len(cells) % 4: cells.append(np.zeros_like(cells[0]))
cv2.imwrite(out, np.vstack([np.hstack(cells[i:i + 4]) for i in range(0, len(cells), 4)]))
