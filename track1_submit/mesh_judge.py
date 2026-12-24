"""Chấm mesh vật mà không cần GT: ở ~10 frame rải đều, thử nhiều hướng, lấy chi phí khớp mask + độ sâu tốt nhất (hàm cost của fix_rot). Thấp = mesh đúng dáng và cỡ.
   python track1_submit/mesh_judge.py --run outputs/t1real/ep11_moge --mesh a.ply b.ply …   → mỗi mesh một dòng; --gt <glb> in thêm sai số dáng so với GT (chỉ để kiểm chứng)"""
import argparse, sys
from pathlib import Path
import numpy as np, trimesh, cv2
sys.path.insert(0, "track1_submit"); import fix_rot as Q
from scipy.spatial.transform import Rotation as Ro
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
def rots(n, seed=0): return Ro.random(n, random_state=seed).as_matrix()
def place(P, K, R, uv, z):      # tâm trên tia qua tâm mask, rồi chỉnh để khung chiếu trùng tâm khung mask
    c = np.array([(uv[0] - K[0, 2]) / K[0, 0] * z, (uv[1] - K[1, 2]) / K[1, 1] * z, z])
    X = P[::5] @ R.T + c; u = X[:, :2] / X[:, 2:]; d = np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1]]) - (u.min(0) + u.max(0)) / 2; c[:2] += d * z; return c
def judge(run, mesh, n=10, N=350):
    P, c0, B, K, fr = Q.prep(run, mesh, 1.0); a = np.array([f[2].sum() * (2 / f[1]) ** 2 if f else 0 for f in fr]); vis = np.array([1 - (f[3] & ~f[2]).mean() if f else 0 for f in fr]); ok = np.nonzero(a > .3 * a.max())[0]
    pick = [s[np.argmax(vis[s])] for s in np.array_split(ok, n) if len(s)]; out = []
    for i in pick:
        f = fr[i]; o, k, M, ig, D = f; uv = o + Q.G / (2 * k); q = M & (D > 0)
        if q.sum() < 20: continue
        z0 = np.median(D[q]); g = lambda R: min((Q.cost(P, K, R, place(P, K, R, uv, z), f, .5), 0) for z in (z0, z0 + .25 * np.ptp(P, 0).min()))[0]
        S = rots(N); e = np.array([g(R) for R in S]); b = e.argsort()[:4]; best = []
        for j in b:
            R, v = S[j], e[j]
            for sg in (20, 10, 5):
                for dR in Ro.from_rotvec(np.random.default_rng(1).normal(0, np.radians(sg), (14, 3))).as_matrix():
                    w = g(dR @ R)
                    if w < v: R, v = dR @ R, w
            best.append(v)
        out.append(min(best))
    return float(np.mean(out)), len(out)
def shape_err(mesh, gt, s=1.0):  # Chamfer (cm) sau khi căn hướng tốt nhất, giữ nguyên cỡ
    f = lambda p, s: (lambda m: (m.sample(1500, seed=0) - m.bounds.mean(0)) * s)(trimesh.load(p, force="mesh")); A, G = f(mesh, s), f(gt, 1.); T = cKDTree(G); h = lambda X: (T.query(X)[0].mean() + cKDTree(X).query(G)[0].mean()) / 2
    r = rots(300); e = [h(A[::4] @ R.T) for R in r]; b = []
    for j in np.argsort(e)[:6]:
        X = A @ r[j].T
        for _ in range(25): Y = G[T.query(X)[1]]; mx, my = X.mean(0), Y.mean(0); U, _, V = np.linalg.svd((Y - my).T @ (X - mx)); R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V; X = (X - mx) @ R.T + my
        b.append(h(X))
    return min(b) * 100
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--mesh", nargs="+", required=True); ap.add_argument("--gt"); a = ap.parse_args()
    for m in a.mesh:
        e, n = judge(a.run, Path(m).resolve()); print(f"{Path(a.run).name} {m} khớp {e:.3f} ({n} frame)" + (f" | dáng so GT {shape_err(m, a.gt):.1f} cm" if a.gt else ""), flush=True)
