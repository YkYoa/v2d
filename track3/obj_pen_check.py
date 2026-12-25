"""Track 3 — hai vật trong động tác mẫu có đâm xuyên nhau không (robot không thể làm theo chỗ xuyên sâu). CPU, chạy ở ~/v2d:
  video_to_data/robotic_grounding/flash_chord/.venv/bin/python track3/obj_pen_check.py [recon_grip.npz] [ep ...]
Hình va chạm = đúng các khối lồi CoACD mà mô phỏng dùng. Độ xuyên = điểm mặt vật này nằm sâu nhất trong khối lồi của vật kia."""
import sys, os; os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np, trimesh
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rt
W = "/home/hoangpham/v2d"; sys.path.insert(0, f"{W}/video_to_data/robotic_grounding/flash_chord/src")
EV = [1, 3, 5, 6, 8, 10, 14, 15, 16, 19, 20, 25, 28, 30, 32, 33, 35, 36, 37, 38]

def hulls(path):
    from flash_chord.assets.mesh import decompose_mesh_file
    return trimesh.load(path, force="mesh"), [ConvexHull(h.vertices).equations for h in decompose_mesh_file(path)]

def depth(pts, H):   # >0: sâu trong khối lồi (m)
    return np.max([(-(pts @ h[:, :3].T + h[:, 3])).min(1) for h in H], axis=0).max()

def ep(e, name):
    z = np.load(f"{W}/outputs/track3/eval_ep{e}/{name}", allow_pickle=True)
    if len(z["objects"]) < 2: return None
    G = [hulls(p) for p in z["mesh_paths_all"][:2]]; pts = [trimesh.sample.sample_surface(m, 1500, seed=0)[0] for m, _ in G]
    X, Q = z["obj_pos_all"], z["obj_wxyz_all"][..., [1, 2, 3, 0]]; T = len(X); D = np.zeros(T)
    for t in range(0, T):
        R = [Rt.from_quat(Q[t, k]).as_matrix() for k in (0, 1)]
        for a, b in ((0, 1), (1, 0)): D[t] = max(D[t], depth((pts[a] @ R[a].T + X[t, a] - X[t, b]) @ R[b], G[b][1]))
    up = [(X[:, k, 2] - X[0, k, 2]) > .03 for k in (0, 1)]
    return e, list(z["objects"][:2]), [len(g[1]) for g in G], D * 100, up

if __name__ == "__main__":
    a = sys.argv[1:]; name = a.pop(0) if a and a[0].endswith(".npz") else "recon_grip.npz"; eps = [int(x) for x in a] or EV
    print("ep  hai vật                          số khối | xuyên cm: frame đầu, trung vị, p90, max | % frame > 1 cm | % frame nhấc: vật1, vật2, cả hai")
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(ep, eps, [name] * len(eps)):
            if r: e, o, n, D, u = r; print(f"{e:<3} {' + '.join(o):<32} {n[0]:>3} {n[1]:>3} | {D[0]:5.1f} {np.median(D):5.1f} {np.percentile(D,90):5.1f} {D.max():5.1f} | {100*(D>1).mean():4.0f} | {100*u[0].mean():4.0f} {100*u[1].mean():4.0f} {100*(u[0]&u[1]).mean():4.0f}")
