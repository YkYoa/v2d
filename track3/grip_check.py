"""Track 3 — tay ROBOT trong tham chiếu có kẹp được vật không (trước khi train, chỉ CPU). Với mỗi vật, lúc mẫu nhấc > 3 cm:
   khoảng cách ngón cái / ngón khác gần nhất tới mặt vật (cm), % frame cả hai < 1.5 cm, % frame có ngón ĐỐI ngón cái (pháp tuyến ngược > 90°), sai lệch IK đầu ngón.
   m3/.venv/bin/python -W ignore track3/grip_check.py tmp/rg/cu tmp/rg/snap      (mỗi đối số = tiền tố thư mục, sau đó là số bài)"""
import sys, json, glob
from multiprocessing import Pool
import numpy as np, trimesh, pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rt
EP = sorted(json.load(open("data/track3_kaggle/roster.json")), key=int)


def one(a):
    pre, e = a; f = glob.glob(f"{pre}{e}/processed/sequence_id=*/robot_name=*/data.parquet")
    if not f: return {}
    c = pq.read_table(f[0]).to_pylist()[0]; P = np.array(c["object_body_position"]); Q = np.array(c["object_body_wxyz"]); out = {}
    for k, o in enumerate(c["object_body_names"]):
        up = np.flatnonzero(P[:, k, 2] - P[0, k, 2] > .03); q = Rt.from_quat(Q[:, k][:, [1, 2, 3, 0]]); best = None
        if len(up) < 5: continue
        m = trimesh.load(c["object_mesh_paths"][k], force="mesh"); m.fix_normals(); p, fi = trimesh.sample.sample_surface(m, 20000, seed=0); t = cKDTree(p); nr = m.face_normals[fi]
        for s in ("right", "left"):
            nm = c[f"{s}_robot_frame_names"]; F = np.array(c[f"robot_{s}_frames"]); F = F.reshape(len(P), len(nm), -1)[up][..., :3]
            ti = [nm.index(f"{s}_{x}_tip_site") for x in ("thumb", "index", "middle", "ring", "pinky")]
            d, i = t.query(np.stack([q[u].inv().apply(F[j, ti] - P[u, k]) for j, u in enumerate(up)])); d = d * 100; n = nr[i]
            opp = ((np.einsum("tj,tkj->tk", n[:, 0], n[:, 1:]) < 0) & (d[:, 1:] < 1.5)).any(1) & (d[:, 0] < 1.5)
            v = (np.median(d[:, 0]), np.median(d[:, 1:].min(1)), 100 * ((d[:, 0] < 1.5) & (d[:, 1:].min(1) < 1.5)).mean(), 100 * opp.mean())
            if best is None or v[0] + v[1] < best[0] + best[1]: best = v
        out[int(e), o] = best
    return out


if __name__ == "__main__":
    V = sys.argv[1:]; R = []
    with Pool(12) as p:
        for v in V: R.append({k: x for d in p.map(one, [(v, e) for e in EP]) for k, x in d.items()})
    K = [k for k in R[0] if all(k in r for r in R)]; print("cái cm, ngón khác cm, % cả hai < 1.5 cm, % kẹp đối diện  |", V)
    for k in K: print("%2d %-18s" % k, " | ".join("%4.1f %4.1f %3.0f%% %3.0f%%" % r[k] for r in R))
    print("%-21s" % f"TB {len(K)} vật", " | ".join("%4.1f %4.1f %3.0f%% %3.0f%%" % tuple(np.mean([r[k] for k in K], 0)) for r in R))
