"""Track 3 — động tác mẫu có vật LƠ LỬNG không: đáy vật cao hơn mặt bàn > 1.5 cm mà không chạm tay (< 4 cm) và không tựa vật khác (< 1.5 cm). CPU, ~/v2d:
  m3/.venv/bin/python -W ignore track3/float_check.py [recon_final.npz] [ep ...]      in: % frame lơ lửng, các quãng, FP có thấy vật lúc đó không, vật cao bao nhiêu"""
import sys, json, numpy as np, trimesh
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rt

def one(a):
    e, src = a; z = np.load(f"outputs/track3/eval_ep{e}/{src}", allow_pickle=True); P = z["obj_pos_all"]; T, N = P.shape[:2]; tz = float(z["table_z"]); out = []
    S = [trimesh.load(str(p), force="mesh").sample(4000, seed=0) for p in z["mesh_paths_all"]]; Q = [Rt.from_quat(z["obj_wxyz_all"][:, k][:, [1, 2, 3, 0]]) for k in range(N)]; tr = [cKDTree(s) for s in S]
    for k in range(N):
        bot = np.array([(Q[k][t].as_matrix()[2] @ S[k].T).min() + P[t, k, 2] - tz for t in range(T)]); fl = bot - max(np.median(bot[:5]), 0) > .015; hand = np.full(T, 9.)
        for t in np.flatnonzero(fl):
            for s in ("right", "left"):
                K = z["kp_" + s][t]
                if np.isfinite(K).all(): hand[t] = min(hand[t], np.sort(tr[k].query(Q[k][t].inv().apply(K - P[t, k]))[0])[:2].mean())
            if hand[t] > .04:
                for j in range(N):
                    if j != k and tr[j].query(Q[j][t].inv().apply(Q[k][t].apply(S[k][::4]) + P[t, k] - P[t, j]))[0].min() < .015: hand[t] = 0
        b = fl & (hand > .04); g = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0])); r = [(x, y - 1) for x, y in zip(g[::2], g[1::2]) if y - x >= 8]
        if r: out.append(f"ep{e:<3} {str(z['objects'][k]):18s} lơ lửng {100 * b.mean():3.0f}% / {T} frame: " + ", ".join(f"f{x}-{y} (cao {100 * np.median(bot[x:y + 1]):.0f} cm, FP {100 * z['obj_valid_all'][x:y + 1, k].mean():.0f}%)" for x, y in r))
    return out or [f"ep{e:<3} không có"]

if __name__ == "__main__":
    a = sys.argv[1:]; src = ([x for x in a if x.endswith(".npz")] or ["recon_final.npz"])[0]; E = [x for x in a if x.isdigit()] or sorted(json.load(open("data/track3_kaggle/roster.json")), key=int)
    with ProcessPoolExecutor(10) as ex: [print(l) for r in ex.map(one, [(e, src) for e in E]) for l in r]
