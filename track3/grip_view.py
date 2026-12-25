"""Track 3 — video so động tác mẫu của tay robot TRƯỚC / SAU sửa tay chạm vật (nhìn ngang bàn, bám theo vật). Chỉ CPU.
   m3/.venv/bin/python -W ignore track3/grip_view.py 37 wooden_spoon right OUT.mp4 tmp/rg/cu tmp/rg/snap"""
import sys, glob, subprocess
import numpy as np, trimesh, cv2, pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Rt
e, obj, side, out, *pre = sys.argv[1:]; W = H = 560; F = 1900.0; CH = ["thumb", "index", "middle", "ring", "pinky"]; COL = [(40, 40, 230), (30, 160, 240), (60, 180, 60), (200, 140, 40), (180, 60, 160)]
D = []
for p in pre:
    c = pq.read_table(glob.glob(f"{p}{e}/processed/sequence_id=*/robot_name=*/data.parquet")[0]).to_pylist()[0]; k = c["object_body_names"].index(obj); P = np.array(c["object_body_position"])[:, k]
    m = trimesh.load(c["object_mesh_paths"][k], force="mesh"); nm = c[f"{side}_robot_frame_names"]; X = np.array(c[f"robot_{side}_frames"]).reshape(len(P), len(nm), -1)[..., :3]
    ch = [[nm.index(f"{side}_hand_C_MC")] + [i for i, n in enumerate(nm) if n.startswith(f"{side}_{f}_") and n.endswith(("PP", "MP", "DP", "tip_site", "MCP_FE"))] for f in CH]
    D.append((P, Rt.from_quat(np.array(c["object_body_wxyz"])[:, k][:, [1, 2, 3, 0]]).as_matrix(), np.asarray(m.vertices), np.asarray(m.faces), X, ch))
P, R0 = D[0][0], D[0][1]; up = np.flatnonzero(P[:, 2] - P[0, 2] > .03); V0 = D[0][2]; ax = R0[up[len(up) // 2]] @ np.linalg.svd(V0 - V0.mean(0), full_matrices=False)[2][0]; T = len(P)
view = np.cross(ax * [1, 1, 0], [0, 0, 1.0]); view /= np.linalg.norm(view); view = view * .97 + np.array([0, 0, -.24]); view /= np.linalg.norm(view); rt = np.cross(view, [0, 0, 1.0]); rt /= np.linalg.norm(rt); dn = np.cross(view, rt); M = np.stack([rt, dn, view])
vw = cv2.VideoWriter("tmp_gv.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 12, (W * len(D), H)); table = P[0, 2] - .02; still = []
for t in range(T):
    row = []; cen = P[t]
    for n, (Pn, Rn, V, Fc, X, ch) in enumerate(D):
        im = np.full((H, W, 3), 245, np.uint8); pr = lambda x: (lambda y: (np.stack([y[..., 0], y[..., 1]], -1) * (F / (1.0)) + [W / 2, H / 2 + 40]))((x - cen) @ M.T)
        hz = int(pr(np.array([*cen[:2], table]))[1]); cv2.line(im, (0, hz), (W, hz), (170, 170, 170), 2)
        v = V @ Rn[t].T + Pn[t]; z = (v - cen) @ view; tri = v[Fc]; nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); sh = np.abs(nn @ [.3, .2, .9]) / (np.linalg.norm(nn, axis=1) + 1e-12); q = pr(v).astype(int)
        for f in np.argsort(-z[Fc].mean(1)): cv2.fillConvexPoly(im, q[Fc[f]], tuple(int(x * (.45 + .5 * sh[f])) for x in (120, 200, 120)))
        for f, idx in enumerate(ch):
            a = pr(X[t, idx]).astype(int); cv2.polylines(im, [a], False, COL[f], 13, cv2.LINE_AA); cv2.circle(im, tuple(int(x) for x in a[-1]), 10, (0, 0, 0) if f else (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(im, f"ep{e} {'TRUOC' if n == 0 else 'SAU'}  frame {t}/{T}" + ("  (dang nhac)" if t in up else ""), (12, 30), 0, .7, (20, 20, 20), 2, cv2.LINE_AA); cv2.putText(im, "do = ngon cai", (12, 56), 0, .55, (40, 40, 230), 1, cv2.LINE_AA); row.append(im)
    fr = np.hstack(row); vw.write(fr)
    if t == up[len(up) // 2]: cv2.imwrite(out[:-4] + ".jpg", fr)
vw.release(); import os; os.replace("tmp_gv.mp4", out); print(out, T)
