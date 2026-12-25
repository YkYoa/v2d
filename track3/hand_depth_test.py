"""Track 3 — thử các cách tính ĐỘ SÂU TAY (không dùng vật), chấm bằng vật: khi vật đang được nhấc, tay phải chạm vật.
   Bài public dùng pose vật mocap (đáp án); bài chấm dùng pose vật tự dựng.  Chạy trên lab_3, chỉ CPU:
   m3/.venv/bin/python track3/hand_depth_test.py public | eval
   In mỗi cách: "trượt" = quãng phải đẩy tay dọc tia nhìn để khớp vật nhất (0 là đúng), % frame ngón cái VÀ ngón khác cách vật < 2 cm."""
import sys, json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np, trimesh, cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rt
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "phone_demo")]
T3 = Path("outputs/track3"); WAYS = ["cu", "moi_khop", "nhin_thay", "p80"]
BONES = [(a, b) for f in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17)) for a, b in zip(f[:-1], f[1:])]


def visible(uv, z, fx, rad=0.010, gap=0.012):
    """Khớp j bị che nếu có đốt không kề đi qua gần nó trên ảnh (< rad quy ra pixel) và gần camera hơn ít nhất gap."""
    v = np.ones(21, bool); w = np.linspace(0, 1, 8)[:, None]
    for a, b in BONES:
        P = uv[a] * (1 - w) + uv[b] * w; Z = (z[a] * (1 - w) + z[b] * w)[:, 0]
        d = np.linalg.norm(uv[:, None] - P[None], axis=-1); hit = ((d < rad * fx / z[:, None]) & (Z[None] < z[:, None] - gap)).any(1); hit[[a, b]] = False; v &= ~hit
    return v


def sample(D, uv):
    zj = np.full(21, np.nan)
    for j in range(21):
        u, v = int(round(uv[j, 0])), int(round(uv[j, 1])); p = D[max(0, v - 3):v + 4, max(0, u - 3):u + 4]; p = p[p > 0]
        if len(p) >= 4: zj[j] = np.median(p)
    return zj


def depths(D, uv, hz, fx):
    """→ {cách: z [21]} hoặc None nếu thiếu dữ liệu."""
    zj = sample(D, uv); g = np.isfinite(zj)
    if g.sum() < 6: return None
    g &= np.abs(zj - np.median(zj[g])) < .06
    if g.sum() < 6: return None
    o = zj - hz; out = {"cu": np.median(zj[g]) + .008 + hz - np.median(hz[g]), "moi_khop": np.median(o[g]) + .008 + hz, "p80": np.percentile(o[g], 80) + .008 + hz}
    v = visible(uv, np.median(o[g]) + hz, fx) & g; out["nhin_thay"] = np.median(o[v]) + .008 + hz if v.sum() >= 4 else out["moi_khop"]
    return out


def run(job):
    import hands_object_from_video as hov
    d, rec = job; r = np.load(d / rec, allow_pickle=True); h = np.load(d / "hands2d.npz"); k = h.files; hov.log = lambda *a, **b: None
    uv, hw, _ = hov.assign_sides(*[h[x] for x in ("uv", "world", "label")] if "uv" in k else [h[x] for x in k[:3]], False, int(r["image_size"][0]), "right", False)
    fx, fy, cx, cy = r["intrinsics"]; R, C = r["cam_R_wc"], r["cam_t_wc"]; multi = "obj_pos_all" in r.files
    names = [str(x) for x in r["objects"]] if multi else [str(r["object_name"])]; S = np.arange(-8, 12.1, .5) / 100; rows = []; chk = []
    for n, o in enumerate(names):
        p = r["obj_pos_all"][:, n] if multi else r["obj_pos"]; qw = r["obj_wxyz_all"][:, n] if multi else r["obj_wxyz"]; q = Rt.from_quat(qw[:, [1, 2, 3, 0]])
        up = np.nonzero(p[:, 2] - p[0, 2] > .03)[0]; up = up[::max(1, len(up) // 50)]
        if len(up) < 5: continue
        mp = str(r["mesh_paths_all"][n] if multi else r["mesh_path"]).replace("/data2/huyhoang", "/home/hoangpham"); mp = mp if os.path.exists(mp) else str(d / f"{o}_sim.obj")
        t = cKDTree(trimesh.load(mp, force="mesh").sample(15000, seed=0)); best = None
        for s, side in enumerate(("right", "left")):
            X = {w: [] for w in WAYS}; ii = []
            for i in up:
                if not np.isfinite(uv[i, s]).all(): continue
                D = np.load(d / "depth" / f"{i:06d}.npz")["d"].astype(np.float32) / 1000; D = np.where(D > 0, D, cv2.morphologyEx(D, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
                Z = depths(D, uv[i, s].astype(float), hw[i, s, :, 2].astype(float), fx)
                if Z is None: continue
                ii.append(i)
                for w in WAYS:
                    z = Z[w]; X[w].append(np.stack([(uv[i, s, :, 0] - cx) / fx * z, (uv[i, s, :, 1] - cy) / fy * z, z], -1) @ R[i].T + C[i])
                chk.append(np.linalg.norm(X["cu"][-1] - r["kp_" + side][i], axis=-1).mean())
            if len(ii) < 5: continue
            res = {}
            for w in WAYS:
                K = np.array(X[w]); ray = K.mean(1) - C[ii]; ray /= np.linalg.norm(ray, axis=1, keepdims=True); N = np.arange(len(ii))
                L = np.stack([t.query(np.stack([q[i].inv().apply(K[a] + x * ray[a] - p[i]) for a, i in enumerate(ii)]))[0] for x in S]) * 100
                th, fi = L[..., 4], np.sort(L[..., [8, 12, 16, 20]], -1)[..., :2].mean(-1); c = th + fi; z0 = int(np.argmin(abs(S)))
                res[w] = (np.median(S[c.argmin(0)]) * 100, 100 * ((th[z0] < 2) & (fi[z0] < 2)).mean(), np.median(th[z0]), np.median(fi[z0]), c.min(0).mean())
            if best is None or np.median([res[w][4] for w in WAYS]) < best[0]: best = (np.median([res[w][4] for w in WAYS]), side, res)
        if best: rows.append((d.name, o, best[1], best[2]))
    return rows, np.nanmedian(chk) * 100 if chk else np.nan


if __name__ == "__main__":
    if sys.argv[1] == "public": J = [(T3 / f"ep{e}", "recon_multi.npz" if (T3 / f"ep{e}/recon_multi.npz").exists() else "recon.npz") for e in (11, 12, 21, 31, 40, 41, 44)]
    else: J = [(T3 / f"eval_ep{e}", "recon.npz") for e in json.load(open("data/track3_kaggle/roster.json"))]
    A = []
    print("trượt (cm) | % frame kẹp được | ngón cái, ngón khác (cm);  cách:", WAYS)
    with Pool(12) as P:
        for rows, c in P.imap(run, J):
            for a, o, s, r in rows:
                A.append([r[w][:4] for w in WAYS]); print(f"{a:9s} {o:18s} {s:5s} " + " | ".join("%+5.1f %3.0f%% %4.1f %4.1f" % r[w][:4] for w in WAYS) + f"  (dựng lại lệch {c:.2f} cm)", flush=True)
    A = np.array(A); print(f"{'TRUNG VỊ':34s} " + " | ".join("%+5.1f %3.0f%% %4.1f %4.1f" % tuple(np.median(A[:, k], 0)) for k in range(len(WAYS))), f" n={len(A)}")
    print(f"{'TB |trượt|, TB %':34s} " + " | ".join("%5.1f %3.0f%%" % (np.abs(A[:, k, 0]).mean(), A[:, k, 1].mean()) for k in range(len(WAYS))))
