"""Track 1 — thử ép chân chạm sàn để sửa độ sâu thân (và chở vật theo), chấm trên FORM-HOI, CPU, ~/v2d/m3:  .venv/bin/python -W ignore ../server/t1_floor_test.py EP
Sàn: hướng pháp tuyến từ điểm MoGe nền phía dưới ảnh (RANSAC, 5 frame, bỏ người + vật). Mỗi frame: đỉnh thấp nhất của thân phải ở cùng độ cao H (trung vị cả đoạn) → dời dọc tia nhìn.
In: ep | góc sàn so với GT (độ) | CD-H: gốc, sàn gain .5, sàn gain 1 | CD-O (vật đứng yên): … | CD-O (vật dời theo thân): …"""
import sys, json, importlib.util, glob
from pathlib import Path
import numpy as np, torch, trimesh, cv2
from scipy.ndimage import median_filter, gaussian_filter1d
sys.path.insert(0, "track1_submit"); import fix_jumps as J, fix_rot as Q
cv2.setNumThreads(1); torch.set_num_threads(1); E = int(sys.argv[1]); run = Path(f"outputs/formhoi_sel/ep{E}_moge"); run = run if run.is_dir() else Path(f"outputs/formhoi/ep{E}_moge")
sp = importlib.util.spec_from_file_location("cdo", "kit/v2d_submission_kit/metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
g = json.load(open(f"data/formhoi_t1/gt/episode_{E:06d}.json")); q = Path(g["seq_dir"]); mesh = lambda p: (lambda m: (np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)))(trimesh.load(p, force="mesh"))
P = np.load(q / "poses.npy").astype(float); gv = torch.load(q / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"]; fit = np.load(run / "mhr_fit_s3d_sm9.npz")
D = J.load(run, "track_c4d_s3dreg_obj.npz", "object_c4d_s3dreg.glb"); s = D[2]; R, t = J.fix(*D)[:2]; R, t = Q.fix(R, t, s, Q.prep(run, "object_c4d_s3dreg.glb", s))[:2]
T = min(len(P), len(R), len(fit["pose"]), len(gv)); fr = np.arange(0, T, max(1, T // 160)); n = len(fr); gv = gv[fr].numpy().astype(float); model = torch.jit.load("checkpoints/mhr/mhr_model.pt", map_location="cpu").float().eval()
with torch.no_grad(): pv = torch.cat([model(torch.tensor(fit["shape"]).float()[None].expand(len(k), -1).contiguous(), torch.tensor(np.concatenate([fit["pose"][k], np.broadcast_to(fit["scales"], (len(k), 68))], 1)).float(), torch.zeros(len(k), 72), True)[0] for k in np.array_split(fr, max(1, n // 16))]).numpy().astype(float) * [1, -1, -1] / 100
# ---- pháp tuyến sàn (hệ camera: y xuống)
X = []; F = sorted(glob.glob(str(run / "moge/*.npz")))
for f in F[:: max(1, len(F) // 5)][:5]:
    z = np.load(f); k = [c for c in z.files if z[c].ndim == 3 and z[c].shape[-1] == 3]; p = z[k[0]] if k else None
    if p is None: d = z[[c for c in z.files if z[c].ndim == 2][0]]; K = z["intrinsics"]; v, u = np.mgrid[:d.shape[0], :d.shape[1]]; fx, fy, cx, cy = (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) if K.ndim == 2 else K; fx, fy, cx, cy = (fx * d.shape[1], fy * d.shape[0], cx * d.shape[1], cy * d.shape[0]) if fx < 10 else (fx, fy, cx, cy); p = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], -1)
    m = cv2.imread(str(run / "sam2" / (Path(f).stem + ".png")), 0); H_ = p.shape[0]; ok = np.isfinite(p).all(-1) & (np.arange(H_)[:, None] > H_ * .55)
    if m is not None: ok &= cv2.dilate((cv2.resize(m, p.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8), np.ones((9, 9))) == 0
    w = p[ok]; X.append(w[np.random.default_rng(0).choice(len(w), min(4000, len(w)), replace=False)])
X = np.concatenate(X); rng = np.random.default_rng(0); best = (0, None)
for _ in range(800):
    a, b, c = X[rng.choice(len(X), 3, replace=False)]; nn = np.cross(b - a, c - a); L = np.linalg.norm(nn)
    if L < 1e-6: continue
    nn /= L; nn *= np.sign(-nn[1] + 1e-9)                              # hướng LÊN (y camera xuống)
    if -nn[1] < .5: continue
    i = np.abs((X - a) @ nn) < .02 * np.linalg.norm(a)
    if i.sum() > best[0]: best = (i.sum(), i)
w = X[best[1]]; nn = np.linalg.svd(w - w.mean(0), full_matrices=False)[2][2]; nn *= np.sign(-nn[1])
# ---- dời dọc tia
ht = pv @ nn; lo = ht.argmin(1); h = ht[np.arange(n), lo]; H = np.median(h); x = pv[np.arange(n), lo]; k = np.clip(H / h, .85, 1.18); k = gaussian_filter1d(median_filter(k, 5, mode="nearest"), 1.5, mode="nearest")   # nhân cả cảnh frame đó với k: đỉnh thấp nhất về đúng độ cao H, hình chiếu giữ nguyên
hi = np.sort(np.random.default_rng(0).choice(gv.shape[1], 1024, replace=False)); gl = M._sample_mesh_surface(*mesh(q / "object_mesh/output_aligned.glb"), 1024, 0); pl = M._sample_mesh_surface(*mesh(run / "object_c4d_s3dreg.glb"), 1024, 0)
Go = np.einsum("tij,pj->tpi", P[fr, :3, :3], gl) + P[fr, None, :3, 3]; Po = s * np.einsum("tij,pj->tpi", R[fr], pl) + t[fr, None]; cd = lambda A, B: float(np.mean(M.symmetric_chamfer_distance(A, B)) * 100); out = []
for gain in (0, .5, 1):
    kk = 1 + gain * (k - 1); c = pv.mean(1); dv = c * (kk - 1)[:, None]; B = pv + dv[:, None]; S = M.fit_similarity_transform(B[0], gv[0]); ap = lambda A: M.apply_similarity_transform(A.reshape(-1, 3), S).reshape(A.shape); oc = Po.mean(1)
    out.append((cd(ap(B[:, hi]), gv[:, hi]), cd(ap(Po), Go), cd(ap(Po + (oc * (kk - 1)[:, None])[:, None]), Go)))
o = np.array(out); S = M.fit_similarity_transform(pv[0], gv[0]); gh = np.sort(gv.reshape(-1, 3) @ (np.asarray(S[1]) @ nn if (np.asarray(S[1]) @ nn).shape == (3,) else nn))
print(E, "| k p5 %.2f p95 %.2f, sàn %d điểm |" % (*np.percentile(k, [5, 95]), best[0]), "CD-H %.1f %.1f %.1f | CD-O vật yên %.1f %.1f %.1f | CD-O dời theo %.1f %.1f %.1f" % (*o[:, 0], *o[:, 1], *o[:, 2]), flush=True)
