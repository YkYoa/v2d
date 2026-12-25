"""Track 1 — trích số liệu để học SỬA CHIỀU SÂU thân / vật (FORM-HOI), chỉ CPU, chạy ở ~/v2d/m3:
  seq 100 122 | xargs -P 6 -I{} .venv/bin/python -W ignore ../server/t1_depth_extract.py {}
→ outputs/t1_depth/ep<E>.npz: f_* = thứ có ở clip thi thật (thân 3D SAM3DB, MoGe, mask, tiêu cự ước lượng, sàn); g_* = đáp án (chỉ để học / chấm);
  s_* = điểm mẫu để chấm CD-H / CD-O nhanh. Không in lỗi nào."""
import sys, json, importlib.util, glob
from pathlib import Path
import numpy as np, torch, trimesh, cv2
from scipy.ndimage import gaussian_filter1d, median_filter
sys.path.insert(0, "track1_submit"); import fix_jumps as J, fix_rot as Q
cv2.setNumThreads(1); torch.set_num_threads(1); E = int(sys.argv[1]); NEW = E >= 2000; ROOT = "data/formhoi_views" if NEW else "data/formhoi_t1"; run = Path(f"outputs/formhoi_sel/ep{E}_moge"); run = run if run.is_dir() else Path(f"outputs/formhoi{'_views' if NEW else ''}/ep{E}_moge")     # ep ≥ 2000: góc nhìn thêm, chỉ cần thân (t1_body_views.sh)
sp = importlib.util.spec_from_file_location("cdo", "kit/v2d_submission_kit/metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
g = json.load(open(f"{ROOT}/gt/episode_{E:06d}.json")); q = Path(g["seq_dir"]); mesh = lambda p: (lambda m: (np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)))(trimesh.load(p, force="mesh"))
ed = json.load(open(q / "edex")); Tc = np.array((ed[0] if isinstance(ed, list) else ed)["cameras"][g["cam_idx"]]["transform"], float)[:3]; tocam = lambda X: (X - Tc[:, 3]) @ Tc[:, :3]          # c0 → camera của clip
model = torch.jit.load("checkpoints/mhr/mhr_model.pt", map_location="cpu").float().eval(); par = torch.load(q / "mhr_params_mv.pt", map_location="cpu", weights_only=False); HASO = (q / "poses.npy").exists()
P = np.load(q / "poses.npy").astype(float) if HASO else np.tile(np.full((4, 4), np.nan), (len(par["mhr_model_params"]), 1, 1)); fit = np.load(run / "mhr_fit_s3d_sm9.npz"); st = json.load(open(run / "frames/frames.json"))["stride"]     # frame k của fit = frame k·st của video
T = min(len(range(0, min(len(P), len(par["mhr_model_params"])), st)), len(fit["pose"])); tracks = {}
for nm, tr, gl in (("c4d", "track_c4d_s3dreg_obj.npz", "object_c4d_s3dreg.glb"), ("own", "object_track_s3d_full.npz", "object.glb")):
    if not ((run / tr).exists() and (run / gl).exists()): continue
    if nm == "c4d": D = J.load(run, tr, gl); s = D[2]; R, t = J.fix(*D)[:2]; R, t = Q.fix(R, t, s, Q.prep(run, gl, s))[:2]
    else: z = np.load(run / tr, allow_pickle=True); R, t, s = z["object_rotation"], z["object_translation"], float(z["object_scale"])
    tracks[nm] = (np.asarray(R, float), np.asarray(t, float), s, M._sample_mesh_surface(*mesh(run / gl), 1024, 0)); T = min(T, len(R))
fr = np.arange(0, T, max(1, T // 160)); n = len(fr); vf = fr * st
with torch.no_grad(): gv = torch.cat([model(par["shape_params"][k].float(), par["mhr_model_params"][k].float(), torch.zeros(len(k), 72), True)[0] for k in np.array_split(vf, max(1, n // 32))]).numpy().astype(float) * [1, -1, -1] / 100     # trùng mhr_mesh_mv.pt (lệch 0.0 mm, đã kiểm)
def body(pose, k=32):
    with torch.no_grad(): return torch.cat([model(torch.tensor(fit["shape"]).float()[None].expand(len(p), -1).contiguous(), torch.tensor(np.concatenate([p, np.broadcast_to(fit["scales"], (len(p), 68))], 1)).float(), torch.zeros(len(p), 72), True)[0] for p in np.array_split(pose, max(1, len(pose) // k))]).numpy().astype(float) * [1, -1, -1] / 100
pv = body(fit["pose"][fr]); rest = body(np.zeros((1, 136), np.float32))[0]; hi = np.sort(np.random.default_rng(0).choice(gv.shape[1], 1024, replace=False)); vs = np.random.default_rng(1).choice(gv.shape[1], 64, replace=False)
fx, fy, cx, cy = fit["intrinsics"].astype(float); gl = M._sample_mesh_surface(*mesh(q / "object_mesh/output_aligned.glb"), 1024, 0) if HASO else np.zeros((8, 3)); Go = np.einsum("tij,pj->tpi", P[vf, :3, :3], gl) + P[vf, None, :3, 3]
F = {k: np.full(n, np.nan) for k in ("moge_p", "moge_o", "ratio_p", "ratio_o_c4d", "ratio_o_own", "area_p", "area_o", "edge_p", "edge_o", "floor_k")}; F["box_p"] = np.full((n, 4), np.nan); F["box_o"] = np.full((n, 4), np.nan); W_, H_ = 768, 576
sd = "sam2_sel" if (run / "sam2_sel").is_dir() else "sam2"; C = 6; back = []
def front(X, d, mk):      # log(MoGe / mặt trước dự đoán) trên ô 6×6 px mà cả hai cùng thấy
    X = X[X[:, 2] > .1]; u, v = (X[:, 0] / X[:, 2] * fx + cx).astype(int), (X[:, 1] / X[:, 2] * fy + cy).astype(int); ok = (u >= 0) & (v >= 0) & (u < W_) & (v < H_); u, v, z = u[ok] // C, v[ok] // C, X[ok, 2]
    Z = np.full((H_ // C, W_ // C), np.inf); np.minimum.at(Z, (v, u), z); D = d[C // 2::C, C // 2::C][:H_ // C, :W_ // C]; m = mk[C // 2::C, C // 2::C][:H_ // C, :W_ // C] & np.isfinite(Z) & np.isfinite(D) & (D > .1); return float(np.median(np.log(D[m] / Z[m]))) if m.sum() >= 8 else np.nan
Op = {k: s * np.einsum("tij,pj->tpi", R[fr], p) + t[fr, None] for k, (R, t, s, p) in tracks.items()}
for i, f in enumerate(fr):
    z = np.load(run / f"moge/{f * st:06d}.npz"); d = z["depth"].astype(float); d[~z["mask"]] = np.nan; m = cv2.imread(str(run / sd / f"{f * st:06d}.png"), 0); m = np.zeros((H_, W_), np.uint8) if m is None else m; m = m if m.shape == (H_, W_) else cv2.resize(m, (W_, H_), interpolation=0)
    for lab, nm in ((1, "p"), (2, "o")):
        k = m == lab; F["area_" + nm][i] = k.mean()
        if k.sum() < 40: continue
        F["moge_" + nm][i] = np.nanmedian(d[k]); y, x = np.where(k); b = np.percentile(x, [.5, 99.5]).tolist() + np.percentile(y, [.5, 99.5]).tolist(); F["box_" + nm][i] = b; F["edge_" + nm][i] = (b[0] < 3) + (b[1] > W_ - 4) + (b[2] < 3) + (b[3] > H_ - 4)
    F["ratio_p"][i] = front(pv[i], d, m == 1)
    for k, X in Op.items(): F["ratio_o_" + k][i] = front(X[i], d, m == 2)
    if i % max(1, n // 6) == 0:
        p = z["points"].astype(float); ok = np.isfinite(p).all(-1) & z["mask"] & (np.arange(H_)[:, None] > H_ * .55) & (cv2.dilate((m > 0).astype(np.uint8), np.ones((9, 9))) == 0); w = p[ok]
        if len(w) > 500: back.append(w[np.random.default_rng(0).choice(len(w), 4000)])
nn = np.array([0, -1., 0])
if back:                                                                                  # pháp tuyến sàn từ MoGe → hệ số k: thân nhân k thì chân chạm sàn
    X = np.concatenate(back); rng = np.random.default_rng(0); best = (0, None)
    for _ in range(600):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]; v = np.cross(b - a, c - a); L = np.linalg.norm(v)
        if L < 1e-6: continue
        v /= L; v *= np.sign(-v[1] + 1e-9)
        if -v[1] < .5: continue
        i = np.abs((X - a) @ v) < .02 * np.linalg.norm(a)
        if i.sum() > best[0]: best = (i.sum(), i)
    if best[1] is not None: w = X[best[1]]; nn = np.linalg.svd(w - w.mean(0), full_matrices=False)[2][2]; nn *= np.sign(-nn[1])
ht = pv @ nn; h = ht.min(1); F["floor_k"] = np.clip(np.median(h) / h, .8, 1.25)
c = pv.mean(1); gc = tocam(gv.mean(1)); rel = pv[:, vs] - c[:, None]; Rf = fit["pose"][fr][:, :6].astype(float)
out = {f"f_{k}": v for k, v in F.items()} | dict(f_c=c, f_rel=rel, f_up=nn, f_pose=fit["pose"][fr], f_K=np.array([fx, fy, cx, cy]), f_height=np.ptp(rest[:, 1]), f_frames=vf, g_c=gc, g_h0=np.ptp(tocam(gv[0]), 0), g_K=np.array(g["K"]), g_obj=tocam(Go.mean(1)), s_pv=pv[:, hi], s_gv=gv[:, hi], s_pv0=pv[0], s_gv0=gv[0], s_go=Go)
for k, X in Op.items(): out["f_obj_" + k] = X.mean(1); out["s_o_" + k] = X
Path("outputs/t1_depth").mkdir(exist_ok=True); np.savez_compressed(f"outputs/t1_depth/ep{E}.npz", **{k: np.asarray(v, np.float32) for k, v in out.items()}); print(E, "xong", n, "frame", list(tracks), flush=True)
