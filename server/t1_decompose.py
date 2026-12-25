"""Track 1 — điểm mất ở đâu? Thay từng phần của kết quả bằng đáp án (FORM-HOI) rồi chấm lại, CPU, ~/v2d/m3:
  for e in 101 102 108 109 112 113 114 116 117 118 119 120 121 122; do .venv/bin/python -W ignore ../server/t1_decompose.py $e & done     (14 đoạn CARI4D chưa học)
In: ep | CD-O: hiện tại, căn thân chuẩn, đúng độ sâu vật, đúng vị trí ngang, đúng cả vị trí, đúng hướng+mesh | CD-H: hiện tại, căn chuẩn, đúng vị trí thân từng frame, đúng độ sâu thân | lệch vật cm: sâu, ngang | cỡ vật / thật"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, torch, trimesh, cv2
sys.path.insert(0, "track1_submit"); import fix_jumps as J, fix_rot as Q
cv2.setNumThreads(1); torch.set_num_threads(1); E = int(sys.argv[1]); run = Path(f"outputs/formhoi_sel/ep{E}_moge"); run = run if run.is_dir() else Path(f"outputs/formhoi/ep{E}_moge")
sp = importlib.util.spec_from_file_location("cdo", "kit/v2d_submission_kit/metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
g = json.load(open(f"data/formhoi_t1/gt/episode_{E:06d}.json")); q = Path(g["seq_dir"]); mesh = lambda p: (lambda m: (np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)))(trimesh.load(p, force="mesh"))
P = np.load(q / "poses.npy").astype(float); gv = torch.load(q / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"]; fit = np.load(run / "mhr_fit_s3d_sm9.npz")
D = J.load(run, "track_c4d_s3dreg_obj.npz", "object_c4d_s3dreg.glb"); s = D[2]; R, t = J.fix(*D)[:2]; R, t = Q.fix(R, t, s, Q.prep(run, "object_c4d_s3dreg.glb", s))[:2]
T = min(len(P), len(R), len(fit["pose"]), len(gv)); fr = np.arange(0, T, max(1, T // 80)); n = len(fr); gv = gv[fr].numpy().astype(float); model = torch.jit.load("checkpoints/mhr/mhr_model.pt", map_location="cpu").float().eval()
with torch.no_grad(): pv = torch.cat([model(torch.tensor(fit["shape"]).float()[None].expand(len(k), -1).contiguous(), torch.tensor(np.concatenate([fit["pose"][k], np.broadcast_to(fit["scales"], (len(k), 68))], 1)).float(), torch.zeros(len(k), 72), True)[0] for k in np.array_split(fr, max(1, n // 16))]).numpy().astype(float) * [1, -1, -1] / 100
h = np.sort(np.random.default_rng(0).choice(gv.shape[1], 1024, replace=False)); sim = M.fit_similarity_transform(pv[0], gv[0]); glo = M.fit_similarity_transform(pv[:, h[::8]].reshape(-1, 3), gv[:, h[::8]].reshape(-1, 3))
ap = lambda X, S=sim: M.apply_similarity_transform(X.reshape(-1, 3), S).reshape(X.shape); cd = lambda A, B: float(np.mean(M.symmetric_chamfer_distance(A, B)) * 100)
gl = M._sample_mesh_surface(*mesh(q / "object_mesh/output_aligned.glb"), 1024, 0); pl = M._sample_mesh_surface(*mesh(run / "object_c4d_s3dreg.glb"), 1024, 0)
Go = np.einsum("tij,pj->tpi", P[fr, :3, :3], gl) + P[fr, None, :3, 3]; Po = s * np.einsum("tij,pj->tpi", R[fr], pl) + t[fr, None]; A, Gh = ap(Po), gv[:, h]
cam = ap(np.zeros((1, 3)))[0]                                                                      # gốc camera sau khi căn → tách sâu (dọc tia) / ngang
pc, gc = A.mean(1), Go.mean(1); rp, rg = np.linalg.norm(pc - cam, axis=1), np.linalg.norm(gc - cam, axis=1); dp, dg = (pc - cam) / rp[:, None], (gc - cam) / rg[:, None]
mv = lambda c: A - pc[:, None] + c[:, None]; o = [cd(A, Go), cd(ap(Po, glo), Go), cd(mv(cam + dp * rg[:, None]), Go), cd(mv(cam + dg * rp[:, None]), Go), cd(mv(gc), Go), cd(Go - gc[:, None] + pc[:, None], Go)]
H = ap(pv[:, h]); hc, gh = H.mean(1), Gh.mean(1); r1, r2 = np.linalg.norm(hc - cam, axis=1), np.linalg.norm(gh - cam, axis=1); dz = (hc - cam) / r1[:, None] * (r2 - r1)[:, None]
b = [cd(H, Gh), cd(ap(pv[:, h], glo), Gh), cd(H - hc[:, None] + gh[:, None], Gh), cd(H + dz[:, None], Gh)]
print(E, "|", *["%.1f" % x for x in o], "|", *["%.1f" % x for x in b], "| %.1f %.1f | %.2f" % (np.median(np.abs(rp - rg)) * 100, np.median(np.linalg.norm(dp - dg, axis=1) * rg) * 100, np.ptp(A[0] - pc[0], 0).max() / np.ptp(Go[0] - gc[0], 0).max()), flush=True)
