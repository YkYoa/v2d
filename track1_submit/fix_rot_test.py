"""Chấm bước giữ hướng trên 1 đoạn có GT (sau fix_jumps), nhiều bộ tham số một lượt, chỉ CPU.   python track1_submit/fix_rot_test.py 117
   in: ep | CD-O trước, mặc định (lam .3 wd .5), wd 0, lam 1, không lật | cùng thứ tự nhưng bỏ lỗi vị trí (chỉ hình dạng + hướng)"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, torch, trimesh, cv2
sys.path.insert(0, "track1_submit"); import fix_jumps as J, fix_rot as Q
cv2.setNumThreads(1); torch.set_num_threads(2); E = int(sys.argv[1]); run = Path(f"outputs/formhoi_sel/ep{E}_moge"); run = run if run.is_dir() else Path(f"outputs/formhoi/ep{E}_moge")
sp = importlib.util.spec_from_file_location("cdo", "kit/v2d_submission_kit/metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
g = json.load(open(f"data/formhoi_t1/gt/episode_{E:06d}.json")); q = Path(g["seq_dir"]); mesh = lambda p: (lambda m: (np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)))(trimesh.load(p, force="mesh"))
gv0 = torch.load(q / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"][0].numpy().astype(float); P = np.load(q / "poses.npy").astype(float)
fit = np.load(run / "mhr_fit_s3d_sm9.npz"); model = torch.jit.load("checkpoints/mhr/mhr_model.pt", map_location="cpu").float().eval()
with torch.no_grad(): v, _ = model(torch.tensor(fit["shape"]).float()[None], torch.tensor(np.concatenate([fit["pose"][:1], np.broadcast_to(fit["scales"], (1, 68))], 1)).float(), torch.zeros(1, 72), True)
sim = M.fit_similarity_transform(v.numpy()[0].astype(float) * [1, -1, -1] / 100, gv0); D = J.load(run, "track_c4d_s3dreg_obj.npz", "object_c4d_s3dreg.glb"); s = D[2]; R, t = J.fix(*D)[:2]
T = min(len(P), len(R), len(fit["pose"])); fr = np.arange(0, T, 4); gl = M._sample_mesh_surface(*mesh(q / "object_mesh/output_aligned.glb"), 1024, 0); pl = M._sample_mesh_surface(*mesh(run / "object_c4d_s3dreg.glb"), 1024, 0)
Gt = np.einsum("tij,pj->tpi", P[fr, :3, :3], gl) + P[fr, None, :3, 3]
def cd(R, t):
    X = M.apply_similarity_transform(s * np.einsum("tij,pj->tpi", R[fr], pl) + t[fr, None], sim); f = lambda X: np.mean(M.symmetric_chamfer_distance(X, Gt)) * 100
    return f(X), f(X - X.mean(1, keepdims=True) + Gt.mean(1, keepdims=True))
pre = Q.prep(run, "object_c4d_s3dreg.glb", s); o = [cd(R, t)]
for kw in (dict(), dict(wd=0), dict(lam=1.), dict(flips=False)): o.append(cd(*Q.fix(R, t, s, pre, **kw)[:2]))
print(E, *["%.2f" % x[0] for x in o], "|", *["%.2f" % x[1] for x in o])
