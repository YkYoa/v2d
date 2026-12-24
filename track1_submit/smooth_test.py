"""Cửa sổ làm mượt thân nào tốt nhất? CD-H trên 1 đoạn có GT, căn similarity ở frame 0 và ở 1/4, 1/2 đoạn (đoạn thi bắt đầu chấm giữa clip). Chỉ dùng CPU.
   python track1_submit/smooth_test.py 113 9 15 21 31 45    → mỗi cửa sổ: CD-H trung bình 3 cách căn; "a31" = chỉ làm mượt mạnh ở frame căn, còn lại 9"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, torch
from scipy.signal import savgol_filter
torch.set_num_threads(2); E = int(sys.argv[1]); run = next(p for p in (Path(f"outputs/formhoi_sel/ep{E}_moge"), Path(f"outputs/formhoi/ep{E}_moge")) if p.is_dir())
sp = importlib.util.spec_from_file_location("cdo", "kit/v2d_submission_kit/metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
q = Path(json.load(open(f"data/formhoi_t1/gt/episode_{E:06d}.json"))["seq_dir"]); gv = torch.load(q / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"].numpy().astype(float)
f = np.load(run / "mhr_fit_s3d.npz"); P0 = f["pose"].astype(float); P0[:, 3:] = np.unwrap(P0[:, 3:], axis=0); T = min(len(P0), len(gv)); mdl = torch.jit.load("checkpoints/mhr/mhr_model.pt", map_location="cpu").float().eval()
A = [0, T // 4, T // 2]; fr = np.arange(0, T, max(8, T // 40)); hi = np.sort(np.random.default_rng(0).choice(gv.shape[1], 1024, replace=False))
def V(P, ii):
    with torch.no_grad(): v = torch.cat([mdl(torch.tensor(f["shape"]).float()[None].expand(len(c), -1).contiguous(), torch.tensor(np.concatenate([c, np.broadcast_to(f["scales"], (len(c), 68))], 1)).float(), torch.zeros(len(c), 72), True)[0] for c in np.array_split(P[ii], max(1, len(ii) // 16))])
    return v.numpy().astype(float) * [1, -1, -1] / 100
sm = lambda w: savgol_filter(P0, w, 2, axis=0, mode="nearest"); base = V(sm(9), fr)[:, hi]; out = []
def score(body, al): return [np.mean(M.symmetric_chamfer_distance(M.apply_similarity_transform(body, M.fit_similarity_transform(al[k], gv[a])), gv[fr][:, hi])) * 100 for k, a in enumerate(A)]
for w in sys.argv[2:]:
    n = int(w.strip("a")); al = V(sm(n), A); out.append(score(base if w[0] == "a" else V(sm(n), fr)[:, hi], al))
print(E, " | ".join(f"{w}: {np.mean(o):.2f} ({' '.join('%.1f' % x for x in o)})" for w, o in zip(sys.argv[2:], out)), flush=True)
