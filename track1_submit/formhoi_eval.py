"""Chấm CD-H / CD-O kiểu Track 1 trên seq FORM-HOI (pseudo-GT 4 camera của NVIDIA), dùng hàm của metric chính thức
   (kit/.../metric_code/track_1/CD-O.py: similarity pred→GT trên đỉnh MHR frame 0, rồi Chamfer đối xứng mọi frame).
   Khác host: không có tập đỉnh "alignment"/"body" ẩn của host → dùng mọi đỉnh để căn và N đỉnh cố định làm bề mặt người.
   python track1_submit/formhoi_eval.py --run outputs/ep100 --gt data/formhoi_t1/gt/episode_000100.json --model checkpoints/mhr/mhr_model.pt"""
import argparse, json, importlib.util
from pathlib import Path
import numpy as np, torch, trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--gt", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--fit", default=None); ap.add_argument("--track", default=None); ap.add_argument("--glb", default=None)
ap.add_argument("--kit", default="kit/v2d_submission_kit"); ap.add_argument("--n", type=int, default=2048)
ap.add_argument("--stride", type=int, default=1, help="chấm mỗi k frame (nhanh hơn)")
ap.add_argument("--scan-align", default="", help="vd 0,5,10,30,60: in CD-H/CD-O nếu căn ở frame k (chẩn đoán frame 0 xấu)")
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("cdo", Path(a.kit) / "metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
run, g = Path(a.run), json.load(open(a.gt)); seq = Path(g["seq_dir"])

def load_mesh(p):
    m = trimesh.load(p, force="mesh"); return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)

# ---- GT (hệ camera front=c0 của rig; similarity pred→GT lo phần đổi hệ)
gv = torch.load(seq / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"].numpy().astype(np.float64)
P = np.load(seq / "poses.npy").astype(np.float64)
gmv, gmf = load_mesh(seq / "object_mesh/output_aligned.glb")
# ---- pred (hệ camera của pipeline Track 1)
fit = np.load(a.fit or run / "mhr_fit.npz"); trk = np.load(a.track or run / "object_track.npz")
pmv, pmf = load_mesh(a.glb or run / "object.glb")
T = min(len(gv), len(P), len(fit["pose"]), len(trk["object_rotation"]))
fr = np.arange(0, T, a.stride)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.jit.load(a.model, map_location=dev).float().eval()
pv = []
with torch.no_grad():
    for s in range(0, T, 128):
        n = min(128, T - s)
        p = torch.tensor(np.concatenate([fit["pose"][s:s + n], np.broadcast_to(fit["scales"], (n, 68))], 1), dtype=torch.float32, device=dev)
        v, _ = model(torch.tensor(fit["shape"], dtype=torch.float32, device=dev)[None].expand(n, -1).contiguous(), p, torch.zeros(n, 72, device=dev), True)
        pv.append(v.cpu().numpy() * np.array([1, -1, -1]) / 100.0)
pv = np.concatenate(pv).astype(np.float64)
assert pv.shape[1] == gv.shape[1], (pv.shape, gv.shape)

rng = np.random.default_rng(0); hidx = np.sort(rng.choice(gv.shape[1], a.n, replace=False))
g_obj_local = M._sample_mesh_surface(gmv, gmf, a.n, 0); p_obj_local = M._sample_mesh_surface(pmv, pmf, a.n, 0)
g_obj = np.einsum("tij,pj->tpi", P[fr, :3, :3], g_obj_local) + P[fr, None, :3, 3]
R, t, s = trk["object_rotation"], trk["object_translation"], float(trk["object_scale"])
p_obj = s * np.einsum("tij,pj->tpi", R[fr], p_obj_local) + t[fr, None]

scale, rot, tr = M.fit_similarity_transform(pv[0], gv[0])
ap_ = lambda X: M.apply_similarity_transform(X, (scale, rot, tr))
cdh = np.mean(M.symmetric_chamfer_distance(ap_(pv[fr][:, hidx]), gv[fr][:, hidx])) * 100
cdo_t = M.symmetric_chamfer_distance(ap_(p_obj), g_obj) * 100; cdo = np.mean(cdo_t)   # host: trung bình theo frame
# chẩn đoán: CD-O khi bỏ lỗi vị trí (chỉ hình dạng+hướng) và lỗi tâm theo thời gian
pc, gc = ap_(p_obj).mean(1), g_obj.mean(1)
cdo_shape = np.mean(M.symmetric_chamfer_distance(ap_(p_obj) - pc[:, None] + gc[:, None], g_obj)) * 100
dc = np.linalg.norm(pc - gc, axis=1) * 100
# chẩn đoán: căn similarity trên MỌI frame (đỉnh người thưa) — tách lỗi do frame 0 khỏi chất lượng quỹ đạo người/vật
sub = hidx[::8]
sg = M.fit_similarity_transform(pv[fr][:, sub].reshape(-1, 3), gv[fr][:, sub].reshape(-1, 3))
apg = lambda X: M.apply_similarity_transform(X, sg)
cdh_g = np.mean(M.symmetric_chamfer_distance(apg(pv[fr][:, hidx]), gv[fr][:, hidx])) * 100
cdo_g = np.mean(M.symmetric_chamfer_distance(apg(p_obj), g_obj)) * 100
dcg = np.linalg.norm(apg(p_obj).mean(1) - gc, axis=1) * 100
res = {"T": int(T), "frames_scored": int(len(fr)), "align_scale": round(float(scale), 3),
       "CD_H_cm": round(float(cdh), 2), "CD_O_cm": round(float(cdo), 2), "CD_O_shape_only_cm": round(float(cdo_shape), 2),
       "global_align": {"CD_H_cm": round(float(cdh_g), 2), "CD_O_cm": round(float(cdo_g), 2),
                        "obj_center_err_median_cm": round(float(np.median(dcg)), 1), "scale": round(float(sg[0]), 3)},
       "obj_center_err_cm": {"median": round(float(np.median(dc)), 1), "p90": round(float(np.percentile(dc, 90)), 1)},
       "obj_size_pred_vs_gt": round(float(np.ptp(s * p_obj_local, 0).max() / np.ptp(g_obj_local, 0).max()), 3)}
if a.scan_align:
    res["align_at_frame"] = {}
    for k in map(int, a.scan_align.split(",")):
        tk = M.fit_similarity_transform(pv[k], gv[k]); f_ = lambda X: M.apply_similarity_transform(X, tk)
        res["align_at_frame"][k] = [round(float(np.mean(M.symmetric_chamfer_distance(f_(pv[fr][:, hidx]), gv[fr][:, hidx])) * 100), 1),
                                    round(float(np.mean(M.symmetric_chamfer_distance(f_(p_obj), g_obj)) * 100), 1)]
print(json.dumps(res))
json.dump(res, open(run / "formhoi_eval.json", "w"), indent=1)
