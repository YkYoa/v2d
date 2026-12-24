"""Chẩn đoán lỗi vật theo thời gian (hệ camera của pipeline): đưa tâm vật GT về hệ pred bằng nghịch đảo similarity frame 0,
   tách lỗi thành độ sâu (dz) và ngang (dxy), kèm z thân pred/GT và số pixel mask vật. In 1 dòng / đoạn frame.
   python track1_submit/formhoi_obj_diag.py --run outputs/formhoi/ep107_moge --gt data/formhoi_t1/gt/episode_000107.json"""
import argparse, json, importlib.util
from pathlib import Path
import numpy as np, torch, trimesh
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--gt", required=True)
ap.add_argument("--fit", default="mhr_fit_s3d_sm9.npz"); ap.add_argument("--tracks", default="object_track.npz,object_track_s3d_full.npz")
ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); ap.add_argument("--kit", default="kit/v2d_submission_kit"); ap.add_argument("--glbs", default="", help="mesh tương ứng từng track (mặc định object.glb)"); ap.add_argument("--bins", type=int, default=14)
a = ap.parse_args(); run = Path(a.run); g = json.load(open(a.gt)); seq = Path(g["seq_dir"])
spec = importlib.util.spec_from_file_location("cdo", Path(a.kit) / "metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
gv = torch.load(seq / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"].numpy().astype(np.float64)
P = np.load(seq / "poses.npy").astype(np.float64)
fit = np.load(run / a.fit); T = min(len(gv), len(P), len(fit["pose"])); fr = np.arange(0, T, 4)
m = torch.jit.load(a.model, map_location="cpu").float().eval(); n = len(fr)
with torch.no_grad():
    p = torch.tensor(np.concatenate([fit["pose"][fr], np.broadcast_to(fit["scales"], (n, 68))], 1), dtype=torch.float32)
    pv = torch.cat([m(torch.tensor(fit["shape"], dtype=torch.float32)[None].expand(len(q), -1).contiguous(), q, torch.zeros(len(q), 72), True)[0] for q in p.split(32)]).numpy() * np.array([1, -1, -1]) / 100.
s, R, t = M.fit_similarity_transform(pv[0].astype(np.float64), gv[0]); R, t = np.asarray(R), np.asarray(t)
fwd = lambda X: M.apply_similarity_transform(X, (s, R, t))
B = fwd(np.vstack([np.zeros(3), np.eye(3)])); A = B[1:] - B[0]           # hàng = ảnh của trục đơn vị (gồm scale)
inv = lambda X: (X - B[0]) @ np.linalg.inv(A)
def center(f): v = np.asarray(trimesh.load(f, force="mesh").bounds).mean(0); return v
gc = inv(np.einsum("tij,j->ti", P[fr, :3, :3], center(seq / "object_mesh/output_aligned.glb")) + P[fr, :3, 3])
hb_g = inv(gv[fr].reshape(-1, 3)).reshape(n, -1, 3).mean(1); hb_p = pv.mean(1); pc0 = center(run / "object.glb")
print(run.name, "T", T, "align scale %.3f" % s, "| đơn vị cm, hệ camera pred; dz>0 = pred xa hơn GT")
bins = np.array_split(np.arange(n), a.bins); med = lambda x, b: np.median(x[b])
rows = {"frame": [f"{fr[b[0]]}" for b in bins], "z_thân_GT": [f"{100*med(hb_g[:,2],b):.0f}" for b in bins],
        "dz_thân": [f"{100*med(hb_p[:,2]-hb_g[:,2],b):+.0f}" for b in bins], "z_vật_GT": [f"{100*med(gc[:,2],b):.0f}" for b in bins]}
for ik, k in enumerate(a.tracks.split(",")):
    if a.glbs: pc0 = center(run / a.glbs.split(",")[ik])
    tr = np.load(run / k, allow_pickle=True); c = float(tr["object_scale"]) * np.einsum("tij,j->ti", tr["object_rotation"][fr], pc0) + tr["object_translation"][fr]
    e = c - gc; ray = c / c[:, 2:] - gc / gc[:, 2:]; nm = "full" if "s3d" in k else ("c4d_" + k.split("_")[2] if "c4d" in k else "gốc")
    rows[f"dz_{nm}"] = [f"{100*med(e[:,2],b):+.0f}" for b in bins]; rows[f"ngang_{nm}"] = [f"{100*med(np.linalg.norm(ray[:, :2],axis=1)*gc[:,2],b):.0f}" for b in bins]
for k, v in rows.items(): print(f"{k:>12}", " ".join(f"{x:>5}" for x in v))
