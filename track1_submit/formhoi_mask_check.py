"""Mask vật có đúng chỗ không? Lệch NGANG giữa tâm mask và tâm vật GT (cm), GT đưa về hệ camera bằng 1 similarity theo thân (không dùng vật).
   python track1_submit/formhoi_mask_check.py --eps 116,119 --dirs sam2,sam2_sel      (CPU; chỉ để chấm, khâu chọn không dùng GT)"""
import argparse, json
from pathlib import Path
import numpy as np, torch, trimesh, cv2
ap = argparse.ArgumentParser(); ap.add_argument("--eps", required=True); ap.add_argument("--dirs", default="sam2,sam2_sel"); ap.add_argument("--fit", default="mhr_fit_s3d_sm9.npz")
ap.add_argument("--root", default="outputs/formhoi"); ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); a = ap.parse_args()
torch.set_num_threads(4); mhr = torch.jit.load(a.model, map_location="cpu").float().eval()
def umeyama(x, y):
    mx, my = x.mean(0), y.mean(0); X, Y = x - mx, y - my; U, S, Vt = np.linalg.svd(Y.T @ X / len(x)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / X.var(0).sum(); return s, R, my - s * R @ mx
for ep in map(int, a.eps.split(",")):
    R0 = Path(a.root) / f"ep{ep}_moge"; seq = Path(json.load(open(f"data/formhoi_t1/gt/episode_{ep:06d}.json"))["seq_dir"]); fit = np.load(R0 / a.fit)
    gv = torch.load(seq / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"].numpy(); P = np.load(seq / "poses.npy").astype(float)
    T = min(len(gv), len(P), len(fit["pose"])); fr = np.arange(0, T, 16); n = len(fr)
    with torch.no_grad():
        q = torch.tensor(np.concatenate([fit["pose"][fr], np.broadcast_to(fit["scales"], (n, 68))], 1), dtype=torch.float32)
        pv = torch.cat([mhr(torch.tensor(fit["shape"], dtype=torch.float32)[None].expand(len(c), -1).contiguous(), c, torch.zeros(len(c), 72), True)[0][:, ::40] for c in q.split(16)]).numpy() * np.array([1, -1, -1]) / 100.
    s, R, t = umeyama(gv[fr][:, ::40].reshape(-1, 3).astype(float), pv.reshape(-1, 3).astype(float)); res = 100 * np.linalg.norm(s * gv[fr][:, ::40] @ R.T + t - pv, axis=-1).mean()
    c0 = np.asarray(trimesh.load(seq / "object_mesh/output_aligned.glb", force="mesh").bounds).mean(0)
    gc = s * (P[:T, :3, :3] @ c0 + P[:T, :3, 3]) @ R.T + t; fx, fy, cx, cy = np.load(R0 / "clouds.npz")["intrinsics"]
    F = sorted((R0 / "frames").glob("*.jpg")); line = f"MASK ep{ep} (thân khớp {res:.0f} cm)"
    for d in a.dirs.split(","):
        if not (R0 / d).exists(): line += f" | {d}: —"; continue
        e = []
        for i in range(0, T, 8):
            m = cv2.imread(str(R0 / d / f"{F[i].stem}.png"), 0) == 2
            if m.sum() < 15: e.append(np.nan); continue
            ys, xs = np.nonzero(m); g = gc[i, :2] / gc[i, 2] * [fx, fy] + [cx, cy]; e.append(np.hypot(xs.mean() - g[0], ys.mean() - g[1]) / fx * gc[i, 2] * 100)
        e = np.array(e); ok = np.isfinite(e); line += f" | {d}: lệch {np.median(e[ok]) if ok.any() else np.nan:.0f} cm (p90 {np.percentile(e[ok], 90) if ok.any() else np.nan:.0f}), thấy {ok.mean()*100:.0f}%, đúng<30cm {(e[ok] < 30).sum() / len(e)*100:.0f}%"
    print(line, flush=True)
