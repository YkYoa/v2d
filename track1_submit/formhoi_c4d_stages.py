"""Khâu nào của CARI4D làm vật trôi? Đo lỗi TÂM VẬT (cm, hệ camera pred) sau từng khâu: SAM2 mask (chỉ ngang) → FoundationPose → CoCoNet → refine.
   GT đưa về hệ pred bằng 1 similarity cho cả clip (thân cuối của CARI4D ↔ thân GT) nên mọi khâu so trong cùng một hệ.
   python track1_submit/formhoi_c4d_stages.py --kind gt --eps 102,105,107,109,113 [--bins 12]"""
import argparse, json, pickle, glob
from pathlib import Path
import numpy as np, torch, trimesh, cv2
ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="gt"); ap.add_argument("--eps", required=True); ap.add_argument("--bins", type=int, default=12)
ap.add_argument("--root", default="outputs/formhoi"); ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); a = ap.parse_args()
TRAIN = {100, 103, 104, 105, 106, 107, 110, 111, 115}                      # trong tập train của checkpoint (formhoi_leak_check.py)
mhr = torch.jit.load(a.model, map_location="cpu").float().eval()
def umeyama(x, y):
    mx, my = x.mean(0), y.mean(0); X, Y = x - mx, y - my; U, S, Vt = np.linalg.svd(Y.T @ X / len(x)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / X.var(0).sum(); return s, R, my - s * R @ mx
ctr = lambda f: np.asarray(trimesh.load(f, force="mesh").bounds).mean(0)
for ep in map(int, a.eps.split(",")):
    W = Path(a.root) / f"c4d_{a.kind}/ep{ep}"; O = W / f"cari4d_out/ep{ep}"; g = json.load(open(f"data/formhoi_t1/gt/episode_{ep:06d}.json")); seq = Path(g["seq_dir"])
    co = torch.load(O / "inference/coconet.pth", map_location="cpu", weights_only=False); re = torch.load(O / "inference/refined.pth", map_location="cpu", weights_only=False)
    fp = pickle.load(open(O / f"foundationpose/ep{ep}.pkl", "rb")); fit = np.load(Path(a.root) / f"ep{ep}_moge/mhr_fit_c4d_{a.kind}.npz")
    gv = torch.load(seq / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"].numpy(); P = np.load(seq / "poses.npy").astype(float)
    T = min(len(gv), len(P), len(fit["pose"])); fr = np.arange(0, T, 8); n = len(fr)
    with torch.no_grad():
        q = torch.tensor(np.concatenate([fit["pose"][fr], np.broadcast_to(fit["scales"], (n, 68))], 1), dtype=torch.float32)
        pv = torch.cat([mhr(torch.tensor(fit["shape"], dtype=torch.float32)[None].expand(len(c), -1).contiguous(), c, torch.zeros(len(c), 72), True)[0][:, ::40] for c in q.split(32)]).numpy() * np.array([1, -1, -1]) / 100.
    s, R, t = umeyama(gv[fr][:, ::40].reshape(-1, 3).astype(float), pv.reshape(-1, 3).astype(float))
    gc = s * (np.einsum("tij,j->ti", P[:T, :3, :3], ctr(seq / "object_mesh/output_aligned.glb")) + P[:T, :3, 3]) @ R.T + t
    c0 = ctr(O / f"export/ep{ep}/object_mesh/output_aligned.glb"); c = lambda M: (np.einsum("tij,j->ti", np.asarray(M)[:T, :3, :3], c0) + np.asarray(M)[:T, :3, 3]).astype(float)
    st = {"FP": c(co["in"]["pose_abs"]), "CoCoNet": c(co["pr"]["pose_abs"]), "refine": c(re["pr"]["pose_abs"])}
    K = np.asarray(co["observations"]["K_full"][0]).astype(float); area = np.zeros(T); mc = np.full((T, 2), np.nan)
    for f in sorted(glob.glob(str(W / "cari4d_in/masks/1/*.png")))[:T]:
        i = int(Path(f).stem); m = cv2.imread(f, 0) > 0; area[i] = m.sum()
        if area[i] > 0: ys, xs = np.nonzero(m); mc[i] = [xs.mean(), ys.mean()]
        hw = m.shape
    gu = gc[:, :2] / gc[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]; mlat = np.linalg.norm(mc - gu, axis=1) / K[0, 0] * gc[:, 2] * 100
    err = {k: 100 * np.linalg.norm(v - gc, axis=1) for k, v in st.items()}
    dz = {k: 100 * (v - gc)[:, 2] for k, v in st.items()}; lat = {k: 100 * gc[:, 2] * np.linalg.norm((v / v[:, 2:] - gc / gc[:, 2:])[:, :2], axis=1) for k, v in st.items()}
    rel = np.asarray(fp["fp_reliable"])[:T].astype(float)
    print(f"\nep{ep} {a.kind} {'[TRONG TRAIN]' if ep in TRAIN else '[chưa train]'} T {T} ảnh {hw} | trung vị/p90/TB lỗi tâm cm: " + " | ".join(f"{k} {np.median(e):.0f}/{np.percentile(e,90):.0f}/{e.mean():.0f}" for k, e in err.items()) + f" | FP tự báo tin cậy {rel.mean()*100:.0f}%")
    B = np.array_split(np.arange(T), a.bins); row = lambda nm, x: print(f"{nm:>16}", " ".join(f"{np.nanmedian(x[b]) if np.isfinite(x[b]).any() else np.nan:>6.0f}" for b in B))
    row("frame", np.arange(T)); row("mask % cỡ max", area / max(area.max(), 1) * 100); row("mask lệch ngang", mlat)
    for k in st: row(k + " ngang", lat[k]); row(k + " dz", dz[k])
    row("FP tin cậy %", rel * 100)
