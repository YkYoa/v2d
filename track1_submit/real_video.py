"""Video so sánh bản nộp cũ (parquet) với bản mới trên 1 đoạn THI (không có GT): trái = cũ, phải = mới; dưới mỗi khung là góc nhìn từ trên (x ngang, z sâu).
   cam = người, hồng = vật, viền trắng = mask vật SAM2. Số "lệch mask" = tâm vật chiếu so với tâm mask (cm) của frame đó: chỉ đo lệch ngang, không đo độ sâu.
   python track1_submit/real_video.py --ep 19 --old outputs/track1_submission_v10.parquet -o outputs/t1real/video/ep19_v10_v11.mp4"""
import argparse
from pathlib import Path
import cv2, imageio_ffmpeg, numpy as np, pandas as pd, torch, trimesh
ap = argparse.ArgumentParser(); ap.add_argument("--ep", type=int, required=True); ap.add_argument("--old", required=True); ap.add_argument("--root", default="outputs/t1real"); ap.add_argument("--track", default="track_c4d_s3dreg_fix.npz")
ap.add_argument("--stride", type=int, default=2); ap.add_argument("--width", type=int, default=800); ap.add_argument("-o", "--out", required=True); a = ap.parse_args()
run = Path(a.root) / f"ep{a.ep}_moge"
d = pd.read_parquet(a.old); d = d[d.row_id.str.startswith(f"t1_{a.ep:06d}_")]; k = d.row_id.str.split("_", expand=True).iloc[:, 2:].astype(int).to_numpy(); X = d[["x", "y", "z"]].to_numpy(float)
def arr(i):   # thứ tự mảng theo v2dlb.mhr_submission._ARRAYS
    m = k[:, 1] == i; o = np.lexsort((k[m, 2], k[m, 0])); f = np.unique(k[m, 0]); return X[m][o].reshape(len(f), -1, 3), f
pose, fr = arr(0); one = lambda i: arr(i)[0][0]; T = len(fr)
old = dict(lab="v10 (cu)", pose=pose.reshape(T, -1)[:, :136], scales=one(1).ravel()[:68], shape=one(2).ravel()[:45], R=arr(3)[0], t=arr(4)[0][:, 0], s=one(5)[0, 0], V=one(6), F=one(7).astype(int))
old["F"] = old["F"][(np.diff(np.sort(old["F"], 1), axis=1) > 0).all(1)]
fit, tr, m = np.load(run / "mhr_fit_s3d_sm9.npz"), np.load(run / a.track), trimesh.load(run / "object_c4d_s3dreg.glb", force="mesh")
new = dict(lab="moi", pose=fit["pose"][fr], scales=fit["scales"], shape=fit["shape"], R=tr["object_rotation"][fr], t=tr["object_translation"][fr], s=float(tr["object_scale"]), V=np.asarray(m.vertices), F=np.asarray(m.faces))
fx, fy, cx, cy = fit["intrinsics"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; M = torch.jit.load("checkpoints/mhr/mhr_model.pt", map_location=dev).float().eval()
idx = np.random.default_rng(0).choice(18439, 1800, replace=False)
for v in (old, new):
    H = []
    with torch.no_grad():
        for s in range(0, T, 128):
            n = min(128, T - s); p = torch.tensor(np.concatenate([v["pose"][s:s + n], np.broadcast_to(v["scales"], (n, 68))], 1), dtype=torch.float32, device=dev)
            H.append(M(torch.tensor(v["shape"], dtype=torch.float32, device=dev)[None].expand(n, -1).contiguous(), p, torch.zeros(n, 72, device=dev), True)[0].cpu().numpy()[:, idx % 18439] * [1, -1, -1] / 100)
    v["H"] = np.concatenate(H); L = trimesh.Trimesh(v["V"], v["F"], process=False).sample(900, seed=0); v["O"] = v["s"] * np.einsum("tij,pj->tpi", v["R"], L) + v["t"][:, None]
fs = sorted((run / "frames").glob("*.jpg")) or sorted((run / "frames").glob("*.png")); ms = sorted((run / "sam2").glob("*.png"))
h0, w0 = cv2.imread(str(fs[0])).shape[:2]; W2, H2 = 2 * cx, 2 * cy; sc = a.width / w0; kx, ky = w0 / W2 if abs(W2 - w0) > 2 else 1., h0 / H2 if abs(H2 - h0) > 2 else 1.
allp = np.concatenate([np.concatenate([v["H"][::9].reshape(-1, 3), v["O"][::9].reshape(-1, 3)]) for v in (old, new)]); lo, hi = np.percentile(allp[:, [0, 2]], [1, 99], axis=0); mid, span = (lo + hi) / 2, max((hi - lo).max() * 1.25, 1.5); TH = 300
def dots(im, u, c, r):
    for x, y in u.astype(int)[(u[:, 0] > 0) & (u[:, 1] > 0) & (u[:, 0] < im.shape[1]) & (u[:, 1] < im.shape[0])]: cv2.circle(im, (int(x), int(y)), r, c, -1)
def pix(P): P = P[P[:, 2] > .05]; return np.stack([(fx * P[:, 0] / P[:, 2] + cx) * kx, (fy * P[:, 1] / P[:, 2] + cy) * ky], 1) * sc
ph = int(h0 * sc) // 2 * 2; Path(a.out).parent.mkdir(parents=True, exist_ok=True)
wr = imageio_ffmpeg.write_frames(a.out, (2 * a.width, ph + TH), fps=30 / a.stride, codec="libx264", pix_fmt_out="yuv420p", quality=6); wr.send(None); err = {0: [], 1: []}
for i in range(0, T, a.stride):
    base = cv2.resize(cv2.imread(str(fs[fr[i]])), (a.width, ph), interpolation=cv2.INTER_AREA); mk = (cv2.imread(str(ms[fr[i]]), 0) == 2).astype(np.uint8); mk = cv2.resize(mk, (a.width, ph), interpolation=cv2.INTER_NEAREST)
    con = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]; out = []
    for j, v in enumerate((old, new)):
        im = (base * .65).astype(np.uint8); dots(im, pix(v["H"][i]), (0, 140, 255), 1); u = pix(v["O"][i]); dots(im, u, (200, 60, 255), 2); cv2.drawContours(im, con, -1, (255, 255, 255), 1); e = np.nan
        if mk.any() and len(u):
            y, x = np.nonzero(mk); z = np.median(v["O"][i][:, 2]); e = np.hypot(*(((u.min(0) + u.max(0)) / 2 - [(x.min() + x.max()) / 2, (y.min() + y.max()) / 2]) / sc / [kx, ky] / [fx, fy] * z)) * 100
        err[j].append(e); cv2.rectangle(im, (0, 0), (a.width, 30), (0, 0, 0), -1)
        cv2.putText(im, f"{v['lab']}  ep{a.ep}  frame {fr[i]}   lech mask {e:4.0f} cm", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        top = np.full((TH, a.width, 3), 25, np.uint8); f = lambda P: np.stack([(P[:, 0] - mid[0]) / span * TH + a.width / 2, TH / 2 - (P[:, 2] - mid[1]) / span * TH], 1)
        dots(top, f(v["H"][i][::2]), (0, 140, 255), 1); dots(top, f(v["O"][i]), (200, 60, 255), 1); cv2.putText(top, f"nhin tu tren, khung cao {span:.1f} m (duoi = gan camera)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (200, 200, 200), 1, cv2.LINE_AA); out.append(np.concatenate([im, top]))
    wr.send(np.ascontiguousarray(np.concatenate(out, 1)[..., ::-1]))
wr.close(); q = lambda x: "%.0f/%.0f" % tuple(np.nanpercentile(x, [50, 90])); jm = lambda v: np.linalg.norm(np.diff(v["O"].mean(1), axis=0), axis=1)[np.diff(fr) == 1].max() * 100
near = lambda v: np.median([np.linalg.norm(v["O"][i][:, None] - v["H"][i][None, ::3], axis=-1).min() for i in range(0, T, 15)]) * 100
print(f"ep{a.ep} T {T} | lệch mask med/p90 cm: v10 {q(err[0])}, mới {q(err[1])} | nhảy max cm: {jm(old):.0f}, {jm(new):.0f} | cách người (trung vị) cm: {near(old):.0f}, {near(new):.0f} | hai thân lệch {np.median(np.linalg.norm(old['H'].mean(1) - new['H'].mean(1), axis=1))*100:.0f} cm")
