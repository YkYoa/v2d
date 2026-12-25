"""Video so sánh hai file nộp Track 1 trên một đoạn thi: trái = trước, phải = sau. Trên: lưới vật + bàn tay chiếu lên video; giữa: nhìn gần từ bên cạnh (xoay 90°), chấm đỏ = đỉnh tay nằm trong vật (coi vật đặc);
dưới: gia tốc vật theo thời gian (càng thấp càng ít giật).   python ../server/t1_pen_video.py --ep 22 --old A.parquet --new B.parquet -o outputs/t1pen/video/ep22.mp4"""
import argparse, cv2, imageio_ffmpeg; from t1_pen_lib import *; import t1_pen_push as Q; cv2.setNumThreads(1)
ap = argparse.ArgumentParser(); ap.add_argument("--ep", type=int, required=True); ap.add_argument("--old", required=True); ap.add_argument("--new", required=True); ap.add_argument("--root", default="outputs/t1real"); ap.add_argument("-o", required=True); ap.add_argument("--labels", default="truoc (v13),sau (v14)"); ap.add_argument("--max", type=int, default=300); ap.add_argument("--start", type=int, default=0); ap.add_argument("--slow", type=float, default=1.); a = ap.parse_args()
run = Path(a.root) / f"ep{a.ep}_moge"; Y = [read_sub(p)[1][a.ep] for p in (a.old, a.new)]; g = Q.sdf(Y[0]); G = (torch.tensor(g[0]).float() * 100, torch.tensor(g[1]).float(), float(g[2]))
Fb = load_gt(113)["raw"]["faces"].numpy(); H = mhr().hands; inv = np.full(18439, -1); inv[H] = np.arange(len(H)); Fh = inv[Fb]; Fh = Fh[(Fh >= 0).all(1)]; fr = Y[0]["frames"]; T = len(fr); sel = np.arange(a.start, min(T, a.start + a.max))
for c in Y:
    c["O"] = c["s"] * np.einsum("tij,pj->tpi", c["R"], c["V"]) + c["t"][:, None]; h = hands(c); c["in"] = np.concatenate([Q.sample(G, torch.tensor(np.einsum("tpi,tij->tpj", h[i:i + 50] - c["t"][i:i + 50, None], c["R"][i:i + 50])).float()).numpy() for i in range(0, T, 50)]); d = np.full(T, np.nan)
    for s in stretches(fr):
        if s.stop - s.start > 2: d[s.start + 1:s.stop - 1] = np.linalg.norm(c["t"][s][2:] - 2 * c["t"][s][1:-1] + c["t"][s][:-2], axis=1) * 100
    c["a"] = d
fit = np.load(run / "mhr_fit_s3d_sm9.npz"); fx, fy, cx, cy = fit["intrinsics"]; fs = sorted((run / "frames").glob("*.jpg")) or sorted((run / "frames").glob("*.png")); h0, w0 = cv2.imread(str(fs[0])).shape[:2]; W = 640; ph = int(h0 * W / w0) // 2 * 2; kx, ky = W / (2 * cx), ph / (2 * cy); ZH, PH = 420, 110
light = np.array([.3, -.5, -.8]) / np.linalg.norm([.3, -.5, -.8]); half = np.linalg.norm(np.ptp(Y[0]["V"], 0)) * Y[0]["s"] / 2 + .12; ym = min(6., np.nanpercentile(Y[0]["a"], 99))
def paint(im, P, U, F, col, alpha=1.):
    """tô tam giác từ xa tới gần"""
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; s = .35 + .65 * np.abs(n @ light); o = np.argsort(-P[F].mean(1)[:, 2]); u = (U[F] * 16).astype(np.int32); L = im if alpha == 1 else im.copy()
    for i in o: cv2.fillConvexPoly(L, u[i], tuple(float(x * s[i]) for x in col), cv2.LINE_AA, 4)
    if alpha < 1: cv2.addWeighted(L, alpha, im, 1 - alpha, 0, im)
Path(a.o).parent.mkdir(parents=True, exist_ok=True); w = imageio_ffmpeg.write_frames(a.o, (2 * W, ph + ZH + PH), fps=max(5, 30 * a.slow), codec="libx264", pix_fmt_out="yuv420p", quality=7); w.send(None)
for i in sel:
    base = cv2.resize(cv2.imread(str(fs[fr[i]])), (W, ph), interpolation=cv2.INTER_AREA); out = []; ce = Y[1]["t"][max(0, i - 8):i + 9].mean(0)
    for c, lab in zip(Y, a.labels.split(",")):
        im = base.copy(); pj = lambda P: np.stack([(fx * P[:, 0] / P[:, 2] + cx) * kx, (fy * P[:, 1] / P[:, 2] + cy) * ky], 1); O, h = c["O"][i], hands(c)[i]; paint(im, O, pj(O), c["F"], (230, 120, 255), .55); paint(im, h, pj(h), Fh, (60, 170, 255), .8)
        z = np.full((ZH, W, 3), 30, np.uint8); side = lambda P: (P - ce) @ np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]]); q = lambda P: P[:, :2] / half * ZH / 2 + [W / 2, ZH / 2]; Oz, hz = side(O), side(h); paint(z, hz, q(hz), Fh, (60, 170, 255)); paint(z, Oz, q(Oz), c["F"], (230, 120, 255), .45); k = c["in"][i] > 0
        for x, y in q(hz)[k][::2].astype(int): cv2.circle(z, (int(x), int(y)), 2, (40, 40, 255), -1)
        cv2.putText(z, "nhin tu ben canh; do = tay nam trong vat: %d dinh, sau nhat %.1f cm" % (k.sum(), max(c["in"][i].max(), 0)), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1, cv2.LINE_AA)
        p = np.full((PH, W, 3), 15, np.uint8); xs = 10 + (W - 20) * np.arange(T) / T; ys = PH - 8 - np.nan_to_num(np.minimum(c["a"], ym)) / ym * (PH - 34)
        for s in stretches(fr): cv2.polylines(p, [np.stack([xs[s], ys[s]], 1).astype(np.int32)], False, (120, 230, 120), 1, cv2.LINE_AA)
        cv2.line(p, (int(xs[i]), 22), (int(xs[i]), PH), (255, 255, 255), 1); cv2.putText(p, "do giat cua vat (cm/frame^2), trung binh %.2f" % np.nanmean(c["a"]), (8, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(im, (0, 0), (W, 28), (0, 0, 0), -1); cv2.putText(im, f"{lab}  ep{a.ep}  frame {fr[i]}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA); out.append(np.concatenate([im, z, p]))
    w.send(np.ascontiguousarray(np.concatenate(out, 1)[..., ::-1]))
w.close(); print("ep%d %d frame → %s" % (a.ep, len(sel), a.o))
