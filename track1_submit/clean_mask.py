"""Bỏ phần mask vật bị lấp nhầm vào nền (vd lòng vòng hula hoop). Không đọc GT; camera đứng yên. Chỉ xét frame có độ đặc (diện tích / bao lồi) > --k × trung vị
   cả đoạn; trong frame đó bỏ pixel giống nền trung vị (< --thr mức màu) tại chỗ vật ít khi đứng (< 30% số frame); luôn giữ viền ngoài ~2 px; chỉ sửa nếu bỏ > 25% mask.
   python track1_submit/clean_mask.py --run outputs/t1real/ep2_moge --out sam2_v5 [--sheet a.jpg]"""
import argparse, shutil
from pathlib import Path
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--src", default="sam2"); ap.add_argument("--out", default="sam2_v5"); ap.add_argument("--k", type=float, default=1.2); ap.add_argument("--thr", type=float, default=28); ap.add_argument("--sheet"); a = ap.parse_args()
cv2.setNumThreads(2); run = Path(a.run); fs = sorted((run / "frames").glob("*.jpg")); ms = sorted((run / a.src).glob("*.png")); T = len(ms); L = np.stack([cv2.imread(str(f), 0) for f in ms]); H, W = L.shape[1:]
def dense(m):
    y, x = np.nonzero(m)
    if len(x) < 30: return np.nan
    z = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(z, cv2.convexHull(np.stack([x, y], 1).astype(np.int32)), 1); return m.sum() / z.sum()
F = np.array([dense(l == 2) for l in L]); md = np.nanmedian(F); todo = np.nonzero(F > a.k * md)[0]; N = L.copy(); done = []
if len(todo) and md < .6:      # vật đặc sẵn thì không thể bị lấp lòng
    im = lambda i: cv2.GaussianBlur(cv2.resize(cv2.imread(str(fs[i])), (W, H), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.int16)
    S = np.linspace(0, T - 1, 60).astype(int); st = np.stack([im(i) for i in S]).astype(np.float32); st[L[S] > 0] = np.nan      # nền: bỏ pixel người/vật
    with np.errstate(all="ignore"): bg = np.nanmedian(st, 0)
    bad = np.isnan(bg).any(-1) | ((L == 2).mean(0) > .3)
    for i in todo:
        m = L[i] == 2; same = (np.abs(im(i) - np.nan_to_num(bg)).max(-1) < a.thr) & ~bad & m; keep = m & ~cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        rim = np.zeros((H, W), np.uint8); cv2.drawContours(rim, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, 3); keep |= m & (rim > 0)      # luôn giữ viền ngoài
        if keep.sum() < .75 * m.sum() and keep.sum() >= 30: N[i][m & ~keep] = 0; done.append(i)
o = run / a.out; shutil.rmtree(o, ignore_errors=True); o.mkdir(); [cv2.imwrite(str(o / f.name), N[i]) for i, f in enumerate(ms)]; shutil.copy(run / a.src / "objects.json", o)
A, B = (L == 2).sum((1, 2)), (N == 2).sum((1, 2)); G = np.array([dense(n == 2) for n in N])
ref = int(A.argmax())
if done:      # frame dựng mesh: vật rỗng đúng mức thường gặp, ít dính người nhất, rồi tới to nhất (chỉ đổi ở đoạn có mask phải sửa)
    K = np.ones((7, 7), np.uint8); tc = np.array([((cv2.dilate((l == 1).astype(np.uint8), K) > 0) & (n == 2)).sum() / max((n == 2).sum(), 1) for l, n in zip(L, N)])
    c = (G <= np.nanmedian(G) * 1.1) & (tc < .02) & (B > .5 * np.median(B)); ref = int(np.where(c, B, 0).argmax()) if c.any() else int(B.argmax())
(o / "ref.txt").write_text(str(ref)); print(f"{run.name}: đặc trung vị {md:.2f}, frame nghi {len(todo)}, đã sửa {len(done)}; frame dựng mesh {A.argmax()} (đặc {F[A.argmax()]:.2f}) → {ref} (đặc {G[ref]:.2f}); còn {int((G > 1.5 * np.nanmedian(G)).sum())} frame nghi bị lấp")
if a.sheet and done:
    R = []
    for i in [ref] + [done[j] for j in np.linspace(0, len(done) - 1, 4).astype(int)]:
        g = cv2.resize(cv2.imread(str(fs[i])), (W, H)); y, x = np.nonzero(L[i] == 2); cy, cx = int(y.mean()), int(x.mean()); h = max(60, int(max(np.ptp(x), np.ptp(y)) * .7)); c = []
        for M in (L, N): q = g.copy(); q[M[i] == 2] = (0, 0, 255); q = cv2.copyMakeBorder(q, h, h, h, h, cv2.BORDER_CONSTANT); c.append(cv2.resize(q[cy:cy + 2 * h, cx:cx + 2 * h], (300, 300)))
        cv2.putText(c[0], str(i), (5, 20), 0, .6, (0, 255, 255), 2); R.append(np.concatenate(c))
    cv2.imwrite(a.sheet, np.concatenate(R, 1))
