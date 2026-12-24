"""Vá mask SAM2 small bằng large, không đọc GT. Gốc là small (large hay tràn nền ở ep122, mất vật ở ep105). Chỉ lấy large trong đoạn mà small ĐỘT NGỘT rơi một mảng còn large vẫn giữ (ep27: mất mặt bàn):
   đoạn liền ≥ 15 frame có diện tích large > 1.25 × small và large chứa ≥ 90% small; quanh lúc bắt đầu, small tụt > 20% còn large đổi < 10%, và trước đó hai bản khớp nhau (IoU > 0.8).
   python track1_submit/merge_mask.py --run outputs/t1real/ep27_moge --big sam2_L --small sam2_v4 --out sam2_M"""
import argparse, shutil
from pathlib import Path
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--big", default="sam2_L"); ap.add_argument("--small", default="sam2_v4"); ap.add_argument("--out", default="sam2_M"); ap.add_argument("--w", type=int, default=15); a = ap.parse_args()
run = Path(a.run); L, S = ([cv2.imread(str(f), 0) for f in sorted((run / d).glob("*.png"))] for d in (a.big, a.small)); T, w = len(S), a.w; assert len(L) == T > 0
l, s, i = (np.array(v, float) for v in zip(*[((x == 2).sum(), (y == 2).sum(), ((x == 2) & (y == 2)).sum()) for x, y in zip(L, S)])); iou = i / np.maximum(l + s - i, 1)
c = (l > 1.25 * s) & (i > .9 * s) & (s > 60); c = np.convolve(c, np.ones(9), "same") > 4; seg, use = [], np.zeros(T, bool); e = np.nonzero(np.diff(np.r_[0, c.astype(int), 0]))[0]      # lấp khe ngắn
for b, f in zip(e[::2], e[1::2]):
    if f - b < w or b < w: continue
    p, q = slice(max(0, b - w - 5), b - 5), slice(b + 5, min(T, b + 5 + w)); ds, dl, m = (np.median(s[q]) / max(np.median(s[p]), 1), np.median(l[q]) / max(np.median(l[p]), 1), np.median(iou[p])); ok = ds < .8 and .9 < dl < 1.1 and m > .8
    seg.append(f"{b}-{f - 1} small×{ds:.2f} large×{dl:.2f} khớp trước {m:.2f} {'LẤY LARGE' if ok else 'bỏ'}"); use[b:f] |= ok
o = run / a.out; shutil.rmtree(o, ignore_errors=True); o.mkdir()
for k, n in enumerate(sorted((run / a.small).glob("*.png"))): cv2.imwrite(str(o / n.name), L[k] if use[k] else S[k])
shutil.copy(run / a.small / "objects.json", o); print(f"{run.name}: lấy large ở {use.sum()}/{T} frame | " + "; ".join(seg))
