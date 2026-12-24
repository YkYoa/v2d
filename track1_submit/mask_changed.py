"""In các đoạn thi có mask vật đổi đáng kể giữa hai bản (≥ --p số frame có IoU < 0.8) → cần chạy lại từ bước 1; đoạn khác giữ kết quả cũ.
   python track1_submit/mask_changed.py --old sam2_v5 --new sam2_v6      (chi tiết ra stderr, danh sách ra stdout)"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--root", default="outputs/t1real"); ap.add_argument("--old", default="sam2_v5"); ap.add_argument("--new", default="sam2_v6"); ap.add_argument("--p", type=float, default=.1); a = ap.parse_args()
def one(e):
    r = Path(a.root) / f"ep{e}_moge"; A, B = (sorted((r / d).glob("*.png")) for d in (a.old, a.new)); assert len(A) == len(B) > 0, e; I = []
    for x, y in zip(A, B):
        p, q = cv2.imread(str(x), 0) == 2, cv2.imread(str(y), 0) == 2; I.append((p & q).sum() / (p | q).sum() if (p | q).sum() > 60 else 1.)
    return e, float((np.array(I) < .8).mean()), float(np.median(I))
if __name__ == "__main__":
    with ProcessPoolExecutor(10) as x: R = list(x.map(one, range(30)))
    for e, f, m in R: print(f"ep{e}: {f*100:.0f}% frame IoU < 0.8, IoU trung vị {m:.2f}", file=sys.stderr)
    print(*[e for e, f, _ in R if f >= a.p])
