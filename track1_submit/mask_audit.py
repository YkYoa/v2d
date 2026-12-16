# Bảng ảnh kiểm mask vật (đỏ = fp/masks dùng cho FP/CARI4D) + người (xanh, nhãn 1 sam2/) ở 3 thời điểm mỗi episode.
import cv2, json, numpy as np
from pathlib import Path
tiles = []
for e in range(30):
    run = Path(f"outputs/ep{e:02d}"); fr = sorted((run / "frames").glob("*.jpg")); T = len(fr); row = []
    for q in (0.15, 0.5, 0.85):
        i = int(q * (T - 1)); im = cv2.imread(str(fr[i])); lab = cv2.imread(str(run / "sam2" / f"{fr[i].stem}.png"), 0)
        om = cv2.imread(str(run / "fp" / "masks" / f"{i:06d}.png"), 0)
        ov = im.copy()
        if lab is not None: ov[lab == 1] = (0.5 * ov[lab == 1] + [127, 60, 0]).astype(np.uint8)
        if om is not None: ov[om > 0] = (0.4 * ov[om > 0] + [0, 0, 150]).astype(np.uint8)
        row.append(cv2.resize(ov, (256, 192)))
    t = cv2.hconcat(row); cv2.putText(t, f"ep{e:02d}", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2); tiles.append(t)
for k in range(3):
    cv2.imwrite(f"/tmp/hp_audit_{k}.jpg", cv2.vconcat(tiles[k * 10:(k + 1) * 10]), [cv2.IMWRITE_JPEG_QUALITY, 80])
print("ok")
