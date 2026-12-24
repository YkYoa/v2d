"""Chọn thêm frame để dựng mesh: mỗi 1/3 đoạn lấy frame mask vật to nhất mà ít dính người (không đọc GT), bỏ frame trùng (±10) với frame cũ.  python track1_submit/mesh_refs.py <run> <frame cũ> → "12 340 501" """
import sys, glob, cv2, numpy as np
r, old = sys.argv[1], int(sys.argv[2]); K = np.ones((7, 7), np.uint8); S = []
for f in sorted(glob.glob(r + "/sam2/*.png")):
    l = cv2.imread(f, 0); m = l == 2; n = m.sum(); H, W = l.shape; y, x = np.nonzero(m)
    edge = n and (x.min() < 2 or y.min() < 2 or x.max() > W - 3 or y.max() > H - 3); S.append(0 if n < 30 or edge else n * max(0, 1 - 4 * ((cv2.dilate((l == 1).astype(np.uint8), K) > 0) & m).sum() / n))
S = np.array(S); T = len(S); o = []
for i in range(3):
    a, b = T * i // 3, T * (i + 1) // 3; j = a + int(S[a:b].argmax())
    if S[j] > 0 and all(abs(j - k) > 10 for k in o + [old]): o.append(j)
print(*o)
