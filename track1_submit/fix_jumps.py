"""Sửa giật quỹ đạo vật (không đọc GT). Frame bị bỏ khi: (a) tâm vật chiếu lên ảnh lệch tâm mask quá --lat m, hoặc (b) tâm vật cách trung vị
   trượt --win frame quá --dev m. Frame bị bỏ được nội suy (vị trí thẳng, hướng slerp) từ frame tốt hai bên. Mask nhỏ hơn 20% trung vị thì không dùng cho (a).
   Frame bị bỏ mà vị trí nội suy lệch mask hơn vị trí gốc trên 10 cm (và gốc lệch < 2 × --lat, độ sâu cách nội suy < 2 × --dev) thì trả lại vị trí gốc (chuyển động nhanh là thật, vd nhấc vòng ở ep1).
   python track1_submit/fix_jumps.py --run outputs/t1real/ep19_moge --track track_c4d_s3dreg_obj.npz --glb object_c4d_s3dreg.glb -o track_c4d_s3dreg_fix.npz"""
import argparse
from pathlib import Path
import cv2, numpy as np, trimesh
from scipy.spatial.transform import Rotation, Slerp


def load(run, track, glb, sam2="sam2"):
    run = Path(run); k = np.load(run / track)
    R, t, s = k["object_rotation"].astype(float), k["object_translation"].astype(float), float(k["object_scale"]); T = len(t)
    c0 = np.asarray(trimesh.load(run / glb, force="mesh").bounds).mean(0); c = s * np.einsum("tij,j->ti", R, c0) + t
    fr = sorted((run / sam2).glob("*.png"))[:T]; z = np.load(sorted((run / "moge").glob("*.npz"))[0])
    K = next(np.asarray(z[n], float) for n in ("K", "intrinsics") if n in z.files)
    H, W = z["depth"].shape; K = K if K[0, 2] > 2 else np.diag([W, H, 1.]) @ K
    uv, ar = np.full((T, 2), np.nan), np.zeros(T)
    for i, f in enumerate(fr):
        m = cv2.imread(str(f), 0) == 2; ar[i] = m.sum()
        if ar[i]:
            y, x = np.nonzero(m); uv[i] = np.array([x.min() + x.max(), y.min() + y.max()]) / 2 * [W / m.shape[1], H / m.shape[0]]
    use = ar > .2 * np.median(ar[ar > 0]); lat = np.zeros(T)
    p = (uv - K[:2, 2]) / [K[0, 0], K[1, 1]]; lat[use] = np.linalg.norm(c[use, :2] - p[use] * c[use, 2:], axis=1)
    return R, t, s, c0, c, lat, use, p


def fix(R, t, s, c0, c, lat, use, p, lat_m=0.15, dev=0.12, win=31, back=True):
    T, h, ok = len(t), win // 2, lat < lat_m
    for _ in range(2):
        w = [slice(max(0, i - h), i + h + 1) for i in range(T)]
        med = np.stack([np.median(c[q][ok[q]], 0) if ok[q].any() else c[i] for i, q in enumerate(w)]); ok = ok & (np.linalg.norm(c - med, axis=1) < dev)
    if ok.sum() < .2 * T: return R, t, c, np.ones(T, bool)      # quá ít frame tốt: giữ nguyên
    for k in range(6):
        g = np.nonzero(ok)[0]; q = np.clip(np.arange(T), g[0], g[-1]); c2 = np.stack([np.interp(q, g, c[g, j]) for j in range(3)], 1)
        l2 = np.linalg.norm(c2[:, :2] - p * c2[:, 2:], axis=1); bad = ~ok & use & (lat < 2 * lat_m) & (l2 > lat + .1) & (np.abs(c2[:, 2] - c[:, 2]) < 2 * dev)
        if not back or not bad.any() or k == 5: break
        ok = ok | bad
    R2 = Slerp(g, Rotation.from_matrix(R[g]))(q).as_matrix()
    return R2, c2 - s * np.einsum("tij,j->ti", R2, c0), c2, ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--track", required=True); ap.add_argument("--glb", required=True)
    ap.add_argument("-o", "--out", required=True); ap.add_argument("--sam2", default="sam2")
    ap.add_argument("--lat", type=float, default=0.15); ap.add_argument("--dev", type=float, default=0.12); ap.add_argument("--win", type=int, default=31)
    a = ap.parse_args(); D = load(a.run, a.track, a.glb, a.sam2); c, lat, use, _ = D[4:]
    R2, t2, c2, ok = fix(*D, a.lat, a.dev, a.win); np.savez(Path(a.run) / a.out, object_rotation=R2, object_translation=t2, object_scale=np.float32(D[2]))
    d = lambda x: np.linalg.norm(np.diff(x, axis=0), axis=1).max() * 100
    print(f"{Path(a.run).name}: bỏ {(~ok).sum()}/{len(ok)} (lệch mask {(lat >= a.lat).sum()}, mask thiếu {(~use).sum()}), lệch mask med/p90 {np.median(lat[use])*100:.0f}/{np.percentile(lat[use], 90)*100:.0f} cm, nhảy max {d(c):.0f} → {d(c2):.0f} cm")
