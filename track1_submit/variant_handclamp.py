#!/usr/bin/env python3
"""M3 v5 probe — vật đang CẦM phải ở gần cổ tay: kẹp độ sâu tâm vật quanh độ sâu cổ tay NLF ở các frame cầm.

Frame "cầm": cổ tay NLF (chiếu 2D) cách mask vật (SAM2, nhãn 2) < --px pixel. Khi đó
  z' = clip(z, z_cổtay − r, z_cổtay + r),  r = --k · nửa cạnh lớn nhất của mesh (× object_scale)     (giữ tia nhìn: t' = t · z'/z)
rồi làm mượt tỉ lệ z'/z theo thời gian. Toạ độ: bản đã "chở" sang hệ thân v4 (= hệ NLF), nên dùng thẳng khớp NLF.
  python variant_handclamp.py --src outputs/var_tr4t005 -o outputs/var_hc
"""
import argparse, shutil
from pathlib import Path
import cv2, numpy as np, trimesh
from scipy.signal import savgol_filter

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--px", type=float, default=15); ap.add_argument("--k", type=float, default=1.0); ap.add_argument("--smooth", type=int, default=9)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); g = f.stem + "_object.glb"; shutil.copy(Path(a.src) / g, out / g)
    d = dict(np.load(f)); t = d["object_translation"].astype(np.float64); T = len(t)
    run = Path(a.runs) / f"ep{e:02d}"; cn = np.load(run / "clouds_nlf.npz"); W3 = cn["joints_smpl"][:, [20, 21]]; W2 = cn["body2d"][:, [15, 16], :2]
    m = trimesh.load(str(Path(a.src) / g), force="mesh", process=False)
    r = a.k * 0.5 * float(np.max(m.extents)) * float(d["object_scale"])
    Wd, H = (int(v) for v in cn["size"])
    stems = [p.stem for p in sorted((run / "frames").glob("*.jpg"))]
    ratio = np.ones(T); held = np.zeros(T, bool)
    for i in range(min(T, len(stems), len(W3))):
        lab = cv2.imread(str(run / "sam2" / f"{stems[i]}.png"), 0)
        if lab is None or not (lab == 2).any() or not np.isfinite(W3[i]).all():
            continue
        if lab.shape != (H, Wd):
            lab = cv2.resize(lab, (Wd, H), interpolation=cv2.INTER_NEAREST)
        dist = cv2.distanceTransform((lab != 2).astype(np.uint8), cv2.DIST_L2, 3)
        best = None
        for k in range(2):
            u, v = W2[i, k]
            if not np.isfinite([u, v]).all():
                continue
            x, y = int(np.clip(u, 0, lab.shape[1] - 1)), int(np.clip(v, 0, lab.shape[0] - 1))
            if dist[y, x] < a.px and (best is None or dist[y, x] < best[0]):
                best = (dist[y, x], k)
        if best is None:
            continue
        zw = W3[i, best[1], 2]; z = t[i, 2]; held[i] = True
        ratio[i] = np.clip(z, zw - r, zw + r) / z
    if a.smooth > 2 and T > a.smooth:
        ratio = savgol_filter(ratio, a.smooth | 1, 2, mode="nearest")
    d["object_translation"] = (t * ratio[:, None]).astype(np.float32)
    np.savez(out / f.name, **d)
    ch = np.abs(ratio - 1) * np.abs(t[:, 2])
    print(f"ep {e:2d}: r {r:.2f} m; frame cầm {held.mean():.2f}; dời z trung vị (frame cầm) {np.median(ch[held]) * 100 if held.any() else 0:.1f} cm, max {ch.max() * 100:.1f} cm")
print("→", out)
