#!/usr/bin/env python3
"""Đưa vật (object_track.npz, dựng từ depth MoGe) về cùng thang độ sâu với thân mới (vd SAM 3D Body, tự ước lượng độ sâu).
ratio = trung vị z khớp thân mới / trung vị z khớp thân cũ (cùng depth MoGe với vật). Nhân translation vật với ratio
(phóng quanh tâm camera nên hình chiếu 2D giữ nguyên); --how full thì nhân cả object_scale.
  python track1_submit/obj_depth_rescale.py --run outputs/formhoi/ep100_moge --old mhr_fit.npz --new mhr_fit_s3d_sm9.npz --how full -o object_track_s3d.npz
"""
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--old", default="mhr_fit.npz"); ap.add_argument("--new", required=True)
ap.add_argument("--track", default="object_track.npz"); ap.add_argument("--how", default="full", choices=["full", "trans"])
ap.add_argument("--per-frame", type=int, default=0, help="W>0: tỉ lệ theo TỪNG frame (z thân mới/cũ), lọc trung vị W frame")
ap.add_argument("--guard", type=float, default=0.0, help="G>0: sau co giãn, frame có |z_vật − z_thân_mới| > G m → kéo vật về z thân (giữ tia nhìn)")
ap.add_argument("--ref", default="fit", choices=["fit", "depth"], help="fit: tỉ lệ = z thân mới / z thân --old; depth: đo thẳng mặt trước thân mới / depth MoGe tại cùng pixel người (cần clouds.npz + --model)")
ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); ap.add_argument("--ref-stride", type=int, default=8)
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); run = Path(a.run)
zo = np.median(np.load(run / a.old)["joints"][..., 2]); zn = np.median(np.load(run / a.new)["joints"][..., 2]); r = float(zn / zo)
t = dict(np.load(run / a.track, allow_pickle=True))
rk = None
if a.ref == "depth":   # thân khớp MediaPipe (--old) có độ lệch z riêng so với depth mà vật dùng → đo thẳng với depth
    import torch
    from scipy.spatial import cKDTree
    f = np.load(run / a.new); c = np.load(run / "clouds.npz"); fx, fy, cx, cy = c["intrinsics"]
    k = np.arange(0, min(len(f["pose"]), len(c["person"])), a.ref_stride); m = torch.jit.load(a.model, map_location="cpu").float().eval()
    proj = lambda X: np.stack([X[:, 0] / X[:, 2] * fx + cx, X[:, 1] / X[:, 2] * fy + cy], 1)
    rk = np.full(len(k), np.nan)
    with torch.no_grad():
        for i, j in enumerate(k):
            q = torch.tensor(np.concatenate([f["pose"][j], f["scales"]])[None], dtype=torch.float32)
            V = m(torch.tensor(f["shape"], dtype=torch.float32)[None], q, torch.zeros(1, 72), True)[0][0].numpy() * np.array([1, -1, -1]) / 100
            C = c["person"][j] / c["scale"][j]; C = C[np.isfinite(C[:, 0])]      # vật dựng từ depth THÔ → bỏ hiệu chỉnh nền
            if len(C) < 100: continue
            nb = cKDTree(proj(V)).query_ball_point(proj(C), 8.0)
            x = [V[b, 2].min() / z for b, z in zip(nb, C[:, 2]) if len(b) >= 3]
            if len(x) >= 50: rk[i] = np.median(x)
    ok = np.isfinite(rk); assert ok.sum() >= 5, "quá ít frame thấy người"
    k, rk = k[ok], rk[ok]; r = float(np.median(rk))
if a.per_frame and rk is not None:
    from scipy.ndimage import median_filter
    n = len(t["object_translation"]); w = max(3, a.per_frame // a.ref_stride | 1)
    t["object_translation"] = t["object_translation"] * np.interp(np.arange(n), k, median_filter(rk, w, mode="nearest"))[:, None]
elif a.per_frame:
    from scipy.ndimage import median_filter
    zo_t = np.median(np.load(run / a.old)["joints"][..., 2], 1); zn_t = np.median(np.load(run / a.new)["joints"][..., 2], 1)
    n = min(len(zo_t), len(zn_t), len(t["object_translation"])); rt = median_filter(zn_t[:n] / zo_t[:n], a.per_frame | 1, mode="nearest")
    rt = np.concatenate([rt, np.full(len(t["object_translation"]) - n, rt[-1])])
    t["object_translation"] = t["object_translation"] * rt[:, None]
else:
    t["object_translation"] = t["object_translation"] * r
if a.how == "full":
    t["object_scale"] = np.asarray(t["object_scale"] * r)
ng = 0
if a.guard > 0:   # vật "bay" ra xa khi mất mask (depth nền) — vd FORM-HOI ep105 → 6.8 m
    zb = np.median(np.load(run / a.new)["joints"][..., 2], 1); tr = t["object_translation"]
    zb = np.concatenate([zb, np.full(max(0, len(tr) - len(zb)), zb[-1])])[:len(tr)]
    bad = np.abs(tr[:, 2] - zb) > a.guard; ng = int(bad.sum())
    tr[bad] = tr[bad] / tr[bad, 2:3] * zb[bad, None]; t["object_translation"] = tr
np.savez(run / a.out, **t); print(f"ratio {r:.3f} ({a.how}{', per-frame W=%d' % a.per_frame if a.per_frame else ''}, guard {ng} frame) → {run / a.out}")
