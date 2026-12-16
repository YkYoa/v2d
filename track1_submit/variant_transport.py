#!/usr/bin/env python3
"""M3 v5 — thân bản mới (v4, NLF) + VẬT của bản cũ (v3) được "chở" sang theo thân.

Metric Track 1 fit 1 Sim(3) trên thân ở frame chấm đầu tiên f0 rồi áp cho cả vật. Vật v3 nhất quán với thân v2 (cùng depth MoGe),
nên ta lấy Sim(3) S: thân v2[f0] → thân v4[f0] (Umeyama trên 127 khớp MHR, hệ camera) và áp S cho vật v3:
  t' = s·R·t + τ ,  R_obj' = R·R_obj ,  object_scale' = s·object_scale  (mesh giữ nguyên của v3)
  python variant_transport.py --new outputs/track1_episodes_v4 --new-fit mhr_fit_v4.npz --old outputs/var_oc30 --old-fit mhr_fit.npz \
      --sample data/track_1_sample_submission.parquet -o outputs/var_tr
"""
import argparse, shutil
from pathlib import Path
import numpy as np, pandas as pd


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean(); return s, R, md - s * R @ ms


ap = argparse.ArgumentParser()
for k in ("--new", "--new-fit", "--old", "--old-fit", "--sample"):
    ap.add_argument(k, required=True)
ap.add_argument("--runs", default="outputs"); ap.add_argument("--episodes", default=None, help="vd 0,3,5 (mặc định: tất cả)")
ap.add_argument("--all-frames", action="store_true", help="Sim(3) trên khớp MỌI frame thay vì chỉ f0")
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ids = pd.read_parquet(a.sample, columns=["row_id"])["row_id"].str.split("_", expand=True)
ep, fr = ids[1].astype(int), ids[2].astype(int); first = fr[fr != 999999].groupby(ep[fr != 999999]).min()
sel = set(int(x) for x in a.episodes.split(",")) if a.episodes else None
for f in sorted(Path(a.new).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1]); d = dict(np.load(f))
    if sel is None or e in sel:
        o = np.load(Path(a.old) / f.name); r = Path(a.runs) / f"ep{e:02d}"; f0 = int(first[e])
        Jo, Jn = np.load(r / a.old_fit)["joints"], np.load(r / a.new_fit)["joints"]
        s, R, tau = umeyama(Jo.reshape(-1, 3), Jn.reshape(-1, 3)) if a.all_frames else umeyama(Jo[f0], Jn[f0])
        d["object_translation"] = (s * o["object_translation"] @ R.T + tau).astype(np.float32)
        d["object_rotation"] = np.einsum("ij,tjk->tik", R, o["object_rotation"]).astype(np.float32)
        d["object_scale"] = np.float32(s * float(o["object_scale"]))
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        print(f"ep {e:2d} f0 {f0:3d}: s {s:.3f}  xoay {ang:5.1f}°  dời {np.linalg.norm(tau):.2f} m")
        shutil.copy(Path(a.old) / (f.stem + "_object.glb"), out / (f.stem + "_object.glb"))
    else:
        shutil.copy(f.with_name(f.stem + "_object.glb"), out / (f.stem + "_object.glb"))
    np.savez(out / f.name, **d)
print("→", out)
