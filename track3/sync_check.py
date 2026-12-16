#!/usr/bin/env python3
"""Track 3 — kiểm tra lệch thời gian giữa pose mocap (parquet) và video ego.
Với mỗi độ lệch L (frame): đặt mesh tại pose mocap của frame i+L, đưa về hệ camera frame i (camera VO đã giải trong recon.npz),
đo ICP tới điểm stereo trong mask SAM2 của vật. Chỉ chấm các frame vật đang di chuyển (lúc vật nằm yên thì lệch thời gian không lộ).
  python sync_check.py --episode 41 --recon outputs/track3/ep41 [--max-lag 30]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ego_recon import DATA, backproject, load_depth, mesh_file, raster_sil  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, required=True); ap.add_argument("--recon", required=True)
    ap.add_argument("--max-lag", type=int, default=30); ap.add_argument("--speed", type=float, default=0.05, help="m/s: ngưỡng 'đang di chuyển'")
    a = ap.parse_args()
    out = Path(a.recon); r = np.load(out / "recon.npz"); n = len(r["obj_pos"]); fps = float(r["fps"])
    tab = pq.read_table(DATA / f"data/chunk-000/episode_{a.episode:06d}.parquet")
    print("cột parquet:", tab.column_names)
    for c in ("timestamp", "frame_index"):
        if c in tab.column_names:
            v = np.asarray(tab.column(c).to_pylist(), float); print(f"{c}: {len(v)} dòng, đầu {v[:3]}, cuối {v[-1]:.3f}, bước trung vị {np.median(np.diff(v)):.4f}")
    cap = cv2.VideoCapture(str(DATA / f"videos/chunk-000/observation.images.ego_cam_a/episode_{a.episode:06d}.mp4"))
    print(f"video cam_a: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frame @ {cap.get(cv2.CAP_PROP_FPS):.3f} fps; parquet {tab.num_rows} dòng; recon {n}")
    rows = tab.column("observation.objects").to_pylist(); names = [o["name"] for o in rows[0]]; ko = names.index(str(r["object_name"]))
    P = np.array([[o["pose"] for o in rw] for rw in rows], float)[:, ko]; T = len(P)

    import trimesh
    mesh = trimesh.load(mesh_file(names[ko]), force="mesh", process=False)
    model = np.asarray(trimesh.sample.sample_surface(mesh, 4000, seed=0)[0])
    Rcw = np.transpose(r["cam_R_wc"], (0, 2, 1)); tcw = -np.einsum("tij,tj->ti", Rcw, r["cam_t_wc"])
    fx, fy, cx, cy = r["intrinsics"]; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    spd = np.r_[0, np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1) * fps]
    use = [i for i in range(a.max_lag, min(n, T) - a.max_lag) if spd[i] > a.speed]
    print(f"frame vật di chuyển (> {a.speed} m/s): {len(use)}")
    rng = np.random.default_rng(0); obs = {}
    for i in use:
        lab = cv2.imread(str(out / "sam2" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        m = cv2.erode((lab == ko + 1).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        q = backproject(load_depth(out, i), K, m)
        if len(q) > 300:
            obs[i] = q[rng.choice(len(q), min(2000, len(q)), replace=False)]
    res = []
    for L in range(-a.max_lag, a.max_lag + 1):
        e = []
        for i, q in obs.items():
            R = Rot.from_quat(P[i + L, 3:7], scalar_first=True).as_matrix()
            mc = (model @ R.T + P[i + L, :3]) @ Rcw[i].T + tcw[i]
            d, _ = cKDTree(mc).query(q); e.append(np.median(d))
        res.append((L, float(np.median(e)) * 1000))
    # 2D: IoU hình chiếu mesh (pose mocap i+L, camera i) với mask SAM2 của ảnh MÀU frame i → lộ lệch giữa ảnh màu và mocap/stereo
    sm = trimesh.load(out / f"{names[ko]}_sim.obj", force="mesh", process=False); sV, sF = np.asarray(sm.vertices), np.asarray(sm.faces)
    masks = {i: cv2.imread(str(out / "sam2" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) == ko + 1 for i in obs}
    Hh, Ww = next(iter(masks.values())).shape; ious = {}
    for L in range(-a.max_lag, a.max_lag + 1, 1 if a.max_lag <= 12 else 2):
        v = []
        for i in obs:
            R = Rot.from_quat(P[i + L, 3:7], scalar_first=True).as_matrix(); Vc = (sV @ R.T + P[i + L, :3]) @ Rcw[i].T + tcw[i]
            if (Vc[:, 2] <= 0.02).any():
                continue
            uv = np.stack([fx * Vc[:, 0] / Vc[:, 2] + cx, fy * Vc[:, 1] / Vc[:, 2] + cy], -1).round().astype(np.int32)
            sil = raster_sil(uv, sF, (Hh, Ww)); m = masks[i]
            v.append((sil & m).sum() / max((sil | m).sum(), 1))
        ious[L] = float(np.median(v))
    bi = max(ious, key=ious.get)
    best = min(res, key=lambda x: x[1])
    for L, e in res:
        if L % 3 == 0 or L == best[0] or L == bi:
            s = f"  IoU 2D {ious[L]:.3f}" if L in ious else ""
            print(f"lệch {L:+3d} frame ({L / fps * 1000:+6.0f} ms): ICP trung vị {e:6.1f} mm{s}" + ("  ← ICP tốt nhất" if L == best[0] else "") + ("  ← IoU tốt nhất" if L == bi else ""))
    print(f"BEST_LAG ICP {best[0]} frame ({best[1]:.1f} mm, lệch 0: {dict(res)[0]:.1f} mm) | IoU 2D {bi} frame ({ious[bi]:.3f}, lệch 0: {ious[0]:.3f})")


if __name__ == "__main__":
    main()
