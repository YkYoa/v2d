#!/usr/bin/env python3
"""Kiểm tra nội bộ (không GT): hình chiếu mesh vật (pose + scale của episode, intrinsics của fit) so với mask SAM2 (nhãn 2), mỗi --every frame.
In theo episode: IoU trung vị, tỉ lệ kích thước sqrt(diện tích chiếu / diện tích mask) trung vị (> 1: vật to/gần quá; < 1: nhỏ/xa quá),
độ lệch tâm 2D trung vị (px). Ý "mesh scale check" của EgoInfinity.
  python diag_silhouette.py --src outputs/var_v9s [--episodes 0,2]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--runs", default="outputs"); ap.add_argument("--fit", default="mhr_fit_s3d_sm9.npz")
ap.add_argument("--episodes", default=None); ap.add_argument("--every", type=int, default=10); ap.add_argument("--faces", type=int, default=3000)
a = ap.parse_args()
sel = set(int(x) for x in a.episodes.split(",")) if a.episodes else None
print("ep | IoU | tỉ lệ kích thước (chiếu/mask) | lệch tâm px | số frame")
for f in sorted(Path(a.src).glob("episode_*.npz")):
    e = int(f.stem.split("_")[1])
    if sel is not None and e not in sel:
        continue
    d = np.load(f); t, R, s = d["object_translation"], d["object_rotation"], float(d["object_scale"])
    m = trimesh.load(str(f).replace(".npz", "_object.glb"), force="mesh", process=False)
    if len(m.faces) > a.faces:
        try:
            m = m.simplify_quadric_decimation(face_count=a.faces)
        except Exception:
            pass
    V, F = np.asarray(m.vertices) * s, np.asarray(m.faces)
    run = Path(a.runs) / f"ep{e:02d}"; fx, fy, cx, cy = np.load(run / a.fit)["intrinsics"]
    frames = sorted((run / "frames").glob("*.jpg")); W, H = cv2.imread(str(frames[0])).shape[1::-1]
    ious, ks, offs = [], [], []
    for i in range(0, min(len(t), len(frames)), a.every):
        lab = cv2.imread(str(run / "sam2" / f"{frames[i].stem}.png"), 0)
        if lab is None:
            continue
        if lab.shape != (H, W):
            lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
        mk = lab == 2
        if mk.sum() < 200:
            continue
        P = V @ R[i].T + t[i]
        if (P[:, 2] <= 0.05).any():
            continue
        uv = np.stack([fx * P[:, 0] / P[:, 2] + cx, fy * P[:, 1] / P[:, 2] + cy], -1)
        sil = np.zeros((H, W), np.uint8); cv2.fillPoly(sil, list(np.round(uv[F]).astype(np.int32)), 1); sil = sil.astype(bool)
        if sil.sum() < 50:
            continue
        hm = lab == 1                                                         # người che vật → bỏ vùng người khỏi so sánh
        valid = ~hm | mk
        ious.append(((sil & mk) & valid).sum() / max(((sil | mk) & valid).sum(), 1))
        ks.append(np.sqrt((sil & valid).sum() / mk.sum()))
        v1, u1 = np.nonzero(sil); v2, u2 = np.nonzero(mk); offs.append(np.hypot(u1.mean() - u2.mean(), v1.mean() - v2.mean()))
    if ious:
        print(f"{e:2d} | {np.median(ious):.2f} | {np.median(ks):.2f} [{np.percentile(ks, 25):.2f} {np.percentile(ks, 75):.2f}] | {np.median(offs):5.0f} | {len(ious)}")
    else:
        print(f"{e:2d} | - | - | - | 0")
