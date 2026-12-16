#!/usr/bin/env python3
"""Chẩn đoán pose FoundationPose của 1 vật: viền mask SAM2 (xanh lá) + hình chiếu mesh tại pose FP (đỏ) [+ pose mocap (vàng)],
ghép lưới các frame chọn → ảnh jpg.
  python fp_overlay.py --ep-dir outputs/track3/ep21 --object water_pitcher --label 2 --frames 0 30 60 90 120 150 [--episode 21] -o /tmp/x.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp_prep import DATA, mesh_file, raster_sil  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True); ap.add_argument("--object", required=True); ap.add_argument("--label", type=int, required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True); ap.add_argument("--episode", type=int, default=None); ap.add_argument("-o", required=True)
    ap.add_argument("--from-recon", action="store_true", help="vẽ pose đã hậu xử lý trong recon.npz (tím) thay vì pose FP thô (đỏ)")
    a = ap.parse_args()
    import trimesh
    import fast_simplification
    ep = Path(a.ep_dir); m = trimesh.load(str(mesh_file(a.object)), force="mesh", process=True); m.merge_vertices(merge_tex=True, merge_norm=True)
    V, F = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces), target_count=1500)
    K = json.load(open(ep / "fp" / a.object / "intrinsics.json")); fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
    gt = None
    if a.episode is not None and (ep / "recon.npz").exists():
        import pyarrow.parquet as pq
        rows = pq.read_table(DATA / f"data/chunk-000/episode_{a.episode:06d}.parquet").column("observation.objects").to_pylist()
        names = [o["name"] for o in rows[0]]; k = names.index(a.object); r = np.load(ep / "recon.npz")
        gt = (np.array([rw[k]["pose"] for rw in rows]), np.transpose(r["cam_R_wc"], (0, 2, 1)), r["cam_t_wc"])

    def draw(img, Tc, col):
        Vc = V @ Tc[:3, :3].T + Tc[:3, 3]
        if (Vc[:, 2] <= 0.02).any():
            return
        uv = np.stack([fx * Vc[:, 0] / Vc[:, 2] + cx, fy * Vc[:, 1] / Vc[:, 2] + cy], -1).round().astype(np.int32)
        sil = raster_sil(uv, F, img.shape[:2]).astype(np.uint8)
        cs, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cs, -1, col, 2)
    tiles = []
    for i in a.frames:
        img = cv2.imread(str(ep / "frames" / f"{i:06d}.jpg")); lab = cv2.imread(str(ep / "sam2" / f"{i:06d}.png"), 0)
        cs, _ = cv2.findContours((lab == a.label).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cs, -1, (0, 255, 0), 2)
        f = ep / "fp" / a.object / "poses" / f"{i:06d}.json"
        if a.from_recon:                                                       # pose ĐÃ hậu xử lý (recon.npz, thế giới → camera)
            r_ = np.load(ep / "recon.npz"); k_ = [str(x) for x in r_["objects"]].index(a.object)
            Rw = Rot.from_quat(r_["obj_wxyz_all"][i, k_], scalar_first=True).as_matrix(); tw = r_["obj_pos_all"][i, k_]
            Rcw = r_["cam_R_wc"][i].T; Tc = np.eye(4); Tc[:3, :3] = Rcw @ Rw; Tc[:3, 3] = Rcw @ (tw - r_["cam_t_wc"][i])
            draw(img, Tc, (255, 0, 255))
        elif f.exists():
            j = json.load(open(f)); q = j["rotation"]; Tc = np.eye(4); Tc[:3, :3] = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); Tc[:3, 3] = j["translation"]
            draw(img, Tc, (0, 0, 255))
        if gt is not None:
            G, Rcw, twc = gt; Tg = np.eye(4); Rm = Rot.from_quat(G[i, 3:], scalar_first=True).as_matrix()
            Tg[:3, :3] = Rcw[i] @ Rm; Tg[:3, 3] = Rcw[i] @ (G[i, :3] - twc[i]); draw(img, Tg, (0, 220, 255))
        cv2.putText(img, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (480, 360)))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows_ = [np.hstack(tiles[r:r + 3]) for r in range(0, len(tiles), 3)]; cv2.imwrite(a.o, np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 80]); print("→", a.o)


if __name__ == "__main__":
    main()
