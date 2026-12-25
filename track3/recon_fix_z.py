#!/usr/bin/env python3
"""Track 3 — sửa độ cao trong recon.npz (episode chấm) → recon_fixz.npz cạnh file gốc:
  (1) cảnh LƠ LỬNG (mặt bàn ước lượng sai, vd ep14: mọi vật + tay cao hơn bàn ~59 cm): nếu ở frame 0 đáy mesh của MỌI vật cao hơn bàn
      > --float-thr, hạ CẢ cảnh (vật, tay, camera, hộp đỡ) xuống bằng khe hở nhỏ nhất → vật thấp nhất nằm đúng trên bàn.
  (2) vật CẮM vào bàn (thìa ep36 −9 cm): mỗi frame, nhấc vật lên đúng phần đáy mesh lọt dưới bàn (chỉ nhấc, không hạ).
Đáy mesh = đỉnh thấp nhất của mesh đã xoay theo pose. Chẩn đoán trước/sau: track3/recon_diag.py.
  m3/.venv/bin/python track3/recon_fix_z.py 14 36 37 ...
"""
import argparse

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot


def verts(path, cache={}):
    if path not in cache:
        v = np.asarray(trimesh.load(str(path), force="mesh").vertices)
        cache[path] = v[np.random.default_rng(0).choice(len(v), min(5000, len(v)), replace=False)]
    return cache[path]


def low_z(path, pos, wxyz):
    R = Rot.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
    return np.einsum("tij,nj->tni", R, verts(path))[..., 2].min(1) + pos[:, 2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("eps", nargs="+")
    ap.add_argument("--float-thr", type=float, default=0.05, help="m: mọi vật cao hơn bàn hơn mức này ở frame 0 → cảnh lơ lửng")
    ap.add_argument("--src", default="recon.npz"); ap.add_argument("--dst", default="recon_fixz.npz")
    a = ap.parse_args()
    for e in a.eps:
        src = f"outputs/track3/eval_ep{e}/{a.src}"; r = dict(np.load(src, allow_pickle=True)); tz = float(r["table_z"])
        P = r["obj_pos_all"].astype(float).copy(); Q = r["obj_wxyz_all"]; paths = r["mesh_paths_all"]
        gap0 = [low_z(paths[k], P[:1, k], Q[:1, k])[0] - tz for k in range(P.shape[1])]
        msg = []
        if min(gap0) > a.float_thr:                                              # (1) hạ cả cảnh
            dz = min(gap0); P[..., 2] -= dz
            for k in ("kp_right", "kp_left"):
                r[k] = r[k].astype(float).copy(); r[k][..., 2] -= dz
            r["cam_t_wc"] = r["cam_t_wc"].astype(float).copy(); r["cam_t_wc"][:, 2] -= dz
            if len(r["support_boxes"]):
                r["support_boxes"] = r["support_boxes"].astype(float).copy(); r["support_boxes"][:, 5] -= dz
            msg.append(f"hạ cảnh {dz * 100:.1f} cm")
        # (2) nhấc phần cắm vào bàn — bàn sim = ĐĨA tâm c0 bán kính rad (cùng công thức retarget_multi.py); chỉ đỉnh nằm trên đĩa mới tính
        c0 = P[0, :, :2].mean(0)
        rad = max(0.10, max(float(np.linalg.norm(P[0, k, :2] - c0)) + float(np.linalg.norm(verts(paths[k]), axis=1).max()) for k in range(P.shape[1])))
        for k in range(P.shape[1]):
            R = Rot.from_quat(Q[:, k][:, [1, 2, 3, 0]]).as_matrix(); W = np.einsum("tij,nj->tni", R, verts(paths[k])) + P[:, k, None]
            on = np.linalg.norm(W[..., :2] - c0, axis=-1) < rad
            pen = np.maximum(0.0, tz - np.where(on, W[..., 2], np.inf).min(1))
            if pen.max() > 0.002:
                P[:, k, 2] += pen; msg.append(f"{r['objects'][k]} nhấc tối đa {pen.max() * 100:.1f} cm ({(pen > 0.002).mean() * 100:.0f}% frame)")
        r["obj_pos_all"] = P; r["obj_pos"] = P[:, int(r["main_index"])]
        np.savez(src.replace(a.src, a.dst), **r)
        print(f"ep{e}: " + ("; ".join(msg) or "không đổi"), flush=True)


if __name__ == "__main__":
    main()
