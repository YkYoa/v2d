#!/usr/bin/env python3
"""Video kiểm tra 4 ô cho Track 3 (recon.npz của ego_recon.py): src cam (mesh vật tại pose MOCAP + tay dựng, chiếu bằng camera
đã giải từng frame, đè lên cam_a) + world top / side / front. Nếu mesh vật trên ô src cam trùng vật thật → vị trí camera đúng.
  python viz_ego4.py --recon outputs/track3/ep41 [--faces 600]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone_demo"))
from viz_recon4 import COL, hand_prims, label, render, shade  # noqa: E402,F401


def mesh_prims(V, F, col):
    out = []
    for f in F:
        q = V[f]; n = np.cross(q[1] - q[0], q[2] - q[0]); ln = np.linalg.norm(n)
        if ln > 1e-12:
            out.append(("poly", q, col, n / ln))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--cell", type=int, default=540); ap.add_argument("--span", type=float, default=0.8)
    ap.add_argument("--faces", type=int, default=600)
    a = ap.parse_args()
    run = Path(a.recon); r = np.load(run / "recon.npz")
    import trimesh
    import fast_simplification
    # mọi vật (khoá nhiều vật nếu có), vật chính màu xanh lá, vật khác màu tím
    if "obj_pos_all" in r.files:
        paths = [str(p) for p in r["mesh_paths_all"]]; PA = r["obj_pos_all"]; QA = r["obj_wxyz_all"]; main = int(r["main_index"])
    else:
        paths = [str(r["mesh_path"])]; PA = r["obj_pos"][:, None]; QA = r["obj_wxyz"][:, None]; main = 0
    objs = []
    for k, pth in enumerate(paths):
        m = trimesh.load(pth, force="mesh", process=True); m.merge_vertices(merge_tex=True, merge_norm=True)
        V0, F = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces), target_count=a.faces)
        objs.append((V0, F, Rot.from_quat(QA[:, k], scalar_first=True).as_matrix(), PA[:, k], COL["object"] if k == main else COL["support"]))
    frames = sorted((run / "frames").glob("*.jpg")); T = len(r["obj_pos"]); frames = frames[:T]
    fx, fy, cx, cy = r["intrinsics"]; Rwc, twc = r["cam_R_wc"], r["cam_t_wc"]
    kp = {s: r[f"kp_{s}"] for s in ("right", "left")}
    C = a.cell; ppm = C / a.span; center = r["obj_pos"][0].copy(); center[2] = float(r["table_z"]) + 0.12
    views = {"world top": (np.array([1, 0, 0.]), np.array([0, 1, 0.]), np.array([0, 0, -1.])),
             "world side": (np.array([0, 1, 0.]), np.array([0, 0, 1.]), np.array([-1, 0, 0.])),
             "world front": (np.array([1, 0, 0.]), np.array([0, 0, 1.]), np.array([0, 1, 0.]))}
    # hướng "front" = nhìn từ phía camera frame đầu (người làm) về phía vật
    fwd = r["obj_pos"][0, :2] - twc[0, :2]; fwd /= np.linalg.norm(fwd) + 1e-9
    f3 = np.r_[fwd, 0]; right = np.cross(f3, [0, 0, 1.0])
    views["world front"] = (right, np.array([0, 0, 1.]), f3)
    views["world top"] = (right, f3, np.array([0, 0, -1.]))
    views["world side"] = (f3, np.array([0, 0, 1.]), -right)

    def ortho(hx, vy):
        def f(P):
            d = P - center; return np.stack([C / 2 + ppm * (d @ hx), C / 2 - ppm * (d @ vy)], -1), True
        return f

    out_path = Path(a.out) if a.out else run / "viz4.mp4"
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(r["fps"]), (2 * C, 2 * C))
    for i in range(T):
        prims = []
        for V0, F, Rq, pq_, col in objs:
            prims += mesh_prims(V0 @ Rq[i].T + pq_[i], F, col)
        for s in ("right", "left"):
            if np.isfinite(kp[s][i]).all():
                prims += hand_prims(kp[s][i], COL[s])
        Rcw = Rwc[i].T; tcw = -Rcw @ twc[i]

        def cam_project(P):
            pc = P @ Rcw.T + tcw
            if (pc[:, 2] <= 0.02).any():
                return None, False
            return np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], -1), True
        cam_project.f = fx
        img = cv2.imread(str(frames[i])); h, w = img.shape[:2]
        src = render(prims, cam_project, lambda P: np.linalg.norm(P - twc[i], axis=-1), img, None, alpha=0.6)
        sc = C / max(h, w); src = cv2.resize(src, (int(w * sc), int(h * sc)))
        cell0 = np.zeros((C, C, 3), np.uint8); y0 = (C - src.shape[0]) // 2; cell0[y0:y0 + src.shape[0], :src.shape[1]] = src
        label(cell0, "src cam"); cells = [cell0]
        for name, (hx, vy, look) in views.items():
            bg = np.full((C, C, 3), 205, np.uint8)
            if name != "world top":
                ty = int(C / 2 - ppm * (float(r["table_z"]) - center[2])); cv2.line(bg, (0, ty), (C, ty), (170, 170, 170), 1)
            cell = render(prims, ortho(hx, vy), lambda P, look=look: P @ look, bg, ppm); label(cell, name); cells.append(cell)
        cv2.putText(cells[0], f"{i}", (C - 60, C - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])]))
    vw.release(); print("→", out_path, T, "frame")


if __name__ == "__main__":
    main()
