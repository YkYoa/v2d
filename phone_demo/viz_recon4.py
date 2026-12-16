#!/usr/bin/env python3
"""Video kiểm tra 4 ô cho kết quả perception (recon.npz của hands_object_from_video.py):
  src cam  — tay + vật dựng 3D, tô khối đặc, chiếu đè lên video gốc (đúng camera đã ước lượng)
  world top / world side / world front — cùng dữ liệu 3D nhìn từ trên xuống, bên cạnh, phía trước (chiếu trực giao)
Overlay 2D không lộ lỗi chiều sâu (tay lật / xuyên hộp vẫn trùng khít trên ảnh); 3 ô thế giới thì lộ.

Không dùng MANO: bàn tay = khối trụ theo 20 xương MediaPipe + lòng bàn tay tô đặc. Chỉ cần numpy + OpenCV.
  python viz_recon4.py --recon outputs/phone_demo/clip2v_recon [--out viz4.mp4] [--cell 540] [--span 0.7]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
PALM = [0, 1, 5, 9, 13, 17]
COL = {"right": (40, 200, 245), "left": (235, 175, 90), "object": (90, 220, 90), "support": (200, 90, 200)}   # BGR: phải vàng, trái xanh
CORN = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2.0
FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
LIGHT = np.array([0.3, -0.5, 0.8]); LIGHT /= np.linalg.norm(LIGHT)


def shade(col, n):
    k = 0.55 + 0.45 * abs(float(n @ LIGHT))
    return tuple(int(c * k) for c in col)


def box_prims(size, R, t, col):
    """6 mặt hộp → [(độ sâu chưa tính, điểm 3D [4,3], màu, pháp tuyến)]."""
    V = (CORN * size) @ R.T + t; out = []
    for f in FACES:
        q = V[list(f)]; n = np.cross(q[1] - q[0], q[2] - q[0]); n /= np.linalg.norm(n) + 1e-12
        out.append(("poly", q, col, n))
    return out


def hand_prims(kp, col, r_finger=0.0085):
    out = []
    palm = kp[PALM]; n = np.cross(kp[5] - kp[0], kp[17] - kp[0]); n /= np.linalg.norm(n) + 1e-12
    out.append(("poly", palm, col, n))
    for a, b in BONES:
        out.append(("bone", kp[[a, b]], col, r_finger * (1.25 if a == 0 else 1.0)))
    return out


def render(prims, project, depth_of, img, ppm=None, alpha=1.0):
    """Painter: vẽ xa → gần. project(P[N,3]) → (uv[N,2], ok); depth_of(P) → độ sâu dọc tia nhìn. ppm: px/m (None = phối cảnh)."""
    layer = img.copy(); items = []
    for kind, P, col, extra in prims:
        uv, ok = project(P)
        if not ok:
            continue
        items.append((float(depth_of(P).mean()), kind, P, uv, col, extra))
    for _, kind, P, uv, col, extra in sorted(items, key=lambda x: -x[0]):
        if kind == "poly":
            c = shade(col, extra)
            cv2.fillPoly(layer, [uv.round().astype(np.int32)], c, cv2.LINE_AA)
            cv2.polylines(layer, [uv.round().astype(np.int32)], True, tuple(int(v * 0.6) for v in c), 1, cv2.LINE_AA)
        else:
            if ppm is None:                                                    # phối cảnh: bán kính theo độ sâu
                rad = max(2, int(round(extra * project.f / max(float(depth_of(P).mean()), 1e-3))))
            else:
                rad = max(2, int(round(extra * ppm)))
            c = shade(col, np.array([0, 0, 1.0]))
            p0, p1 = (tuple(int(v) for v in uv[0].round()), tuple(int(v) for v in uv[1].round()))
            cv2.line(layer, p0, p1, c, 2 * rad, cv2.LINE_AA)
            cv2.circle(layer, p1, rad, c, -1, cv2.LINE_AA); cv2.circle(layer, p0, rad, c, -1, cv2.LINE_AA)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0) if alpha < 1 else layer


def label(img, text):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(img, (4, 4), (12 + w, 12 + h), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 8 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True, help="thư mục *_recon (có recon.npz, frames/)")
    ap.add_argument("--out", default=None); ap.add_argument("--cell", type=int, default=540)
    ap.add_argument("--span", type=float, default=0.7, help="bề rộng cảnh trong các ô thế giới (m)")
    a = ap.parse_args()
    run = Path(a.recon); r = np.load(run / "recon.npz")                                   # chỉ mảng số, không cần pickle
    frames = sorted((run / "frames").glob("*.jpg")) or sorted((run / "frames").glob("*.png"))
    T = len(r["obj_pos"]); assert len(frames) >= T, (len(frames), T)
    fx, fy, cx, cy = r["intrinsics"]; Rwc = r["cam_to_world_R"]; k = float(r["metric_scale"])
    origin = r["origin"]; off = np.array([0, 0, float(r["cam_height"]) + float(r["table_z"])])
    size = np.asarray(r["box_size"], float); sup = r["support_boxes"] if "support_boxes" in r.files else np.zeros((0, 10))
    cam_w = off - origin                                                       # tâm camera trong hệ thế giới (gốc camera ↦ off − origin)
    Rq = Rot.from_quat(r["obj_wxyz"], scalar_first=True).as_matrix()
    kp = {s: r[f"kp_{s}"] for s in ("right", "left")}
    C = a.cell; ppm = C / a.span; center = r["obj_pos"][0].copy(); center[2] = float(r["table_z"]) + 0.08

    def cam_project(P):
        pc = ((P + origin) - off) @ Rwc / k
        if (pc[:, 2] <= 1e-4).any():
            return None, False
        return np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], -1), True
    cam_project.f = fx * k                                                     # px·m / độ sâu (m) cho bán kính khối trụ
    cam_depth = lambda P: np.linalg.norm(P - cam_w, axis=-1)

    # ô thế giới (trực giao): (trục ngang, trục dọc hướng lên, hướng nhìn từ người xem vào cảnh)
    views = {"world top": (np.array([1, 0, 0.]), np.array([0, 1, 0.]), np.array([0, 0, -1.])),
             "world side": (np.array([0, 1, 0.]), np.array([0, 0, 1.]), np.array([-1, 0, 0.])),
             "world front": (np.array([1, 0, 0.]), np.array([0, 0, 1.]), np.array([0, 1, 0.]))}

    def ortho(hx, vy):
        def f(P):
            d = P - center
            return np.stack([C / 2 + ppm * (d @ hx), C / 2 - ppm * (d @ vy)], -1), True
        return f

    out_path = Path(a.out) if a.out else run / "viz4.mp4"
    fps = float(r["fps"]); vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * C, 2 * C))
    for i in range(T):
        prims = box_prims(size, Rq[i], r["obj_pos"][i], COL["object"])
        for sb in sup:
            prims += box_prims(sb[:3], Rot.from_quat(sb[6:], scalar_first=True).as_matrix(), sb[3:6], COL["support"])
        for s in ("right", "left"):
            if np.isfinite(kp[s][i]).all():
                prims += hand_prims(kp[s][i], COL[s])
        img = cv2.imread(str(frames[i])); h, w = img.shape[:2]
        src = render(prims, cam_project, cam_depth, img, None, alpha=0.85)
        sc = C / max(h, w); src = cv2.resize(src, (int(w * sc), int(h * sc)))
        cell0 = np.zeros((C, C, 3), np.uint8); y0 = (C - src.shape[0]) // 2; x0 = (C - src.shape[1]) // 2
        cell0[y0:y0 + src.shape[0], x0:x0 + src.shape[1]] = src; label(cell0, "src cam")
        cells = [cell0]
        for name, (hx, vy, look) in views.items():
            bg = np.full((C, C, 3), 205, np.uint8)
            ty = int(C / 2 - ppm * (float(r["table_z"]) - center[2]))       # vạch mặt bàn ở ô side/front
            if name != "world top":
                cv2.line(bg, (0, ty), (C, ty), (170, 170, 170), 1)
            cell = render(prims, ortho(hx, vy), lambda P, look=look: P @ look, bg, ppm)
            label(cell, name); cells.append(cell)
        cv2.putText(cells[0], f"{i}", (C - 60, C - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])]))
    vw.release(); print("→", out_path, f"{T} frame @ {fps:.2f} fps")


if __name__ == "__main__":
    main()
