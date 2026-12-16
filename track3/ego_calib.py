"""Track 3 — calibration camera ego (OAK) + độ sâu stereo theo mét, chiếu về camera màu cam_a.

meta/camera_calibration.json (OAK factory calibration):
  ego_cam_a  2028×1520 màu, hfov 108°, có `extrinsics_to_stereo_left` = T(cam_a → cam_b)   (cam_b = "stereo left" của thiết bị)
  ego_cam_b / ego_cam_c 1280×800 mono, hfov 127°; cam_c có `extrinsics_to_stereo_left` = T(cam_c → cam_b)
  stereo_pairs[ego]: left = cam_c, right = cam_b (thiết bị xoay 180° nên đảo trái/phải), baseline 75 mm, kèm R chỉnh song song.
  Méo ống kính: mô hình rational 14 hệ số của OpenCV.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Cam:
    K: np.ndarray
    D: np.ndarray
    size: tuple[int, int]          # (W, H)


def load_calib(path: str | Path):
    c = json.load(open(path)); cams = {}
    for name in ("ego_cam_a", "ego_cam_b", "ego_cam_c"):
        v = c["cameras"][name]
        cams[name] = Cam(np.array(v["intrinsic_matrix"], float), np.array(v["distortion_coefficients"], float), tuple(v["resolution"]))
    T_a_to_b = np.array(c["cameras"]["ego_cam_a"]["extrinsics_to_stereo_left"], float)
    T_c_to_b = np.array(c["cameras"]["ego_cam_c"]["extrinsics_to_stereo_left"], float)
    T_b_to_c = np.linalg.inv(T_c_to_b)
    return cams, T_a_to_b, T_c_to_b, T_b_to_c


class StereoDepth:
    """SGBM trên cặp (trái = cam_c, phải = cam_b) đã chỉnh song song → điểm 3D trong hệ cam_c → chiếu về cam_a (đã khử méo)."""

    def __init__(self, calib_path, num_disp=192, block=5, a_scale=0.5):
        self.cams, T_a_b, T_c_b, T_b_c = load_calib(calib_path)
        cl, cr = self.cams["ego_cam_c"], self.cams["ego_cam_b"]
        R, t = T_c_b[:3, :3], T_c_b[:3, 3]                                  # điểm hệ c → hệ b (trái → phải)
        self.R1, self.R2, self.P1, self.P2, self.Q, _, _ = cv2.stereoRectify(cl.K, cl.D.reshape(1, -1), cr.K, cr.D.reshape(1, -1), cl.size, R.copy(), t.reshape(3, 1).copy(), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.m1 = cv2.initUndistortRectifyMap(cl.K, cl.D, self.R1, self.P1, cl.size, cv2.CV_32FC1)
        self.m2 = cv2.initUndistortRectifyMap(cr.K, cr.D, self.R2, self.P2, cr.size, cv2.CV_32FC1)
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block, P1=8 * block * block, P2=32 * block * block,
                                          disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.T_c_to_a = np.linalg.inv(T_a_b) @ T_c_b                         # hệ c → hệ a
        ca = self.cams["ego_cam_a"]; W, H = ca.size
        self.a_size = (int(W * a_scale), int(H * a_scale))
        # cam_a khử méo, giữ nguyên tiêu cự (thu nhỏ a_scale) → ma trận Ka dùng cho MediaPipe/MoGe/chiếu điểm
        self.Ka = ca.K.copy(); self.Ka[:2] *= a_scale
        self.ma = cv2.initUndistortRectifyMap(ca.K, ca.D, None, self.Ka, self.a_size, cv2.CV_32FC1)

    def undistort_a(self, img_a):
        return cv2.remap(img_a, *self.ma, cv2.INTER_LINEAR)

    def points_c(self, img_c, img_b):
        """→ (điểm 3D [N,3] trong hệ cam_c gốc (chưa xoay chỉnh), ảnh disparity)."""
        g = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        L = cv2.remap(g(img_c), *self.m1, cv2.INTER_LINEAR); Rr = cv2.remap(g(img_b), *self.m2, cv2.INTER_LINEAR)
        disp = self.sgbm.compute(L, Rr).astype(np.float32) / 16.0
        xyz = cv2.reprojectImageTo3D(disp, self.Q)                           # hệ cam_c đã chỉnh song song
        ok = (disp > 1.0) & np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0.1) & (xyz[..., 2] < 4.0)
        p = xyz[ok] @ self.R1                                                # bỏ xoay chỉnh: R1 đưa hệ c gốc → hệ chỉnh, nên p_gốc = R1ᵀ p
        return p, disp, L

    def depth_a(self, img_c, img_b):
        """Ảnh độ sâu (m) của cam_a đã khử méo (z-buffer từ điểm stereo), 0 = không có."""
        p, disp, L = self.points_c(img_c, img_b)
        q = p @ self.T_c_to_a[:3, :3].T + self.T_c_to_a[:3, 3]
        q = q[q[:, 2] > 0.1]
        u = self.Ka[0, 0] * q[:, 0] / q[:, 2] + self.Ka[0, 2]; v = self.Ka[1, 1] * q[:, 1] / q[:, 2] + self.Ka[1, 2]
        W, H = self.a_size; ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        m = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        D = np.full((H, W), np.inf, np.float32)
        np.minimum.at(D, (vi[m], ui[m]), q[m, 2].astype(np.float32))
        D[~np.isfinite(D)] = 0
        return D, disp, L
