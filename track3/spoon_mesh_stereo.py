#!/usr/bin/env python3
"""Track 3 — mesh vật DẸT nằm trên bàn (wooden_spoon) chỉ từ độ sâu stereo, CPU (không SAM 3D: SAM 3D cần ~16 GB VRAM, mà phải chừa
≥ 9.5 GB cho đồng đội trên card 24 GB). Frame tham chiếu: vật nằm yên trên bàn, không bị tay che (frame đầu clip).
  1. mặt bàn cục bộ: RANSAC trên điểm stereo quanh vật (ngoài mask vật + tay)
  2. dấu chân: mỗi pixel mask → tia ∩ mặt phẳng cao ½ độ dày → ô lưới 2 mm (hệ mặt bàn: u theo trục dài vật, z = pháp tuyến)
  3. độ cao mặt trên: điểm stereo trong mask, trung bình theo ô, lấp ô trống, làm mượt, kẹp [0.5, 3] cm
  4. mesh kín: mặt trên (độ cao) + đáy phẳng (z = 0) + vách theo biên ô → làm mượt Laplace → gốc ở tâm hộp bao
  python spoon_mesh_stereo.py --ep-dir outputs/track3/eval_ep35 --label 1 --name wooden_spoon --out outputs/track3/meshes/wooden_spoon
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ego_calib import StereoDepth  # noqa: E402
from fp_prep import DATA  # noqa: E402


def fit_plane(P, iters=500, thr=0.006, seed=0):
    rng = np.random.default_rng(seed); best = (0, None)
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n); inl = np.abs((P - s[0]) @ n) < thr
        if inl.sum() > best[0]:
            best = (inl.sum(), inl)
    inl = best[1]; c = P[inl].mean(0); _, _, Vt = np.linalg.svd(P[inl] - c); n = Vt[2]
    return n if n[1] < 0 else -n, c, float(inl.mean())                          # hệ camera OpenCV: "lên" có y âm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True); ap.add_argument("--label", type=int, required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--ref", type=int, default=-1); ap.add_argument("--search", type=int, default=15)
    ap.add_argument("--cell", type=float, default=0.002); ap.add_argument("--frames", type=int, default=5, help="số frame liền nhau (vật nằm yên) để trung bình độ sâu")
    a = ap.parse_args()
    ep = Path(a.ep_dir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sd = StereoDepth(DATA / "meta/camera_calibration.json"); K = sd.Ka; W, H = sd.a_size
    hd = np.load(ep / "hands2d.npz"); uvh = hd["uv"]; n = len(list((ep / "frames").glob("*.jpg")))

    def hand_mask(i):
        hm = np.zeros((H, W), np.uint8)
        for s in range(uvh.shape[1]):
            if np.isfinite(uvh[i, s]).all():
                cv2.fillConvexPoly(hm, cv2.convexHull(uvh[i, s].astype(np.int32)), 1)
        return cv2.dilate(hm, np.ones((31, 31), np.uint8)).astype(bool)
    # ---- frame tham chiếu: mask lớn, không chạm tay, không chạm mép
    best = (-1, -1e9)
    for i in (range(min(n, a.search)) if a.ref < 0 else [a.ref]):
        m = cv2.imread(str(ep / "sam2" / f"{i:06d}.png"), 0) == a.label
        if m.sum() < 200:
            continue
        ys, xs = np.nonzero(m); edge = xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4
        sc = m.sum() - 3 * (m & hand_mask(i)).sum() - (1e5 if edge else 0)
        if sc > best[1]:
            best = (i, sc)
    ref = best[0]; mask = cv2.imread(str(ep / "sam2" / f"{ref:06d}.png"), 0) == a.label
    # độ sâu trung bình vài frame liền nhau (giảm nhiễu stereo) — chỉ dùng frame mà mask gần như trùng (vật chưa động)
    Ds = []
    for i in range(ref, min(n, ref + a.frames)):
        mi = cv2.imread(str(ep / "sam2" / f"{i:06d}.png"), 0) == a.label
        if (mi & mask).sum() / max((mi | mask).sum(), 1) > 0.9:
            Ds.append(np.load(ep / "depth" / f"{i:06d}.npz")["d"].astype(np.float32) / 1000.0)
    Dst = np.stack(Ds); Dst[Dst <= 0] = np.nan; D = np.nanmedian(Dst, 0); D = np.nan_to_num(D, nan=0.0)
    print(f"frame tham chiếu {ref}, {len(Ds)} frame độ sâu, mask {int(mask.sum())} px", flush=True)

    def back(msk):
        v, u = np.nonzero(msk & (D > 0)); z = D[v, u]
        return np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    # ---- mặt bàn cục bộ quanh vật
    ys, xs = np.nonzero(mask); pad = 60
    roi = np.zeros((H, W), bool); roi[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad] = True
    bgm = roi & ~cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~hand_mask(ref)
    labs = cv2.imread(str(ep / "sam2" / f"{ref:06d}.png"), 0); bgm &= labs == 0
    nrm, c0, inl = fit_plane(back(bgm))
    # hệ mặt bàn: z = nrm, u = trục dài của điểm vật chiếu lên mặt bàn
    Pm = back(cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    hgt = (Pm - c0) @ nrm
    pr = Pm - np.outer(hgt, nrm); X0 = pr - pr.mean(0); _, _, Vt = np.linalg.svd(X0, full_matrices=False)
    ex = Vt[0] - (Vt[0] @ nrm) * nrm; ex /= np.linalg.norm(ex); ey = np.cross(nrm, ex); org = pr.mean(0)
    h_med = float(np.clip(np.median(hgt[(hgt > 0.002) & (hgt < 0.05)]) if ((hgt > 0.002) & (hgt < 0.05)).any() else 0.012, 0.006, 0.03))
    # ---- dấu chân: tia pixel mask ∩ mặt phẳng cao h_med/2
    v, u = np.nonzero(mask); rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    plane_pt = c0 + nrm * (h_med / 2); tt = ((plane_pt @ nrm) / (rays @ nrm)); Xr = rays * tt[:, None]
    uv2 = np.stack([(Xr - org) @ ex, (Xr - org) @ ey], -1)
    lo = uv2.min(0) - 3 * a.cell; nu, nv = (np.ceil((uv2.max(0) + 3 * a.cell - lo) / a.cell)).astype(int)
    cells = np.zeros((nv, nu), np.uint8); ij = ((uv2 - lo) / a.cell).astype(int); cells[ij[:, 1], ij[:, 0]] = 1
    cells = cv2.morphologyEx(cells, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(cells, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); big = max(cs, key=cv2.contourArea)
    cells = np.zeros_like(cells); cv2.drawContours(cells, [big], -1, 1, -1); inside = cells.astype(bool)
    # ---- độ cao mặt trên theo ô
    pu = np.stack([(pr - org) @ ex, (pr - org) @ ey], -1); pij = ((pu - lo) / a.cell).astype(int)
    ok = (pij[:, 0] >= 0) & (pij[:, 0] < nu) & (pij[:, 1] >= 0) & (pij[:, 1] < nv) & (hgt > 0.002) & (hgt < 0.05)
    hs = np.zeros((nv, nu)); hc = np.zeros((nv, nu)); np.add.at(hs, (pij[ok, 1], pij[ok, 0]), hgt[ok]); np.add.at(hc, (pij[ok, 1], pij[ok, 0]), 1)
    hm_ = np.where(hc > 0, hs / np.maximum(hc, 1), np.nan)
    have = np.isfinite(hm_) & inside
    if have.sum() > 20:
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        idx = distance_transform_edt(~have, return_distances=False, return_indices=True); hf = hm_[idx[0], idx[1]]
        hf = gaussian_filter(hf, 3.0)
    else:
        hf = np.full((nv, nu), h_med)
    hf = np.clip(hf, 0.005, 0.03)
    # ---- mesh kín trên lưới đỉnh (nv+1) × (nu+1)
    node_top = -np.ones((nv + 1, nu + 1), int); node_bot = -np.ones((nv + 1, nu + 1), int); V = []
    hpad = np.pad(hf, 1, mode="edge")
    def nid(arr, r, c, top):
        if arr[r, c] < 0:
            x, y = lo[0] + c * a.cell, lo[1] + r * a.cell
            z = float(hpad[r:r + 2, c:c + 2].mean()) if top else 0.0
            arr[r, c] = len(V); V.append((x, y, z))
        return arr[r, c]
    Fs = []
    for r in range(nv):
        for c in range(nu):
            if not inside[r, c]:
                continue
            a0, a1, a2, a3 = (nid(node_top, r, c, 1), nid(node_top, r, c + 1, 1), nid(node_top, r + 1, c + 1, 1), nid(node_top, r + 1, c, 1))
            b0, b1, b2, b3 = (nid(node_bot, r, c, 0), nid(node_bot, r, c + 1, 0), nid(node_bot, r + 1, c + 1, 0), nid(node_bot, r + 1, c, 0))
            Fs += [(a0, a1, a2), (a0, a2, a3), (b0, b2, b1), (b0, b3, b2)]
            for (dr, dc), (t0, t1, q0, q1) in (((-1, 0), (a0, a1, b0, b1)), ((0, 1), (a1, a2, b1, b2)), ((1, 0), (a2, a3, b2, b3)), ((0, -1), (a3, a0, b3, b0))):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < nv and 0 <= cc < nu and inside[rr, cc]):
                    Fs += [(t1, t0, q0), (t1, q0, q1)]
    import trimesh
    V = np.array(V); Vw = org + np.outer(V[:, 0], ex) + np.outer(V[:, 1], ey) + np.outer(V[:, 2], nrm)   # hệ camera frame tham chiếu
    m = trimesh.Trimesh(V, np.array(Fs), process=True)
    trimesh.repair.fix_normals(m); trimesh.smoothing.filter_taubin(m, iterations=10)
    if m.volume < 0:
        m.invert()
    cen = (m.vertices.max(0) + m.vertices.min(0)) / 2; m.vertices -= cen
    m.visual.vertex_colors = np.tile(np.array([205, 160, 110, 255], np.uint8), (len(m.vertices), 1))   # màu gỗ (FP cần màu)
    m.export(str(out / f"{a.name}.ply")); m.export(str(out / f"{a.name}.glb"))
    # pose của mesh trong camera frame tham chiếu (kiểm tra / khởi tạo)
    Rbc = np.stack([ex, ey, nrm], 1); tbc = org + Rbc @ cen
    ext = np.round((m.vertices.max(0) - m.vertices.min(0)) * 100, 1).tolist()
    rep = {"name": a.name, "episode_dir": str(ep), "ref_frame": ref, "depth_frames": len(Ds), "plane_inlier": round(inl, 3), "thickness_median_cm": round(h_med * 100, 2),
           "extent_cm": ext, "faces": int(len(m.faces)), "watertight": bool(m.is_watertight), "volume_cm3": round(float(m.volume) * 1e6, 1),
           "T_cam_obj_ref": np.r_[np.c_[Rbc, tbc], [[0, 0, 0, 1]]].tolist()}
    json.dump(rep, open(out / "report.json", "w"), indent=1); print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
