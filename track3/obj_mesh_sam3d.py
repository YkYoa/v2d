#!/usr/bin/env python3
"""Track 3 — dựng mesh vật từ 1 frame video ego bằng SAM 3D Objects (docker v2d_sam3d), thang mét từ độ sâu stereo.
Dùng cho vật KHÔNG có mesh public (wooden_spoon) và cho phương án CD-O "tự dựng" (b).

  1. frame tham chiếu: mask SAM2 của vật lớn + ít bị tay che (--ref để chọn tay)
  2. point map: MoGe-2 (dày đặc) × thang = trung vị(độ sâu stereo / độ sâu MoGe) trên mask vật
  3. SAM 3D Objects → object.glb + transform.json (scale, xoay, dịch về camera)
  4. mesh mét: đỉnh × scale (giữ hướng chuẩn của SAM 3D), dời gốc về tâm hộp bao, giảm lưới, màu đỉnh
     → <out>/<vật>.ply + <vật>.glb; kiểm thang: so kích thước với điểm stereo trong mask
  python obj_mesh_sam3d.py --ep-dir outputs/track3/eval_ep35 --label 1 --name wooden_spoon --out outputs/track3/meshes/wooden_spoon
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phone_demo")); sys.path.insert(0, str(HERE.parent / "demo_track1"))
from ego_calib import StereoDepth  # noqa: E402
from fp_prep import DATA  # noqa: E402

WEIGHTS = "/home/hoangpham/v2d/weights"


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True); ap.add_argument("--label", type=int, required=True, help="nhãn SAM2 của vật (chỉ số + 1)")
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ref", type=int, default=-1)
    ap.add_argument("--faces", type=int, default=20000); ap.add_argument("--search", type=int, default=0, help="số frame đầu để tìm frame tham chiếu (0 = cả clip)")
    ap.add_argument("--align-fp", default=None, help="thư mục poses FP của vật trên mesh scan → xuất thêm <tên>_scanframe.glb (hệ vật scan)")
    a = ap.parse_args()
    ep = Path(a.ep_dir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); wk = out / "sam3d_in"; wk.mkdir(exist_ok=True)
    frames = sorted((ep / "frames").glob("*.jpg")); n = len(frames)
    sd = StereoDepth(DATA / "meta/camera_calibration.json"); K = sd.Ka; W, H = sd.a_size
    # ---- frame tham chiếu: nhiều pixel vật nhất, trừ vùng tay (bao lồi MediaPipe nở 15 px), vật không chạm mép ảnh
    hd = np.load(ep / "hands2d.npz"); uvh = hd["uv"]
    best = (-1, 0)
    rng = range(n if a.search <= 0 else min(n, a.search))
    for i in (rng if a.ref < 0 else [a.ref]):
        m = cv2.imread(str(ep / "sam2" / f"{i:06d}.png"), 0) == a.label
        if m.sum() < 200:
            continue
        hm = np.zeros((H, W), np.uint8)
        for s in range(uvh.shape[1]):
            if np.isfinite(uvh[i, s]).all():
                cv2.fillConvexPoly(hm, cv2.convexHull(uvh[i, s].astype(np.int32)), 1)
        hm = cv2.dilate(hm, np.ones((15, 15), np.uint8)).astype(bool)
        ys, xs = np.nonzero(m); edge = xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4
        score = (m & ~hm).sum() - 2 * (m & hm).sum() - (5000 if edge else 0)
        if score > best[1] or best[0] < 0:
            best = (i, score)
    ref = best[0]; log(f"frame tham chiếu {ref} (điểm {best[1]})")
    img = cv2.imread(str(frames[ref])); mask = cv2.imread(str(ep / "sam2" / f"{ref:06d}.png"), 0) == a.label
    # ---- MoGe → point map, thang theo stereo
    import torch
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to("cuda").eval()
    t = torch.tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
    with torch.no_grad():
        o = model.infer(t)
    pts = o["points"].float().cpu().numpy(); Kn = o["intrinsics"].float().cpu().numpy(); del model; torch.cuda.empty_cache()
    D = np.load(ep / "depth" / f"{ref:06d}.npz")["d"].astype(np.float32) / 1000.0
    er = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (D > 0) & np.isfinite(pts[..., 2])
    s = float(np.median(D[er] / pts[..., 2][er])) if er.sum() > 50 else 1.0
    pts = (pts * s).astype(np.float32); pts[~np.isfinite(pts)] = np.nan
    log(f"thang MoGe → stereo: {s:.3f} ({int(er.sum())} pixel)")
    cv2.imwrite(str(wk / "image.png"), img); cv2.imwrite(str(wk / "mask.png"), mask.astype(np.uint8) * 255); np.save(wk / "points.npy", pts)
    json.dump({"fx": float(Kn[0, 0] * W), "fy": float(Kn[1, 1] * H), "cx": float(Kn[0, 2] * W), "cy": float(Kn[1, 2] * H), "width": W, "height": H},
              open(wk / "intrinsics.json", "w"), indent=1)
    (wk / "ref.txt").write_text(str(ref))
    # ---- SAM 3D Objects
    so = (out / "sam3d").resolve(); so.mkdir(exist_ok=True)
    import os
    cmd = ["docker", "run", "--rm", "--runtime=nvidia", "--gpus", "all", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-e", "TORCH_HOME=/data/weights_dir/sam3d/torch_home", "-e", "HF_HOME=/data/weights_dir/sam3d/hf_home", "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
           "-v", f"{wk.resolve()}:/data/image_path", "-v", f"{WEIGHTS}:/data/weights_dir", "-v", f"{so}:/data/mesh_path", "-v", "/home/hoangpham/v2d/tmp_docker:/tmp", "v2d_sam3d",
           "python", "-m", "v2d.sam3d.lib.image_to_mesh", "--image_path", "/data/image_path/image.png", "--mask_path", "/data/image_path/mask.png",
           "--weights_dir", "/data/weights_dir/sam3d", "--pointmap_path", "/data/image_path/points.npy", "--pointmap_intrinsics_path", "/data/image_path/intrinsics.json",
           "--mesh_path", "/data/mesh_path/object.glb", "--transform_path", "/data/mesh_path/transform.json", "--intrinsics_path", "/data/mesh_path/intrinsics_out.json",
           "--seed", "0", "--use_vertex_color"]
    if not (so / "object.glb").exists():
        with open(out / "sam3d_log.txt", "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        log(f"SAM 3D Objects rc={rc}")
    # ---- mesh mét
    import fast_simplification
    import trimesh
    from scipy.spatial import cKDTree
    T = json.load(open(so / "transform.json")); sc = np.array(T["scale"], float)
    m = trimesh.load(str(so / "object.glb"), force="mesh")
    try:
        col = m.visual.to_color().vertex_colors
    except Exception:
        col = getattr(m.visual, "vertex_colors", None)
    V = np.asarray(m.vertices, float) * sc; F = np.asarray(m.faces); V0 = V.copy()
    V = V - (V.max(0) + V.min(0)) / 2
    red = max(0.0, 1.0 - a.faces / len(F))
    V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=red) if red > 0 else (V, F)
    mm = trimesh.Trimesh(V2, F2, process=False)
    if col is not None and len(col) == len(V0):
        mm.visual.vertex_colors = col[cKDTree(V).query(V2)[1]]
    mm.export(str(out / f"{a.name}.ply")); mm.export(str(out / f"{a.name}.glb"))
    # ---- (tuỳ chọn) đặt mesh tự dựng vào HỆ VẬT của mesh scan (để dùng chung quỹ đạo FP-trên-scan): transform.json = vật → camera
    #      (OpenCV, X = R·(s·v) + t); pose FP của scan ở frame tham chiếu = T(cam ← scan) ⇒ v_scan = R_csᵀ (R (V + c) + t − t_cs)
    aligned = None
    if a.align_fp:
        pf = Path(a.align_fp) / f"{ref:06d}.json"
        if pf.exists():
            from scipy.spatial.transform import Rotation as Rot
            q = T["rotation"]; Rs = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); ts = np.array(T["translation"], float)
            jp = json.load(open(pf)); qp = jp["rotation"]; Rcs = Rot.from_quat([qp[1], qp[2], qp[3], qp[0]]).as_matrix(); tcs = np.array(jp["translation"], float)
            c = (V0.max(0) + V0.min(0)) / 2
            Vs = ((V2 + c) @ Rs.T + ts - tcs) @ Rcs
            ma = trimesh.Trimesh(Vs, F2, process=False); ma.visual = mm.visual; ma.export(str(out / f"{a.name}_scanframe.glb")); aligned = str(out / f"{a.name}_scanframe.glb")
            log(f"mesh trong hệ vật scan → {aligned}")
    # ---- kiểm thang: kích thước mesh vs điểm stereo trong mask (hệ camera, PCA)
    q = np.stack([(np.nonzero(er)[1] - K[0, 2]) / K[0, 0] * D[er], (np.nonzero(er)[0] - K[1, 2]) / K[1, 1] * D[er], D[er]], -1)
    def pca_ext(X):
        X = X - np.median(X, 0); _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False); Y = X @ Vt.T
        return np.percentile(Y, 98, 0) - np.percentile(Y, 2, 0)
    ext_m = np.sort(V2.max(0) - V2.min(0))[::-1]; ext_s = np.sort(pca_ext(q))[::-1] if len(q) > 50 else None
    rep = {"name": a.name, "episode_dir": str(ep), "ref_frame": ref, "moge_scale": s, "sam3d_scale": float(sc[0]), "faces": int(len(F2)),
           "aligned_scanframe": aligned, "extent_mesh_cm": np.round(ext_m * 100, 1).tolist(), "extent_stereo_visible_cm": np.round(ext_s * 100, 1).tolist() if ext_s is not None else None}
    json.dump(rep, open(out / "report.json", "w"), indent=1); log(json.dumps(rep))


if __name__ == "__main__":
    main()
