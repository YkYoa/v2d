#!/usr/bin/env python3
"""Track 3 — đầu vào FoundationPose (module v2d_foundation_pose của NVIDIA) cho từng vật của 1 episode, từ thư mục ego_recon.py
(frames/ cam_a khử méo 0.5×, depth/*.npz mm từ stereo, sam2/*.png nhãn = chỉ số vật + 1). KHÔNG dùng mocap.

Ghi <ep>/fp/<vật>/: video.mp4, depth/%06d.png (DepthImage NVIDIA: 65535/(z+1)), masks/%06d.png, intrinsics.json,
mesh_fp.ply (mesh scan đã gộp đỉnh + giảm lưới, màu đỉnh từ texture), reference_frame.txt (frame mask lớn nhất trong 60 frame đầu).
Chạy bằng venv host của NVIDIA (có v2d.common):
  /home/hoangpham/v2d/v2dhost/.venv/bin/python track3/fp_prep.py --ep-dir outputs/track3/ep11 --objects blue_cup beige_cup
  /home/hoangpham/v2d/m3/.venv/bin/python track3/fp_prep.py --ep-dir outputs/track3/ep11 --objects blue_cup beige_cup --mesh-only [--faces 20000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ego_calib import StereoDepth  # noqa: E402

DATA = Path("/home/hoangpham/v2d/data/v2d_challenge/track_3/public")


def raster_sil(uv, F, shape):
    """Hình chiếu đặc của mesh: tô TỪNG tam giác (cv2.fillPoly với nhiều đa giác chồng nhau tô chẵn-lẻ → mesh kín bị thủng)."""
    sil = np.zeros(shape, np.uint8)
    for tri in uv[F]:
        cv2.fillConvexPoly(sil, tri, 1)
    return sil.astype(bool)


OWN_MESH = Path("/home/hoangpham/v2d/outputs/track3/meshes")      # mesh tự dựng (vd wooden_spoon không có trong dữ liệu public)


def mesh_file(nm):
    """mesh/<vật>/<vật>.glb | <vật>_visual.glb (public); nếu không có: outputs/track3/meshes/<vật>/<vật>.{glb,ply,obj}."""
    d = DATA / "mesh" / nm
    for f in (d / f"{nm}.glb", d / f"{nm}_visual.glb", *[OWN_MESH / nm / f"{nm}.{e}" for e in ("glb", "ply", "obj")]):
        if f.exists():
            return f
    g = sorted(d.glob("*.glb")) if d.exists() else []
    if g:
        return g[0]
    raise FileNotFoundError(f"không có mesh cho '{nm}' (public hoặc {OWN_MESH / nm})")


def make_mesh(nm, out, faces):
    import fast_simplification
    import trimesh
    from scipy.spatial import cKDTree
    m = trimesh.load(str(mesh_file(nm)), force="mesh", process=False)
    try:
        col = m.visual.to_color().vertex_colors if hasattr(m.visual, "to_color") else getattr(m.visual, "vertex_colors", None)
    except Exception:
        col = getattr(m.visual, "vertex_colors", None)
    V0 = np.asarray(m.vertices, float)
    mm = trimesh.Trimesh(m.vertices, m.faces, process=True); mm.merge_vertices(merge_tex=True, merge_norm=True)   # glb texture tách đỉnh theo UV
    V2, F2 = (fast_simplification.simplify(np.asarray(mm.vertices, np.float32), np.asarray(mm.faces), target_count=faces)
              if len(mm.faces) > faces else (np.asarray(mm.vertices, np.float32), np.asarray(mm.faces)))   # mesh đã nhỏ (thìa tự dựng)
    s = trimesh.Trimesh(V2, F2, process=False)
    if col is not None and len(col) == len(V0):
        s.visual.vertex_colors = col[cKDTree(V0).query(V2)[1]]
    s.export(str(out)); return len(F2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True); ap.add_argument("--objects", nargs="+", required=True, help="tên vật theo đúng thứ tự nhãn SAM2 (1, 2, …)")
    ap.add_argument("--faces", type=int, default=20000); ap.add_argument("--fps", type=float, default=20.25)
    ap.add_argument("--ref-window", type=int, default=15, help="tìm frame tham chiếu FP trong N frame đầu")
    ap.add_argument("--mesh-only", action="store_true", help="chỉ làm mesh_fp.ply (chạy bằng venv có fast_simplification, vd m3/.venv)")
    a = ap.parse_args()
    ep = Path(a.ep_dir); frames = sorted((ep / "frames").glob("*.jpg")); n = len(frames)
    if a.mesh_only:
        for nm in a.objects:
            (ep / "fp" / nm).mkdir(parents=True, exist_ok=True)
            print(f"{nm}: mesh {make_mesh(nm, ep / 'fp' / nm / 'mesh_fp.ply', a.faces)} mặt", flush=True)
        return
    from v2d.common.datatypes import CameraIntrinsics
    sd = StereoDepth(DATA / "meta/camera_calibration.json"); K = sd.Ka; W, H = sd.a_size
    for k, nm in enumerate(a.objects):
        out = ep / "fp" / nm; (out / "depth").mkdir(parents=True, exist_ok=True); (out / "masks").mkdir(exist_ok=True)
        CameraIntrinsics(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]), width=W, height=H).save(str(out / "intrinsics.json"))
        vw = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H)); npx = []
        for i, f in enumerate(frames):
            vw.write(cv2.imread(str(f)))
            if k == 0 or not (ep / "fp" / a.objects[0] / "depth" / f"{i:06d}.png").exists():
                z = np.load(ep / "depth" / f"{i:06d}.npz")["d"].astype(np.float32) / 1000.0
                zc = cv2.morphologyEx(z, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); z = np.where(z > 0, z, zc)
                cv2.imwrite(str(out / "depth" / f"{i:06d}.png"), (65535.0 / (z + 1.0)).clip(0, 65535).astype(np.uint16))
            else:                                                             # độ sâu giống nhau cho mọi vật → chép
                (out / "depth" / f"{i:06d}.png").write_bytes((ep / "fp" / a.objects[0] / "depth" / f"{i:06d}.png").read_bytes())
            lab = cv2.imread(str(ep / "sam2" / f"{f.stem}.png"), 0); m = (lab == k + 1).astype(np.uint8)
            cv2.imwrite(str(out / "masks" / f"{i:06d}.png"), m * 255); npx.append(int(m.sum()))
        vw.release()
        # frame tham chiếu: đầu clip (cảnh còn tĩnh, vật chưa bị cầm), mask ≥ 80 % mask lớn nhất trong cửa sổ — đăng ký sai ở frame
        # vật đang bay (bình tưới ep21) làm sai cả pose ban đầu, mà Kaggle căn thế giới theo pose ban đầu
        npx = np.array(npx); w_ = npx[: max(1, min(a.ref_window, n))]; ref = int(np.flatnonzero(w_ >= 0.8 * w_.max())[0]) if w_.max() > 0 else int(np.argmax(npx))
        (out / "reference_frame.txt").write_text(str(ref))
        print(f"{nm}: {n} frame {W}x{H}, pixel mask trung vị {int(np.median(npx))}, frame tham chiếu {ref} → {out}", flush=True)


if __name__ == "__main__":
    main()
