#!/usr/bin/env python3
"""M3 v7 — Thân người bằng SAM 3D Body (Meta, "SAM License"; quyền truy cập HF: facebook/sam-3d-body-dinov3).

Model xuất thẳng tham số MHR — đúng định dạng Track 1 — nên thay được cả bước NLF → fit MHR.
Mỗi frame: prompt = box + mask người từ SAM2 (nhãn 1), intrinsics = K của MoGe (như cách NVIDIA gọi trong v2d_sam3d_body).
Ghi `<run>/<out>` cùng khuôn với mhr_fit_v4.npz để dùng lại pack/variant_transport:
  pose [T,136]   = mhr_model_params[:, :136], tịnh tiến [0:3] = pred_cam_t (bỏ lật Y/Z) × 10   (giống export_mhr_outputs của NVIDIA)
  scales [68], shape [45] = trung vị theo thời gian (submission chỉ có 1 bộ / episode)
  joints [T,127,3] = khớp MHR (mét, hệ camera) tính lại bằng mhr_model.pt từ pose + scales/shape trung vị
  raw_*          = đầu ra gốc từng frame để kiểm
Chạy trong env riêng (`/home/hoangpham/v2d/sam3db/.venv`), PYTHONPATH trỏ tới lib của module v2d_sam3d_body:
  MOMENTUM_ENABLED=0 PYTHONPATH=.../v2d_sam3d_body/lib python sam3d_body_run.py --run outputs/ep03 \
      --weights checkpoints/sam3d_body --mhr checkpoints/mhr/mhr_model.pt -o mhr_fit_s3d.npz
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--mhr", required=True)
    ap.add_argument("--inference", default="body", choices=["body", "full"]); ap.add_argument("-o", "--out", default="mhr_fit_s3d.npz")
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N frame đầu (thử nhanh)")
    a = ap.parse_args()
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    run = Path(a.run); frames = sorted((run / "frames").glob("*.jpg")); T = len(frames) if not a.limit else min(a.limit, len(frames))
    c = np.load(run / "clouds.npz"); fx, fy, cx, cy = (float(v) for v in c["intrinsics"]); w, h = (int(v) for v in c["size"])
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
    wd = Path(a.weights)
    model, cfg = load_sam_3d_body(checkpoint_path=str(wd / "model.ckpt"), device="cuda", mhr_path=str(wd / "assets" / "mhr_model.pt"))
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    keys = ("mhr_model_params", "shape_params", "scale_params", "pred_cam_t", "focal_length", "pred_keypoints_2d", "pred_vertices")
    rec = {k: [] for k in keys}; ok = np.zeros(T, bool); prev_box = None; t0 = time.time()
    for i in range(T):
        img = cv2.cvtColor(cv2.imread(str(frames[i])), cv2.COLOR_BGR2RGB)
        lab = cv2.imread(str(run / "sam2" / f"{frames[i].stem}.png"), 0)
        mask = None; box = prev_box
        if lab is not None:
            lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.nonzero(lab == 1)
            if len(xs) > 200:
                box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
                mask = ((lab == 1).astype(np.uint8) * 255)[..., None]
        if box is None:
            box = np.array([0, 0, img.shape[1], img.shape[0]], np.float32)
        prev_box = box
        with torch.inference_mode():
            outs = est.process_one_image(img=img, bboxes=box[None], masks=None if mask is None else mask[None],
                                         cam_int=torch.from_numpy(K)[None], inference_type=a.inference)
        if not outs:
            for k in keys:
                rec[k].append(None)
            continue
        o = outs[0]; ok[i] = True
        for k in keys:
            v = o[k]; rec[k].append(v.detach().float().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, np.float32))
        if i % 100 == 0:
            print(f"frame {i}/{T}  {(time.time() - t0) / (i + 1) * 1000:.0f} ms/frame", flush=True)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        raise SystemExit("SAM 3D Body không trả kết quả nào")
    fill = lambda k: np.stack([rec[k][i] if ok[i] else rec[k][idx[np.argmin(np.abs(idx - i))]] for i in range(T)])
    P = fill("mhr_model_params"); cam_t = fill("pred_cam_t"); shp = fill("shape_params")
    native = cam_t.copy(); native[:, [1, 2]] *= -1
    pose = P[:, :136].copy(); pose[:, 0:3] = native * 10
    scales = np.median(P[:, 136:204], 0).astype(np.float32) if P.shape[1] >= 204 else np.median(fill("scale_params"), 0).astype(np.float32)
    shape = np.median(shp, 0).astype(np.float32)
    mhr = torch.jit.load(a.mhr, map_location="cuda").float().eval(); flip = np.array([1, -1, -1]) / 100.0; J = []
    with torch.no_grad():
        for s in range(0, T, 64):
            n = min(64, T - s)
            prm = torch.tensor(np.concatenate([pose[s:s + n], np.broadcast_to(scales, (n, 68))], 1), dtype=torch.float32, device="cuda")
            _, sk = mhr(torch.tensor(shape, device="cuda")[None].expand(n, -1), prm, torch.zeros(n, 72, device="cuda"), True)
            J.append(sk[..., :3].cpu().numpy() * flip)
    J = np.concatenate(J).astype(np.float32)
    # kiểm: khớp tính lại vs đỉnh SAM3D (cùng hệ camera) — lệch tâm thân cho biết quy ước tịnh tiến có đúng không
    Vs = fill("pred_vertices") + cam_t[:, None]
    dc = np.linalg.norm(Vs.mean(1) - J.mean(1), axis=1)
    rep = {"frames": T, "ok_frames": int(ok.sum()), "ms_per_frame": (time.time() - t0) / T * 1000,
           "params_dim": int(P.shape[1]), "focal_median": float(np.median(fill("focal_length"))), "fx_moge": fx,
           "center_gap_cm_median": float(np.median(dc) * 100), "pelvis_z_median": float(np.median(J[:, 1, 2])),
           "shape_std": float(shp.std(0).mean()), "vram_peak_mb": torch.cuda.max_memory_allocated() / 1e6}
    np.savez(run / a.out, pose=pose.astype(np.float32), scales=scales, shape=shape, joints=J, intrinsics=c["intrinsics"],
             report=json.dumps(rep), raw_params=P.astype(np.float32), raw_cam_t=cam_t.astype(np.float32), ok=ok)
    print("report:", json.dumps(rep))


if __name__ == "__main__":
    main()
