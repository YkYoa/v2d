#!/usr/bin/env python3
"""Video so sánh cho harness FORM-HOI Track 1: chiếu GT và dự đoán (sau đúng phép căn similarity frame 0 của metric) lên video
camera thật. Mỗi biến thể 1 khung, đặt cạnh nhau; chữ trên khung = CD-H/CD-O frame hiện tại và trung bình cả clip.
  xanh lá = GT người, xanh lơ = GT vật, cam = người dự đoán, hồng = vật dự đoán.
  python track1_submit/formhoi_video.py --run outputs/formhoi/ep100_moge --gt data/formhoi_t1/gt/episode_000100.json \
     --var "baseline:mhr_fit.npz:object_track.npz" --var "final:mhr_fit_s3d_sm9.npz:object_track_s3d_full.npz" -o compare.mp4
"""
import argparse, importlib.util, json
from pathlib import Path
import cv2, imageio_ffmpeg, numpy as np, torch, trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--gt", required=True)
ap.add_argument("--var", action="append", required=True, help="nhãn:file_fit:file_track[:file_glb] (file trong --run)")
ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); ap.add_argument("--kit", default="kit/v2d_submission_kit")
ap.add_argument("--stride", type=int, default=2); ap.add_argument("--width", type=int, default=640); ap.add_argument("-o", "--out", required=True)
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("cdo", Path(a.kit) / "metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
run, g = Path(a.run), json.load(open(a.gt)); seq = Path(g["seq_dir"])
mesh = lambda p: (lambda m: (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)))(trimesh.load(p, force="mesh"))

# GT (hệ c0) → hệ camera của video: nghịch đảo transform edex (cam→c0)
E = json.load(open(seq / "edex")); E = E[0] if isinstance(E, list) else E
Tc = np.eye(4); Tc[:3] = np.array(E["cameras"][g["cam_idx"]]["transform"]); Tc = np.linalg.inv(Tc)
fx, fy, cx, cy = g["K"]
gv = torch.load(seq / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False)["pred_vertices"].numpy().astype(np.float64)
P = np.load(seq / "poses.npy").astype(np.float64); gmv, gmf = mesh(seq / "object_mesh/output_aligned.glb")
rng = np.random.default_rng(0); hidx = np.sort(rng.choice(gv.shape[1], 1500, replace=False))
g_loc = M._sample_mesh_surface(gmv, gmf, 800, 0)
dev = "cuda" if torch.cuda.is_available() else "cpu"; model = torch.jit.load(a.model, map_location=dev).float().eval()

def body(fit, T):
    out = []
    with torch.no_grad():
        for s in range(0, T, 128):
            n = min(128, T - s)
            p = torch.tensor(np.concatenate([fit["pose"][s:s + n], np.broadcast_to(fit["scales"], (n, 68))], 1), dtype=torch.float32, device=dev)
            v, _ = model(torch.tensor(fit["shape"], dtype=torch.float32, device=dev)[None].expand(n, -1).contiguous(), p, torch.zeros(n, 72, device=dev), True)
            out.append(v.cpu().numpy() * np.array([1, -1, -1]) / 100.0)
    return np.concatenate(out).astype(np.float64)

V = []
for spec_ in a.var:
    lab, ff, tf, *gl = spec_.split(":"); fit = np.load(run / ff); trk = np.load(run / tf); pmv, pmf = mesh(run / (gl[0] if gl else "object.glb"))
    T = min(len(gv), len(P), len(fit["pose"]), len(trk["object_rotation"])); pv = body(fit, T)
    sim = M.fit_similarity_transform(pv[0], gv[0]); A = lambda X: M.apply_similarity_transform(X, sim)   # như metric: căn frame 0
    p_loc = M._sample_mesh_surface(pmv, pmf, 800, 0); s = float(trk["object_scale"])
    po = s * np.einsum("tij,pj->tpi", trk["object_rotation"][:T], p_loc) + trk["object_translation"][:T, None]
    V.append(dict(lab=lab, T=T, ph=A(pv[:, hidx]), po=A(po)))
T = min(v["T"] for v in V); fr = np.arange(0, T, a.stride)
go = np.einsum("tij,pj->tpi", P[:T, :3, :3], g_loc) + P[:T, None, :3, 3]; gh = gv[:T, hidx]
for v in V:   # CD từng frame (cùng hàm metric; ít điểm hơn bộ chấm nên số hơi khác formhoi_eval.json)
    v["cdh"] = M.symmetric_chamfer_distance(v["ph"][fr], gh[fr]) * 100; v["cdo"] = M.symmetric_chamfer_distance(v["po"][fr], go[fr]) * 100

def proj(X):   # X hệ c0 → pixel video gốc
    Xc = X @ Tc[:3, :3].T + Tc[:3, 3]; ok = Xc[:, 2] > 0.05
    return np.stack([fx * Xc[ok, 0] / Xc[ok, 2] + cx, fy * Xc[ok, 1] / Xc[ok, 2] + cy], 1)

def dots(img, uv, col, sc, r=1):
    uv = (uv * sc).astype(int); h, w = img.shape[:2]; m = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    for u, y in uv[m]:
        cv2.circle(img, (int(u), int(y)), r, col, -1, cv2.LINE_AA)

cap = cv2.VideoCapture(str(seq / "videos" / f"{g['camera']}_stereo_camera_left.mp4")); W0 = int(cap.get(3)); sc = a.width / W0
wr = imageio_ffmpeg.write_frames(a.out, (a.width * len(V), int(cap.get(4) * sc) + 0), fps=30 / a.stride, codec="libx264", pix_fmt_out="yuv420p", quality=7)
wr.send(None); fi = 0
for k, f in enumerate(fr):
    while fi <= f:
        ok, img = cap.read(); fi += 1
    if not ok:
        break
    base = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); panes = []
    for v in V:
        im = (base * 0.6).astype(np.uint8)
        dots(im, proj(gh[f][::2]), (80, 220, 80), sc); dots(im, proj(go[f]), (255, 220, 0), sc)
        dots(im, proj(v["ph"][f][::2]), (0, 140, 255), sc); dots(im, proj(v["po"][f]), (200, 60, 255), sc, 2)
        cv2.rectangle(im, (0, 0), (im.shape[1], 46), (0, 0, 0), -1)
        cv2.putText(im, f"{v['lab']}   frame {f}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(im, f"CD-H {v['cdh'][k]:5.1f}  CD-O {v['cdo'][k]:5.1f} cm   (mean {v['cdh'].mean():.1f} / {v['cdo'].mean():.1f})",
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        panes.append(im)
    fr_img = np.concatenate(panes, 1)
    cv2.putText(fr_img, "GT nguoi=xanh la  GT vat=xanh lo  pred nguoi=cam  pred vat=hong", (8, fr_img.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    wr.send(np.ascontiguousarray(fr_img[..., ::-1]))
wr.close(); print("→", a.out, {v["lab"]: [round(float(v["cdh"].mean()), 1), round(float(v["cdo"].mean()), 1)] for v in V})
