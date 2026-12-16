# M3 v9 — chuyển kết quả CARI4D chính thức (inference/refined.pth) sang khuôn fit/episode Track 1.
# Chạy TRONG container v2d_cari4d (có sam_3d_body + lib_mhr), cwd = /workspace/v2d_cari4d/lib/cari4d:
#   docker run --rm --gpus all -v <seq_out>:/d -v <weights>:/w -v <scripts>:/s -w /workspace/v2d_cari4d/lib/cari4d v2d_cari4d \
#       python /s/cari4d_export.py --seq /d --assets /w/cari4d/sam3d_body -o /d/cari4d_fit.npz
# Ghi: pose [T,136] (tịnh tiến [0:3] = mhr_trans lật Y/Z × 10, như v7), scales [68], shape [45] (trung vị theo thời gian),
#      joints [T,127,3] (mét, hệ camera, tính lại từ pose+scales/shape trung vị), object_R [T,3,3], object_t [T,3] (vật→camera),
#      obj_V/obj_F (mesh đã căn chỉnh của CARI4D), và sai số kiểm tra đỉnh (layer CARI4D vs mhr_model.pt từ tham số Track 1).
import argparse, sys, numpy as np, torch, trimesh
from pathlib import Path
sys.path.insert(0, "/workspace/v2d_cari4d/lib/cari4d")
from lib_mhr.mhr_layer import MHRLayer
from lib_mhr.schema import MHR_PARAM_DIMS
ap = argparse.ArgumentParser(); ap.add_argument("--seq", required=True); ap.add_argument("--assets", required=True); ap.add_argument("-o", required=True)
ap.add_argument("--block", default="pr"); ap.add_argument("--refined", default="inference/refined.pth")
a = ap.parse_args(); seq = Path(a.seq); dev = "cuda" if torch.cuda.is_available() else "cpu"
b = torch.load(seq / a.refined, map_location="cpu", weights_only=False); pr = b[a.block]; T = len(b["frames"])
layer = MHRLayer.from_mhr_assets(mhr_assets_root=a.assets, device=dev); be = layer.backend if hasattr(layer, "backend") else layer._backend
P, VC = [], []
with torch.no_grad():
    for s in range(0, T, 32):
        sl = slice(s, min(s + 32, T)); prm = {k: torch.as_tensor(np.asarray(pr[k][sl]), device=dev, dtype=torch.float32) for k in MHR_PARAM_DIMS}
        ctx = be._vertices_context(prm, detach_fixed=True); trans, body, shape, scale = be._mutable_vertices_inputs(prm, ctx)
        verts, mp = ctx.head.mhr_forward(global_trans=torch.zeros_like(trans), global_rot=ctx.global_rot, body_pose_params=body, hand_pose_params=ctx.hand,
                                         scale_params=scale, shape_params=shape, expr_params=ctx.face, return_model_params=True)
        P.append(mp.cpu().numpy()); VC.append((verts * ctx.flip + trans[:, None, :]).cpu().numpy())
P = np.concatenate(P); VC = np.concatenate(VC); trans = np.asarray(pr["mhr_trans"], np.float64)
native = trans.copy(); native[:, [1, 2]] *= -1
pose = P[:, :136].copy(); pose[:, 0:3] = native * 10
scales = np.median(P[:, 136:204], 0).astype(np.float32); shape = np.median(np.asarray(pr["mhr_shape"]), 0).astype(np.float32)
mhr = torch.jit.load(str(Path(a.assets) / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"), map_location=dev).float().eval()
flip = np.array([1, -1, -1]) / 100.0; J, V = [], []
with torch.no_grad():
    for s in range(0, T, 64):
        n = min(64, T - s); prm = torch.tensor(np.concatenate([pose[s:s + n], np.broadcast_to(scales, (n, 68))], 1), dtype=torch.float32, device=dev)
        v, sk = mhr(torch.tensor(shape, device=dev)[None].expand(n, -1), prm, torch.zeros(n, 72, device=dev), True)
        J.append(sk[..., :3].cpu().numpy() * flip); V.append(v.cpu().numpy() * flip)
V = np.concatenate(V); err = np.linalg.norm(V - VC, axis=-1)
pa = np.asarray(pr["pose_abs"], np.float64)
mesh = trimesh.load(str(seq / "export" / seq.name / "object_mesh" / "output_aligned.glb"), force="mesh", process=False)
np.savez(a.o, pose=pose.astype(np.float32), scales=scales, shape=shape, joints=np.concatenate(J).astype(np.float32),
         object_R=pa[:, :3, :3].astype(np.float32), object_t=pa[:, :3, 3].astype(np.float32),
         obj_V=np.asarray(mesh.vertices, np.float32), obj_F=np.asarray(mesh.faces, np.int32), verts_err_mean=err.mean(1))
print(f"{seq.name}: T {T}, sai số đỉnh layer↔Track1 trung bình {err.mean()*100:.2f} cm (max frame {err.mean(1).max()*100:.2f} cm); "
      f"mesh vật {len(mesh.faces)} mặt cỡ {np.round(np.ptp(mesh.vertices,0),3)}; tâm người z trung vị {np.median(VC.mean(1)[:,2]):.2f} m, vật z {np.median(pa[:,2,3]):.2f} m")
