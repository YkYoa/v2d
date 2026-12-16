# "Mesh autoscaling" cho mesh SAM 3D Objects (README CARI4D: phải tự làm trước khi đưa mesh vào CARI4D).
# Hình chiếu chỉ ràng buộc tỉ lệ kích thước/độ sâu → lấy độ sâu thật của vật từ point map trong mask đã co viền
# (bỏ pixel rìa lẫn depth nền — lỗi hay gặp ở vật mảnh/nhỏ), so với độ sâu mặt trước của mesh đặt theo transform.json,
# rồi co/giãn mesh theo k = z_pointmap / z_mesh (giữ nguyên hình chiếu). Ghi <dir>/mesh_fp_as.ply nếu --write.
#   python mesh_autoscale.py --dirs outputs/ep19/fp,outputs/ep16/fp [--write --min-dev 0.1]
import argparse, json, cv2, numpy as np, trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation
ap = argparse.ArgumentParser(); ap.add_argument("--dirs", required=True); ap.add_argument("--write", action="store_true"); ap.add_argument("--min-dev", type=float, default=0.1)
a = ap.parse_args()
for d in map(Path, a.dirs.split(",")):
    try:
        T = json.load(open(d / "sam3d" / "transform.json")); q = T["rotation"]; R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        V = np.asarray(trimesh.load(str(d / "sam3d" / "object.glb"), force="mesh").vertices, float) * np.array(T["scale"], float)
        X = V @ R.T + np.array(T["translation"], float)
        P = np.load(d / "sam3d_in" / "points.npy"); M = cv2.imread(str(d / "sam3d_in" / "mask.png"), 0) > 127
        Me = cv2.erode(M.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        z = P[..., 2][Me & np.isfinite(P[..., 2])]; src = "co viền"
        if len(z) < 30: z = P[..., 2][M & np.isfinite(P[..., 2])]; z = z[z <= np.percentile(z, 40)]; src = "40% gần nhất"
        K = json.load(open(d / "intrinsics.json")); fx, fy, cx, cy = (K.get(k, K.get(k.upper())) for k in ("fx", "fy", "cx", "cy")) if "fx" in K or "FX" in K else (K["K"][0][0], K["K"][1][1], K["K"][0][2], K["K"][1][2])
        u = np.round(X[:, 0] / X[:, 2] * fx + cx).astype(int); v = np.round(X[:, 1] / X[:, 2] * fy + cy).astype(int)
        ok = (u >= 0) & (v >= 0) & (u < M.shape[1]) & (v < M.shape[0]); inm = np.zeros(len(X), bool); inm[ok] = M[v[ok], u[ok]]
        zm = np.percentile(X[inm, 2], 20) if inm.sum() > 20 else np.percentile(X[:, 2], 20)
        k = float(np.median(z) / zm); ext = np.ptp(V, 0)
        msg = f"{d.parent.name}: mask {M.sum()} px ({src}, {len(z)} điểm), z point map {np.median(z):.2f} m, z mesh {zm:.2f} m, %đỉnh rơi vào mask {inm.mean()*100:.0f}% → k {k:.2f}; cỡ {np.round(ext,2)} → {np.round(ext*k,2)} m"
        if a.write and abs(k - 1) > a.min_dev and (d / "mesh_fp.ply").exists():
            m = trimesh.load(str(d / "mesh_fp.ply"), process=False); m.apply_scale(k); m.export(str(d / "mesh_fp_as.ply")); msg += " [ghi mesh_fp_as.ply]"
        print(msg)
    except Exception as ex:
        print(f"{d.parent.name}: lỗi {ex}")
