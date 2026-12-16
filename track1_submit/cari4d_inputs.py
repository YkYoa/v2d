# Chuẩn bị đầu vào cho pipeline CARI4D chính thức (v2d.cari4d.docker.run_inference) từ một run của mình:
#   <out>/<seq>.0.color.mp4, <out>/masks/0 (người = nhãn 1 của sam2/), <out>/masks/1 (vật = fp/masks nếu có, không thì nhãn 2),
#   <out>/object.glb (mesh SAM 3D Objects đã ở đơn vị mét: fp/mesh_fp.ply).
#   python cari4d_inputs.py --run outputs/ep16
import argparse, shutil, cv2, numpy as np, trimesh
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("-o", default=None)
ap.add_argument("--mesh", default=None, help="mesh khác (mặc định fp/mesh_fp.ply), vd vật v6 khi chưa có SAM 3D"); ap.add_argument("--mesh-scale", type=float, default=1.0)
a = ap.parse_args(); run = Path(a.run); seq = run.name; out = Path(a.o or run / "cari4d_in")
(out / "masks" / "0").mkdir(parents=True, exist_ok=True); (out / "masks" / "1").mkdir(parents=True, exist_ok=True)
frames = sorted((run / "frames").glob("*.jpg")); fp = run / "fp"
shutil.copy(fp / "video.mp4", out / f"{seq}.0.color.mp4")
cap = cv2.VideoCapture(str(out / f"{seq}.0.color.mp4")); nv = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
assert nv == len(frames), (nv, len(frames))
nobj = 0; areas = np.array([(cv2.imread(str(fp / 'masks' / f'{i:06d}.png'), 0) > 0).sum() if (fp / 'masks' / f'{i:06d}.png').exists() else 0 for i in range(len(frames))])
nz = np.flatnonzero(areas > 0); nfill = 0   # frame mask rỗng → lấy mask frame gần nhất có vật (FP trong CARI4D lỗi 'centroid infinity' nếu rỗng)
for i, f in enumerate(frames):
    lab = cv2.imread(str(run / "sam2" / f"{f.stem}.png"), cv2.IMREAD_GRAYSCALE)
    om = cv2.imread(str(fp / "masks" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) if (fp / "masks" / f"{i:06d}.png").exists() else None
    if om is None: om = (lab == 2).astype(np.uint8) * 255
    else: nobj += 1
    if (om > 0).sum() == 0 and len(nz): om = cv2.imread(str(fp / 'masks' / f'{nz[np.argmin(np.abs(nz - i))]:06d}.png'), 0); nfill += 1
    cv2.imwrite(str(out / "masks" / "0" / f"{i:06d}.png"), ((lab == 1) & (om == 0)).astype(np.uint8) * 255)
    cv2.imwrite(str(out / "masks" / "1" / f"{i:06d}.png"), (om > 0).astype(np.uint8) * 255)
m = trimesh.load(str(a.mesh or fp / "mesh_fp.ply"), force="mesh", process=False); m.apply_scale(a.mesh_scale); m.export(str(out / "object.glb"))
print(f"{seq}: {len(frames)} frame, mask vật từ fp/masks {nobj}/{len(frames)} (lấp {nfill} frame rỗng), mesh {len(m.faces)} mặt, cỡ {np.round(np.ptp(m.vertices,0),3)} m → {out}")
