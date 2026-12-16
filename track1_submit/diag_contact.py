# Kiểm tra nội bộ (không dùng GT): khoảng cách gần nhất vật ↔ đỉnh thân người theo frame, cho một thư mục episode.
# Vật đang cầm mà cách người > vài chục cm là dấu hiệu đặt sai độ sâu (vd vòng mảnh lấy depth nền).
#   python diag_contact.py --dirs outputs/var_v8a,outputs/var_c4d_a --episodes 14,16,19,29
import argparse, numpy as np, torch, trimesh
from pathlib import Path
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument("--dirs", required=True); ap.add_argument("--episodes", required=True)
ap.add_argument("--model", default="checkpoints/mhr/mhr_model.pt"); ap.add_argument("--every", type=int, default=10)
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2e9 else "cpu"
mhr = torch.jit.load(a.model, map_location=dev).float().eval(); flip = np.array([1, -1, -1]) / 100.0
def stats(root, e):
    f = Path(root) / f"episode_{e:06d}.npz"; d = np.load(f); T = len(d["pose"]); idx = np.arange(0, T, a.every)
    with torch.no_grad():
        prm = torch.tensor(np.concatenate([d["pose"][idx], np.broadcast_to(d["scales"], (len(idx), 68))], 1), dtype=torch.float32, device=dev)
        v, _ = mhr(torch.tensor(d["shape"], device=dev)[None].expand(len(idx), -1), prm, torch.zeros(len(idx), 72, device=dev), True)
    H = v.cpu().numpy() * flip
    m = trimesh.load(str(f).replace(".npz", "_object.glb"), force="mesh", process=False)
    P = np.asarray(m.sample(1500) if len(m.faces) else m.vertices, np.float64) * float(d["object_scale"])
    dm = np.array([cKDTree(H[k]).query(P @ d["object_rotation"][i].T.astype(np.float64) + d["object_translation"][i])[0].min() for k, i in enumerate(idx)])
    return np.median(dm), np.percentile(dm, 90), (dm > 0.3).mean()
dirs = a.dirs.split(","); print("ep | " + " | ".join(f"{Path(x).name}: trung vị / p90 (m), %frame > 0.3 m" for x in dirs))
for e in map(int, a.episodes.split(",")):
    print(f"{e:2d} | " + " | ".join("{:.3f} / {:.3f}, {:.0f}%".format(*(lambda s: (s[0], s[1], s[2] * 100))(stats(x, e))) for x in dirs))
