"""Chốt chặn trước khi train G1: vật nằm trên bàn ở frame 0 có tự đổ khi không ai chạm không (thả trong MuJoCo 1,5 giây). Tự nghiêng > 15° → thoát mã 1, không train.
~/v2d, venv FlashCHORD:  python g1/settle_check.py ep37"""
import glob, os, re, sys, numpy as np, pyarrow.parquet as pq, trimesh
from scipy.spatial.transform import Rotation as R
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{W}/track3"); from rest_pose_fix import settle
b = f"{W}/outputs/g1/{sys.argv[1]}"; d = pq.read_table(glob.glob(f"{b}/processed/*/*/data.parquet")[0]).to_pylist()[0]; c = re.findall(r"translate = \(([^)]*)\)", open(glob.glob(f"{b}/reconstructed_stage/*_support.usda")[0]).read())[0]; tz = float(c.split(",")[2]) + .005; bad = 0
for k, n in enumerate(d["object_body_names"]):
    u = d["object_urdf_paths"][k]; H = trimesh.load(os.path.join(os.path.dirname(u), re.search(r'<collision>.*?filename="([^"]+)"', open(u).read(), re.S)[1]), force="mesh").convex_hull; r = R.from_quat(np.asarray(d["object_body_wxyz"][0][k], float)[[1, 2, 3, 0]]); lo = r.apply(H.vertices)[:, 2].min() + d["object_body_position"][0][k][2] - tz
    if abs(lo) > .02: print(f"{n}: đáy cách bàn {100*lo:.1f} cm (nằm trên vật khác), không kiểm được"); continue
    t, _ = settle(H, r); bad |= t > 15; print(f"{n}: tự nghiêng {t:.0f}° → {'TỰ ĐỔ' if t > 15 else 'vững'}")
sys.exit(int(bad))
