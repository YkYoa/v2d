"""Mẫu có giữ tay CỨNG với vật lúc cầm không: cổ tay nhìn từ hệ toạ độ của vật phải gần như đứng yên khi tay đang nắm. Trôi nhiều = lỗi dựng tay (hoặc người đổi thế cầm thật, xem video để phân biệt). CPU, ~/v2d:
  m3/.venv/bin/python g1/grip_slip.py outputs/phone_demo/t3r*
Cột: số frame cầm | lệch cổ tay so với vị trí trung vị trong hệ vật p50 / p90 (cm) | lệch hướng p50 / p90 (độ) | bước nhảy p99 (cm/frame). Mỗi đoạn cầm liền nhau tính riêng."""
import glob, os, sys, numpy as np, pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as Ro
Q = lambda q: Ro.from_quat(np.asarray(q, float)[..., [1, 2, 3, 0]])
for d in sorted(sys.argv[1:], key=lambda s: int("".join(c for c in os.path.basename(s)[3:] if c.isdigit()) or 0)):
    f = glob.glob(f"{d}/task/processed/*/robot_name=sharpa_wave/data.parquet") or glob.glob(f"{d}/processed/*/robot_name=sharpa_wave/data.parquet")
    if not f: continue
    r = pq.read_table(f[0]).to_pylist()[0]; z = np.load(r["raw_motion_file"].replace("/data2/huyhoang", "/home/hoangpham"), allow_pickle=True); P = np.asarray(r["object_body_position"], float); O = np.asarray(r["object_body_wxyz"], float); n = len(P)
    if "hold_left" not in z.files: print(f"{os.path.basename(d):<8} (ban dung cu, khong ghi frame cam)"); continue
    for s in ("left", "right"):
        h = np.asarray(z[f"hold_{s}"]).reshape(len(z[f"hold_{s}"]), -1)[np.minimum(np.arange(n), len(z[f"hold_{s}"]) - 1)]; w = np.asarray(r[f"robot_{s}_wrist_position"], float); q = Q(r[f"robot_{s}_wrist_wxyz"])
        for k, nm in enumerate(r["object_body_names"][:h.shape[1]]):
            i = np.where(h[:, k])[0]; G = [g for g in np.split(i, np.where(np.diff(i) > 1)[0] + 1) if len(g) >= 10]
            if not G: continue
            e, a, v = [], [], []
            for g in G:
                R = Q(O[g, k]); x = 100 * R.inv().apply(w[g] - P[g, k]); rr = R.inv() * q[g]; e += list(np.linalg.norm(x - np.median(x, 0), axis=1)); a += list(np.degrees((rr.mean().inv() * rr).magnitude())); v += list(np.linalg.norm(np.diff(x, axis=0), axis=1))
            print(f"{os.path.basename(d):<8} {s:<5} {nm:<18} {sum(map(len, G)):4d} f {len(G)} doan | lech {np.median(e):4.1f} / {np.percentile(e, 90):4.1f} cm | huong {np.median(a):4.1f} / {np.percentile(a, 90):4.1f} do | nhay p99 {np.percentile(v, 99):4.1f} cm/f")
