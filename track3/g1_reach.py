"""Mục tiêu cuối (G1 + tay Sharpa): cánh tay G1 có đưa cổ tay Sharpa tới đúng chỗ của động tác mẫu không? IK 7 khớp/tay, CPU, ~/v2d:
  m3/.venv/bin/python track3/g1_reach.py THƯ_MỤC_MẪU... (vd tmp/rg/snap  tmp/rg2/snap)   → chỗ đứng tốt nhất + % frame với tới từng bài
ROLL="-90" cố định góc gắn tay (độ). Giả định: đế Sharpa gắn sau khớp wrist_yaw 5 cm, ngón dọc trục cẳng tay; G1 đứng yên, quay mặt theo hướng người quay video; thân nghiêng 0 hoặc 20 độ.
Chưa xét: va chạm tay–bàn–thân, tốc độ khớp, giữ thăng bằng."""
import sys, glob, os, numpy as np, pandas as pd, xml.etree.ElementTree as E
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation as Rt
W = "/home/hoangpham/v2d"; U = f"{W}/video_to_data/robotic_grounding/flash_chord/src/flash_chord/assets/urdfs/g1/main_with_hand.urdf"
ROLL = [np.radians(float(x)) for x in os.environ.get("ROLL", "0 90 180 -90").split()]; MNT = 0.05; TIP = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])     # cột = trục tay Sharpa (z = ngón) trong khung wrist_yaw (x = dọc cẳng tay)

def chain(side):
    J = {j.get("name"): j for j in E.parse(U).getroot().iter("joint")}; out = []
    for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"):
        j = J[f"{side}_{n}_joint"]; o = j.find("origin"); f = lambda s: np.array([float(x) for x in s.split()]); l = j.find("limit")
        out.append((Rt.from_euler("xyz", f(o.get("rpy"))).as_matrix(), f(o.get("xyz")), f(j.find("axis").get("xyz")), float(l.get("lower")), float(l.get("upper"))))
    return out

def fk(C, q, roll):
    n = len(q); R = np.broadcast_to(np.eye(3), (n, 3, 3)); p = np.zeros((n, 3)); ax, ps = [], []
    for i, (Ro, o, a, _, _) in enumerate(C):
        p = p + R @ o; R = R @ Ro; ax.append(R @ a); ps.append(p); c, s = np.cos(q[:, i]), np.sin(q[:, i]); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = R @ (np.eye(3) + s[:, None, None] * K + (1 - c)[:, None, None] * (K @ K))
    return p + R[:, :, 0] * MNT, R @ Rt.from_euler("x", roll).as_matrix() @ TIP, np.stack(ax, 1), np.stack(ps, 1)

def ik(C, P, R, roll, it=50):
    lo, hi = np.array([c[3] for c in C]), np.array([c[4] for c in C]); mid = np.clip([0, 0, 0, .8, 0, 0, 0], lo, hi); rng = np.random.default_rng(0); best = None
    for k in range(3):
        q = np.tile(mid if k == 0 else rng.uniform(lo * .6, hi * .6), (len(P), 1))
        for _ in range(it):
            p, r, ax, ps = fk(C, q, roll); e = np.concatenate([P - p, .15 * Rt.from_matrix(R @ r.transpose(0, 2, 1)).as_rotvec()], 1)
            J = np.concatenate([np.cross(ax, p[:, None] - ps), .15 * ax], 2); q = np.clip(q + np.clip(np.einsum("nij,nj->ni", J, np.linalg.solve(J.transpose(0, 2, 1) @ J + 1e-4 * np.eye(6), e[..., None])[..., 0]), -.3, .3), lo, hi)
        p, r, _, _ = fk(C, q, roll); d = np.linalg.norm(P - p, axis=1) * 100; a = np.degrees(Rt.from_matrix(R @ r.transpose(0, 2, 1)).magnitude()); s = d + a / 5
        if best is None: best = [d, a, s]
        else: m = s < best[2]; best = [np.where(m, x, y) for x, y in zip((d, a, s), best)]
    return best[0], best[1]

def ep(f):
    os.environ["OMP_NUM_THREADS"] = "1"; d = pd.read_parquet(f).iloc[0]; z = np.load(d["raw_motion_file"], allow_pickle=True); A = lambda c: np.stack(d[c]).astype(float)
    n = len(A("robot_right_wrist_position")); T = np.unique(np.linspace(0, n - 1, 36).astype(int)); obj = np.stack([np.stack(v) for v in d["object_body_position"]])[0].mean(0)
    f_ = (z["obj_pos_all"][0].mean(0) - z["cam_t_wc"][0])[:2]; yaw = np.arctan2(f_[1], f_[0]); Rb = Rt.from_euler("z", yaw).as_matrix(); tz = float(z["table_z"])
    H = {s: (A(f"robot_{s}_wrist_position"), Rt.from_quat(A(f"robot_{s}_wrist_wxyz")[:, [1, 2, 3, 0]]).as_matrix()) for s in ("right", "left")}; best = None
    def test(bx, by, bz, lean, roll, T):                                  # b = gốc torso so với vật (trước mặt, ngang) và mặt bàn
        Rt_ = Rb @ Rt.from_euler("y", lean).as_matrix(); o = np.array([obj[0], obj[1], tz]) + Rb @ np.array([-bx, by, bz]); r = []
        for s, g in (("right", -1), ("left", 1)): r.append(ik(C[s], (H[s][0][T] - o) @ Rt_, Rt_.T @ H[s][1][T], g * roll))
        return r
    C = {s: chain(s) for s in ("right", "left")}; ok = lambda r: np.mean([((x[0] < 2) & (x[1] < 15)).mean() for x in r]); sc = lambda r: np.mean([np.minimum(x[0] + x[1] / 5, 15).mean() for x in r])
    T8 = T[::5]; G = [(bx, by, bz, l, ro) for bx in (.25, .35, .45) for by in (-.08, .08) for bz in (-.1, .05, .2) for l in (0, .35) for ro in ROLL]
    top = sorted(G, key=lambda g: sc(test(*g, T8)))[:4]; R_ = [(test(*g, T), g) for g in top]; r, g = max(R_, key=lambda x: ok(x[0])); hold = [z[f"hold_{s}"].any(1)[np.minimum(T, len(z["hold_right"]) - 1)] for s in ("right", "left")]
    h = np.concatenate([((x[0] < 2) & (x[1] < 15))[m] for x, m in zip(r, hold)]); d_ = np.concatenate([x[0] for x in r]); a_ = np.concatenate([x[1] for x in r])
    return os.path.basename(f.split("/processed")[0]), 100 * ok(r), 100 * h.mean() if len(h) else np.nan, np.percentile(d_, 90), np.percentile(a_, 90), g

if __name__ == "__main__":
    fs = [f for p in sys.argv[1:] for f in sorted(glob.glob((p if p.endswith("/") else p + "*/") + "processed/*/*/data.parquet"))]; print("mẫu     với tới % (<2cm, <15°) | khi đang cầm % | sai p90 cm, độ | đứng cách vật, ngang, cao torso so bàn (m), nghiêng, góc gắn")
    with ProcessPoolExecutor(10) as ex:
        R = list(ex.map(ep, fs))
    for n, a, h, d, o, g in R: print(f"{n:<8} {a:5.0f} | {h:5.0f} | {d:5.1f} {o:4.0f} | {g[0]:.2f} {g[1]:+.2f} {g[2]:+.2f} {np.degrees(g[3]):.0f}° {np.degrees(g[4]):.0f}°")
    print(f"TB {np.mean([r[1] for r in R]):.0f} | cầm {np.nanmean([r[2] for r in R]):.0f}")
