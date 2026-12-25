"""Vật chưa ai cầm mà bản dựng đặt ở thế tự đổ → thay bằng thế nằm vững khớp video nhất. MỘT luật cho mọi bài, không chọn tay:
 1. Đoạn trước lần cầm đầu tiên, đáy vật cách bàn < 2 cm: thả vật trong MuJoCo (bao lồi, ma sát 1, không tay) 1,5 giây. Tự nghiêng ≤ 15° → giữ nguyên bản dựng.
 2. Tự đổ → ứng viên = các thế nằm vững của vật (thả từ 24 hướng) + các thế của chính vật ở những frame khác, đều thả cho nằm yên; tinh chỉnh chỗ đặt và góc xoay trên bàn theo mặt nạ SAM2 (IoU trung bình 4 frame).
 3. Lấy ứng viên IoU cao nhất; các ứng viên kém không quá 0,03 coi như hoà → chọn thế gần hướng lúc bắt đầu cầm nhất. Chỉ nhận khi IoU không kém bản dựng cũ. Sau khi cầm, độ sửa giảm dần về 0 trong 8 frame.
CPU, ~/v2d, venv FlashCHORD:  python track3/rest_pose_fix.py VÀO.npz RA.npz [ep ...]      (bỏ RA = "-" để chỉ kiểm)"""
import glob, os, sys, numpy as np, trimesh, mujoco
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
xw = lambda q: np.asarray(q)[..., [1, 2, 3, 0]]
def settle(H, r, sec=1.5):                                               # thả từ sát bàn, trả về (góc nghiêng thêm so với phương đứng, hướng cuối)
    s = mujoco.MjSpec(); s.option.timestep = .002; s.add_mesh(name="m", uservert=H.vertices.flatten().astype(float), userface=H.faces.flatten())
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1], friction=[1, .005, .0001]); q = r.as_quat(); b = s.worldbody.add_body(pos=[0, 0, -r.apply(H.vertices)[:, 2].min() + 5e-4], quat=[q[3], q[0], q[1], q[2]]); b.add_freejoint(); b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", mass=.3, friction=[1, .005, .0001])
    m = s.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d); g = m.geom_bodyid[-1]; q0 = d.xquat[g].copy(); [mujoco.mj_step(m, d) for _ in range(int(sec / .002))]; a, c = R.from_quat(xw(q0)), R.from_quat(xw(d.xquat[g]))
    return float(np.degrees(np.arccos(np.clip(a.inv().apply([0, 0, 1.]) @ c.inv().apply([0, 0, 1.]), -1, 1)))), c * a.inv() * r
def one(a):
    ep, src, dst = a; E = f"outputs/track3/eval_ep{ep}"; z = dict(np.load(f"{E}/{src}", allow_pickle=True)); P, Q = z["obj_pos_all"].astype(float).copy(), z["obj_wxyz_all"].astype(float).copy(); T, N = P.shape[:2]; tz = float(z["table_z"]); out = []; ch = False; fx, fy, cx, cy = z["intrinsics"]
    F = sorted(glob.glob(f"{E}/sam2/*.png")); hold = z["hold_right"].reshape(T, -1) | z["hold_left"].reshape(T, -1) if "hold_right" in z else None
    if hold is None: return f"ep{ep}: không có cờ cầm"
    for k in range(N):
        nm = str(z["objects"][k]); p = f"{E}/{nm}_sim.obj"; m = trimesh.load(p, force="mesh"); H = m.convex_hull; n = int(np.argmax(hold[:, k])) if hold[:, k].any() else T; r = R.from_quat(xw(Q[:, k]))
        if n < 6: out.append(f"ep{ep:<3}{nm:<18} cầm từ frame {n}, bỏ qua"); continue
        t0 = min(3, n - 1); lo = r[t0].apply(H.vertices)[:, 2].min() + P[t0, k, 2] - tz
        if abs(lo) > .02: out.append(f"ep{ep:<3}{nm:<18} đáy cách bàn {100*lo:.1f} cm (nằm trên vật khác), bỏ qua"); continue
        tilt, _ = settle(H, r[t0]); 
        if tilt <= 15: out.append(f"ep{ep:<3}{nm:<18} vững (tự nghiêng {tilt:.0f}°)"); continue
        fr = np.unique(np.linspace(0, max(n - 8, 1), 4).astype(int)); M = [np.asarray(Image.open(F[t]))[::2, ::2] == k + 1 for t in fr]; s = M[0].shape[1] / float(z["image_size"][0])
        def iou(rr, pos):
            X = rr.apply(m.vertices) + pos; v = []
            for t, g in zip(fr, M):
                C = (X - z["cam_t_wc"][t]) @ z["cam_R_wc"][t]; u = np.stack([fx * C[:, 0] / C[:, 2] + cx, fy * C[:, 1] / C[:, 2] + cy], 1) * s; I = Image.new("1", (g.shape[1], g.shape[0])); D = ImageDraw.Draw(I); [D.polygon([tuple(x) for x in u[f]], fill=1) for f in m.faces]; I = np.asarray(I); v.append((I & g).sum() / max((I | g).sum(), 1))
            return float(np.mean(v))
        old = float(np.mean([iou(r[t], P[t, k]) for t in fr[:2]])); w, V = np.linalg.eigh(np.cov((m.vertices - m.vertices.mean(0)).T)); L = V[:, 2]; hd = lambda q: np.arctan2(*(q.apply(L)[[1, 0]])); ct = r[t0].apply(m.vertices.mean(0)) + P[t0, k]
        cand = list(R.create_group("O")) + [r[t] for t in range(n, T, max((T - n) // 8, 1))]; C = []
        for c in cand:
            _, c = settle(H, c); d2, c2 = settle(H, c)
            if d2 > 5 or any(np.degrees(np.arccos(np.clip(c2.inv().apply([0, 0, 1.]) @ b.inv().apply([0, 0, 1.]), -1, 1))) < 8 for b in C): continue
            C.append(c2)
        res = []
        for c in C:
            c = R.from_euler("z", hd(r[t0]) - hd(c)) * c
            def pose(x, c=c): q = R.from_euler("z", x[2]) * c; o = ct + [x[0], x[1], 0] - q.apply(m.vertices.mean(0)); o[2] = tz - q.apply(H.vertices)[:, 2].min(); return q, o
            b = minimize(lambda x: -iou(*pose(x)), [0, 0, 0], method="Nelder-Mead", options=dict(maxfev=90, initial_simplex=[[0, 0, 0], [.02, 0, 0], [0, .02, 0], [0, 0, .12]])); res.append((-b.fun, *pose(b.x)))
        best = max(x[0] for x in res); tie = [x for x in res if x[0] >= best - .03]; g = r[min(n, T - 1)]; i, q, o = min(tie, key=lambda x: (x[1].inv() * g).magnitude()); far = np.degrees((q.inv() * g).magnitude())
        ok = i >= old; out.append(f"ep{ep:<3}{nm:<18} TỰ ĐỔ {tilt:.0f}° | IoU cũ {old:.3f} → mới {i:.3f} ({len(res)} thế, {len(tie)} hoà) | lệch hướng lúc cầm {far:.0f}° | {'SỬA frame 0–%d' % n if ok else 'KHÔNG nhận'}")
        if ok:
            dr = (r[n - 1].inv() * q).as_rotvec(); dp = o - P[n - 1, k]; Q[:n, k] = q.as_quat()[[3, 0, 1, 2]]; P[:n, k] = o; ch = True
            for j in range(8):
                if n + j < T: f = 1 - (j + 1) / 9; Q[n + j, k] = (r[n + j] * R.from_rotvec(dr * f)).as_quat()[[3, 0, 1, 2]]; P[n + j, k] += dp * f
    if dst != "-":
        mi = int(z["main_index"]); z["obj_pos_all"], z["obj_wxyz_all"], z["obj_pos"], z["obj_wxyz"] = P, Q, P[:, mi], Q[:, mi]; z["rest_fixed"] = np.array(ch); np.savez(f"{E}/{dst}", **z)
    return "\n".join(out)
def safe(a):
    try: return one(a)
    except Exception as e: import traceback; return f"ep{a[0]} LỖI {traceback.format_exc()[-500:]}"
if __name__ == "__main__":
    src, dst = sys.argv[1:3]; eps = [int(x) for x in sys.argv[3:]] or [1, 3, 5, 6, 8, 10, 14, 15, 16, 19, 20, 25, 28, 30, 32, 33, 35, 36, 37, 38]
    with ProcessPoolExecutor(8) as ex: [print(x, flush=True) for x in ex.map(safe, [(e, src, dst) for e in eps])]
