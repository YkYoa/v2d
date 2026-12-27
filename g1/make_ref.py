"""Động tác mẫu bàn tay bay (Track 3 / điện thoại) → động tác mẫu G1 + Sharpa 58 khớp, định dạng motion_v1 của NVIDIA (dùng cho FlashCHORD và nhánh GR00T). CPU, ~/v2d:
  m3/.venv/bin/python g1/make_ref.py search THƯ_MỤC_TASK...                    → 1 chiều cao bàn + 1 độ nghiêng thân tốt nhất cho MỌI bài (chỗ đứng chọn riêng từng bài)
  m3/.venv/bin/python g1/make_ref.py make THƯ_MỤC_TASK TÊN OUT --table 0.9     → OUT/processed/sequence_id=TÊN/robot_name=g1_sharpa/data.parquet + mặt bàn + báo cáo
Khung toạ độ mới: gốc = sàn giữa hai chân robot, x = trước mặt. Robot đứng yên nên vật, bàn, tiếp xúc được dời về khung này."""
import sys, os, glob, json, shutil, argparse, re, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation as Rt
from scipy.ndimage import maximum_filter1d, gaussian_filter1d, median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g1_kin import Robot, Arm, SIDES
CALM = os.environ.get("CALM", "0") == "1"                                 # CALM=1: lọc cổ tay lúc không cầm (calm_hand). Đã thử trên ep37 (26/12), KHÔNG tốt hơn → mặc định tắt
DIG = ("thumb", "index", "middle", "ring", "pinky"); wx = lambda q: np.asarray(q)[..., [1, 2, 3, 0]]; xw = lambda q: np.asarray(q)[..., [3, 0, 1, 2]]
SAMPLE = os.path.expanduser("~/v2d/video_to_data/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/processed/sequence_id=tissue_box_simple/robot_name=vega_sharpa/data.parquet")

loc = lambda p: str(p).replace("/data2/huyhoang/v2d", os.path.expanduser("~/v2d"))              # bài train ở lab_1 còn giữ đường dẫn cũ
def nest(v):                                                             # mảng lồng nhau của pandas → numpy
    a = np.asarray(v)
    while a.dtype == object: a = np.stack([np.stack(list(x)) if np.asarray(x).dtype == object else np.asarray(x) for x in a]) if len(a) else a.astype(float)
    return a
def load(task):
    p = sorted(glob.glob(f"{task}/processed/sequence_id=*/robot_name=sharpa_wave/data.parquet"))[0]; d = pq.read_table(p).to_pylist()[0]; A = lambda c: np.asarray(d[c], float); n = len(d["robot_right_wrist_position"])
    H = {s: (A(f"robot_{s}_wrist_position"), Rt.from_quat(wx(A(f"robot_{s}_wrist_wxyz"))).as_matrix()) for s in SIDES}
    raw = d["raw_motion_file"].replace("/data2/huyhoang/v2d", "/home/hoangpham/v2d"); z = np.load(raw, allow_pickle=True); idx = np.minimum(np.arange(n), len(z["hold_right"]) - 1)
    hold = {s: z[f"hold_{s}"].reshape(len(z["hold_right"]), -1).any(1)[idx] for s in SIDES}; H = {s: (calm_hand(H[s][0], hold[s], d["fps"]) if CALM else H[s][0], H[s][1]) for s in SIDES}; o0 = np.asarray(d["object_body_position"], float)[0].mean(0)
    us = glob.glob(f"{task}/reconstructed_stage/*_support.usda")[0]; m = re.findall(r"translate = \(([^)]*)\)", open(us).read()); assert len(m) == 1, "mặt bàn có khối phụ — chưa hỗ trợ"
    c = np.array([float(x) for x in m[0].split(",")]); tz = c[2] + .005; lift = {s: raise_hand(np.asarray(d[f"robot_{s}_frames"], float)[:, 2:, 2] - tz, H[s][0][:, 2] - tz, hold[s], d["fps"]) for s in SIDES}
    H = {s: (H[s][0] + lift[s][:, None] * [0, 0, 1.], H[s][1]) for s in SIDES}; v = (z["obj_pos_all"][0].mean(0) - z["cam_t_wc"][0])[:2]
    return dict(d=d, H=H, hold=hold, obj=o0, tz=tz, yaw=np.arctan2(v[1], v[0]), usda=us, sup=c, n=n, lift=lift)

def calm_hand(p, hold, fps):                                             # tay KHÔNG cầm: lọc trung vị 0,75 s rồi làm mượt → bỏ cú nhảy do nhiễu độ sâu MediaPipe; frame đang cầm giữ nguyên, chuyển tiếp 0,15 s
    n = int(fps); hold = np.array([hold[t:t + n + 1].any() for t in range(len(hold))])          # 1 giây trước mỗi lần cầm cũng giữ nguyên: đoạn tiến tới nắm cần chính xác
    k = int(.375 * fps); q = gaussian_filter1d(median_filter(p, (2 * k + 1, 1), mode="nearest"), .1 * fps, axis=0); j = max(int(.15 * fps), 1); w = np.convolve(np.pad((~hold).astype(float), j, "edge"), np.ones(2 * j + 1) / (2 * j + 1), "valid") * ~hold
    return p + (q - p) * w[:, None]

def raise_hand(z, palm, hold, fps):                                      # tay nghỉ trong mẫu hay nằm dưới mặt bàn → nâng để khung thấp nhất ≥ 1,2 cm, gốc bàn tay ≥ 6 cm; mượt; frame đang cầm (và 0,2 s quanh đó) giữ nguyên
    need = np.maximum(np.maximum(.012 - z.min(1), 0.06 - palm), 0); k = max(int(.15 * fps), 1); need = gaussian_filter1d(maximum_filter1d(need, 2 * k + 1), k); free = gaussian_filter1d((~maximum_filter1d(hold.astype(int), 2 * k + 1).astype(bool)).astype(float), k)
    return need * np.where(hold, 0, free)

def wrist_in_torso(K, bx, by, dy, bz, lean, T):                          # bx,by: gốc thân cách vật; dy: xoay thêm; bz: gốc thân cao hơn mặt bàn
    Rb = Rt.from_euler("z", K["yaw"] + dy).as_matrix(); Rt_ = Rb @ Rt.from_euler("y", lean).as_matrix(); o = np.array([K["obj"][0], K["obj"][1], K["tz"]]) + Rb @ np.array([-bx, by, bz])
    return {s: ((K["H"][s][0][T] - o) @ Rt_, Rt_.T @ K["H"][s][1][T]) for s in SIDES}, Rb, o
GRID = [(bx, by, dy) for bx in (.2, .27, .34, .41, .48) for by in (-.1, 0, .1) for dy in (-.35, 0, .35)]
def stands(a):                                                           # điểm mỗi chỗ đứng, cho 1 cặp (bz, nghiêng)
    task, bz, lean, nT = a; K = load(task); A = {s: Arm(Robot(), s) for s in SIDES}; T = np.unique(np.linspace(0, K["n"] - 1, nT).astype(int)); W = [wrist_in_torso(K, *g, bz, lean, T)[0] for g in GRID]; sc = 0; wt = 0; ok = 0; hk = 0
    for s in SIDES:
        d, r = A[s].ik_frames(np.concatenate([w[s][0] for w in W]), np.concatenate([w[s][1] for w in W])); d, r = d.reshape(len(GRID), -1), r.reshape(len(GRID), -1); h = K["hold"][s][T]; w = np.where(h, 1, .3)
        sc = sc + (np.minimum(d + r / 5, 15) * w).sum(1); wt += w.sum(); g_ = (d < 2) & (r < 15); ok = ok + g_.sum(1); hk = hk + g_[:, h].sum(1)
    sc = sc / wt; i = int(np.argmin(sc)); H = sum(K["hold"][s][T].sum() for s in SIDES); return task, bz, lean, sc[i], ok[i] / (2 * len(T)), hk[i] / max(H, 1), GRID[i], np.argsort(sc)[:4].tolist()

def search(tasks, n):
    J = [(t, bz, np.radians(l), 10) for t in tasks for bz in (-.25, -.2, -.15, -.1, -.05, 0, .05) for l in (0, 10, 20, 29)]
    with ProcessPoolExecutor(n) as ex: R = list(ex.map(stands, J, chunksize=2))
    T0 = {}; [T0.setdefault((r[1], round(np.degrees(r[2]))), []).append(r) for r in R]; print("thân cao hơn bàn | nghiêng | sai TB (cm-tương đương) | với tới % | khi cầm %")
    for k, v in sorted(T0.items(), key=lambda x: np.mean([r[3] for r in x[1]]))[:8]: print(f"{k[0]:+.2f} m | {k[1]:2d}° | {np.mean([r[3] for r in v]):.2f} | {100 * np.mean([r[4] for r in v]):.0f} | {100 * np.mean([r[5] for r in v]):.0f}")
    k = min(T0, key=lambda x: np.mean([r[3] for r in T0[x]])); print("từng bài ở lựa chọn tốt nhất:"); [print(f"  {os.path.basename(os.path.dirname(r[0].rstrip('/')) if r[0].rstrip('/').endswith('task') else r[0].rstrip('/')):<8} với tới {100 * r[4]:.0f}% | khi cầm {100 * r[5]:.0f}% | đứng cách vật {r[6][0]:.2f} m, lệch {r[6][1]:+.1f} m, xoay {np.degrees(r[6][2]):+.0f}°") for r in T0[k]]

def _track(a):
    task, g, bz, lean, seeds = a; K = load(task); W, Rb, o = wrist_in_torso(K, *g, bz, lean, np.arange(K["n"])); rob = Robot(); up = Rt.from_euler("y", lean).as_matrix().T @ [0, 0, 1]; q, e, c = {}, {}, 0
    for s in SIDES:
        A = Arm(rob, s); w = np.where(K["hold"][s], 1., .4); w = np.maximum(w, np.convolve(w, np.ones(9) / 9, "same")); q[s] = A.ik_track(*W[s], K["d"]["fps"], up, -bz, w, seeds=seeds); e[s] = A.err(q[s], *W[s]); c += (np.minimum(e[s][0] + e[s][1] / 5, 15) * w).mean()
    return c, g, q, e
def make(a):
    rob = Robot(); tw = rob.fk({n: np.zeros(1) for n in rob.joints}, ["torso_link"])["torso_link"]; Ht = tw[0][0, 2]; lean = float(Rt.from_matrix(tw[1][0]).as_euler("yxz")[0]); bz = Ht - a.table; K = load(a.task); d = K["d"]; n = K["n"]
    top = stands((a.task, bz, lean, 24))[7]
    with ProcessPoolExecutor(4) as ex: c, g, q, e = min(ex.map(_track, [(a.task, GRID[i], bz, lean, a.seeds) for i in top]), key=lambda x: x[0])
    _, Rb, o = wrist_in_torso(K, *g, bz, lean, [0]); org = np.array([o[0], o[1], 0]) - Rb @ [tw[0][0, 0], tw[0][0, 1], 0]; org[2] = K["tz"] - a.table; P = lambda p: (np.asarray(p, float) - org) @ Rb; Q = lambda x: xw((Rt.from_matrix(Rb.T) * Rt.from_quat(wx(np.asarray(x, float)).reshape(-1, 4))).as_quat()).reshape(np.shape(x))
    fing = {s: [str(x) for x in d[f"{s}_robot_finger_joint_names"]] for s in SIDES}; Qj = {}; 
    for s in SIDES:
        for i, m in enumerate(Arm(rob, s).names): Qj[m] = q[s][:, i]
        F = np.asarray(d[f"robot_{s}_finger_joints"], float); [Qj.__setitem__(m, np.clip(F[:, i], rob.lim[m][0], rob.lim[m][1])) for i, m in enumerate(fing[s])]
    names = [m for m in rob.joints]; assert set(names) == set(Qj) and len(names) == 58; JP = np.stack([Qj[m] for m in names], 1)
    DP = {s: [f"{s}_{x}_DP" for x in DIG] for s in SIDES}; ee = ["left_wrist_yaw_link", "right_wrist_yaw_link"]; X = rob.fk(Qj, ee + DP["left"] + DP["right"] + ["left_hand_C_MC", "right_hand_C_MC"]); pose = lambda l: np.concatenate([X[l][0], xw(Rt.from_matrix(X[l][1]).as_quat())], 1)
    ob = np.asarray(d["object_body_position"], float); oq = np.asarray(d["object_body_wxyz"], float); op = P(ob); oq = Q(oq); con = lambda k, r: [((P if r else lambda v: np.asarray(v, float) @ Rb)(d[f"mano_{s}_object_contact_{k}"])).astype("f4").tolist() for s in SIDES]
    name = a.name; out = f"{a.out}/processed"; dst = f"{out}/sequence_id={name}/robot_name=g1_sharpa"; os.makedirs(dst, exist_ok=True); os.makedirs(f"{a.out}/reconstructed_stage", exist_ok=True)
    row = dict(schema_version="motion_v1", motion_kind="single_robot", source_dataset="ego_recon", raw_motion_file=d["raw_motion_file"], fps=float(d["fps"]), coord_frame="robot_base_z_up", robot_joint_names=names, robot_root_position=np.zeros((n, 3)).tolist(), robot_root_wxyz=np.tile([1., 0, 0, 0], (n, 1)).tolist(), robot_joint_positions=JP.tolist(),
        ee_link_names=ee, ee_pose_w=np.stack([pose(l) for l in ee], 1).tolist(), hand_sides=list(SIDES), hand_frame_names=[DP[s] for s in SIDES], hand_frames_w=[np.stack([pose(l) for l in DP[s]], 1).tolist() for s in SIDES], hand_finger_joint_names=[fing[s] for s in SIDES], hand_finger_joints=[np.stack([Qj[m] for m in fing[s]], 1).tolist() for s in SIDES],
        object_name=d["object_name"], safe_object_name=d["safe_object_name"], object_body_names=d["object_body_names"], safe_object_body_names=d["safe_object_body_names"], object_mesh_paths=[loc(x) for x in d["object_mesh_paths"]], object_urdf_paths=[loc(x) for x in d["object_urdf_paths"]], object_mesh_radius=d["object_mesh_radius"], object_articulation=[0.] * n,
        object_root_position=op[:, 0].tolist(), object_root_axis_angle=Rt.from_quat(wx(oq[:, 0])).as_rotvec().tolist(), object_body_position=op.tolist(), object_body_wxyz=oq.tolist(), hand_contact_link_names=[], hand_link_contact_positions=[[], []], hand_link_contact_normals=[[], []], hand_object_contact_positions=con("positions", 1), hand_object_contact_normals=con("normals", 0),
        hand_object_contact_part_ids=[np.asarray(d[f"mano_{s}_object_contact_part_ids"]).astype(int).tolist() for s in SIDES], hand_contact_active=[(np.asarray(d[f"mano_{s}_object_contact_part_ids"]) > 0).any(1).astype(float).tolist() for s in SIDES], source_kind=d.get("source_kind") or "", source_payload=b"", source_joint_names=[])
    sch = pq.ParquetFile(SAMPLE).schema_arrow; sch = pa.schema([x for x in sch if x.name not in ("sequence_id", "robot_name")]); pq.write_table(pa.Table.from_pylist([row], schema=sch), f"{dst}/data.parquet")
    c0 = P(K["sup"]); s_ = open(K["usda"]).read(); s_ = re.sub(r"translate = \([^)]*\)", f"translate = ({c0[0]}, {c0[1]}, {c0[2]})", s_); open(f"{a.out}/reconstructed_stage/{name}_support.usda", "w").write(s_)
    # --- kiểm: sai số, tốc độ khớp, mô-men giữ tĩnh (tay + bàn tay, chưa có vật), khoảng cách khuỷu–bàn
    vel = {s: np.abs(np.diff(q[s], axis=0)).max(0) * d["fps"] for s in SIDES}; tau = torque(rob, Qj); ok = np.concatenate([(e[s][0] < 2) & (e[s][1] < 15) for s in SIDES]); h = np.concatenate([K["hold"][s] for s in SIDES]); D = np.concatenate([e[s][0] for s in SIDES]); G = np.concatenate([e[s][1] for s in SIDES])
    Z = rob.fk(Qj, [f"{s}_{l}" for s in SIDES for l in ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")]); clr = min(v[0][:, 2].min() for v in Z.values()) - a.table
    rep = dict(name=name, frames=n, fps=d["fps"], table_m=a.table, lean_deg=round(np.degrees(lean), 1), raised_cm={s: round(100 * float(K["lift"][s].max()), 1) for s in SIDES}, hold_below_table_cm=round(100 * max([0.] + [float((-(np.asarray(d[f"robot_{s}_frames"], float)[:, 2:, 2] - K["tz"]).min(1))[K["hold"][s]].max()) for s in SIDES if K["hold"][s].any()]), 1), stand=dict(ahead=g[0], side=g[1], yaw_deg=round(np.degrees(g[2]))), reach_pct=round(100 * ok.mean(), 1), reach_hold_pct=round(100 * ok[h].mean(), 1) if h.any() else None, hold_err_cm_p50_p90=[round(float(np.percentile(D[h], x)), 2) for x in (50, 90)] if h.any() else None, hold_err_deg_p50_p90=[round(float(np.percentile(G[h], x)), 1) for x in (50, 90)] if h.any() else None,
        max_joint_speed=round(float(max(v.max() for v in vel.values())), 1), min_clear_cm=round(100 * clr, 1), static_torque_Nm={k: [round(float(x), 1) for x in v] for k, v in tau.items()})
    json.dump(rep, open(f"{a.out}/g1_report.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(rep, ensure_ascii=False))
def torque(rob, Q):                                                      # mô-men trọng lực lớn nhất ở vai/khuỷu/cổ tay do tay + bàn tay Sharpa tự gây ra
    par = {l: j["parent"] for l, j in rob.J.items()}; out = {}; X = rob.fk(Q, list(rob.mass))
    for s in SIDES:
        t = []
        for l, j in rob.J.items():
            if j["type"] == "fixed" or not j["name"].startswith(s) or not j["name"].endswith("_joint"): continue
            sub = [k for k in rob.mass if _under(par, k, l)]; p, R = X[l]; F = sum(np.cross(X[k][0] + X[k][1] @ rob.mass[k][1] - p, [0, 0, -9.81 * rob.mass[k][0]]) for k in sub); t.append((j["name"], np.abs((F * (R @ j["axis"])).sum(1)).max()))
        out[s] = [x[1] for x in t]
    return out
def _under(par, k, l):
    while k in par:
        if k == l: return True
        k = par[k]
    return k == l
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="c"); s1 = sp.add_parser("search"); s1.add_argument("tasks", nargs="+"); s1.add_argument("-j", type=int, default=12); s2 = sp.add_parser("make"); s2.add_argument("task"); s2.add_argument("name"); s2.add_argument("out"); s2.add_argument("--table", type=float, required=True); s2.add_argument("--seeds", type=int, default=6); a = ap.parse_args()
    search(a.tasks, a.j) if a.c == "search" else make(a)
