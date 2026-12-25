#!/usr/bin/env python3
"""Track 3 — dựng tay + vật từ video ego của NVIDIA (camera đội đầu, di chuyển) → recon.npz cho phone_demo/retarget_sharpa.py.

Không MANO / SAM 3 (quy ước 13/11). Mỗi episode:
  1. khung hình: cam_a (màu) khử méo, thu 0.5×; độ sâu theo mét từ cặp stereo (trái = cam_c, phải = cam_b) chiếu về cam_a
  2. tay 2D: MediaPipe trên cam_a; gán trái/phải theo vị trí (ego: tay phải bên phải ảnh)
  3. mask vật: Grounding DINO (frame đầu) + SAM 2.1 lan theo video
  4. camera từng frame: VO cảnh tĩnh (ORB + độ sâu stereo + PnP), loại tay + vật
  5. hệ thế giới + pose vật, 2 chế độ:
     - mocap (mặc định, episode public): pose vật = mocap; neo camera vào hệ mocap (trọng lực + quét yaw, ICP + IoU mọi vật)
     - --no-mocap (episode chấm / kiểm chứng): pose vật = FoundationPose (hệ camera → thế giới qua VO); thế giới: z lên theo
       mặt phẳng ngang (bàn) frame đầu, mặt bàn ở z = TABLE_Z, gốc xy dưới vật chính frame đầu, yaw: hướng nhìn camera đầu = −x.
       Hậu xử lý pose: loại frame IoU hình chiếu thấp / nhảy, chuẩn hoá đối xứng (cốc xoay trục, nắp 180°), nội suy,
       đóng băng đoạn đứng yên, làm mượt, hạ vật nằm yên xuống mặt bàn.
  6. tay 3D: (u, v) MediaPipe + độ sâu stereo tại khớp + độ sâu tương đối world-landmarks → thế giới; lấp khe tay trong hệ vật.
  7. recon.npz: khoá 1 vật cũ (obj_pos / obj_wxyz / mesh_path = vật chính) + khoá nhiều vật (objects, obj_pos_all [T,K,3],
     obj_wxyz_all [T,K,4] w-first, obj_valid_all [T,K], mesh_paths_all [K], main_index).

  python ego_recon.py --episode 41 --out outputs/track3/ep41                                   # public, mocap
  python ego_recon.py --episode 41 --out outputs/track3/nm_ep41 --no-mocap                     # public, kiểm chứng không mocap
  python ego_recon.py --episode 35 --out outputs/track3/eval_ep35 --no-mocap --split evaluation   # vật lấy từ roster.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phone_demo"))
from ego_calib import StereoDepth  # noqa: E402
from fp_prep import DATA, mesh_file, make_mesh, raster_sil  # noqa: E402,F401  (mesh_file: mesh public hoặc mesh tự dựng, vd wooden_spoon)
import hands_object_from_video as hov  # noqa: E402  (detect_object, run_hands, assign_sides, rp)

DATA_EVAL = DATA.parent / "evaluation"
ROSTER = Path("/home/hoangpham/v2d/data/track3_kaggle/roster.json")
HOST_PY = "/home/hoangpham/v2d/v2dhost/.venv/bin/python"
RECON_DIR = "/home/hoangpham/v2d/video_to_data/reconstruction"
FP_WEIGHTS = "/home/hoangpham/v2d/weights/foundationpose"
DOCKER_TMP = Path("/home/hoangpham/v2d/tmp_docker")                           # /tmp cho container (ổ gốc server đầy)
FP_IMAGE = os.environ.get("FP_IMAGE", "v2d_foundation_pose")                      # lab_3 (5090): image CARI4D v2d_cari4d:cu128base đã có sẵn FoundationPose
TABLE_Z = 0.60                                                                  # chế độ không mocap: độ cao mặt bàn (mocap public ~0.60)
SYM_AXIAL = {"beige_cup", "blue_cup"}; SYM_HALF = {"white_pot_lid"}
SYM_FLIP = {"wooden_spoon"}                                                # FP lật 180° quanh trục chính khi đăng ký lại (thìa dẹt) → chọn liên tục
REREG_DEFAULT = {"wooden_spoon": 0.5, "water_pitcher": 0.5}       # vật mảnh / ra khỏi khung khi rót → FP mất bám không tự bắt lại
PROMPT = {"white_pot": "a white saucepan with a long handle",   # "a white pot" chỉ ra thân nồi → mask thiếu tay cầm → sai phía 180°
          "white_pot_lid": "a white pot lid", "blue_cup": "a blue cup", "beige_cup": "a beige cup",
          "mini_dust_pan": "a small dustpan", "mini_sweeper": "a small brush", "plastic_dish_rack": "a white dish rack",
          "water_pitcher": "a white plastic watering can with a long spout",   # "a watering can" → DINO trả box của cốc xanh
          "wooden_piece_1": "a rectangular wooden plank", "wooden_piece_2": "a rectangular wooden plank",   # "a wooden board" → cả mặt bàn gỗ tròn
          "wooden_spoon": "a wooden spoon"}


def box_iou(p, q):
    iw = max(0, min(p[2], q[2]) - max(p[0], q[0])); ih = max(0, min(p[3], q[3]) - max(p[1], q[1])); I = iw * ih
    return I / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - I)


def detect_boxes(frame, prompt, device, thr=0.2):
    """Grounding DINO: mọi ứng viên (điểm, box) giảm dần, bỏ box trùm > 60 % ảnh."""
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid = "IDEA-Research/grounding-dino-tiny"; proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(device).eval(); img = Image.open(frame).convert("RGB")
    inp = proc(images=img, text=prompt.rstrip(".") + " .", return_tensors="pt").to(device)
    with torch.no_grad():
        o = model(**inp)
    r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=thr, text_threshold=thr, target_sizes=[img.size[::-1]])[0]
    del model
    W_, H_ = img.size
    c = [(s, b) for s, b in zip(r["scores"].tolist(), r["boxes"].tolist()) if (b[2] - b[0]) * (b[3] - b[1]) < 0.6 * W_ * H_]
    return sorted(c, key=lambda x: -x[0])


def distinct_boxes(cands, k):
    """k box khác nhau cho k vật cùng prompt: bỏ box bao chứa box ứng viên khác (vd mặt bàn chứa 2 miếng gỗ), chọn điểm cao nhất
    không trùng (IoU < 0.3), sắp trái → phải."""
    def contains(p, q):
        return p[0] <= q[0] + 5 and p[1] <= q[1] + 5 and p[2] >= q[2] - 5 and p[3] >= q[3] - 5 and box_iou(p, q) < 0.9
    keep = [c for c in cands if not any(contains(c[1], d[1]) for d in cands if d is not c)]
    pick = []
    for s, b in keep:
        if all(box_iou(b, q) < 0.3 for _, q in pick):
            pick.append((s, b))
        if len(pick) == k:
            break
    return [b for _, b in sorted(pick, key=lambda x: (x[1][0] + x[1][2]) / 2)]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


GPU_RESERVE_MB = int(os.environ.get("GPU_RESERVE_MB", 9500))                                                           # user 18/11: luôn chừa ≥ 9.5 GB VRAM cho đồng đội


def gpu_free_mb():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


TEAMMATE = "datdang"


def teammate_mb():
    """VRAM đồng đội đang giữ (MB): cộng used_memory các tiến trình GPU của user TEAMMATE."""
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    tot = 0
    for line in q.strip().splitlines():
        try:
            pid, mem = (s.strip() for s in line.split(","))
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
            tot += int(mem) if user == TEAMMATE else 0
        except Exception:
            pass
    return tot


GPU_LOCK = Path("/home/hoangpham/v2d/outputs/.gpu_launch.lock")               # khoá chung với agent B: [kiểm VRAM → khởi động → chờ cấp phát]


class gpu_slot:
    """with gpu_slot(need, what): chờ đủ VRAM (không giữ khoá khi chờ), lấy khoá chung, kiểm lại, vào khối (khởi động job);
    gọi .allocated() hoặc thoát khối để nhả khoá — nhả sau khi job đã cấp phát xong bộ nhớ."""

    def __init__(self, need_mb, what=""):
        self.need, self.what, self.f = need_mb, what, None

    def __enter__(self):
        import fcntl
        while True:
            wait_gpu(self.need, self.what)
            self.f = open(GPU_LOCK, "a"); fcntl.flock(self.f, fcntl.LOCK_EX)
            if gpu_free_mb() >= self.need + max(0, GPU_RESERVE_MB - teammate_mb()) + 1000:
                return self
            fcntl.flock(self.f, fcntl.LOCK_UN); self.f.close(); self.f = None; time.sleep(10)

    def allocated(self):
        import fcntl
        if self.f is not None:
            fcntl.flock(self.f, fcntl.LOCK_UN); self.f.close(); self.f = None

    def __exit__(self, *exc):
        self.allocated()


def wait_gpu(need_mb, what=""):
    """Quy tắc (phiên chính duyệt 18/11): chạy khi trống ≥ nhu cầu + max(0, 9.5 GB − VRAM đồng đội đang giữ) + 1 GB dự phòng
    (đồng đội luôn có ≥ 9.5 GB kể cả phần họ đang dùng; họ dừng → chừa đủ 9.5 GB). Kiểm tra mỗi 15 s, tối đa 3 giờ."""
    t0 = time.time(); said = False
    while True:
        req = need_mb + max(0, GPU_RESERVE_MB - teammate_mb()) + 1000; free = gpu_free_mb()
        if free >= req:
            return
        if not said:
            log(f"chờ GPU cho {what}: cần trống {req} MB, đang {free} MB"); said = True
        if time.time() - t0 > 3 * 3600:
            raise SystemExit("hết 3 giờ chờ GPU")
        time.sleep(15)


# ----------------------------------------------------------------------------- hình học
def rigid_fit(A, B, w=None):
    """R, t cực tiểu Σ w‖R A + t − B‖² (Kabsch)."""
    w = np.ones(len(A)) if w is None else w; w = w / w.sum()
    ca, cb = (w[:, None] * A).sum(0), (w[:, None] * B).sum(0)
    H = ((A - ca) * w[:, None]).T @ (B - cb); U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def icp_obs_to_model(obs, model_w, R, t, iters=30, trim=0.8):
    """Tìm T (cam ← world) sao cho R·model_w + t ≈ obs; tương ứng: mỗi điểm quan sát → điểm mesh gần nhất (mesh thấy một phần)."""
    for _ in range(iters):
        mw = model_w @ R.T + t; tree = cKDTree(mw)
        d, j = tree.query(obs); keep = d <= np.quantile(d, trim)
        dR, dt = rigid_fit(mw[j[keep]], obs[keep]); R, t = dR @ R, dR @ t + dt
        if np.linalg.norm(dt) < 1e-5 and Rot.from_matrix(dR).magnitude() < 1e-5:
            break
    mw = model_w @ R.T + t; d, _ = cKDTree(mw).query(obs)
    return R, t, float(np.sqrt(np.mean(np.sort(d)[: int(trim * len(d))] ** 2)))


def fit_plane(P, iters=400, thr=0.01, seed=0):
    rng = np.random.default_rng(seed); best = (0, None)
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n); inl = np.abs((P - s[0]) @ n) < thr
        if inl.sum() > best[0]:
            best = (inl.sum(), (n, s[0], inl))
    n, p0, inl = best[1]; c = P[inl].mean(0); _, _, Vt = np.linalg.svd(P[inl] - c); n = Vt[2]
    return n, c, inl


def backproject(D, K, mask):
    v, u = np.nonzero(mask & (D > 0)); z = D[v, u]
    return np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)


def align_z(nv):
    """R với R·[0,0,1] = nv."""
    z = np.array([0, 0, 1.0]); v = np.cross(z, nv); s = np.linalg.norm(v); c = z @ nv
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + vx + vx @ vx * (1 - c) / s ** 2


def sym_axis(pts):
    """Trục đối xứng ước lượng (hệ vật): vectơ riêng có trị riêng khác biệt nhất (cốc: trục; nắp: pháp tuyến)."""
    ev, evec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    gaps = [abs(ev[i] - ev[(i + 1) % 3]) + abs(ev[i] - ev[(i + 2) % 3]) for i in range(3)]
    return evec[:, int(np.argmax(gaps))]


def axis_rot(axis, ang):
    return Rot.from_rotvec(np.outer(np.atleast_1d(ang), axis)).as_matrix()


# ----------------------------------------------------------------------------- các bước
def stage_frames(ep, out, sd, max_frames, root=DATA):
    fdir = out / "frames"; ddir = out / "depth"; fdir.mkdir(parents=True, exist_ok=True); ddir.mkdir(exist_ok=True)
    caps = {c: cv2.VideoCapture(str(root / f"videos/chunk-000/observation.images.ego_cam_{c}/episode_{ep:06d}.mp4")) for c in "abc"}
    n = int(caps["a"].get(cv2.CAP_PROP_FRAME_COUNT)); n = min(n, max_frames) if max_frames else n
    if (ddir / f"{n - 1:06d}.npz").exists():
        log(f"khung hình + độ sâu: đã có {n} frame"); return n
    t0 = time.time()
    for i in range(n):
        ims = {c: caps[c].read()[1] for c in "abc"}
        cv2.imwrite(str(fdir / f"{i:06d}.jpg"), sd.undistort_a(ims["a"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
        D, _, _ = sd.depth_a(ims["c"], ims["b"])
        np.savez_compressed(ddir / f"{i:06d}.npz", d=(D * 1000).astype(np.uint16))          # mm
    log(f"khung hình + độ sâu stereo: {n} frame, {time.time() - t0:.0f} s")
    return n


def load_depth(out, i):
    D = np.load(out / "depth" / f"{i:06d}.npz")["d"].astype(np.float32) / 1000.0
    Dc = cv2.morphologyEx(D, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # lấp lỗ lưới do z-buffer thưa
    return np.where(D > 0, D, Dc)


def run_fp(out, names, n, fps, rereg=None, res="640x480"):
    """FoundationPose cho từng vật (bỏ qua vật đã có đủ pose). Mesh: chạy tại chỗ (venv này có fast_simplification);
    đầu vào + FP: venv host NVIDIA (v2d.common / v2d.foundation_pose)."""
    for nm in names:
        d = out / "fp" / nm; d.mkdir(parents=True, exist_ok=True)
        if not (d / "mesh_fp.ply").exists():
            log(f"FP mesh {nm}: {make_mesh(nm, d / 'mesh_fp.ply', 20000)} mặt")
    if not all((out / "fp" / nm / "reference_frame.txt").exists() for nm in names):
        subprocess.run([HOST_PY, str(HERE / "fp_prep.py"), "--ep-dir", str(out), "--objects", *names, "--fps", str(fps)], check=True)
    # gọi docker trực tiếp (wrapper NVIDIA không cho thêm volume): /tmp của container → thư mục trên /data2
    # (ổ gốc server đầy 100 % ngày 18/11 → mkdtemp trong container lỗi "No space left on device")
    DOCKER_TMP.mkdir(parents=True, exist_ok=True)
    for nm in names:
        d = (out / "fp" / nm).resolve()
        if (d / "poses").exists() and len(list((d / "poses").glob("*.json"))) >= n:
            continue
        cmd = ["docker", "run", "--rm", "--runtime=nvidia", "--gpus", "all", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
               "-e", "FOUNDATIONPOSE_WEIGHTS_DIR=/data/weights_dir/foundationpose", "-v", f"{d}:/data/video_path", "-v", f"{Path(FP_WEIGHTS).parent}:/data/weights_dir",
               "-v", f"{DOCKER_TMP}:/tmp", FP_IMAGE, "python", "-m", "v2d.foundation_pose.lib.run_video_to_poses",
               "--video_path", "/data/video_path/video.mp4", "--depth_folder", "/data/video_path/depth", "--masks_folder", "/data/video_path/masks",
               "--camera_intrinsics_path", "/data/video_path/intrinsics.json", "--mesh_path", "/data/video_path/mesh_fp.ply",
               "--weights_dir", "/data/weights_dir/foundationpose", "--poses_dir", "/data/video_path/poses", "--backend", "nvlabs_pytorch",
               "--reference_frame", (d / "reference_frame.txt").read_text().strip(), "--register_iteration", "10", "--track_iteration", "5",
               "--n_particles", "1", "--particle_process_noise_t", "0.005", "--particle_process_noise_r", "0.02", "--particle_iteration", "3",
               "--particle_mask_iou_weight", "1.0"] + ([] if res == "full" else ["--target_width", res.split("x")[0], "--target_height", res.split("x")[1]])   # 640×480: bộ nhớ ~0.4× (252 giả thuyết × H×W)
        if rereg is not None:
            cmd += ["--reregister_iou_thresh", str(rereg)]
        elif nm in REREG_DEFAULT:                                              # vật mảnh hay mất bám khi lật nhanh (thìa ep35 f150) → đăng ký lại khi IoU mask < 0.5
            cmd += ["--reregister_iou_thresh", str(REREG_DEFAULT[nm])]
        t0 = time.time(); rc, npose = -1, 0
        for attempt in range(6):                                               # GPU dùng chung: khoá chung + chừa cho đồng đội + ~3.5 GB cho FP, thử lại khi OOM
            with open(d / "fp_log.txt", "w") as lf:
                with gpu_slot(7000 if res == "full" else 4000, f"FoundationPose {nm} ({res})") as slot:
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                    for _ in range(9):                                         # nhả khoá khi FP đã cấp phát (đăng ký xong / tối đa 45 s)
                        if proc.poll() is not None:
                            break
                        time.sleep(5)
                    slot.allocated()
                rc = proc.wait()
            npose = len(list((d / "poses").glob("*.json"))) if (d / "poses").exists() else 0
            if npose >= n:
                break
            log(f"FoundationPose {nm}: lần {attempt + 1} lỗi (rc={rc}, {npose} pose), thử lại"); time.sleep(20)
        log(f"FoundationPose {nm}: rc={rc}, {time.time() - t0:.0f} s, {npose} pose")
        if npose == 0:
            raise SystemExit(f"FoundationPose {nm} không ra pose — xem {d / 'fp_log.txt'}")


def load_fp(out, nm, n):
    """→ T(cam_i ← vật) [n,4,4], NaN nếu thiếu."""
    T = np.full((n, 4, 4), np.nan)
    for i in range(n):
        f = out / "fp" / nm / "poses" / f"{i:06d}.json"
        if f.exists():
            j = json.load(open(f)); q = j["rotation"]
            T[i] = np.eye(4); T[i, :3, :3] = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); T[i, :3, 3] = j["translation"]
    return T


def interp_poses(pos, R, good):
    """Nội suy vị trí (tuyến tính) + xoay (slerp) qua frame tốt; hai đầu giữ nguyên."""
    n = len(pos); idx = np.flatnonzero(good)
    if len(idx) == 0:
        return pos, R
    t = np.arange(n); tc = np.clip(t, idx[0], idx[-1])
    p2 = np.stack([np.interp(tc, idx, pos[idx, c]) for c in range(3)], -1)
    R2 = Slerp(idx, Rot.from_matrix(R[idx]))(tc).as_matrix() if len(idx) > 1 else np.repeat(R[idx], n, 0)
    return p2, R2


def postprocess(pos, R, good, fps, sym, axis, paxes=None, max_step_deg=50.0):
    """Chuẩn hoá đối xứng → loại bước nhảy xoay → nội suy → đóng băng đoạn đứng yên → làm mượt. Trả về pos, R, mask đứng yên
    (good bị sửa tại chỗ: frame nhảy bị loại).
    sym: "axial" (cốc) | "half" (nắp) | "flip" (vật dẹt gần đối xứng gương, vd thìa: FP hay lật 180° quanh trục chính khi đăng ký lại
    → chọn trong {I, Rπ quanh 3 trục chính} tư thế gần frame trước nhất — liên tục theo thời gian, bắt đầu từ frame tham chiếu đầu clip)."""
    n = len(pos); R = R.copy(); idx = np.flatnonzero(good)
    if sym and len(idx):
        if sym == "flip":
            cand = np.stack([np.eye(3)] + [axis_rot(paxes[:, j], np.pi)[0] for j in range(3)])
        else:
            cand = axis_rot(axis, np.radians(np.arange(0, 360, 5)) if sym == "axial" else np.array([0, np.pi]))
        prev = R[idx[0]]
        for i in idx:                                                          # chọn tư thế tương đương gần frame trước nhất
            Rc = R[i] @ cand; d = Rot.from_matrix(np.einsum("ji,kjl->kil", prev, Rc)).magnitude(); R[i] = Rc[int(np.argmin(d))]; prev = R[i]
    # bước nhảy xoay > max_step_deg giữa 2 frame tốt liên tiếp (≥ 1000°/s — không phải chuyển động thật) → loại, nội suy
    idx = np.flatnonzero(good); prev = None
    for i in idx:
        if prev is not None and np.degrees(Rot.from_matrix(R[prev].T @ R[i]).magnitude()) > max_step_deg * max(1, i - prev) ** 0.5:
            good[i] = False; continue
        prev = i
    pos, R = interp_poses(pos, R, good)
    # đứng yên: vận tốc (đã lọc nhẹ) < 3 cm/s và < 0.3 rad/s, đoạn ≥ 10 frame
    w = min(7, n - (1 - n % 2)); w -= 1 - w % 2
    ps = savgol_filter(pos, w, 2, axis=0, mode="nearest") if w >= 5 else pos
    v = np.r_[0, np.linalg.norm(np.diff(ps, axis=0), axis=1)] * fps
    wr = np.r_[0, Rot.from_matrix(np.einsum("tji,tjk->tik", R[:-1], R[1:])).magnitude()] * fps
    mov = (v > 0.03) | (wr > 0.3)
    mov = np.convolve(mov.astype(float), np.ones(5), "same") > 0                # nới 2 frame mỗi phía
    static = ~mov; seg = []
    i = 0
    while i < n:
        if static[i]:
            j = i
            while j < n and static[j]:
                j += 1
            if j - i >= 10:
                seg.append((i, j))
            else:
                static[i:j] = False
            i = j
        else:
            i += 1
    # làm mượt phần chuyển động
    w = min(9, n - (1 - n % 2)); w -= 1 - w % 2
    if w >= 5:
        pos = savgol_filter(pos, w, 2, axis=0, mode="nearest")
        q = Rot.from_matrix(R).as_quat()
        for t in range(1, n):                                                  # dấu quaternion liên tục
            if q[t] @ q[t - 1] < 0:
                q[t] = -q[t]
        q = savgol_filter(q, w, 2, axis=0, mode="nearest"); R = Rot.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    for a_, b_ in seg:                                                         # đóng băng
        pos[a_:b_] = np.median(pos[a_:b_], 0); R[a_:b_] = Rot.from_matrix(R[a_:b_]).mean().as_matrix()
    return pos, R, static


# ----------------------------------------------------------------------------- chính
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--object", default=None, help="tên vật chính (mặc định: vật di chuyển nhiều nhất)")
    ap.add_argument("--objects", nargs="*", default=None, help="danh sách vật (thứ tự = nhãn SAM2); mặc định: parquet / roster")
    ap.add_argument("--no-mocap", action="store_true", help="pose vật từ FoundationPose, thế giới theo mặt bàn (không dùng mocap)")
    ap.add_argument("--split", choices=["public", "evaluation"], default="public")
    ap.add_argument("--iou-min", type=float, default=0.35, help="--no-mocap: loại frame có IoU hình chiếu FP < ngưỡng (khi mask đủ lớn)")
    ap.add_argument("--rereg", type=float, default=None, help="FoundationPose --reregister_iou_thresh")
    ap.add_argument("--fp-res", default="640x480", help="độ phân giải xử lý FoundationPose: WxH hoặc full (1014×760, cần ~6 GB)")
    ap.add_argument("--no-union", action="store_true", help="chỉ nhận frame theo IoU với mask của chính vật (tắt tiêu chí hợp mask)")
    ap.add_argument("--vo", choices=["kf", "chain"], default="kf", help="VO: keyframe (khớp frame 0 / keyframe) hoặc nối chuỗi t−1 → t")
    ap.add_argument("--prep-only", action="store_true", help="chỉ khung hình + độ sâu + SAM2 + tay 2D (vd trước khi có mesh vật)")
    ap.add_argument("--max-frames", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--faces", type=int, default=4000, help="số mặt mesh giảm lưới cho sim")
    a = ap.parse_args()
    if a.split == "evaluation":
        a.no_mocap = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); ep = a.episode; fps = 20.25
    sd = StereoDepth(DATA / "meta/camera_calibration.json"); K = sd.Ka; W, H = sd.a_size
    root = DATA_EVAL if a.split == "evaluation" else DATA

    # ---- danh sách vật (+ pose mocap nếu có)
    P = vis = None
    if a.split == "public":
        tab = pq.read_table(DATA / f"data/chunk-000/episode_{ep:06d}.parquet"); rows = tab.column("observation.objects").to_pylist()
        names = [o["name"] for o in rows[0]]
        if not a.no_mocap:
            P = np.array([[o["pose"] for o in r] for r in rows], float); vis = np.array([[o["visible"] for o in r] for r in rows])
    else:
        names = list(json.load(open(ROSTER))[str(ep)])
    if a.objects:
        names = a.objects
    log(f"episode {ep} ({a.split}, {'không mocap' if a.no_mocap else 'mocap'}): vật {names}")

    n = stage_frames(ep, out, sd, a.max_frames, root); frames = [out / "frames" / f"{i:06d}.jpg" for i in range(n)]
    if P is not None:
        P, vis = P[:n], vis[:n]

    # ---- mask vật (SAM 2.1) cho mọi vật của episode
    if not all((out / "sam2" / f"{p.stem}.png").exists() for p in frames):
        slot = gpu_slot(2500, "Grounding DINO + SAM2").__enter__() if a.device == "cuda" else None   # giữ khoá suốt DINO + SAM2 (~20 s)
        prm = {nm: PROMPT.get(nm, nm.replace("_", " ")) for nm in names}; boxes = {}
        for p_ in dict.fromkeys(prm.values()):
            grp = [nm for nm in names if prm[nm] == p_]
            if len(grp) == 1:
                boxes[grp[0]] = hov.detect_object(frames[0], p_, a.device)
            else:                                                              # nhiều vật cùng prompt (2 miếng gỗ): box khác nhau, trái → phải
                bs = distinct_boxes(detect_boxes(frames[0], p_, a.device), len(grp))
                for j_, nm in enumerate(grp):
                    boxes[nm] = bs[j_] if j_ < len(bs) else bs[-1]
                log(f"'{p_}' cho {grp}: box {[[round(v) for v in boxes[nm]] for nm in grp]} (gán trái → phải theo thứ tự roster — CHƯA kiểm danh tính)")
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                if box_iou(boxes[names[x]], boxes[names[y]]) > 0.7:
                    log(f"CẢNH BÁO: box '{names[x]}' và '{names[y]}' trùng nhau (IoU {box_iou(boxes[names[x]], boxes[names[y]]):.2f}) — "
                        "Grounding DINO có thể nhận nhầm vật (sửa PROMPT) hoặc 2 vật chồng nhau ở frame đầu")
        try:
            hov.rp.run_sam2(out / "frames", frames, out / "sam2", boxes, "facebook/sam2.1-hiera-small", a.device)
        finally:
            if slot is not None:
                slot.allocated()
    labs = [cv2.imread(str(out / "sam2" / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE) for p in frames]
    # ---- tay 2D
    uv_raw, hw_raw, lab_raw, _ = hov.run_hands(frames, out / "hands2d.npz")
    uv, hw, n_relabel = hov.assign_sides(uv_raw, hw_raw, lab_raw, False, W, "right", False)
    if a.prep_only:
        log("--prep-only: xong khung hình + độ sâu + SAM2 + tay 2D"); return
    k31 = np.ones((31, 31), np.uint8); k9 = np.ones((9, 9), np.uint8); rng = np.random.default_rng(0)
    hand_masks = []
    for i in range(n):
        hm = np.zeros((H, W), np.uint8)
        for s in range(2):
            if np.isfinite(uv[i, s]).all():
                cv2.fillConvexPoly(hm, cv2.convexHull(uv[i, s].astype(np.int32)), 1)
        hand_masks.append(cv2.dilate(hm, k31))

    # ---- mesh mọi vật (mét, hệ của chính mesh = hệ pose)
    import trimesh
    import fast_simplification
    meshes, models, sims, sims_iou = {}, {}, {}, {}
    for k, nm in enumerate(names):
        mk = trimesh.load(mesh_file(nm), force="mesh", process=False); meshes[k] = mk
        mm = trimesh.Trimesh(mk.vertices, mk.faces, process=True); mm.merge_vertices(merge_tex=True, merge_norm=True)   # glb texture: đỉnh tách theo UV
        v2, f2 = fast_simplification.simplify(np.asarray(mm.vertices, np.float32), np.asarray(mm.faces), target_count=a.faces)
        sims[k] = trimesh.Trimesh(v2, f2, process=True); sims[k].export(out / f"{nm}_sim.obj")
        sims_iou[k] = fast_simplification.simplify(np.asarray(mm.vertices, np.float32), np.asarray(mm.faces), target_count=1500)
        models[k] = np.asarray(trimesh.sample.sample_surface(mk, 6000, seed=0)[0])
        log(f"mesh {nm}: {len(mk.faces)} mặt → {len(sims[k].faces)}, kích thước {np.round(mk.bounding_box.extents * 100, 1)} cm ({mesh_file(nm).name})")

    def sil_iou(k, Tc, i, min_px=150, union=False):
        """IoU hình chiếu mesh k tại T(cam←vật) với mask SAM2 của k (ngoài vùng tay); NaN nếu mask quá nhỏ.
        union=True → (IoU, độ chính xác = tỉ lệ hình chiếu nằm trong HỢP mask mọi vật): vật chồng nhau (nắp đậy nồi) làm SAM2 gán
        thân nồi cho nhãn nắp → IoU riêng thấp dù pose đúng, nhưng hình chiếu vẫn nằm trong hợp mask."""
        m = labs[i] == k + 1; valid = hand_masks[i] == 0; mu = labs[i] > 0
        if (m & valid).sum() < min_px and not (union and (mu & valid).sum() >= min_px):
            return (np.nan, np.nan) if union else np.nan
        sv, sf = sims_iou[k]; Vc = sv @ Tc[:3, :3].T + Tc[:3, 3]
        if (Vc[:, 2] <= 0.02).any():
            return (0.0, 0.0) if union else 0.0
        uvp = np.stack([K[0, 0] * Vc[:, 0] / Vc[:, 2] + K[0, 2], K[1, 1] * Vc[:, 1] / Vc[:, 2] + K[1, 2]], -1).round().astype(np.int32)
        sil = raster_sil(uvp, sf, (H, W))
        iou = float(((sil & m) & valid).sum() / max(((sil | m) & valid).sum(), 1))
        if not union:
            return iou
        sv_ = sil & valid
        return iou, float((sv_ & mu).sum() / max(sv_.sum(), 1)) if sv_.sum() >= min_px else np.nan

    # ---- trọng lực: mặt phẳng ngang lớn nhất (bàn/sàn) ở frame đầu, ngoài vật + tay
    D0 = load_depth(out, 0)
    bg = backproject(D0, K, (labs[0] == 0) & (hand_masks[0] == 0) & (D0 < 2.5)); bg = bg[rng.choice(len(bg), min(30000, len(bg)), replace=False)]
    nrm, c0, inl = fit_plane(bg)
    if nrm[1] > 0:                                                            # hệ camera OpenCV: y hướng xuống → "lên" có y âm
        nrm = -nrm
    log(f"mặt phẳng ngang frame đầu: pháp tuyến cam {np.round(nrm, 3)}, inlier {inl.mean():.0%}")

    # ---- (a) bám camera bằng CẢNH TĨNH (VO stereo): ORB + điểm 3D từ độ sâu stereo của frame tham chiếu + PnP RANSAC (+ tinh LM).
    #      Loại tay + mọi vật. --vo kf (mặc định): khớp với frame 0 / keyframe hiện tại / frame trước, ưu tiên frame 0 rồi keyframe
    #      → không cộng dồn sai số mỗi frame (nối chuỗi t−1 → t trôi ~6 cm sau 13 s ở ep40/44). --vo chain: cách cũ.
    orb = cv2.ORB_create(4000); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    T_t0 = np.tile(np.eye(4), (n, 1, 1)); vo_inl = np.zeros(n, int); vo_ref = np.zeros(n, int); feats = {}

    def pnp(src, pts, des):
        pts0, des0, D0_ = src
        if des0 is None or des is None or len(des0) < 8 or len(des) < 8:
            return None, 0
        ms = [m for m, m2 in (x for x in bf.knnMatch(des0, des, k=2) if len(x) == 2) if m.distance < 0.75 * m2.distance]
        X, U = [], []
        for m in ms:
            u0, v0 = pts0[m.queryIdx]; z = D0_[int(v0), int(u0)]
            if 0.2 < z < 3.0:
                X.append([(u0 - K[0, 2]) / K[0, 0] * z, (v0 - K[1, 2]) / K[1, 1] * z, z]); U.append(pts[m.trainIdx])
        if len(X) < 30:
            return None, 0
        X, U = np.array(X, np.float64), np.array(U, np.float64)
        okp, rv, tv, inl_ = cv2.solvePnPRansac(X, U, K, None, reprojectionError=2.0, iterationsCount=300, flags=cv2.SOLVEPNP_ITERATIVE)
        if not okp or inl_ is None or len(inl_) < 20:
            return None, 0
        rv, tv = cv2.solvePnPRefineLM(X[inl_[:, 0]], U[inl_[:, 0]], K, None, rv, tv)
        T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv.ravel(); return T, len(inl_)

    kf = 0
    for i, p in enumerate(frames):
        g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
        msk = ((labs[i] == 0) & (hand_masks[i] == 0)).astype(np.uint8) * 255
        msk = cv2.erode(msk, np.ones((15, 15), np.uint8))
        kps, des = orb.detectAndCompute(g, msk); pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
        feats[i] = (pts, des, load_depth(out, i))
        if i == 0:
            continue
        refs = [0, kf, i - 1] if a.vo == "kf" else [i - 1]
        res = {}
        for r_ in dict.fromkeys(refs):
            res[r_] = pnp(feats[r_], pts, des)
        best_inl = max(v[1] for v in res.values())
        if best_inl == 0:
            T_t0[i] = T_t0[i - 1]; vo_ref[i] = -1; kf = i; continue
        pick = None
        for r_ in dict.fromkeys(refs):                                         # ưu tiên frame 0, rồi keyframe, rồi frame trước
            if res[r_][1] >= max(60, 0.6 * best_inl):
                pick = r_; break
        pick = pick if pick is not None else max(res, key=lambda r_: res[r_][1])
        T_t0[i] = res[pick][0] @ T_t0[pick]; vo_inl[i] = res[pick][1]; vo_ref[i] = pick   # T(cam_t ← cam_0)
        if a.vo == "kf" and pick != 0 and (pick == i - 1 or res[pick][1] < 150):
            kf = i                                                            # keyframe mới khi keyframe cũ yếu
        for j_ in [j_ for j_ in feats if j_ not in (0, kf, i)]:
            del feats[j_]
    n_kf = len(set(vo_ref[1:].tolist())); f0 = float((vo_ref[1:] == 0).mean())
    log(f"VO cảnh tĩnh ({a.vo}): inlier PnP trung vị {int(np.median(vo_inl[1:]))}, frame < 20 inlier: {int((vo_inl[1:] < 20).sum())}, "
        f"{f0:.0%} frame khớp thẳng frame 0, {n_kf} frame tham chiếu")

    cam_info = {}; obj_quality = {}
    if a.no_mocap:
        # ---- (b') thế giới theo mặt bàn: R ánh z thế giới → nrm; yaw: hướng nhìn camera đầu = −x; mặt bàn ở z = TABLE_Z
        R0 = align_z(nrm); f_w = R0.T @ np.array([0, 0, 1.0]); yaw = np.arctan2(f_w[1], f_w[0])
        R0 = R0 @ Rot.from_euler("z", yaw - np.pi).as_matrix()                 # X_W = Rz(α) X_W' ⇒ R0' = R0 Rz(α), hướng nhìn mới có yaw π
        t0_ = c0 - TABLE_Z * nrm                                               # nrm·t = nrm·c0 − TABLE_Z  ⇒ mặt bàn ở z_w = TABLE_Z
        T_0w = np.eye(4); T_0w[:3, :3] = R0; T_0w[:3, 3] = t0_
        Tcw = np.einsum("tij,jk->tik", T_t0, T_0w)
        # ---- (c') FoundationPose → thế giới, hậu xử lý
        run_fp(out, names, n, fps, a.rereg, a.fp_res)
        Kn = len(names); P = np.zeros((n, Kn, 7)); vis = np.zeros((n, Kn), bool); static_all = np.zeros((n, Kn), bool)
        for k, nm in enumerate(names):
            Tc = load_fp(out, nm, n); have = np.isfinite(Tc[:, 0, 0])
            qq = np.array([sil_iou(k, Tc[i], i, union=True) if have[i] else (np.nan, np.nan) for i in range(n)], float)
            ious, prec = qq[:, 0], qq[:, 1]
            # tin frame: khớp hình chiếu với mask của chính vật, HOẶC hình chiếu nằm gọn trong hợp mask mọi vật (SAM2 lẫn nhãn vật chồng nhau)
            g_own = have & (np.nan_to_num(ious, nan=-1.0) >= a.iou_min)
            g_uni = have & (np.nan_to_num(prec, nan=-1.0) >= 0.8) & (not a.no_union)
            # hợp mask CHỈ cho đoạn đầu / cuối clip (trước frame IoU-riêng tốt đầu tiên, sau frame tốt cuối): cứu pose ban đầu khi vật
            # chồng nhau (nắp đậy nồi ep1) — Kaggle căn thế giới theo pose đầu. Ở giữa clip nó nhận nhầm pose bị kéo sang vật khác
            # (cốc lồng cốc ep11: AUC 0.954 → 0.882) → để nội suy.
            io = np.flatnonzero(g_own); edge = np.ones(n, bool)
            if len(io):
                edge[io[0]:io[-1] + 1] = False
            good = g_own | (g_uni & edge)
            Tw = np.full_like(Tc, np.nan); Tinv = np.linalg.inv(Tcw)
            Tw[have] = np.einsum("tij,tjk->tik", Tinv[have], Tc[have])
            pos = np.where(have[:, None], Tw[:, :3, 3], 0); Rm = np.where(have[:, None, None], Tw[:, :3, :3], np.eye(3))
            # nhảy: lệch > 8 cm so với trung vị cửa sổ 9 frame tốt
            gi = np.flatnonzero(good)
            for j_, i in enumerate(gi):
                nb = gi[max(0, j_ - 4):j_ + 5]
                if len(nb) >= 5 and np.linalg.norm(pos[i] - np.median(pos[nb], 0)) > 0.08:
                    good[i] = False
            if good.sum() == 0:
                good = have.copy()
            sym = "axial" if nm in SYM_AXIAL else ("half" if nm in SYM_HALF else ("flip" if nm in SYM_FLIP else None))
            ev_, evec_ = np.linalg.eigh(np.cov((models[k] - models[k].mean(0)).T))
            pos, Rm, st = postprocess(pos, Rm, good, fps, sym, sym_axis(models[k]), paxes=evec_)
            P[:, k, :3] = pos; P[:, k, 3:] = Rot.from_matrix(Rm).as_quat(scalar_first=True); vis[:, k] = good; static_all[:, k] = st
            obj_quality[nm] = {"fp_frames": int(have.sum()), "good_frames": int(good.sum()), "iou_median": round(float(np.nanmedian(ious)), 3) if np.isfinite(ious).any() else None,
                               "union_prec_median": round(float(np.nanmedian(prec)), 3) if np.isfinite(prec).any() else None,
                               "observed_frac": round(float(np.isfinite(ious).mean()), 3), "static_frac": round(float(st.mean()), 3)}
            log(f"pose {nm}: {obj_quality[nm]}")
        # vật chính = di chuyển nhiều nhất
        move = [float(np.ptp(P[vis[:, k], k, :3], 0).max()) if vis[:, k].any() else 0.0 for k in range(Kn)]
        ko = names.index(a.object) if a.object else int(np.argmax(move)); obj = names[ko]
        # gốc xy dưới vật chính frame đầu (dịch thế giới: X' = X − d ⇔ t' = t + R0 d)
        dxy = np.r_[P[0, ko, :2], 0.0]; P[:, :, :3] -= dxy; T_0w[:3, 3] += R0 @ dxy; Tcw = np.einsum("tij,jk->tik", T_t0, T_0w)
        # vật nằm yên sát mặt bàn (đáy lệch < 3 cm) → hạ / nâng đáy đúng mặt bàn, chuyển tiếp 6 frame
        for k in range(Kn):
            sv = np.asarray(sims[k].vertices); st = static_all[:, k]; i = 0
            while i < n:
                if not st[i]:
                    i += 1; continue
                j = i
                while j < n and st[j]:
                    j += 1
                Rm = Rot.from_quat(P[i, k, 3:], scalar_first=True).as_matrix(); bot = float((sv @ Rm.T + P[i, k, :3])[:, 2].min())
                dz = TABLE_Z - bot
                if abs(dz) < 0.03:
                    ramp = np.zeros(n); ramp[i:j] = 1
                    for r_ in range(1, 7):
                        if i - r_ >= 0: ramp[i - r_] = max(ramp[i - r_], 1 - r_ / 7)
                        if j - 1 + r_ < n: ramp[j - 1 + r_] = max(ramp[j - 1 + r_], 1 - r_ / 7)
                    P[:, k, 2] += dz * ramp
                i = j
        Rs, ts = Tcw[:, :3, :3], Tcw[:, :3, 3]
        cam_info = {"mode": "no_mocap", "table_z": TABLE_Z, "plane_inlier": round(float(inl.mean()), 3)}
        log(f"vật chính {obj} (di chuyển {np.round(move, 2)} m)")
    else:
        # ---- (b) neo vào hệ mocap tại frame vật nằm yên + thấy rõ: quét yaw (trọng lực từ mặt phẳng ngang), chấm ICP + IoU mọi vật
        move = [np.ptp(P[vis[:, k], k, :3], 0).max() if vis[:, k].any() else 0 for k in range(len(names))]
        obj = a.object or names[int(np.argmax(move))]; ko = names.index(obj)
        log(f"vật chính {obj} (di chuyển {np.round(move, 2)} m)")

        def world_model_all(i):
            return np.concatenate([models[k][::2] @ Rot.from_quat(P[i, k, 3:7], scalar_first=True).as_matrix().T + P[i, k, :3]
                                   for k in range(len(names)) if vis[i, k]])

        def iou_all(R, t, i):
            """½(IoU từng vật với mask của chính nó) + ½(IoU hợp): 2 cốc giống nhau đổi chỗ / SAM2 lẫn nhãn vật chồng nhau."""
            valid = hand_masks[i] == 0; v = []; sil_u = np.zeros((H, W), bool); m_u = np.zeros((H, W), bool)
            for k, (sv, sf) in sims_iou.items():
                if not vis[i, k]:
                    continue
                Rm = Rot.from_quat(P[i, k, 3:7], scalar_first=True).as_matrix(); Vc = (sv @ Rm.T + P[i, k, :3]) @ R.T + t
                if (Vc[:, 2] <= 0.02).any():
                    return 0.0
                uvp = np.stack([K[0, 0] * Vc[:, 0] / Vc[:, 2] + K[0, 2], K[1, 1] * Vc[:, 1] / Vc[:, 2] + K[1, 2]], -1).round().astype(np.int32)
                sil = raster_sil(uvp, sf, (H, W)); m = labs[i] == k + 1
                v.append(((sil & m) & valid).sum() / max(((sil | m) & valid).sum(), 1)); sil_u |= sil; m_u |= m
            if not v:
                return 0.0
            return float(0.5 * np.mean(v) + 0.5 * ((sil_u & m_u) & valid).sum() / max(((sil_u | m_u) & valid).sum(), 1))

        obs_all = {}
        for i in range(min(n, 60)):
            D = load_depth(out, i); qa = []
            for k in range(len(names)):
                if vis[i, k]:
                    mk = cv2.erode((labs[i] == k + 1).astype(np.uint8), k9).astype(bool) & (hand_masks[i] == 0); qk = backproject(D, K, mk)
                    qa.append(qk[rng.choice(len(qk), min(3500, len(qk)), replace=False)] if len(qk) else qk)
            obs_all[i] = np.concatenate(qa) if qa else np.zeros((0, 3))
        cand = [i for i in obs_all if len(obs_all[i]) > 300 and vis[i, ko]]
        i0 = max(cand, key=lambda i: len(obs_all[i]) - 5 * i) if cand else 0
        Ra = align_z(nrm); best = None; mw0 = world_model_all(i0); oa0 = obs_all[i0]
        log(f"neo: frame {i0}, vật thấy được {[names[k] for k in range(len(names)) if vis[i0, k]]}, {len(oa0)} điểm stereo")
        for yaw in np.radians(np.arange(0, 360, 10)):
            R = Ra @ Rot.from_euler("z", yaw).as_matrix(); t = np.median(oa0, 0) - R @ mw0.mean(0)
            R, t, e = icp_obs_to_model(oa0, mw0, R, t, iters=40)
            iou = iou_all(R, t, i0); tilt = np.degrees(np.arccos(np.clip((R @ [0, 0, 1.0]) @ nrm, -1, 1)))
            cost = (1 - iou) + 10 * e + 0.002 * tilt
            if best is None or cost < best[0]:
                best = (cost, R, t, e, tilt, np.degrees(yaw), iou)
        _, Ri0, ti0, e0, tilt0, yaw0, iou0 = best
        log(f"neo camera (frame {i0}): IoU hình chiếu {iou0:.3f}, ICP {e0 * 1000:.1f} mm, lệch trọng lực {tilt0:.1f}°, yaw {yaw0:.0f}°")
        T_i0w = np.eye(4); T_i0w[:3, :3] = Ri0; T_i0w[:3, 3] = ti0                    # T(cam_i0 ← world)
        T_0w = np.linalg.inv(T_t0[i0]) @ T_i0w                                     # T(cam_0 ← world)
        Tcw = np.einsum("tij,jk->tik", T_t0, T_0w); Rs, ts = Tcw[:, :3, :3], Tcw[:, :3, 3]
        cam_info = {"mode": "mocap", "icp_mm": round(e0 * 1000, 1), "gravity_dev_deg": round(float(tilt0), 1), "yaw_deg": float(yaw0), "anchor_iou": round(float(iou0), 3)}

    # ---- (c) kiểm tra: ICP + IoU của vật chính (pose đang dùng) với camera ở từng frame
    model = models[ko]; sim = sims[ko]
    err = np.full(n, np.nan); ious = np.full(n, np.nan)
    for i in range(n):
        if not vis[i, ko]:
            continue
        Rm = Rot.from_quat(P[i, ko, 3:7], scalar_first=True).as_matrix(); Tc = np.eye(4); Tc[:3, :3] = Rs[i] @ Rm; Tc[:3, 3] = Rs[i] @ P[i, ko, :3] + ts[i]
        if i % 3 == 0:
            m = cv2.erode((labs[i] == ko + 1).astype(np.uint8), k9).astype(bool) & (hand_masks[i] == 0); q = backproject(load_depth(out, i), K, m)
            if len(q) > 300:
                q = q[rng.choice(len(q), min(3000, len(q)), replace=False)]
                d, _ = cKDTree(model[::2] @ Tc[:3, :3].T + Tc[:3, 3]).query(q); d = np.sort(d)[: int(0.8 * len(d))]; err[i] = float(np.sqrt(np.mean(d ** 2)))
        if i % 5 == 0:
            ious[i] = sil_iou(ko, Tc, i)
    ok = np.isfinite(err) & (err < 0.015)
    log(f"camera + pose vật chính: ICP trung vị {np.nanmedian(err) * 1000:.1f} mm, {ok[np.isfinite(err)].mean() if np.isfinite(err).any() else 0:.0%} frame < 15 mm; IoU hình chiếu trung vị {np.nanmedian(ious):.3f}")
    # T_world←cam rồi làm mượt (đầu người chuyển động mượt)
    Rwc = np.transpose(Rs, (0, 2, 1)); twc = -np.einsum("tij,tj->ti", Rwc, ts)
    w = min(9, n - (1 - n % 2)); w -= 1 - w % 2
    if w >= 5:
        twc = savgol_filter(twc, w, 2, axis=0, mode="nearest")
        rv = (Rot.from_matrix(Rwc[0]).inv() * Rot.from_matrix(Rwc)).as_rotvec()
        Rwc = (Rot.from_matrix(Rwc[0]) * Rot.from_rotvec(savgol_filter(rv, w, 2, axis=0, mode="nearest"))).as_matrix()

    # ---- tay 3D (hệ camera) → thế giới
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    kp = {"right": np.full((n, 21, 3), np.nan), "left": np.full((n, 21, 3), np.nan)}; bone = {"right": [], "left": []}
    for i in range(n):
        D = load_depth(out, i)
        for s, name in enumerate(("right", "left")):
            if not np.isfinite(uv[i, s]).all():
                continue
            zj = np.full(21, np.nan)
            for j in range(21):
                u_, v_ = int(round(uv[i, s, j, 0])), int(round(uv[i, s, j, 1]))
                patch = D[max(0, v_ - 3):v_ + 4, max(0, u_ - 3):u_ + 4]; patch = patch[patch > 0]
                if len(patch) >= 4:
                    zj[j] = np.median(patch)
            g = np.isfinite(zj)
            if g.sum() < 6:
                continue
            med = np.median(zj[g]); g &= np.abs(zj - med) < 0.06
            if g.sum() < 6:
                continue
            rel = hw[i, s, :, 2] - np.median(hw[i, s, g, 2])                  # world landmarks: mét thật, dấu +1
            z = np.median(zj[g]) + 0.008 + rel
            pc = np.stack([(uv[i, s, :, 0] - cx) / fx * z, (uv[i, s, :, 1] - cy) / fy * z, z], -1)
            kp[name][i] = pc @ Rwc[i].T + twc[i]
            bone[name].append(np.linalg.norm(pc[9] - pc[0]))
    # bỏ frame cổ tay nhảy (> 1.5 m/s so với hai phía)
    for name in kp:
        k_ = kp[name]; idx = np.flatnonzero(np.isfinite(k_[:, 0, 0]))
        if len(idx) > 4:
            v = np.linalg.norm(np.diff(k_[idx, 0], axis=0), axis=1) / np.diff(idx) * fps
            spike = np.r_[False, (v[:-1] > 1.5) & (v[1:] > 1.5), False]; k_[idx[spike]] = np.nan

    # ---- CHỈ chế độ mocap: frame không thấy vật có pose 0 → giữ pose frame hợp lệ gần nhất. Chế độ không mocap đã nội suy slerp trong
    #      postprocess; giữ gần nhất ở đây ghi đè thành bậc thang (bước xoay thìa tới 150° ở ep3) → bỏ qua.
    for k in (range(len(names)) if not a.no_mocap else []):
        idx = np.flatnonzero(vis[:, k])
        if len(idx) and len(idx) < n:
            near = idx[np.clip(np.searchsorted(idx, np.arange(n)), 0, len(idx) - 1)]
            near2 = idx[np.clip(np.searchsorted(idx, np.arange(n)) - 1, 0, len(idx) - 1)]
            pick = np.where(np.abs(near - np.arange(n)) <= np.abs(near2 - np.arange(n)), near, near2)
            bad = ~vis[:, k]; P[bad, k] = P[pick[bad], k]

    # ---- lấp khoảng trống tay KHI ĐANG CẦM VẬT: nội suy tay trong HỆ VẬT (vật chính) rồi đưa ra thế giới theo pose vật từng frame
    Rq_all = Rot.from_quat(P[:, ko, 3:7], scalar_first=True).as_matrix(); pq_all = P[:, ko, :3]
    tree_m = cKDTree(model); fill_info = {}
    for name in kp:
        k_ = kp[name]; vis_h = np.isfinite(k_[:, 0, 0]); n_fill = 0
        loc = np.full_like(k_, np.nan)
        loc[vis_h] = np.einsum("tji,tkj->tki", Rq_all[vis_h], k_[vis_h] - pq_all[vis_h, None])      # hệ vật: Rᵀ(p − t)
        near = np.zeros(n, bool)
        near[vis_h] = tree_m.query(loc[vis_h][:, [4, 8, 12, 16, 20]].reshape(-1, 3))[0].reshape(-1, 5).min(1) <= 0.05
        idx = np.flatnonzero(vis_h)
        for a_, b_ in zip(idx[:-1], idx[1:]):
            if b_ - a_ > 1 and (near[a_] or near[b_]):
                for t_ in range(a_ + 1, b_):
                    w_ = (t_ - a_) / (b_ - a_); L = (1 - w_) * loc[a_] + w_ * loc[b_]
                    k_[t_] = L @ Rq_all[t_].T + pq_all[t_]; n_fill += 1
        fill_info[name] = n_fill
    log(f"lấp tay theo hệ vật khi đang cầm: {fill_info} frame")

    # ---- xuất
    q_w = P[:, ko, 3:7]; p_w = P[:, ko, :3]
    if a.no_mocap:
        table_z = TABLE_Z
    else:
        Rm0 = Rot.from_quat(q_w[0], scalar_first=True).as_matrix(); table_z = float((np.asarray(sim.vertices) @ Rm0.T + p_w[0])[:, 2].min())
    cam0 = twc[0]
    # bệ đỡ: cuối clip vật nằm cao hơn mặt bàn (vd cốc đặt chồng vào cốc khác) → hộp đứng yên ngay dưới đáy vật, để sim có chỗ đặt
    sup = []
    RmT = Rot.from_quat(q_w[-1], scalar_first=True).as_matrix(); VT = np.asarray(sim.vertices) @ RmT.T + p_w[-1]
    h_end = float(VT[:, 2].min()) - table_z
    if h_end > 0.01:
        foot = VT[VT[:, 2] < VT[:, 2].min() + 0.005]; xy = foot[:, :2].mean(0)
        sup.append([0.05, 0.05, h_end, xy[0], xy[1], table_z + h_end / 2, 1, 0, 0, 0])
        log(f"bệ đỡ cuối clip: đáy vật cao {h_end * 100:.1f} cm trên bàn → hộp 5×5×{h_end * 100:.1f} cm tại {np.round(xy, 3)}")
    np.savez(out / "recon.npz", fps=fps, kp_right=kp["right"], kp_left=kp["left"], obj_pos=p_w, obj_wxyz=q_w,
             support_boxes=np.array(sup, float).reshape(-1, 10),
             mesh_path=str((out / f"{obj}_sim.obj").resolve()), table_z=table_z, origin=-cam0, cam_height=cam0[2] - table_z,
             cam_R_wc=Rwc, cam_t_wc=twc, intrinsics=np.array([fx, fy, cx, cy]), image_size=np.array([W, H]), object_name=obj,
             objects=np.array(names), obj_pos_all=P[:, :, :3], obj_wxyz_all=P[:, :, 3:7], obj_valid_all=vis,
             mesh_paths_all=np.array([str((out / f"{nm}_sim.obj").resolve()) for nm in names]), main_index=ko,
             pose_source="foundationpose" if a.no_mocap else "mocap")
    rep = {"episode": ep, "split": a.split, "pose_source": "foundationpose" if a.no_mocap else "mocap", "object": obj, "objects": names,
           "frames": n, "fps": fps, "table_z": round(table_z, 3), "camera": cam_info, "objects_quality": obj_quality,
           "check_iou_median": round(float(np.nanmedian(ious)), 3) if np.isfinite(ious).any() else None, "vo_inliers_median": int(np.median(vo_inl[1:])),
           "check_icp_mm_median": round(float(np.nanmedian(err) * 1000), 1) if np.isfinite(err).any() else None,
           "check_icp_ok_frac": round(float(ok[np.isfinite(err)].mean()), 3) if np.isfinite(err).any() else None,
           "hands": {nm: {"visible_frac": round(float(np.isfinite(kp[nm][:, 0, 0]).mean()), 3),
                          "wrist_to_middle_mcp_cm_median": round(float(np.median(bone[nm]) * 100), 1) if bone[nm] else None} for nm in kp},
           "relabelled_detections": int(n_relabel), "hand_frames_filled_in_object_frame": fill_info}
    json.dump(rep, open(out / "report.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(rep, indent=1, ensure_ascii=False)); log(f"→ {out / 'recon.npz'}")


if __name__ == "__main__":
    main()
