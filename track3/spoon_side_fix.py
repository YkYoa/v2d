"""Track 3 — sửa thìa bị lật 180° quanh cán (FoundationPose không phân biệt được hai mặt thìa dẹt). CPU, ~/v2d:
  m3/.venv/bin/python track3/spoon_side_fix.py [vào=recon.npz] [ra=recon_side0.npz] [ep ...]
Thìa có 2 cục đánh dấu đế đen lệch hai bên cán. Mỗi frame xét 24 góc lăn quanh cán: chỗ mô hình có cục phải tối trên ảnh; ưu tiên {giữ, lật 180}.
Pose có thể lệch ảnh 1–3 cm (lúc FP mất bám) → mỗi góc lăn được dịch ≤ 3 cm / xoay ≤ 16° trong ảnh, phạt theo độ dịch và phần cán rơi ngoài mask SAM2 của thìa.
Viterbi cả bài: điểm ảnh + phạt xoay nhanh giữa 2 frame. Một luật cho mọi bài có thìa, không chỉnh tay từng bài."""
import sys, glob, cv2, numpy as np, trimesh
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation as Rt
EPS = [3, 5, 6, 15, 16, 32, 33, 35, 36, 37]
SIG_LUM, SIG_DEG, PRIOR, CAP, N = 60.0, 4.0, 1.0, 4, 24   # độ sáng (0–255), độ xoay / frame, phạt góc lăn khác {0, 180}, chặn điểm ảnh, số góc lăn
SIG_SH, W_MASK = .007, 3.0                                  # độ dịch trong ảnh (m), phạt phần cán ngoài mask. Chọn trên ep 5 6 33 35 36 37 (67 frame đọc mắt) + ep 32 (35 frame); kiểm trên ep 3 15 16
ROT = np.radians([-16, -8, 0, 8, 16]); TH = np.arange(16, 256, 10); g_ = np.arange(-.03, .0301, .004); SH = np.array([(a, b) for a in g_ for b in g_ if a * a + b * b <= 9.01e-4])

def bumps(m):
    """2 điểm gốc cục đánh dấu trên cán (hệ vật) + tâm + trục dài."""
    V = np.asarray(m.vertices); c = V.mean(0); A = np.linalg.svd(V - c, full_matrices=False)[2]; q = (V - c) @ A.T
    b = np.linspace(q[:, 0].min(), q[:, 0].max(), 65); k = np.clip(np.digitize(q[:, 0], b) - 1, 0, 63); out = []
    for s in (1, -1):
        e = np.array([np.max(s * q[k == i, 1], initial=0) for i in range(64)]); base = np.array([np.median(e[max(0, i - 9):i + 10]) for i in range(64)])
        mid = np.arange(64); x = np.where((mid > 12) & (mid < 52), e - base, 0); i = int(x.argmax()); out.append((x[i], (b[i] + b[i + 1]) / 2, s * (base[i] + x[i] * .4)))
    P = np.array([c + A[0] * u + A[1] * w for _, u, w in out]); return P, [o[0] for o in out], c, A[0]

def p15(g, r):
    """Phân vị 15 của độ sáng trong ô vuông bán kính r, cho mọi điểm ảnh."""
    A = np.stack([cv2.boxFilter((g <= T).astype(np.float32), -1, (2 * r + 1,) * 2, borderType=cv2.BORDER_REPLICATE) for T in TH]) >= .15
    return np.where(A.any(0), TH[A.argmax(0)], 255).astype(np.float32)

def feats(e, src):
    D = f"/home/hoangpham/v2d/outputs/track3/eval_ep{e}"; z = dict(np.load(f"{D}/{src}", allow_pickle=True)); k = [str(o) for o in z["objects"]].index("wooden_spoon")
    m = trimesh.load(str(z["mesh_paths_all"][k]), force="mesh"); B, hgt, c, ax = bumps(m); G = [Rt.from_rotvec(2 * np.pi * i / N * ax) for i in range(N)]
    V = np.asarray(m.vertices); u = (V - c) @ ax; w = np.linalg.norm(np.cross(V - c, ax), axis=1); wd = lambda q: np.percentile(w[q], 90); sg = 1 if wd(u > np.percentile(u, 85)) > wd(u < np.percentile(u, 15)) else -1   # phía lòng thìa
    ub = (B - c) @ ax; tip = sg * np.abs(u[np.sign(u) == sg]).max(); line = np.array([c + ax * a for a in np.linspace(tip * .9, sg * (sg * ub).min(), 12)]); mid = (c + ax * ub.mean())[None]
    X = z["obj_pos_all"][:, k]; R = Rt.from_quat(z["obj_wxyz_all"][:, k][:, [1, 2, 3, 0]]); T = len(X); fr = sorted(glob.glob(f"{D}/frames/*.jpg")); fx, fy, cx, cy = z["intrinsics"]
    RR = [R * g for g in G]; XX = [X + R.apply(c) - r.apply(c) for r in RR]; L = np.zeros((T, N)); Ro = np.array([[[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]] for a in ROT])
    pen = (np.linalg.norm(SH, axis=1) / SIG_SH) ** 2 / 2 + ((ROT / np.radians(8)) ** 2 / 2)[:, None]
    for t in range(T):
        im = cv2.GaussianBlur(cv2.imread(fr[t], 0), (0, 0), 1.0); H, W = im.shape; M = cv2.dilate((cv2.imread(f"{D}/sam2/{t:06d}.png", 0) == k + 1).astype(np.uint8), np.ones((3, 3), np.uint8))
        pj = lambda P: (lambda q: (np.stack([fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy], -1), q[:, 2].mean()))((P - z["cam_t_wc"][t]) @ z["cam_R_wc"][t])
        pm, d = pj(R[t].apply(mid) + X[t]); D15 = p15(im, max(3, int(fx * .008 / d)))
        def look(I, P, miss):                                                            # I tại các điểm P sau mọi phép dịch / xoay trong ảnh: [xoay, dịch, điểm]
            q = np.round((pm + np.einsum("rij,pj->rpi", Ro, P - pm))[:, None] + SH[None, :, None] * fx / d).astype(int); ok = (q[..., 0] >= 0) & (q[..., 0] < W) & (q[..., 1] >= 0) & (q[..., 1] < H)
            return np.where(ok, I[q[..., 1].clip(0, H - 1), q[..., 0].clip(0, W - 1)], miss)
        with np.errstate(all="ignore"): out = np.nan_to_num(1 - np.nanmean(look(M.astype(float), pj(R[t].apply(line) + X[t])[0], np.nan), -1)) if M.sum() > 150 else 0
        for s in range(N): L[t, s] = (look(D15, pj(RR[s][t].apply(B) + XX[s][t])[0], 110).mean(-1) / SIG_LUM + pen + W_MASK * out).min()
    return z, k, c, G, X, R, RR, XX, L

def solve(L, RR, G):
    T = len(L); ang = np.arange(N) * 360 / N; off = np.minimum(ang % 180, 180 - ang % 180)          # lệch khỏi {giữ, lật}
    U = np.clip(L - L.min(1, keepdims=True), 0, CAP) + np.minimum(off / 90, 1) * PRIOR
    C = U[0].copy(); bk = np.zeros((T, N), int)
    for t in range(1, T):
        A = RR[0][t - 1].inv() * RR[0][t]                                                 # bước xoay gốc; trạng thái a→b: G_a⁻¹·A·G_b
        Mt = C[:, None] + np.degrees([(G[a].inv() * A * Rt.concatenate(G)).magnitude() for a in range(N)]) / SIG_DEG; bk[t] = Mt.argmin(0); C = Mt.min(0) + U[t]
    s = np.zeros(T, int); s[-1] = C.argmin()
    for t in range(T - 1, 0, -1): s[t - 1] = bk[t, s[t]]
    return s, ang

def run(a):
    e, src, dst = a; D = f"/home/hoangpham/v2d/outputs/track3/eval_ep{e}"; z, k, c, G, X, R, RR, XX, L = feats(e, src); s, ang = solve(L, RR, G); T = len(L)
    q = np.array([RR[s[t]][t].as_quat() for t in range(T)]); x = np.array([XX[s[t]][t] for t in range(T)])
    Q = Rt.from_quat(q); w = np.exp(-.5 * (np.arange(-3, 4) / 1.2) ** 2)
    sm = [t for t in range(T) if len(set(s[max(t - 3, 0):t + 4])) > 1]                    # chỉ làm mượt quanh chỗ đổi góc lăn (bước 15°)
    q2 = q.copy(); x2 = x.copy()
    for t in sm:
        i = np.clip(np.arange(t - 3, t + 4), 0, T - 1); r = Q[i].mean(w); q2[t] = r.as_quat(); x2[t] = x[t] + Q[t].apply(c) - r.apply(c)
    z["obj_pos_all"][:, k] = x2; z["obj_wxyz_all"][:, k] = q2[:, [3, 0, 1, 2]]
    if int(z["main_index"]) == k: z["obj_pos"], z["obj_wxyz"] = z["obj_pos_all"][:, k].copy(), z["obj_wxyz_all"][:, k].copy()
    z["spoon_flipped"] = (np.abs((ang[s] + 180) % 360 - 180) > 90).astype(int); z["spoon_roll_deg"] = ang[s]; np.savez(f"{D}/{dst}", **z); mx = lambda R: np.degrees((R[:-1].inv() * R[1:]).magnitude())
    n = np.arange(T); f = z["spoon_flipped"]; p = mx(Rt.from_quat(q2))
    return f"ep{e:<3} lật {100*f.mean():3.0f}% frame, đổi tại {(np.flatnonzero(np.diff(f))+1).tolist()} | điểm ảnh {np.median(L[:,0]):.2f} → {np.median(L[n,s]):.2f} | xoay/frame max {mx(R).max():.0f} → {p.max():.0f}°, tổng {mx(R).sum():.0f} → {p.sum():.0f}°"

if __name__ == "__main__":
    cv2.setNumThreads(1)
    a = sys.argv[1:]; f = [x for x in a if x.endswith(".npz")]; src, dst = (f + ["recon.npz", "recon_side0.npz"][len(f):])[:2]; eps = [int(x) for x in a if x.isdigit()] or EPS
    with ProcessPoolExecutor(10) as ex: [print(r) for r in ex.map(run, [(e, src, dst) for e in eps])]
