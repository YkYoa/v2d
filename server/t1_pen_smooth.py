"""Bước 1: giảm giật vật và người mà không làm mất chuyển động nhanh thật. Một luật, một bộ tham số cho mọi đoạn.
Tìm quỹ đạo x cực tiểu  Σ ρ((x−z)/σ) + Σ ρ(Δ³x/q):  σ = nhiễu tự đo của từng đoạn, từng trục (nhiễu nhiều thì làm mượt mạnh); q = độ đổi gia tốc của tay người (cố định);
ρ là hàm Student-t nên frame nhảy bị bỏ qua, còn cú ném/va chạm (Δ³ lớn ở vài frame) vẫn được giữ. Vị trí làm trong toạ độ tia nhìn (x/z, y/z, log z) vì nhiễu độ sâu lớn hơn nhiễu ngang."""
from t1_pen_lib import *
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation as Ro
P0 = dict(q=.0025, qz=.001, qr=.1, nu=4., rest_r=1.2, rest_a=4., rest_n=20, rest_m=8, qb=.03, qa=.1, body=True, floor=.05)

def noise(z, t):
    """σ đo được: MAD của sai phân bậc 3 (chuyển động thật gần như bằng 0 ở bậc này)"""
    ok = (t[3:] - t[:-3]) == 3; d = z[3:] - 3 * z[2:-1] + 3 * z[1:-2] - z[:-3]; d = d[ok] if ok.sum() > 10 else d; return 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0) / np.sqrt(20)
def solve(z, t, sig, q, nu=4., it=12, w0=None):
    """z [N,D] ở các frame t (được phép đứt quãng) → [N,D] đã làm mượt; mỗi cột có σ riêng, trọng số chung cho cả nhóm cột"""
    n = t[-1] - t[0] + 1; i = t - t[0]; D = z.shape[1]; w = np.ones(len(z)) if w0 is None else w0.copy(); u = np.ones(max(n - 3, 0)); K = np.array([-1., 3, -3, 1]); x = z.copy()
    if n < 6: return z.copy()
    for _ in range(it):
        X = np.zeros((n, D))
        for d in range(D):
            A = np.zeros((4, n)); A[3, i] += w / sig[d] ** 2; A[3] += 1e-9 / sig[d] ** 2
            for a in range(4):
                for b in range(a, 4): A[3 - (b - a), b:b + n - 3] += K[a] * K[b] * u / q[d] ** 2
            r = np.zeros(n); r[i] = w * z[:, d] / sig[d] ** 2; X[:, d] = solveh_banded(A, r)
        x = X[i]; e = (((x - z) / sig) ** 2).sum(1); j = ((X[3:] - 3 * X[2:-1] + 3 * X[1:-2] - X[:-3]) / q); w = (nu + D) / (nu + e) * (1 if w0 is None else w0); u = (nu + D) / (nu + (j ** 2).sum(1))
    return x
def ray(t): return np.c_[t[:, :2] / t[:, 2:], np.log(t[:, 2])]
def unray(r): z = np.exp(r[:, 2:]); return np.c_[r[:, :2] * z, z]
def rest(t, R, fr, size, p):
    """các đoạn vật thật sự nằm yên: ≥ rest_n frame liền, tâm ở trong bán kính rest_r cm (bỏ qua nhiễu độ sâu ×2) và hướng lệch < rest_a độ"""
    out, a, N = [], 0, len(t); zm = t[:, 2]
    while a < N - p["rest_n"]:
        b = a + p["rest_n"]
        def ok(b): c = np.median(t[a:b], 0); d = (t[a:b] - c) * 100 / [1, 1, 2]; m = Ro.from_matrix(R[a:b]).mean(); return np.linalg.norm(d, axis=1).max() < p["rest_r"] and np.rad2deg((m.inv() * Ro.from_matrix(R[a:b])).magnitude()).max() < p["rest_a"]
        if fr[b - 1] - fr[a] > 2 * p["rest_n"] or not ok(b): a += 5; continue
        while b < N and ok(min(b + 10, N)): b = min(b + 10, N)
        out.append((a, b)); a = b
    return out
def smooth_obj(c, **kw):
    p = {**P0, **kw}; fr = c["frames"]; t, R = c["t"], c["R"]; z = np.median(t[:, 2]); r = ray(t) * z * 100                             # đơn vị gần bằng cm
    s = np.maximum(noise(r, fr), p["floor"]); X = np.c_[solve(r[:, :2], fr, s[:2], [p["q"]] * 2, p["nu"]), solve(r[:, 2:], fr, s[2:], [p["qz"]], p["nu"])]; x = unray(X / z / 100)
    q = Ro.from_matrix(R).as_quat(); q *= np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])[:, None]; L = np.linalg.norm(np.ptp(c["V"], 0)) * c["s"] * 100 / 2; f = 2 * np.rad2deg(1)          # quaternion → độ
    sr = np.maximum(np.full(4, noise(q * f, fr).max()), .1); q = solve(q * f, fr, sr, [p["qr"]] * 4, p["nu"]); Q = Ro.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)); R2 = Q.as_matrix()
    seg = rest(x, R2, fr, L, p)
    if seg:                                                            # nằm yên: thay số đo bằng một giá trị duy nhất rồi giải lại, hai đầu đoạn vẫn nối trơn
        r2, q2, w = X.copy(), q.copy(), np.full(len(fr), 1.)
        for a, b in seg: r2[a:b] = np.median(r[a:b], 0); m = Q[a:b].mean().as_quat() * f; r2[a:b, 2] = np.median(X[a:b, 2]); q2[a:b] = m * np.sign((m * q[a:b]).sum(1, keepdims=True)); w[a:b] = 50
        for a, b in seg:                                               # bỏ số đo ở rest_m frame sát mỗi mép (trừ đầu/cuối đoạn) để hai quãng nằm yên cạnh nhau không nối bằng cú nhảy 1 frame
            if a > 0: w[a:a + p["rest_m"]] = 0
            if b < len(fr): w[b - p["rest_m"]:b] = 0
        X = np.c_[solve(r2[:, :2], fr, s[:2], [p["q"]] * 2, p["nu"], w0=w), solve(r2[:, 2:], fr, s[2:], [p["qz"]], p["nu"], w0=w)]; q = solve(q2, fr, sr, [p["qr"]] * 4, p["nu"], w0=w); x = unray(X / z / 100); R2 = Ro.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    return dict(c, t=x, R=R2), dict(sig=s, sr=sr[0], rest=sum(b - a for a, b in seg) / len(fr), nrest=len(seg))
def smooth_body(c, **kw):
    """người: cùng bộ lọc trên khớp hông (tia nhìn) và trên từng góc khớp"""
    p = {**P0, **kw}; fr = c["frames"]; po = c["pose"].copy(); _, J = body(po[:1], c["scales"], c["shape"], [0]); e = po[:1].copy(); e[0, 0] += 1; k = np.linalg.norm(body(e, c["scales"], c["shape"], [0])[1][0, 1] - J[0, 1])   # mét trên 1 đơn vị tịnh tiến
    S = np.array([1, -1, -1.]); T = po[:, :3] * k * S; o = J[0, 1] - T[0]; t = T + o; z = np.median(t[:, 2]); r = ray(t) * z * 100; s = np.maximum(noise(r, fr), p["floor"])
    x = unray(np.c_[solve(r[:, :2], fr, s[:2], [p["qb"]] * 2, p["nu"]), solve(r[:, 2:], fr, s[2:], [p["qb"] / 2], p["nu"])] / z / 100); po[:, :3] = (x - o) * S / k
    a = np.unwrap(po[:, 3:], axis=0) * np.rad2deg(1); g = np.maximum(noise(a, fr), .05); po[:, 3:] = np.concatenate([solve(a[:, i:i + 1], fr, g[i:i + 1], [p["qa"]], p["nu"], it=6) for i in range(a.shape[1])], 1) / np.rad2deg(1)
    d = {k: v for k, v in c.items() if k not in ("hv", "j")}; return dict(d, pose=po)
