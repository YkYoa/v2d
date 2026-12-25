"""Bước 2 (luôn chạy cuối): tách tay ra khỏi vật bằng dịch chuyển nhỏ nhất và trơn theo thời gian. Không đổi mesh, không đổi cỡ, không dịch từng frame riêng lẻ.
Ẩn số: độ lệch vật d(t) và độ lệch từng bàn tay e(t), cm.  Cực tiểu  A·Σ relu(độ_sâu + lề)² + wo|d|² + wh|e|² + So|Δ²d|² + Sh|Δ²e|².
Tay ôm quanh vật (ống, tay cầm) thì dịch cả bàn tay không gỡ được, nên còn cho các khớp ngón mở nhẹ: δθ(t), phạt wf|δθ|² + Sf|Δ²δθ|², tối đa ~fmax rad.
Độ lệch tay được thực hiện bằng các góc khớp cánh tay của MHR (bài toán ngược có hãm), nên người vẫn là một cơ thể MHR hợp lệ."""
from t1_pen_lib import *
import scipy.ndimage as nd
from t1_pen_smooth import rest, P0
P1 = dict(margin=.3, A=30., wo=1., wh=1., wr=.5, So=100., Sh=50., it=100, every=4, use_obj=True, use_hand=True, use_fing=True, wf=.05, Sf=20., fmax=.6, dmax=3.)

def sdf(c, n=100, r=.02):
    """lưới độ sâu có dấu (m, dương = bên trong) trong hệ mesh nhân scale. Mesh CARI4D/SAM3D là vỏ rỗng (thành dày ~7 mm): coi vật là ĐẶC, tức mọi chỗ không đi tới được từ bên ngoài, để tay luôn bị đẩy ra ngoài chứ không lọt vào trong lòng.
    'Đi tới được' nghĩa là quả cầu bán kính r lọt vào được: lõi ống lăn, khe hở nhỏ của lưới đều tính là bên trong"""
    pad = r + .012
    F = c["F"]; V = c["V"] * c["s"]; v = [np.ascontiguousarray(V[F[:, k]]) for k in range(3)]; k = np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0]), axis=1) > 1e-14; v = [np.ascontiguousarray(x[k]) for x in v]
    lo, hi = V.min(0) - pad, V.max(0) + pad; h = max((hi - lo).max() / n, .003); N = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 4); G = lo + h * np.stack(np.meshgrid(*[np.arange(x) for x in N], indexing="ij"), -1).reshape(-1, 3)
    w, d = PEN._PENETRATION_KERNELS; D = d(G, *v).reshape(N); wall = (np.abs(w(G, *v)) > .5).reshape(N)
    lab, _ = nd.label(~wall & (D > r)); C = lab == lab[0, 0, 0]; out = (nd.distance_transform_edt(~C) * h <= r) & ~wall; sol = ~out       # C = chỗ đặt được tâm quả cầu, nối với góc lưới
    e, i = nd.distance_transform_edt(sol, return_indices=True); S = np.where(sol, np.maximum(e * h - np.minimum(D[tuple(i)], h), 0), -D); return S, lo, h, float((sol & ~wall).sum() / max(sol.sum(), 1))
def sample(g, x):
    D, lo, h = g; N = torch.tensor(D.shape); u = (x - lo) / h; ins = ((u >= 0) & (u <= N - 1.001)).all(-1); u = torch.minimum(u.clamp(min=0), N - 1.001); i = u.long(); f = u - i; o = 0
    for a in range(8):
        b = torch.tensor([a >> 2 & 1, a >> 1 & 1, a & 1]); j = i + b; o = o + D[j[..., 0], j[..., 1], j[..., 2]] * torch.where(b.bool(), f, 1 - f).prod(-1)
    return torch.where(ins, o, torch.full_like(o, -1.))
def d2(x, fr): ok = torch.tensor((fr[2:] - fr[:-2]) == 2); return (x[:-2] - 2 * x[1:-1] + x[2:])[ok]

def arm(c, e):
    """e [T,2,3] m → pose mới: góc cánh tay sao cho cổ tay dịch e, giữ hướng bàn tay; 2 vòng Gauss–Newton có hãm"""
    po = c["pose"].copy(); m = mhr(); T = len(po); t0 = T // 2; act = [t for t in range(T) if np.abs(e[t]).max() > 1e-5]
    if not hasattr(m, "arm"):                                          # tham số pose nào chỉ quay cánh tay: làm cổ tay này dịch mà hông, đầu và tay kia đứng yên
        B = np.repeat(po[t0:t0 + 1], 137, 0); B[np.arange(136), np.arange(136)] += .05; J = body(B, c["scales"], c["shape"], [0])[1]; D = np.linalg.norm(J[:136] - J[136], axis=2); m.arm = []
        for w, o in ((42, 78), (78, 42)): m.arm.append([i for i in range(3, 136) if D[i, w] > 1e-4 and D[i, o] < 1e-6 and D[i, 1] < 1e-6 and D[i, 113] < 1e-6])
    H = (m.hands[:m.nh][::40], m.hands[m.nh:][::40]); al = np.concatenate(H); n0 = len(H[0])
    if not act: return po
    act = np.array(act); goal = body(po[act], c["scales"], c["shape"], al)[0]; goal[:, :n0] += e[act, 0][:, None]; goal[:, n0:] += e[act, 1][:, None]
    sl = (slice(0, n0), slice(n0, None)); f = lambda q: body(q, c["scales"], c["shape"], al)[0]; cur = f(po[act]); J = [[], []]
    for a, b in zip(*m.arm):                                           # hai tay độc lập nên thử chung một lượt; đạo hàm tính một lần, dùng cho cả hai vòng
        q = po[act].copy(); q[:, [a, b]] += 1e-2; y = (f(q) - cur) / 1e-2
        for s in (0, 1): J[s].append(y[:, sl[s]].reshape(len(act), -1))
    for k in range(2):
        for s in (0, 1): Jc = np.stack(J[s], 2); r = (goal[:, sl[s]] - cur[:, sl[s]]).reshape(len(act), -1); n = Jc.shape[1]; I = m.arm[s]; po[np.ix_(act, I)] += np.linalg.solve(np.einsum("tki,tkj->tij", Jc, Jc) / n + 1e-5 * np.eye(len(I)), np.einsum("tki,tk->ti", Jc, r)[..., None] / n)[..., 0]
        if k == 0: cur = f(po[act])
    return po
def fingers(c, act, ix):
    """đạo hàm (m/rad) của các đỉnh bàn tay ix theo từng tham số khớp ngón, ở các frame act; hai tay thử chung một lượt"""
    m = mhr(); po = c["pose"]; f = lambda q, i=m.hands[ix]: body(q, c["scales"], c["shape"], i)
    if not hasattr(m, "fing"):                                         # tham số chỉ làm động ngón: đỉnh tay dịch mà cổ tay đứng yên
        B = np.repeat(po[len(po) // 2][None], 137, 0); B[np.arange(136), np.arange(136)] += .05; V, J = f(B, m.hands); D = np.linalg.norm(V[:136] - V[136], axis=2); K = np.linalg.norm(J[:136] - J[136], axis=2); m.fing = [[i for i in range(3, 136) if D[i, sl].max() > 1e-4 and K[i, 42] < 1e-6 and K[i, 78] < 1e-6 and K[i, 1] < 1e-6 and D[i, ot].max() < 1e-6] for sl, ot in ((slice(0, m.nh), slice(m.nh, None)), (slice(m.nh, None), slice(0, m.nh)))]
    v0 = f(po[act])[0]; out = []
    for a, b in zip(*m.fing): q = po[act].copy(); q[:, [a, b]] += .05; out.append((f(q)[0] - v0) / .05)
    return np.stack(out, 2).astype(np.float32)                         # [n, đỉnh, K, 3]
def push(c, g=None, **kw):
    p = {**P1, **kw}; g = g or sdf(c); G = (torch.tensor(g[0]).float() * 100, torch.tensor(g[1]).float(), float(g[2])); H = hands(c); nh = mhr().nh; ix = np.r_[np.arange(0, nh, p["every"]), np.arange(nh, H.shape[1], p["every"])]; T = len(H); fr = c["frames"]
    R = torch.tensor(c["R"]).float(); L = torch.einsum("tpi,tij->tpj", torch.tensor(H[:, ix] - c["t"][:, None]).float(), R); ti, vi = torch.nonzero(sample(G, L) > -p["dmax"], as_tuple=True)          # chỉ giữ các cặp (frame, đỉnh) ở gần vật
    if not len(ti): return dict(c), dict(obj=0., objmax=0., hand=0., handmax=0.)
    W = torch.full((T, 1), float(p["wo"]))                             # vật đang nằm yên thì giữ yên (nặng thêm wr), để tay nhường
    for a, b in rest(c["t"], c["R"], fr, 0, P0): W[a:b] += p["wr"]
    hi = torch.tensor((ix >= nh).astype(int))[vi]; L = L[ti, vi]; Rt = R[ti]; U = 8.; Jf = None                                                                                          # ẩn ngón f tính bằng cm ở đầu ngón (1 rad ≈ 8 cm)
    if p["use_fing"]: act = np.unique(ti.numpy()); pos = np.full(T, -1); pos[act] = np.arange(len(act)); Jf = torch.tensor(fingers(c, act, ix))[torch.tensor(pos)[ti], vi]; Jf = torch.einsum("pki,pij->pkj", Jf, Rt) / U
    d = torch.zeros(T, 3, requires_grad=True); e = torch.zeros(T, 2, 3, requires_grad=True); f = torch.zeros(T, 2, Jf.shape[1] if Jf is not None else 1, requires_grad=True)
    o = torch.optim.LBFGS([x for x, u in ((d, p["use_obj"]), (e, p["use_hand"]), (f, p["use_fing"])) if u], lr=1, max_iter=p["it"], history_size=20, line_search_fn="strong_wolfe", tolerance_change=1e-6)
    def loss():
        x = L + torch.einsum("pi,pij->pj", e[ti, hi] - d[ti], Rt) / 100; l = 0
        if Jf is not None: x = x + torch.einsum("pk,pkj->pj", f[ti, hi], Jf); l = p["wf"] * (f ** 2).sum() + p["Sf"] * (d2(f, fr) ** 2).sum() + 10 * (torch.relu(f.abs() / U - p["fmax"]) ** 2).sum() * U ** 2
        q = torch.relu(sample(G, x) + p["margin"]); return l + p["A"] * (q ** 2).sum() / len(ix) * 100 + (W * d ** 2).sum() + p["wh"] * (e ** 2).sum() + p["So"] * (d2(d, fr) ** 2).sum() + p["Sh"] * (d2(e, fr) ** 2).sum()
    def clo(): o.zero_grad(); l = loss(); l.backward(); return l
    o.step(clo); D, E, F = (x.detach().numpy().astype(float) for x in (d, e, f)); out = dict({a: b for a, b in c.items() if a not in ("hv", "j")}, t=c["t"] + D / 100); n = lambda x: np.linalg.norm(x, axis=-1); i = dict(obj=n(D).mean(), objmax=n(D).max(), hand=n(E).mean(), handmax=n(E).max())
    if p["use_hand"]: out["pose"] = arm(c, E / 100)
    if p["use_fing"]:
        out["pose"] = out["pose"].copy(); i["ngón"] = np.rad2deg(np.abs(F).max(-1).max() / U)
        for s in (0, 1): out["pose"][:, mhr().fing[s]] += F[:, s] / U
    return out, i
