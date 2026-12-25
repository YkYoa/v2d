"""Động học G1 + Sharpa bằng numpy (không cần GPU): đọc URDF ghép, FK cho mọi khung, IK cánh tay theo cả quỹ đạo (mượt, trong giới hạn khớp, khuỷu không chạm bàn)."""
import os, xml.etree.ElementTree as E, numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation as Rt
URDF = os.path.expanduser("~/v2d/video_to_data/robotic_grounding/flash_chord/src/flash_chord/assets/urdfs/g1_sharpa/g1_sharpa_58dof.urdf")
SIDES = ("left", "right"); ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
f = lambda s: np.array([float(x) for x in (s or "0 0 0").split()]); skew = lambda a: np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

class Robot:
    def __init__(s, path=URDF):
        r = E.parse(path).getroot(); s.J = {}; s.mass = {}
        for j in r.findall("joint"):
            o, l, a = j.find("origin"), j.find("limit"), j.find("axis")
            s.J[j.find("child").get("link")] = dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), xyz=f(o.get("xyz")), R=Rt.from_euler("xyz", f(o.get("rpy"))).as_matrix(),
                axis=f(a.get("xyz")) if a is not None else None, lim=(float(l.get("lower")), float(l.get("upper")), float(l.get("effort")), float(l.get("velocity"))) if l is not None else None)
        for l in r.findall("link"):
            i = l.find("inertial")
            if i is not None: s.mass[l.get("name")] = (float(i.find("mass").get("value")), f(i.find("origin").get("xyz") if i.find("origin") is not None else None))
        s.joints = [j["name"] for j in s.J.values() if j["type"] != "fixed"]; s.lim = {j["name"]: j["lim"] for j in s.J.values() if j["lim"]}
    def path(s, link, base="root"):
        out = []
        while link != base: out.append(s.J[link]); link = s.J[link]["parent"]
        return out[::-1]
    def fk(s, q, links):                                                 # q: {tên khớp: (T,)} → {link: (p, R)}
        T = len(next(iter(q.values()))); C = {"root": (np.zeros((T, 3)), np.broadcast_to(np.eye(3), (T, 3, 3)))}
        def go(l):
            if l in C: return C[l]
            j = s.J[l]; p, R = go(j["parent"]); p = p + R @ j["xyz"]; R = R @ j["R"]
            if j["type"] != "fixed": R = R @ Rt.from_rotvec(np.asarray(q[j["name"]])[:, None] * j["axis"]).as_matrix()
            C[l] = (p, R); return C[l]
        return {l: go(l) for l in links}

class Arm:
    """Chuỗi 7 khớp torso_link → bàn tay Sharpa; mọi thứ tính trong khung torso."""
    def __init__(s, rob, side):
        s.C = []; s.names = []; P = np.zeros(3); R = np.eye(3)
        for j in rob.path(f"{side}_hand_C_MC", "torso_link"):
            P = P + R @ j["xyz"]; R = R @ j["R"]
            if j["type"] != "fixed": s.C.append((P, R, j["axis"], skew(j["axis"]))); s.names.append(j["name"]); P, R = np.zeros(3), np.eye(3)
        s.end = (P, R); s.lo, s.hi, s.eff, s.vel = np.array([rob.lim[n] for n in s.names]).T; assert len(s.C) == 7
    def fk(s, q):
        n = len(q); R = np.broadcast_to(np.eye(3), (n, 3, 3)); p = np.zeros((n, 3)); ax, ps = [], []
        for i, (o, Ro, a, K) in enumerate(s.C):
            p = p + R @ o; R = R @ Ro; ax.append(R @ a); ps.append(p); c, si = np.cos(q[:, i]), np.sin(q[:, i]); R = R @ (np.eye(3) + si[:, None, None] * K + (1 - c)[:, None, None] * (K @ K))
        return p + R @ s.end[0], R @ s.end[1], np.stack(ax, 1), np.stack(ps, 1)
    def err(s, q, P, R): p, r, _, _ = s.fk(q); return np.linalg.norm(P - p, axis=1) * 100, np.degrees(Rt.from_matrix(R @ r.transpose(0, 2, 1)).magnitude())
    def ik_frames(s, P, R, it=40, seeds=3):                              # từng frame độc lập — dùng để dò chỗ đứng
        mid = np.clip([0, 0, 0, .8, 0, 0, 0], s.lo, s.hi); rng = np.random.default_rng(0); best = None
        for k in range(seeds):
            q = np.tile(mid if k == 0 else rng.uniform(s.lo * .6, s.hi * .6), (len(P), 1))
            for _ in range(it):
                p, r, ax, ps = s.fk(q); e = np.concatenate([P - p, .15 * Rt.from_matrix(R @ r.transpose(0, 2, 1)).as_rotvec()], 1); J = np.concatenate([np.cross(ax, p[:, None] - ps), .15 * ax], 2)
                q = np.clip(q + np.clip(np.einsum("nij,nj->ni", J, np.linalg.solve(J.transpose(0, 2, 1) @ J + 1e-4 * np.eye(6), e[..., None])[..., 0]), -.3, .3), s.lo, s.hi)
            d, a = s.err(q, P, R); c = d + a / 5
            best = [d, a, c] if best is None else [np.where(c < best[2], x, y) for x, y in zip((d, a, c), best)]
        return best[0], best[1]
    def ik_track(s, P, R, fps, up, tab, w, seeds=8, it=60):              # cả quỹ đạo: Gauss–Newton dải băng. up,tab: pháp tuyến và cao độ mặt bàn trong khung torso; w: trọng số bám từng frame
        T = len(P); rng = np.random.default_rng(0); best = None; SP, SR, SV, SA, CL, SC, BD = .004, .07, 2.5, 25.0, .055, .004, .15
        D = np.zeros((3, T * 7)); I = np.arange(T)                       # phần mượt (vận tốc + gia tốc), giống nhau cho mọi khớp
        H1 = np.zeros((T, 3))
        for c, s_ in (((-1, 1), fps / SV), ((1, -2, 1), fps * fps / SA)):
            k = len(c)
            for t in range(T - k + 1):
                for a in range(k):
                    for b in range(a, k): H1[t + b, b - a] += c[a] * c[b] * s_ * s_
        mid = np.clip([0, 0, 0, .8, 0, 0, 0], s.lo, s.hi)
        for k in range(seeds):
            q = np.tile(mid if k == 0 else rng.uniform(s.lo * .6, s.hi * .6), (T, 1)); lam = 1e-1
            def cost(q, full=False):
                p, r, ax, ps = s.fk(q); ep = (P - p) / SP; er = Rt.from_matrix(R @ r.transpose(0, 2, 1)).as_rotvec() / SR; m = np.sqrt((ep ** 2).sum(1) + (er ** 2).sum(1)); g = w / np.sqrt(1 + (m / 6) ** 2)  # chịu được frame với không tới
                z = np.minimum(ps[:, 3:] @ up - tab - CL, 0) / SC; hz = ps[:, 3:] * [1, 1, 0]; dn = np.linalg.norm(hz, axis=2) + 1e-6; bd = np.where(ps[:, 3:, 2] > -.05, np.minimum(dn - BD, 0), 0) / SC; v = np.diff(q, axis=0) * fps / SV; a = np.diff(q, 2, axis=0) * fps ** 2 / SA
                C = (w * 36 * (np.sqrt(1 + (m / 6) ** 2) - 1) * 2).sum() + (z ** 2).sum() + (bd ** 2).sum() + (v ** 2).sum() + (a ** 2).sum() + 1e-2 * ((q - mid) ** 2).sum()
                return (C, p, ax, ps, ep, er, g, z, bd, hz / dn[..., None]) if full else C
            for _ in range(it):
                C, p, ax, ps, ep, er, g, z, bd, nb = cost(q, True); J = np.concatenate([np.cross(ax, p[:, None] - ps) / SP, ax / SR], 2); e = np.concatenate([ep, er], 1)
                A = np.einsum("nij,nkj,n->nik", J, J, g); b = np.einsum("nij,nj,n->ni", J, e, g)
                for m_ in range(4):                                       # khuỷu, 3 khớp cổ tay phải cao hơn mặt bàn 5 cm
                    j = np.where(np.arange(7) < 3 + m_, np.cross(ax, ps[:, 3 + m_][:, None] - ps) @ up / SC, 0) * (z[:, m_] < 0)[:, None]; A += j[:, :, None] * j[:, None, :]; b -= j * z[:, m_][:, None]
                    j = np.where(np.arange(7) < 3 + m_, np.einsum("nij,nj->ni", np.cross(ax, ps[:, 3 + m_][:, None] - ps), nb[:, m_]) / SC, 0) * (bd[:, m_] < 0)[:, None]; A += j[:, :, None] * j[:, None, :]; b -= j * bd[:, m_][:, None]   # và cách trục thân 15 cm
                A += np.eye(7) * 1e-2; b -= 1e-2 * (q - mid)
                L = lambda x: sum(np.einsum("t,tj->tj", H1[:, d], x) if d == 0 else np.pad(H1[d:, d, None] * x[:-d], ((d, 0), (0, 0))) + np.pad(H1[d:, d, None] * x[d:], ((0, d), (0, 0))) for d in range(3)); b -= L(q)
                for _t in range(6):
                    B = np.zeros((15, T * 7)); M = A + np.eye(7) * lam * np.maximum(np.einsum("nii->ni", A), 1.0)[:, None]
                    for i in range(7):
                        for j_ in range(i, 7): B[14 - (j_ - i), np.arange(T) * 7 + j_] = M[:, i, j_]
                        for d in range(3): B[14 - 7 * d, np.arange(d, T) * 7 + i] += H1[d:, d]
                    qn = np.clip(q + np.clip(solveh_banded(B, b.ravel()).reshape(T, 7), -.4, .4), s.lo + .01, s.hi - .01); Cn = cost(qn)
                    if Cn < C: lam = max(lam / 5, 1e-6); break
                    lam *= 5
                else: break
                q = qn
                if C - Cn < 1e-4 * C: break
            Cf = cost(q)
            if best is None or Cf < best[0]: best = (Cf, q)
        return best[1]
