"""Thư viện chung cho bước hậu xử lý cuối của Track 1 (giảm giật vật + giảm xuyên tay–vật). Chỉ CPU. Chạy ở ~/v2d/m3 với PYTHONPATH=outputs/t1pen/site (numba cài riêng, không đụng .venv).
Một "clip" là dict: pose, scales, shape, R [T,3,3], t [T,3], s, V, F (mesh vật), frames (số frame thật, có thể đứt quãng)."""
import os, sys, json, importlib.util, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, torch, trimesh
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2))); KIT = Path("kit/v2d_submission_kit")

def kit(n):
    p = importlib.util.spec_from_file_location(n.replace("-", ""), KIT / f"metric_code/track_1/{n}.py"); m = importlib.util.module_from_spec(p); p.loader.exec_module(m); return m
PEN = kit("PEN"); JB = list(PEN.MHR_TABLE3_BODY_JOINT_INDICES); _M = None
def mhr():
    global _M
    if _M is None:
        _M = torch.jit.load("checkpoints/mhr/mhr_model.pt", map_location="cpu").float().eval(); b = dict(_M.named_buffers()); par = b["character_torch.skeleton.joint_parents"].numpy(); L = "character_torch.linear_blend_skinning."
        ji, w, vi = (b[L + k + "_flattened"].numpy() for k in ("skin_indices", "skin_weights", "vert_indices")); h = []
        for r in (42, 78):                                             # 42 = cổ tay phải, 78 = cổ tay trái: đỉnh gắn trên 50 % vào bàn tay
            d = np.zeros(127, bool); d[r] = 1
            for j in range(127): d[j] |= par[j] >= 0 and d[par[j]]
            a = np.zeros(18439); np.add.at(a, vi, w * d[ji]); h.append(np.flatnonzero(a > .5))
        _M.hands = np.concatenate(h); _M.nh = len(h[0])
    return _M
def body(pose, scales, shape, idx=None):
    """đỉnh (idx hoặc tất cả) và 127 khớp, mét, hệ camera"""
    m = mhr(); V, J = [], []
    with torch.no_grad():
        for s in range(0, len(pose), 32):
            p = np.concatenate([pose[s:s + 32], np.broadcast_to(scales, (len(pose[s:s + 32]), 68))], 1); v, k = m(torch.tensor(np.asarray(shape)).float()[None].expand(len(p), -1).contiguous(), torch.tensor(p).float(), torch.zeros(len(p), 72), True)
            v = v.numpy(); V.append((v if idx is None else v[:, idx]).astype(float)); J.append(k[..., :3].numpy().astype(float))
    f = np.array([1, -1, -1]) / 100.; return np.concatenate(V) * f, np.concatenate(J) * f

def load_mesh(p): m = trimesh.load(p, force="mesh"); return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
def load_run(run, track="track_c4d_s3dreg_rot.npz", glb="object_c4d_s3dreg.glb", fit="mhr_fit_s3d_sm9.npz"):
    run = Path(run); f, k = np.load(run / fit), np.load(run / track); T = min(len(f["pose"]), len(k["object_translation"])); V, F = load_mesh(run / glb)
    return dict(pose=f["pose"][:T].astype(float), scales=f["scales"], shape=f["shape"], R=k["object_rotation"][:T].astype(float), t=k["object_translation"][:T].astype(float), s=float(k["object_scale"]), V=V, F=F, frames=np.arange(T))
def load_gt(e):
    q = Path(json.load(open(f"data/formhoi_t1/gt/episode_{e:06d}.json"))["seq_dir"]); g = torch.load(q / "mhr_mesh_mv.pt", map_location="cpu", weights_only=False); P = np.load(q / "poses.npy").astype(float); V, F = load_mesh(q / "object_mesh/output_aligned.glb")
    return dict(hv=g["pred_vertices"].numpy().astype(float), P=P, V=V, F=F, raw=g)
def read_sub(path):
    """file nộp → (bảng gốc, {ep: clip})"""
    import pandas as pd
    return read_sub_df(pd.read_parquet(path))
def read_sub_df(d):
    k = d.row_id.str.split("_", expand=True).iloc[:, 1:].astype(int).to_numpy(); X = d[["x", "y", "z"]].to_numpy(float); out = {}
    for e in np.unique(k[:, 0]):
        def arr(a):
            i = np.flatnonzero((k[:, 0] == e) & (k[:, 2] == a)); i = i[np.lexsort((k[i, 3], k[i, 1]))]; n = len(np.unique(k[i, 1])); return X[i].reshape(n, -1, 3), i.reshape(n, -1), np.unique(k[i, 1])
        A = [arr(a) for a in range(8)]; F = A[7][0][0].astype(np.int64); n = len(A[0][2]); u, _, vt = np.linalg.svd(A[3][0])
        out[int(e)] = dict(pose=A[0][0].reshape(n, -1)[:, :136], scales=A[1][0].ravel()[:68], shape=A[2][0].ravel()[:45], R=u @ vt, Rraw=A[3][0], t=A[4][0][:, 0], s=float(A[5][0][0, 0, 0]), V=A[6][0][0], F=F, frames=A[0][2], rows={"R": A[3][1], "t": A[4][1][:, 0], "V": A[6][1][0], "pose": A[0][1]})
    return d, out
def stretches(fr): b = np.flatnonzero(np.diff(fr) != 1) + 1; e = [0, *b.tolist(), len(fr)]; return [slice(a, b) for a, b in zip(e[:-1], e[1:])]

def hands(c):
    if "hv" not in c: c["hv"], c["j"] = body(c["pose"], c["scales"], c["shape"], mhr().hands)
    return c["hv"]
def depth(c, R=None, t=None, every=1):
    """độ sâu (m) của từng đỉnh bàn tay nằm trong vật, đúng cách tính chính thức: [T, 2×H]"""
    R = c["R"] if R is None else R; t = c["t"] if t is None else t; h = hands(c)[::every]; L = np.einsum("tpi,tij->tpj", h - t[::every, None], R[::every]) / c["s"]
    F = c["F"][(np.sort(c["F"], 1)[:, 1:] != np.sort(c["F"], 1)[:, :-1]).all(1)]; L = L.reshape(-1, 3); q = np.flatnonzero(((L > c["V"].min(0)) & (L < c["V"].max(0))).all(1)); d = np.zeros(len(L))   # ngoài hộp bao thì chắc chắn không xuyên
    if len(q): d[q] = PEN._penetration_depth(L[q], c["V"], F)
    return d.reshape(h.shape[:2]) * c["s"]
def pen_cm(d): return float(np.maximum(d, 0).mean() * 100)
def acc(x, frames): return np.concatenate([x[s][:-2] - 2 * x[s][1:-1] + x[s][2:] for s in stretches(frames) if s.stop - s.start > 2]) * 100
