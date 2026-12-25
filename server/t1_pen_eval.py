"""Chấm đủ 5 điểm Track 1 (CD-H, CD-O, ACC-H, ACC-O, PEN) trên đoạn FORM-HOI có GT, đúng công thức chính thức (căn Sim(3) ở frame 0).
CD chấm mỗi 4 frame cho nhanh; ACC, PEN mọi frame (PEN mỗi 2 frame). prepare(e) nạp sẵn GT một lần, score(clip) chấm một phương án."""
from t1_pen_lib import *
M = kit("CD-O")
def prepare(e, c, stride=4, n=1024):
    g = load_gt(e); P = g["P"]; T = min(len(P), len(c["t"]), len(g["hv"])); fr = np.arange(0, T, stride); H = np.sort(np.random.default_rng(0).choice(18439, n, replace=False)); m = mhr()
    fit = getattr(prepare, "fit", None)
    if fit is None:                                                    # khớp thật: hồi quy tuyến tính đỉnh → 127 khớp không có sẵn, nên lấy trung bình đỉnh theo trọng số da của khớp (cùng cách cho hai bên)
        b = dict(m.named_buffers()); L = "character_torch.linear_blend_skinning."; ji, w, vi = (b[L + k + "_flattened"].numpy() for k in ("skin_indices", "skin_weights", "vert_indices")); W = np.zeros((127, 18439)); np.add.at(W, (ji, vi), w)
        fit = W[JB]; ok = fit.sum(1) > 1e-6; fit = fit[ok] / fit[ok].sum(1, keepdims=True); prepare.fit = fit
    gl = M._sample_mesh_surface(g["V"], g["F"], n, 0); Go = np.einsum("tij,pj->tpi", P[fr, :3, :3], gl) + P[fr, None, :3, 3]
    return dict(T=T, fr=fr, H=H, gh=g["hv"][fr][:, H], gv0=g["hv"][0], ghand=np.stack([g["hv"][:T][:, h].mean(1) for h in (m.hands[:m.nh], m.hands[m.nh:])], 1), Go=Go, gt_t=P[:T, :3, 3], gj=np.einsum("jv,tvi->tji", fit, g["hv"][:T]))
def score(p, c, pen=True):
    T, fr = p["T"], p["fr"]; v, _ = body(c["pose"][:T], c["scales"], c["shape"]); sim = M.fit_similarity_transform(v[0], p["gv0"]); A = lambda X: M.apply_similarity_transform(X, sim); cd = lambda a, b: np.mean(M.symmetric_chamfer_distance(a, b)) * 100
    ol = M._sample_mesh_surface(c["V"], c["F"], len(p["H"]), 0); O = c["s"] * np.einsum("tij,pj->tpi", c["R"][fr], ol) + c["t"][fr, None]; F = np.arange(T); e = lambda a, b: np.linalg.norm(acc(A(a), F) - acc(b, F), axis=-1).mean()
    r = dict(CDH=cd(A(v[fr][:, p["H"]]), p["gh"]), CDO=cd(A(O), p["Go"]), ACCH=e(np.einsum("jv,tvi->tji", prepare.fit, v), p["gj"]), ACCO=e(c["t"][:T, None], p["gt_t"][:, None]))
    if pen: q = dict(c, hv=v[:, mhr().hands]); q.pop("j", 0); r["PEN"] = pen_cm(depth(q, c["R"][:T], c["t"][:T], every=2)) * float(sim[0])
    sp = lambda x: np.percentile(np.linalg.norm(np.diff(x, axis=0), axis=1), 99) * 100; r["v99"] = sp(A(c["t"][:T])); r["v99gt"] = sp(p["gt_t"])
    vp, vg = (np.diff(x, axis=0) * 100 for x in (A(c["t"][:T]), p["gt_t"])); n = np.linalg.norm(vg, axis=1); k = n >= np.percentile(n, 95); r["fast"] = np.linalg.norm(vp[k], axis=1).mean() / n[k].mean(); r["ferr"] = np.linalg.norm(vp[k] - vg[k], axis=1).mean()   # 5 % frame vật thật nhanh nhất: tỉ lệ tốc độ, sai vận tốc (cm/frame)
    hj = lambda V: np.stack([V[:, h].mean(1) for h in (mhr().hands[:mhr().nh], mhr().hands[mhr().nh:])], 1); a, b = (np.linalg.norm(np.diff(x, axis=0), axis=2).ravel() * 100 for x in (hj(A(v)), p["ghand"])); k = b >= np.percentile(b, 95); r["hand"] = a[k].mean() / b[k].mean()   # bàn tay: tỉ lệ tốc độ ở 5 % frame nhanh nhất
    return r
