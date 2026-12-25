"""Track 1 — sai khoảng cách có học được không? CPU, chạy ở ~/v2d/m3 sau t1_depth_extract.py:
  .venv/bin/python -W ignore ../server/t1_depth_fit.py [c4d|own] [ep…]
Đích: log hệ số nhân khoảng cách theo tia nhìn, e_b (thân) và e_o (vật), tính theo cỡ thân (vì đề căn Sim(3) theo thân frame 0).
In: (1) dạng sai từng clip; (2) CẬN TRÊN khi biết đáp án: hằng số / tuyến tính theo độ sâu / trôi chậm / từng frame; (3) cách đơn giản, kiểm chéo bỏ-một-người."""
import sys, importlib.util, json, csv
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter1d as gf, median_filter
from scipy.spatial import cKDTree
TR = sys.argv[1] if len(sys.argv) > 1 else "c4d"; EPS = [int(x) for x in sys.argv[2:]] or list(range(100, 123)); L = np.log
sp = importlib.util.spec_from_file_location("cdo", "kit/v2d_submission_kit/metric_code/track_1/CD-O.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
meta = {r["seq"]: r for r in csv.DictReader(open("../data/form_hoi/meta.csv"))}
def fill(x):
    x = np.asarray(x, float).copy(); ok = np.isfinite(x)
    if ok.sum() < 3: return np.zeros_like(x)
    return np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])
def sm(x, k=3): return gf(median_filter(fill(x), 5, mode="nearest"), k, mode="nearest")
def load(E):
    d = np.load(f"outputs/t1_depth/ep{E}.npz")
    if TR != "body" and f"f_obj_{TR}" not in d.files: return None
    d = {k: d[k].astype(float) for k in d.files}; q = meta[Path(json.load(open(f"data/formhoi_{'views' if E >= 2000 else 't1'}/gt/episode_{E:06d}.json"))["seq_dir"]).name]
    if TR == "body": d.update(f_obj_body=d["f_c"], g_obj=d["g_c"], s_o_body=d["s_pv"][:, :8], s_go=d["s_gv"][:, :8], f_ratio_o_body=d["f_ratio_p"])      # góc nhìn chỉ có thân: vật = chỗ giữ chỗ, KHÔNG đọc CD-O
    sg = M.fit_similarity_transform(d["s_pv0"], d["s_gv0"]); s = float(getattr(sg, "scale", sg[0] if isinstance(sg, tuple) and np.ndim(sg[0]) == 0 else np.nan))
    if not np.isfinite(s): a, b = d["s_pv0"], d["s_gv0"]; s = float(np.sqrt(((b - b.mean(0)) ** 2).sum() / ((a - a.mean(0)) ** 2).sum()))
    zb, zo = d["f_c"][:, 2], d["f_obj_" + TR][:, 2]; d.update(E=E, TR=TR, person=q["person"].zfill(3), obj=q["obj"], sig=s, zb=zb, zo=zo, eb=L(d["g_c"][:, 2] / (s * zb)), eo=L(d["g_obj"][:, 2] / (s * np.maximum(zo, .2))))
    d["rp"], d["ro"], d["fk"] = sm(d["f_ratio_p"]), sm(d["f_ratio_o_" + TR]), sm(L(d["f_floor_k"])); d["edge"] = fill(d["f_edge_p"]); return d
def score(d, kb=None, ko=None):                                    # nhân khoảng cách dọc tia (cỡ giữ nguyên) → CD-H, CD-O gần đúng như đề
    TR = d["TR"]; n = len(d["zb"]); kb, ko = [np.zeros(n) if k is None else np.broadcast_to(k, n) for k in (kb, ko)]; mb, mo = (np.exp(kb) - 1)[:, None] * d["f_c"], (np.exp(ko) - 1)[:, None] * d["f_obj_" + TR]
    S = M.fit_similarity_transform(d["s_pv0"] + mb[0], d["s_gv0"]); ap = lambda X: M.apply_similarity_transform(X.reshape(-1, 3), S).reshape(X.shape)
    def cd(A, B): return 100 * np.mean([(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) * CF for a, b in zip(A, B)])
    return cd(ap(d["s_pv"] + mb[:, None]), d["s_gv"]), cd(ap(d["s_o_" + TR] + mo[:, None]), d["s_go"])
_a, _b = np.random.default_rng(0).normal(size=(2, 200, 3)); CF = float(np.mean(M.symmetric_chamfer_distance(_a[None], _b[None]))) / (cKDTree(_b).query(_a)[0].mean() + cKDTree(_a).query(_b)[0].mean())
def job(a): return score(*a)
def show(nm, S, base=None):
    S = np.array(S); w = "" if base is None else " | tot hon %d/%d, %d/%d | te nhat %+.1f, %+.1f" % ((S[:, 0] < base[:, 0] - .05).sum(), len(S), (S[:, 1] < base[:, 1] - .05).sum(), len(S), (S[:, 0] - base[:, 0]).max(), (S[:, 1] - base[:, 1]).max())
    print("%-46s CD-H %6.2f  CD-O %6.2f (trung vi %5.2f, %5.2f)%s" % (nm, *S.mean(0), *np.median(S, 0), w), flush=True); return S
if __name__ == "__main__":
    D = [d for d in map(load, EPS) if d is not None]; print("track", TR, len(D), "clip,", len({d["person"] for d in D}), "nguoi,", len({d["obj"] for d in D}), "loai vat; he so chamfer", round(CF, 3)); ex = ProcessPoolExecutor(6); run = lambda K: list(ex.map(job, [(d, *k) for d, k in zip(D, K)]))
    print("ep nguoi vat | than: hang so %, he so theo log z, troi cham %, rung % | vat: hang so %, he so, troi %, rung % | vat-than hang so % | z than m, z dao dong %")
    for d in D:
        r = []
        for e, z in ((d["eb"], d["zb"]), (d["eo"], d["zo"])): x = L(np.maximum(z, .2)); x = x - x.mean(); b = float((x * e).sum() / ((x ** 2).sum() + 1e-3)); lo = gf(e, 6, mode="nearest"); r += [100 * np.median(e), b, 100 * lo.std(), 100 * (e - lo).std()]
        print("%d %s %-18s | %6.1f %5.2f %5.1f %5.1f | %6.1f %5.2f %5.1f %5.1f | %6.1f | %.2f %4.1f" % (d["E"], d["person"], d["obj"], *r, 100 * np.median(d["eo"] - d["eb"]), np.median(d["zb"]), 100 * L(d["zb"]).std()), flush=True)
    z0 = lambda d: np.zeros(len(d["zb"])); lin = lambda e, z: np.polyval(np.polyfit(L(np.maximum(z, .2)), e, 1), L(np.maximum(z, .2)))
    print("\n== can tren (biet dap an)"); B = show("hien tai", run([(z0(d), z0(d)) for d in D]))
    for nm, f in (("hang so rieng tung clip", lambda e, z: np.full(len(e), np.median(e))), ("tuyen tinh rieng tung clip", lin), ("troi cham (loc ~2 s)", lambda e, z: gf(e, 6, mode="nearest")), ("dung tung frame", lambda e, z: e)): show(nm, run([(f(d["eb"], d["zb"]), f(d["eo"], d["zo"])) for d in D]), B)
    show("chi than dung tung frame", run([(d["eb"], z0(d)) for d in D]), B); show("chi vat dung tung frame", run([(z0(d), d["eo"]) for d in D]), B); show("vat dich CUNG than (k_o = k_b dung)", run([(d["eb"], d["eb"]) for d in D]), B)
    print("\n== cach don gian, kiem cheo bo-mot-nguoi (he so hoc tren cac nguoi khac)")
    def feats(d, w):                                                # đặc trưng mức clip và mức lệch-trong-clip
        X = dict(z=L(np.maximum(d["zb"], .2)), zo=L(np.maximum(d["zo"], .2)), rp=d["rp"], ro=d["ro"], fk=d["fk"]); return {k: v.mean() for k, v in X.items()} | dict(h=L(d["f_height"])), {k: v - v.mean() for k, v in X.items()}
    def cv(cl, wi, lam=(1., 1.), shared=False):
        out = []
        for d in D:
            tr = [x for x in D if x["person"] != d["person"]]; ks = []
            for t in ("eb", "eo"):
                C = np.array([[feats(x, t)[0][k] for k in cl] for x in tr]).reshape(len(tr), -1); y = np.array([np.median(x[t]) for x in tr]); mu, sd = C.mean(0), C.std(0) + 1e-6; Z = (C - mu) / sd; w = np.linalg.solve(Z.T @ Z + lam[0] * np.eye(Z.shape[1]), Z.T @ (y - y.mean())) if len(cl) else np.zeros(0)
                f0, f1 = feats(d, t); k = np.full(len(d["zb"]), y.mean() + ((np.array([f0[c] for c in cl]) - mu) / sd) @ w if len(cl) else y.mean())
                if wi:
                    A = np.concatenate([np.stack([feats(x, t)[1][c] for c in wi], 1) / np.sqrt(len(x["zb"])) for x in tr]); b = np.concatenate([np.clip(x[t] - np.median(x[t]), -.4, .4) / np.sqrt(len(x["zb"])) for x in tr]); v = np.linalg.solve(A.T @ A + lam[1] * 1e-3 * np.eye(len(wi)), A.T @ b); k = k + np.stack([f1[c] for c in wi], 1) @ v
                ks.append(k)
            out.append((ks[0], ks[0]) if shared else tuple(ks))
        return out
    R = {}
    for nm, cl, wi in (("1 he so chung", [], []), ("tuyen tinh theo do sau du doan", [], ["z", "zo"]), ("he so clip tu chieu cao nguoi", ["h"], []), ("he so clip tu MoGe", ["rp", "ro"], []), ("he so clip tu san", ["fk"], []), ("troi theo MoGe", [], ["rp", "ro"]), ("troi theo san", [], ["fk"]), ("clip + troi theo MoGe", ["rp", "ro"], ["rp", "ro"]), ("tat ca (ridge)", ["h", "rp", "ro", "fk", "z"], ["z", "zo", "rp", "ro", "fk"])): R[nm] = show(nm, run(cv(cl, wi, (3., 1.))), B)
    b = min(R, key=lambda k: R[k].sum(1).mean()); print("\n== tung clip: hien tai -> cach don gian tot nhat (%s)" % b); [print(d["E"], d["person"], d["obj"], "CD-H %.1f -> %.1f  CD-O %.1f -> %.1f" % (x[0], y[0], x[1], y[1])) for d, x, y in zip(D, B, R[b])]
