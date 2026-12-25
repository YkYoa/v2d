"""Track 1 — học độ lệch khoảng cách SO VỚI FRAME ĐẦU (đề căn theo thân ở frame 0 nên chỉ phần này ăn điểm). CPU, ~/v2d/m3 (PYTHONPATH=../tmp/skl):
  .venv/bin/python -W ignore ../server/t1_depth_rel.py
Thân: đích e_b(t) − e_b(0), đặc trưng X(t) − X(0). Vật so với thân: đích e_o − e_b (kể cả hằng số). Bỏ-một-người; so với không sửa và với cận trên."""
import sys; sys.argv = [sys.argv[0], "own"]; sys.path.insert(0, "../server")
import numpy as np, t1_depth_fit as F, t1_depth_feat as Z
from scipy.ndimage import gaussian_filter1d as gf
from sklearn.ensemble import ExtraTreesRegressor
def model(kind, X, y, w, B):
    if kind.startswith("ridge"): sd = np.sqrt((X ** 2 * w[:, None]).sum(0) / w.sum()) + 1e-6; A = X / sd; return B / sd @ np.linalg.solve((A * w[:, None]).T @ A + float(kind[5:] or 1) * np.eye(A.shape[1]), (A * w[:, None]).T @ y)
    return ExtraTreesRegressor(300, min_samples_leaf=15, max_features=.4, n_jobs=6, random_state=0).fit(X, y, w).predict(B)
def ref0(v): return v[:4].mean(0)                                    # frame đầu (4 mẫu ≈ 0.5 s, đỡ rung)
def body(tr, te, kind, npc=8, shrink=1.):
    m = np.concatenate([d["R"] - ref0(d["R"]) for d in tr]); V = np.linalg.svd(m[:: max(1, len(m) // 1500)], full_matrices=False)[2][:npc]; g = lambda d: np.concatenate([d["X"] - ref0(d["X"]), (d["R"] - ref0(d["R"])) @ V.T], 1)
    X = np.concatenate([g(d) for d in tr]); y = np.concatenate([d["yb"] for d in tr]); w = np.concatenate([np.full(len(d["yb"]), 1 / len(d["yb"])) for d in tr]); p = gf(model(kind, X, y, w, g(te)), 3, mode="nearest"); return shrink * (p - ref0(p))
def rel(tr, te, kind, shrink=1.):
    X = np.concatenate([d["XO"] for d in tr]); y = np.concatenate([d["yr"] for d in tr]); w = np.concatenate([np.full(len(d["yr"]), 1 / len(d["yr"])) for d in tr]); mu = (X * w[:, None]).sum(0) / w.sum(); my = (y * w).sum() / w.sum(); return shrink * gf(my + model(kind, X - mu, y - my, w, te["XO"] - mu), 3, mode="nearest")
if __name__ == "__main__":
    D = [Z.prep(F, e, "own") for e in range(100, 123)]; ex = F.ProcessPoolExecutor(6); run = lambda DD, K: np.array(list(ex.map(F.job, [(d, *k) for d, k in zip(DD, K)]))); oth = lambda DD, d: [x for x in DD if x["person"] != d["person"]]
    def line(nm, S, b, c): v, b = S[:, c], b[:, c]; print("%-34s %6.2f (trung vi %5.2f) tot hon %d/%d, te hon %d, te nhat %+.1f" % (nm, v.mean(), np.median(v), (v < b - .1).sum(), len(v), (v > b + .1).sum(), (v - b).max()), flush=True)
    O = [np.zeros(len(d["zb"])) for d in D]; B = run(D, [(o, None) for o in O]); print("THAN (23 clip, CD-H)"); line("hien tai", B, B, 0); line("can tren: troi dung so voi frame dau", run(D, [(d["yb"], None) for d in D]), B, 0); best = {}
    for kind in ("ridge.3", "ridge1", "ridge3", "ridge10", "cay"):
        P = [body(oth(D, d), d, kind) for d in D]; r2 = 1 - sum(((d["yb"] - p) ** 2).mean() for d, p in zip(D, P)) / sum((d["yb"] ** 2).mean() for d in D); S = run(D, [(p, None) for p in P]); line("%s R2 %.2f" % (kind, r2), S, B, 0); best[kind] = (S[:, 0].mean(), P, S)
        for s in (.5,): line("   x%.1f" % s, run(D, [(s * p, None) for p in P]), B, 0)
    print("tung clip (cay):", " ".join("%d:%.1f>%.1f" % (d["E"], a, b) for d, a, b in zip(D, B[:, 0], best["cay"][2][:, 0])))
    print("duong cong hoc (cay, 3 lan rut):")
    for n in (4, 8, 12, 16, 19):
        q = []
        for s in range(3):
            rng = np.random.default_rng(s); P = [body([oth(D, d)[i] for i in rng.choice(len(oth(D, d)), min(n, len(oth(D, d))), replace=False)], d, "cay") for d in D]; q.append((1 - sum(((d["yb"] - p) ** 2).mean() for d, p in zip(D, P)) / sum((d["yb"] ** 2).mean() for d in D), run(D, [(p, None) for p in P])[:, 0].mean()))
        print("  n=%d R2 %.2f ± %.2f  CD-H %.2f" % (n, np.mean(q, 0)[0], np.std(q, 0)[0], np.mean(q, 0)[1]), flush=True)
    G = [Z.prep(F, e, "c4d") for e in range(100, 123)]; G = [d for d in G if d is not None]; pb = {d["E"]: p for d, p in zip(D, best["cay"][1])}; O = [np.zeros(len(d["zb"])) for d in G]; B = run(G, [(o, o) for o in O]); print("\nVAT (14 clip CARI4D, CD-O)"); line("hien tai", B, B, 1)
    line("can tren: than + vat dung", run(G, [(d["yb"], d["yb"] + d["yr"]) for d in G]), B, 1); line("vat di cung than da sua (cay)", run(G, [(pb[d["E"]], pb[d["E"]]) for d in G]), B, 1); line("vat di cung than dung", run(G, [(d["yb"], d["yb"]) for d in G]), B, 1)
    for kind in ("ridge1", "ridge10", "cay"):
        P = [rel(oth(G, d), d, kind) for d in G]; line("vat-than %s, than giu nguyen" % kind, run(G, [(o, p) for o, p in zip(O, P)]), B, 1); S = run(G, [(pb[d["E"]], pb[d["E"]] + p) for d, p in zip(G, P)]); line("vat-than %s + than da sua" % kind, S, B, 1)
    print("tung clip:", " ".join("%d:%.1f>%.1f" % (d["E"], a, b) for d, a, b in zip(G, B[:, 1], S[:, 1])))
