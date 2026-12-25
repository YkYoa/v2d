"""Track 1 — cần thêm bao nhiêu clip? Đường cong học cho phần TRÔI TRONG CLIP của khoảng cách (thân: 23 clip; vật so với thân: clip có CARI4D). CPU, ~/v2d/m3:
  .venv/bin/python -W ignore ../server/t1_depth_curve.py
Bỏ-một-người; mỗi mức n rút ngẫu nhiên n clip train từ người khác, 12 lần. R2 = phần dao động trong clip giải thích được trên người chưa thấy (0 = không hơn 'không sửa', âm = hại)."""
import sys; sys.argv = [sys.argv[0], "own"]; sys.path.insert(0, "../server")
import numpy as np, t1_depth_fit as F
from scipy.ndimage import gaussian_filter1d as gf
from sklearn.ensemble import ExtraTreesRegressor
D = [F.load(e) for e in range(100, 123)]; L = np.log
def base(d):                                                         # đặc trưng có ở clip thi thật
    K, c, r = d["f_K"], d["f_c"], d["f_rel"]; b = np.stack([F.fill(d["f_box_p"][:, i]) for i in range(4)], 1); up = d["f_up"]; h = (d["f_rel"] + c[:, None]) @ up
    return np.stack([L(c[:, 2]), c[:, 0] / c[:, 2], c[:, 1] / c[:, 2], d["rp"], d["fk"], L(np.maximum(b[:, 1] - b[:, 0], 5)), L(np.maximum(b[:, 3] - b[:, 2], 5)), b[:, 3] / 576, F.fill(d["f_edge_p"]), np.ptp(h, axis=1), np.ptp(r[..., 2], axis=1), np.ptp(r[..., 0], axis=1)], 1)
for d in D: d["X"], d["R"] = base(d), d["f_rel"].reshape(len(d["zb"]), -1); d["dev"] = gf(d["eb"], 3, mode="nearest"); d["dev"] = np.clip(d["dev"] - d["dev"].mean(), -.15, .15)
def design(tr, te, pca):
    m = np.concatenate([d["R"] - d["R"].mean(0) for d in tr]); V = np.linalg.svd(m[:: max(1, len(m) // 1500)], full_matrices=False)[2][:pca]; g = lambda d: np.concatenate([d["X"] - d["X"].mean(0), (d["R"] - d["R"].mean(0)) @ V.T], 1); return [g(d) for d in tr], g(te)
def fit(tr, te, kind, ykey="dev"):
    A, B = design(tr, te, 8 if kind != "ridge4" else 0); X = np.concatenate(A); y = np.concatenate([d[ykey] for d in tr]); w = np.concatenate([np.full(len(d[ykey]), 1 / len(d[ykey])) for d in tr]); mu, sd = 0, X.std(0) + 1e-6
    if kind.startswith("ridge"): Z = X / sd; v = np.linalg.solve((Z * w[:, None]).T @ Z + (.3 * len(tr) / 20 + .3) * np.eye(Z.shape[1]), (Z * w[:, None]).T @ y); p = B / sd @ v
    else: p = ExtraTreesRegressor(200, min_samples_leaf=15, max_features=.5, n_jobs=6, random_state=0).fit(X, y, w).predict(B)
    p = gf(p, 3, mode="nearest"); return p - p.mean()
def curve(DD, ykey, nm):
    print("\n==", nm, len(DD), "clip; do lech chuan trong clip TB %.2f %%" % (100 * np.mean([d[ykey].std() for d in DD])))
    for kind in ("ridge", "cay"):
        for n in (4, 8, 12, 16, 20):
            rs = []
            for s in range(12 if kind == "ridge" else 3):
                rng = np.random.default_rng(s); num = den = 0
                for d in DD:
                    tr = [x for x in DD if x["person"] != d["person"]]
                    if len(tr) < n: continue
                    p = fit([tr[i] for i in rng.choice(len(tr), n, replace=False)], d, kind, ykey); num += ((d[ykey] - p) ** 2).mean(); den += (d[ykey] ** 2).mean()
                if den: rs.append(1 - num / den)
            if rs: print("%-6s n=%2d  R2 %.3f ± %.3f" % (kind, n, np.mean(rs), np.std(rs)), flush=True)
curve(D, "dev", "than: troi trong clip")
F.TR = "c4d"; DO = []
for d in D:
    if "f_obj_c4d" not in d: continue
    q = F.load(d["E"]); q["X"] = np.concatenate([d["X"], np.stack([q["ro"], q["rp"], L(q["zo"]) - L(q["zb"]), L(np.maximum(F.fill(q["f_area_o"]), 1e-5))], 1)], 1); q["R"] = d["R"]; y = gf(q["eo"] - q["eb"], 3, mode="nearest"); q["dev"] = np.clip(y - y.mean(), -.15, .15); DO.append(q)
curve(DO, "dev", "vat so voi than: troi trong clip (CARI4D)")
print("\n== CD-H khi ap mo hinh than (bo-mot-nguoi, tat ca clip train)")
if __name__ == "__main__":
    F.TR = "own"; ex = F.ProcessPoolExecutor(6); z = [np.zeros(len(d["zb"])) for d in D]; run = lambda K: np.array(list(ex.map(F.job, [(d, k, None) for d, k in zip(D, K)])))[:, 0]; b = run(z); print("hien tai %.2f; can tren (troi dung) %.2f" % (b.mean(), run([d["dev"] for d in D]).mean()))
    for kind in ("ridge", "cay"): c = run([fit([x for x in D if x["person"] != d["person"]], d, kind) for d in D]); print("%s %.2f, tot hon %d/%d, te nhat %+.1f" % (kind, c.mean(), (c < b - .05).sum(), len(c), (c - b).max()), " ".join("%d:%.1f>%.1f" % (d["E"], x, y) for d, x, y in zip(D, b, c)))
