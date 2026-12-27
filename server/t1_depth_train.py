"""Track 1 — train mô hình sửa khoảng cách THÂN (độ lệch so với frame đầu) trên các góc nhìn FORM-HOI. Chạy ở ~/v2d/m3 (PYTHONPATH=../tmp/skl):
  .venv/bin/python -W ignore ../server/t1_depth_train.py cv       → kiểm chéo theo người trên tập train + đường cong học (không đọc val)
  .venv/bin/python -W ignore ../server/t1_depth_train.py val      → chọn mô hình bằng cv, rồi chấm val MỘT lần cùng các cách đơn giản
  .venv/bin/python -W ignore ../server/t1_depth_train.py test     → sau khi val NHẬN: mô hình đóng băng (outputs/t1_depth/frozen_0500.json) chấm 12 clip test, một lần
LUẬT (chốt 25/12 19:30, trước khi có số val): mô hình = loại có CD-H kiểm chéo thấp nhất; chỉ nhận nếu trên val CD-H trung bình thấp hơn 'không sửa' VÀ thấp hơn mọi cách đơn giản (1 hệ số chung, tuyến tính theo độ sâu, hệ số theo chiều cao người).
Không nhận → báo và dừng, không mở tập test. Test (12 clip) chỉ chạy một lần, sau khi đã nhận."""
import sys; mode = sys.argv[1] if len(sys.argv) > 1 else "cv"; sys.argv = [sys.argv[0], "body"]; sys.path.insert(0, "../server")
import json, os, pickle, numpy as np, torch, t1_depth_fit as F, t1_depth_feat as Z, t1_depth_rel as R
from scipy.ndimage import gaussian_filter1d as gf
L = np.log; roles = {int(k): v for k, v in json.load(open("data/formhoi_views/roles.json")).items()}; torch.set_num_threads(4); DEV = "cuda" if os.environ.get("T1_GPU") else "cpu"
class Net(torch.nn.Module):                                           # TCN nhỏ: đặc trưng lệch so với frame đầu → độ lệch log khoảng cách
    def __init__(s, n, h=48):
        super().__init__(); c = lambda a, b, d: torch.nn.Conv1d(a, b, 5, padding=2 * d, dilation=d); s.i, s.a, s.b, s.o, s.d = c(n, h, 1), c(h, h, 2), c(h, h, 4), torch.nn.Conv1d(h, 1, 1), torch.nn.Dropout(.3); torch.nn.init.zeros_(s.o.weight); torch.nn.init.zeros_(s.o.bias)
    def forward(s, x): g = torch.nn.functional.gelu; x = s.d(g(s.i(x))); x = x + s.d(g(s.a(x))); x = x + s.d(g(s.b(x))); y = s.o(x)[:, 0]; return y - y[:, :4].mean(1, keepdim=True)
def pca(tr, k=8): m = np.concatenate([d["R"] - R.ref0(d["R"]) for d in tr]); return np.linalg.svd(m[:: max(1, len(m) // 3000)], full_matrices=False)[2][:k]
def feat(d, V): return np.concatenate([d["X"] - R.ref0(d["X"]), (d["R"] - R.ref0(d["R"])) @ V.T], 1)
def tcn(tr, tes, seeds=3, ep=60):
    V = pca(tr); A = [feat(d, V) for d in tr]; sd = np.sqrt(np.mean([(a ** 2).mean(0) for a in A], 0)) + 1e-6; T = 160; rs = lambda a: np.stack([np.interp(np.linspace(0, len(a) - 1, T), np.arange(len(a)), c) for c in np.atleast_2d(a.T)]); X = torch.tensor(np.stack([rs(a / sd) for a in A])).float().clamp(-6, 6).to(DEV); Y = torch.tensor(np.stack([rs(d["yb"])[0] for d in tr])).float().to(DEV) * 100; out = [0.] * len(tes)
    for s in range(seeds):
        torch.manual_seed(s); n = Net(X.shape[1]).to(DEV); o = torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, ep * max(1, len(tr) // 16))
        for _ in range(ep):
            for b in torch.randperm(len(tr)).split(16):
                if len(b) < 2: continue
                x = X[b] + .1 * torch.randn_like(X[b]); l = torch.nn.functional.smooth_l1_loss(n(x), Y[b], beta=2.); o.zero_grad(); l.backward(); o.step(); sch.step()
        n.eval()
        for i, d in enumerate(tes):
            a = feat(d, V) / sd
            with torch.no_grad(): p = n(torch.tensor(rs(a)[None]).float().clamp(-6, 6).to(DEV))[0].cpu().numpy() / 100
            out[i] = out[i] + np.interp(np.linspace(0, T - 1, len(a)), np.arange(T), p) / seeds
    return out
def predict(kind, tr, tes): return tcn(tr, tes) if kind == "tcn" else [R.body(tr, d, kind) for d in tes]
KINDS = ("ridge3", "ridge30", "cay", "tcn")
def simple(tr, d):                                                    # các cách đơn giản (học trên train)
    m = [float(np.median(x["eb"])) for x in tr]; x = np.concatenate([L(t["zb"]) for t in tr]); y = np.concatenate([t["eb"] for t in tr]); a, b = np.polyfit(x, y, 1); h = np.array([L(t["f_height"]) for t in tr]); c = np.polyfit(h, m, 1); n = len(d["zb"])
    return {"1 he so chung": np.full(n, np.mean(m)), "tuyen tinh theo do sau": a * L(d["zb"]) + b, "he so theo chieu cao nguoi": np.full(n, float(np.polyval(c, L(d["f_height"]))))}
if __name__ == "__main__":
    ex = F.ProcessPoolExecutor(6); run = lambda DD, K: np.array(list(ex.map(F.job, [(d, k, None) for d, k in zip(DD, K)])))[:, 0]; ld = lambda ids: [Z.prep(F, e, "body") for e in ids if os.path.exists(f"outputs/t1_depth/ep{e}.npz")]
    if mode == "test":
        z = json.load(open("outputs/t1_depth/frozen_0500.json")); tr = ld(z["train"]); te = ld([e for e, r in roles.items() if r["role"] == "test"]); assert len(tr) == len(z["train"]) and len(te) == 12; b = run(te, [np.zeros(len(d["zb"])) for d in te])
        line = lambda nm, c: print("%-28s CD-H %.2f (trung vi %.2f) tot hon %d/12, kem hon %d/12, te nhat %+.1f" % (nm, c.mean(), np.median(c), (c < b - .1).sum(), (c > b + .1).sum(), (c - b).max()), flush=True); print("TEST 12 clip, nguoi", sorted({d["person"] for d in te}), "| train", len(tr)); line("khong sua", b); line("can tren", run(te, [d["yb"] for d in te]))
        for k in ("1 he so chung", "tuyen tinh theo do sau", "he so theo chieu cao nguoi"): line(k, run(te, [simple(tr, d)[k] for d in te]))
        P = predict(z["kind"], tr, te); c = run(te, P); line("MO HINH " + z["kind"], c); g = b - c; print("giam TB %.2f, sai so chuan %.2f" % (g.mean(), g.std(ddof=1) / 12 ** .5)); print("tung clip:", " ".join("%d(%s,%s):%.1f>%.1f" % (d["E"], d["person"], d["obj"], x, y) for d, x, y in zip(te, b, c))); print("TEST_DONE"); sys.exit()
    tr = ld(list(range(100, 123)) + [e for e, r in roles.items() if r["role"] in ("A", "B1", "B2")]); per = sorted({d["person"] for d in tr}); zero = lambda DD: [np.zeros(len(d["zb"])) for d in DD]; b = run(tr, zero(tr)); print("train", len(tr), "goc nhin,", len(per), "nguoi | khong sua CD-H %.2f | can tren (dung do lech so voi frame dau) %.2f" % (b.mean(), run(tr, [d["yb"] for d in tr]).mean()), flush=True)
    def cv(kind, frac=1., seed=0):
        P = [None] * len(tr); rng = np.random.default_rng(seed)
        for p in per: te = [i for i, d in enumerate(tr) if d["person"] == p]; T = [d for d in tr if d["person"] != p]; T = T if frac == 1 else [T[i] for i in rng.choice(len(T), max(6, int(frac * len(T))), replace=False)]; [P.__setitem__(i, q) for i, q in zip(te, predict(kind, T, [tr[i] for i in te]))]
        return P
    r2 = lambda DD, P: 1 - sum(((d["yb"] - p) ** 2).mean() for d, p in zip(DD, P)) / sum((d["yb"] ** 2).mean() for d in DD); res = {}
    line = lambda nm, c, b0, r="": print("%-28s %s CD-H %.2f (trung vi %.2f) tot hon %d/%d, te nhat %+.1f" % (nm, r, c.mean(), np.median(c), (c < b0 - .1).sum(), len(c), (c - b0).max()), flush=True)
    for k in KINDS: P = cv(k); c = run(tr, P); res[k] = c.mean(); line("cv " + k, c, b, "R2 %.2f" % r2(tr, P))
    best = min(res, key=res.get); print("chon bang cv:", best)
    if mode == "cv":
        for f in (.1, .25, .5): q = [(r2(tr, P), run(tr, P).mean()) for P in (cv(best, f, s) for s in range(2))]; print("duong cong hoc %s, %d%% so clip: R2 %.2f CD-H %.2f" % (best, 100 * f, *np.mean(q, 0)), flush=True)
    if mode == "val":
        va = ld([e for e, r in roles.items() if r["role"] == "val"]); assert len(va) == 10; b = run(va, zero(va)); print("\n== VAL 10 clip, nguoi", sorted({d["person"] for d in va})); line("khong sua", b, b); line("can tren", run(va, [d["yb"] for d in va]), b); S = {}
        for k in ("1 he so chung", "tuyen tinh theo do sau", "he so theo chieu cao nguoi"): S[k] = run(va, [simple(tr, d)[k] for d in va]); line(k, S[k], b)
        P = predict(best, tr, va); c = run(va, P); line("MO HINH " + best, c, b, "R2 %.2f" % r2(va, P)); print("tung clip:", " ".join("%d(%s):%.1f>%.1f" % (d["E"], d["obj"], x, y) for d, x, y in zip(va, b, c))); print("KET LUAN:", "NHAN" if c.mean() < b.mean() and all(c.mean() < v.mean() for v in S.values()) else "KHONG NHAN")
