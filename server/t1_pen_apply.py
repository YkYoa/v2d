"""Bước hậu xử lý CUỐI cho một file nộp Track 1 bất kỳ: làm mượt vật + người, rồi tách tay khỏi vật. Chỉ CPU, một luật cho cả 30 đoạn, chỉ sửa pose / hướng / vị trí vật (mesh, cỡ, dáng người giữ nguyên).
  python ../server/t1_pen_apply.py --in outputs/track1_submission_v13_final.parquet --out outputs/track1_submission_v14_pen.parquet [--steps smooth,push] [--jobs 8]
In bảng dự đoán từng đoạn: PEN (công thức chính thức) và độ giật vật/người trước–sau; ghi kèm <out>.json."""
import argparse, time; from t1_pen_lib import *; import t1_pen_smooth as S, t1_pen_push as Q; from concurrent.futures import ProcessPoolExecutor
def jit(c): _, J = body(c["pose"], c["scales"], c["shape"], [0]); f = lambda x: float(np.linalg.norm(acc(x, c["frames"]), axis=-1).mean()); v = lambda: np.concatenate([np.linalg.norm(np.diff(c["t"][s], axis=0), axis=1) for s in stretches(c["frames"])]) * 100; return dict(PEN=pen_cm(depth(c)), aO=f(c["t"][:, None]), aH=f(J[:, JB]), v95=float(np.percentile(v(), 95)))
def one(a):
    e, c, steps, w = a; t = time.time(); r = {"trước": jit(c)}; b = c; info = {}
    if "smooth" in steps: b, i = S.smooth_obj(b); b = S.smooth_body(b); r["mượt"] = jit(b); info.update(nghỉ=float(i["rest"]))
    if "push" in steps: b, i = Q.push(b, wo=w, wh=w); r["tách"] = jit(b); info.update({k: float(v) for k, v in i.items()})
    b = {k: v for k, v in b.items() if k not in ("hv", "j")}; return e, b, r, dict(info, giây=time.time() - t)
def check(a, b):
    """định dạng: cùng row_id, chỉ khác ở mảng 0, 3, 4; số hữu hạn; ma trận xoay trực giao"""
    assert (a.row_id == b.row_id).all() and (a.code_commit_url == b.code_commit_url).all() and list(a.columns) == list(b.columns) and (a.dtypes == b.dtypes).all(); k = a.row_id.str.split("_").str[3].astype(int).to_numpy(); X, Y = (q[["x", "y", "z"]].to_numpy(float) for q in (a, b))
    assert np.isfinite(Y).all(); m = np.abs(X - Y).max(1) > 0; assert set(np.unique(k[m])) <= {0, 3, 4}, np.unique(k[m]); _, s = read_sub_df(b); err = max(np.abs(np.einsum("tij,tkj->tik", c["Rraw"], c["Rraw"]) - np.eye(3)).max() for c in s.values()); assert err < 1e-3 and all(np.linalg.det(c["Rraw"]).min() > 0 for c in s.values()); return "đổi %d/%d hàng, lệch trực giao %.1e" % (m.sum(), len(a), err)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="i", required=True); ap.add_argument("--out", required=True); ap.add_argument("--steps", default="smooth,push"); ap.add_argument("--w", type=float, default=Q.P1["wo"], help="phạt độ dịch: nhỏ = PEN thấp hơn, dịch nhiều hơn"); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--eps", default=""); a = ap.parse_args()
    d, C = read_sub(a.i); E = [int(x) for x in a.eps.split(",")] if a.eps else sorted(C, key=lambda e: -len(C[e]["frames"])); X = d[["x", "y", "z"]].to_numpy(float).copy(); L = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for e, b, r, i in ex.map(one, [(e, C[e], a.steps.split(","), a.w) for e in E]):
            c = C[e]; n = len(c["frames"]); w = c["rows"]; P = X[w["pose"]].reshape(n, -1); P[:, :136] = b["pose"]; X[w["pose"]] = P.reshape(n, -1, 3); X[w["R"]] = b["R"]; X[w["t"]] = b["t"]; L[e] = dict(r, **i); print(e, n, " | ".join("%s PEN %.5f giật vật %.3f người %.3f tốc độ %.2f" % (k, *v.values()) for k, v in r.items()), {k: round(v, 2) for k, v in i.items()}, flush=True)
    o = d.copy(); ty = d["x"].dtype
    for j, k in enumerate("xyz"): o[k] = X[:, j].astype(ty)
    o.to_parquet(a.out, index=False); import pandas as pd; print(check(d, pd.read_parquet(a.out))); json.dump(L, open(a.out + ".json", "w"), ensure_ascii=False, indent=1)
    for k in ("trước", "mượt", "tách"):
        q = [v[k] for v in L.values() if k in v]
        if q: print("TB", k, "PEN %.5f (Kaggle ≈ %.5f)" % (np.mean([x["PEN"] for x in q]), .75 * np.mean([x["PEN"] for x in q])), "giật vật %.3f người %.3f" % (np.mean([x["aO"] for x in q]), np.mean([x["aH"] for x in q])))
