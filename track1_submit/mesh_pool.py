"""Chọn MỘT mesh cho cả nhóm đoạn cùng vật từ bảng điểm của server/t1_mesh_pool.sh: mesh có điểm khớp trung bình trên mọi đoạn thấp nhất (không dùng GT).
   python track1_submit/mesh_pool.py outputs/t1real/pool/9.log
   python track1_submit/mesh_pool.py outputs/formhoi/pool/101.log --test outputs/formhoi/mesh_judge.log   # thử luật trên mọi bộ 3 đoạn, so sai số dáng với GT"""
import argparse, itertools, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("--test"); a = ap.parse_args()
S = {}
for l in open(a.log, encoding="utf8"):
    m = re.match(r"ep(\d+)_moge (\S+) khớp ([\d.]+)", l)
    if m: S[int(m[1]), m[2]] = float(m[3])
E = sorted({e for e, _ in S}); src = lambda p: int(re.search(r"/ep(\d+)/", p)[1]); own = lambda e: next(p for _, p in S if src(p) == e and "/c4d_s3d/" in p)
def pick(g): c = sorted({p for _, p in S if src(p) in g}); return min(c, key=lambda p: np.mean([S[e, p] for e in g]))
if a.test:
    G = {m[1]: float(m[2]) for l in open(a.test, encoding="utf8") if (m := re.match(r"\S+ (\S+) khớp .*GT ([\d.]+)", l))}
    d = np.array([[np.mean([G[own(e)] for e in g]), G[pick(g)], max(G[own(e)] for e in g)] for g in itertools.combinations(E, 3)])
    print(f"{len(d)} bộ 3 đoạn: sai số dáng mesh riêng {d[:,0].mean():.2f} → mesh chung {d[:,1].mean():.2f} cm (mesh riêng tệ nhất trong bộ TB {d[:,2].mean():.2f}); tốt hơn {(d[:,1]<d[:,0]).sum()}, tệ hơn {(d[:,1]>d[:,0]).sum()}; mesh chung tệ nhất {d[:,1].max():.1f}")
p = pick(E); print("chọn", p, f"{np.mean([S[e, p] for e in E]):.3f}", "| mesh riêng trên chính đoạn đó:", " ".join(f"ep{e} {S[e, own(e)]:.3f}→{S[e, p]:.3f}" for e in E))
# Luật dùng thật: chỉ thay mesh HỎNG NẶNG = điểm TB trên cả nhóm > THR × trung vị của mọi ứng viên trong nhóm; thay bằng mesh "chọn" ở trên. Mesh khác giữ nguyên.
THR = 1.2; C = sorted({p for _, p in S}); g = {p: np.mean([S[e, p] for e in E]) for p in C}; med = np.median(list(g.values()))
for q in C:
    if g[q] > THR * med: print(f"HỎNG {q} {g[q] / med:.2f}" + (f" → thay ep{src(q)}" if q == own(src(q)) else " (mesh phụ, bỏ qua)") + (f" | dáng so GT {G[q]:.1f} cm, trung vị nhóm {np.median([G[p] for p in C]):.1f}" if a.test else ""))
print("tỉ lệ mesh riêng / trung vị nhóm:", " ".join(f"ep{e} {g[own(e)] / med:.2f}" for e in E))
