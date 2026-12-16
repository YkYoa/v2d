"""So sánh kết quả Track 3 theo từng episode giữa các thư mục results*; chọn bản tốt nhất (SR rồi AUC).
   python track3/compare_results.py <submission_dir> [dir1 dir2 ...]"""
import json, sys, glob, os
sub = sys.argv[1]
dirs = sys.argv[2:] or ["results_1stage", "results", "results_long", "results_fixz", "results_seed7"]
eps = sorted({int(os.path.basename(p)[8:14]) for d in dirs for p in glob.glob(f"{sub}/{d}/episode_*.json")})
best = {}
print("ep  " + "".join(f"{d.replace('results','r') or 'r':>18}" for d in dirs) + "   best")
for e in eps:
    row, cand = [], []
    for d in dirs:
        p = f"{sub}/{d}/episode_{e:06d}.json"
        if os.path.exists(p) and os.path.exists(p[:-5] + ".parquet"):
            m = json.load(open(p))["metrics"]
            row.append(f"{m['chord_sr']:.0f}/{m['add_auc']:.3f}/{m['mppe_cm']:5.1f}")
            cand.append((m["chord_sr"], m["add_auc"], d))
        else:
            row.append("-")
    b = max(cand); best[e] = b[2]
    print(f"{e:<4}" + "".join(f"{r:>18}" for r in row) + f"   {b[2]} (AUC {b[1]:.3f})")
json.dump(best, open(f"{sub}/best_of.json", "w"), indent=1)
print("mean best AUC:", round(sum(max((json.load(open(f'{sub}/{d}/episode_{e:06d}.json'))['metrics']['add_auc'] for d in dirs if os.path.exists(f'{sub}/{d}/episode_{e:06d}.json'))) for e in eps) / len(eps), 3))
