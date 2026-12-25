"""Đo sàn: chính dữ liệu thật FORM-HOI có PEN và gia tốc bao nhiêu (mỗi clip một dòng). PEN tính trên bàn tay thật với mesh vật thật."""
import sys; from t1_pen_lib import *; import fast_simplification as FS
from concurrent.futures import ProcessPoolExecutor
def f(e):
    try: g = load_gt(e)
    except Exception as x: return e, str(x)[:60]
    V, F = FS.simplify(g["V"].astype(np.float32), g["F"].astype(np.int32), max(0., 1 - 4000 / len(g["F"]))); g["V"], g["F"] = V.astype(float), F.astype(np.int64); H = mhr().hands; P = g["P"]; T = min(len(P), len(g["hv"])); c = dict(hv=g["hv"][:T, H], R=P[:T, :3, :3], t=P[:T, :3, 3], s=1., V=g["V"], F=g["F"]); k = max(1, T // 150); d = depth(c, every=k)
    a = np.linalg.norm(acc(c["t"], np.arange(T)), axis=1); return e, T, len(g["F"]), pen_cm(d), (d > 0).any(1).mean(), d.max() * 100, a.mean(), np.median(a), np.percentile(a, 99)
if __name__ == "__main__":
    E = [int(x) for x in sys.argv[1:]] or sorted(int(p.stem[8:]) for p in Path("data/formhoi_t1/gt").glob("episode_*.json"))
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(f, E))
    print("ep T mặt PEN(cm) frame_xuyên sâu_nhất(cm) | |gia tốc| vật TB giữa p99")
    for r in R: print(r[0], *(["LỖI", r[1]] if len(r) < 3 else ["%d %d %.4f %.2f %.1f | %.3f %.3f %.2f" % r[1:]]))
    R = [r for r in R if len(r) > 3]; print("TB PEN %.5f giữa %.5f | |acc| TB %.3f giữa %.3f" % (np.mean([r[3] for r in R]), np.median([r[3] for r in R]), np.mean([r[6] for r in R]), np.median([r[6] for r in R])))
