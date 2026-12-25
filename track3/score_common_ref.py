"""Track 3 — chấm nhiều bộ kết quả theo CÙNG một động tác mẫu (recon_final.npz = pose vật tốt nhất hiện có), vì AUC trong episode_*.json tính theo mẫu riêng của từng bản:
bản cũ bám đúng cái thìa bị lật vẫn được điểm cao. Dùng hàm của BTC (căn cảnh đầu, đối xứng, AUC / MPPE). Không phải mocap → chỉ là ước lượng điểm Kaggle.
  m3/.venv/bin/python -W ignore track3/score_common_ref.py results_best results_final [...]      (~/v2d, CPU; thư mục cuối còn thiếu bài nào thì để trống)"""
import sys, json, os, glob, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); W = "/home/hoangpham/v2d"; SUB = f"{W}/outputs/track3/submission"
EPS = sorted(map(int, json.load(open(f"{W}/data/track3_kaggle/roster.json"))))

def one(a):
    d, e = a; f = f"{SUB}/{d}/episode_{e:06d}.parquet"
    if not os.path.exists(f): return None
    import submit_local_score as S; M = S.metric_module(); t = pd.read_parquet(f); t = t[t.environment_id == 0].sort_values(["step", "object_body_id"]); B = int(t.object_body_id.max()) + 1; n = int(t.step.max()) + 1
    names = [str(x) for x in t[t.step == 0].object_body_name]; ach = t[[f"achieved_{c}" for c in ("position_x", "position_y", "position_z", "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w")]].to_numpy(float).reshape(n, B, 7)
    z = np.load(f"{W}/outputs/track3/eval_ep{e}/recon_final.npz", allow_pickle=True); idx = [[str(o) for o in z["objects"]].index(x) for x in names]
    S.mesh_file = lambda nm: str(z["mesh_paths_all"][[str(o) for o in z["objects"]].index(nm)])                     # thìa không có bản quét của BTC → mesh tự dựng
    ref = np.concatenate([z["obj_pos_all"][:, idx], z["obj_wxyz_all"][:, idx][..., [1, 2, 3, 0]]], -1); T = len(ref); ach = S.resample(ach, T)[:, None].copy(); ref = ref[:, None].copy(); vs, ax, od = [], [], []
    for k, nm in enumerate(names):
        an, p, x, o = S.geometry(nm, M); vs.append(p); ax.append(x); od.append(o)
        for X in (ach, ref): X[:, :, k, :3] += np.einsum("twij,j->twi", M._rotation_matrix(X[:, :, k, 3:]), an)
    ach = M._align_registered_scene(ach, ref, ax); return [float(M._registered_pose_metric(m, ach, ref, vs, ax, od)) for m in ("add_auc", "mppe_cm", "spider_sr")]

if __name__ == "__main__":
    D = sys.argv[1:] or ["results_best"]
    with ProcessPoolExecutor(10) as ex: R = dict(zip([(d, e) for d in D for e in EPS], ex.map(one, [(d, e) for d in D for e in EPS])))
    print("ep   " + "".join(f"{d.replace('results_', ''):>20}" for d in D) + "     (AUC / MPPE cm / SP-SR, cùng mẫu recon_final)")
    for e in EPS: print(f"{e:<5}" + "".join(f"{'-':>20}" if R[d, e] is None else f"{R[d, e][0]:>9.3f}/{R[d, e][1]:5.1f}/{R[d, e][2]:.0f}" + " " * 3 for d in D))
    both = [e for e in EPS if all(R[d, e] for d in D)]; print(f"TB {len(both)} bài có đủ mọi bộ:", *[f"{d} {np.mean([R[d, e][0] for e in both]):.3f} (SR {np.mean([R[d, e][2] for e in both]):.2f})" for d in D])
    for d in D: x = [R[d, e] for e in EPS if R[d, e]]; print(f"  {d}: {len(x)} bài, AUC {np.mean([i[0] for i in x]):.3f}, SP-SR {np.mean([i[2] for i in x]):.2f}")
