"""Lượt hỏng thì hỏng ở giai đoạn nào (trước nhấc | nhấc + giữ | sau khi đặt) và vì lệch vị trí (> 10 cm) hay lệch hướng (> 0,5 rad) trước.
Trên lab_3, trong flash_chord/.venv, ở ~/v2d:  python g1/fail_phase.py ep37 wooden_spoon p2 0.1 1.0       (bài, vật, policy, kg, ma sát)"""
import glob, os, sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false"); W = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{W}/g1")
import numpy as np, robust_eval as E; H = E.H
ep, obj, tag, kg, mu = sys.argv[1:6]; ck = max(glob.glob(f"{W}/outputs/g1/{ep}/policy_{tag}/policy_*.safetensors"), key=lambda p: int(p.split("_")[-1].split(".")[0])); src = glob.glob(f"{W}/outputs/g1/{ep}/processed/*/*/data.parquet")[0]
q, u = E.variant(src, obj, float(kg), f"{W}/tmp/robust/ph_{ep}_{tag}_{kg}_{mu}"); c0, r0, keep = H.checkpoint_config, H.record_object_pose_rollout, {}
def cfg(m): c = c0(m); c["task"]["parquet"] = q; c["scene"]["contact_friction"] = float(mu); return c
def rec(*x, **k): keep["r"] = r0(*x, **k); return keep["r"]
H.checkpoint_config, H.record_object_pose_rollout, H._resolve_parquet = cfg, rec, lambda c, r: c["task"]["parquet"]
H.evaluate_checkpoint(ck, world_count=256); r = keep["r"]; k = r.object_body_names.index(obj); A, R = np.asarray(r.achieved_pose_w), np.asarray(r.reference_pose_w); R = np.broadcast_to(R[:, None] if R.ndim == 3 else R, A.shape); A, R = A[:, :, k], R[:, :, k]
e = np.linalg.norm(A[..., :3] - R[..., :3], axis=-1); g = 2 * np.arccos(np.clip(np.abs((A[..., 3:] * R[..., 3:]).sum(-1)), 0, 1)); z = R[:, 0, 2] - R[0, 0, 2]; up = np.where(z > .03)[0]; a, b = up[0], up[-1]; P = (e > .1); G = (g > .5); any_ = P | G; f = np.where(any_.any(0), any_.argmax(0), -1); n = A.shape[1]
print(f"KQ {tag} {kg} kg mu {mu} | mau nhac frame {a}-{b} / {len(e)} | dat {100*(f<0).mean():.0f} %"); 
for nm, m in (("truoc nhac", (f >= 0) & (f < a)), ("nhac+giu", (f >= a) & (f <= b)), ("sau khi dat", f > b)):
    w = np.where(m)[0]; pos = sum(P[f[i], i] for i in w); print(f"KQ    hong {nm:<12} {100*m.mean():4.0f} %  (vi tri truoc {100*pos/n:.0f} %, huong truoc {100*(len(w)-pos)/n:.0f} %)  frame trung vi {np.median(f[w]) if len(w) else -1:.0f}")
lift = (A[a:b + 1, :, 2].max(0) - A[0, :, 2]) > .1; print(f"KQ    nhac cao > 10 cm: {100*lift.mean():.0f} % | giu toi cuoi doan nhac (lech < 10 cm o frame {b}): {100*(e[b] < .1).mean():.0f} %")
from scipy.spatial.transform import Rotation as Ro
L = [i for i in range(n) if f[i] > b and not P[f[i], i]]                 # hỏng vì hướng sau khi đặt: lật mặt hay chỉ xoay trên bàn
if L:
    q_ = lambda X: Ro.from_quat(X); up = lambda X: q_(X).inv().apply([0, 0, 1.]); tl = [np.degrees(np.arccos(np.clip((up(A[f[i], i:i + 1, 3:]) * up(R[f[i], i:i + 1, 3:])).sum(), -1, 1))) for i in L]; mv = [100 * np.linalg.norm(A[f[i], i, :3] - A[max(f[i] - 20, 0), i, :3]) for i in L]
    print(f"KQ    {len(L)} luot lech huong sau khi dat: nghieng/lan trung vi {np.median(tl):.0f} do (con lai la xoay tren ban), frame p10/50/90 {np.percentile([f[i] for i in L], [10, 50, 90])}, vat dich trong 20 buoc truoc do {np.median(mv):.1f} cm")
