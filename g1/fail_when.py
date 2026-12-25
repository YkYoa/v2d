"""Policy G1 + Sharpa hỏng ở đâu: sai số vật theo từng frame (trung vị mọi lượt) so với mẫu, và frame đầu tiên vượt ngưỡng 10 cm / 0,5 rad.
Trên lab_3, trong flash_chord/.venv, ở ~/v2d:  python g1/fail_when.py ep37 p2"""
import glob, os, sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
import flash_chord.evaluation.harness as H
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ep, tag = sys.argv[1:3]; keep = {}
ck = max(glob.glob(f"{W}/outputs/g1/{ep}/policy_{tag}/policy_*.safetensors"), key=lambda p: int(p.split("_")[-1].split(".")[0])); f0 = H.record_object_pose_rollout
def rec(*x, **k): keep["r"] = f0(*x, **k); return keep["r"]
H.record_object_pose_rollout = rec; o = H.evaluate_checkpoint(ck, world_count=64); r = keep["r"]; print("truong:", [k for k in dir(r) if not k.startswith("_")])
A, R = np.asarray(r.achieved_pose_w), np.asarray(r.reference_pose_w); R = R[:, None] if R.ndim == 3 else R; A = A[:, :, 0]; R = np.broadcast_to(R, (A.shape[0], R.shape[1]) + R.shape[2:])[:, :, 0]
e = 100 * np.linalg.norm(A[..., :3] - R[..., :3], axis=-1); g = np.degrees(2 * np.arccos(np.clip(np.abs((A[..., 3:] * R[..., 3:]).sum(-1)), 0, 1)))
first = lambda b: np.where(b.any(0), b.argmax(0), -1); print("buoc", A.shape, "| frame dau vuot 10 cm p10/50/90", np.percentile(first(e > 10), [10, 50, 90]), "| vuot 28.6 do", np.percentile(first(g > 28.65), [10, 50, 90]))
for t in sorted(set(list(range(0, 12)) + list(range(12, len(e), 12)))): print(f"t{t:3d} lech {np.median(e[t]):7.1f} cm  huong {np.median(g[t]):6.1f} do | mau z {100*np.median(R[t,:,2]):6.1f}  that z {100*np.median(A[t,:,2]):6.1f} | mau xy {R[t,0,:2].round(3)} that xy {np.median(A[t,:,:2],0).round(3)}")
