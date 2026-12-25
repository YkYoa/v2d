"""Policy thầy G1 + Sharpa có chịu được vật nặng hơn / trơn hơn lúc train không (cùng policy, chỉ đổi khối lượng vật chính và ma sát lúc chấm).
Chạy trên lab_3, trong flash_chord/.venv:  python g1/robust_eval.py ep28 white_pot --mass 0.3 0.6 1.0 --mu 1.0 0.6
Mỗi dòng: % lượt đạt theo bộ chấm của NVIDIA (vật lệch < 10 cm và < 0.5 rad mọi lúc) và % lượt đạt tiêu chí PLAN (vật chính lệch < 5 cm: trung bình cả lượt | mọi lúc)."""
import argparse, glob, json, os, re, shutil, sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import flash_chord.evaluation.harness as H

def variant(src, obj, mass, out):   # bản sao dữ liệu bài với khối lượng khác (quán tính nhân cùng tỉ lệ)
    b = src.split("/processed/")[0]; shutil.rmtree(out, ignore_errors=True); shutil.copytree(b, out, ignore=shutil.ignore_patterns("policy_*")); t = pq.read_table(src); r = t.to_pylist()[0]; k = r["object_body_names"].index(obj); P = list(r["object_urdf_paths"]); x = open(P[k]).read()
    m0 = float(re.search(r'<mass value="([^"]+)"', x)[1]); s = mass / m0; x = re.sub(r'<mass value="[^"]+"', f'<mass value="{mass}"', x)
    x = re.sub(r'(i[xyz][xyz])="([^"]+)"', lambda g: f'{g[1]}="{float(g[2]) * s:.8f}"', x)
    P[k] = os.path.join(os.path.dirname(P[k]), f"tmp_{obj}_{mass}.urdf"); open(P[k], "w").write(x)      # cùng thư mục để đường dẫn mesh tương đối còn đúng
    i = t.schema.get_field_index("object_urdf_paths"); t = t.set_column(i, t.schema.field(i), pa.array([P], t.schema.field(i).type)); q = src.replace(b, out); pq.write_table(t, q); return q, P[k]

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("ep"); a.add_argument("obj"); a.add_argument("--tag", default="p1"); a.add_argument("--worlds", type=int, default=256)
    a.add_argument("--mass", type=float, nargs="+", default=[0.3, 0.6, 1.0]); a.add_argument("--mu", type=float, nargs="+", default=[1.0]); a = a.parse_args()
    ck = max(glob.glob(f"{W}/outputs/g1/{a.ep}/policy_{a.tag}/policy_*.safetensors"), key=lambda p: int(p.split("_")[-1].split(".")[0])); src = glob.glob(f"{W}/outputs/g1/{a.ep}/processed/*/*/data.parquet")[0]
    cfg0 = H.checkpoint_config; rec0 = H.record_object_pose_rollout; keep = {}
    def rec(*x, **k): keep["r"] = rec0(*x, **k); return keep["r"]
    H.record_object_pose_rollout = rec; res = []
    for mu in a.mu:
        for m in a.mass:
            q, u = variant(src, a.obj, m, f"{W}/tmp/robust/{a.ep}_{m}")
            def cfg(meta, q=q, mu=mu): c = cfg0(meta); c["task"]["parquet"] = q; c["scene"]["contact_friction"] = mu; return c
            H.checkpoint_config = cfg; H._resolve_parquet = lambda c, r: c["task"]["parquet"]
            o = H.evaluate_checkpoint(ck, world_count=a.worlds); os.remove(u); r = keep["r"]
            A, R = np.asarray(r.achieved_pose_w), np.asarray(r.reference_pose_w); R = R[:, None] if R.ndim == 3 else R      # bước × thế giới × vật × 7
            e = np.linalg.norm(A[..., :3] - R[..., :3], axis=-1)[:, :, r.object_body_names.index(a.obj)]; T = 0; assert e.shape == (o.step_count, a.worlds), e.shape
            row = dict(mass=m, mu=mu, nvidia=100 * o.reference_tracking.success_rate, mean5=100 * float((e.mean(T) < .05).mean()), max5=100 * float((e.max(T) < .05).mean()), max10=100 * float((e.max(T) < .1).mean()), err_cm=100 * float(np.median(e.mean(T)))); res.append(row)
            print("KQ", json.dumps(row), flush=True)
    json.dump(res, open(f"{W}/outputs/g1/{a.ep}/robust_{a.tag}.json", "w"), indent=1); print("ROBUST_DONE")
