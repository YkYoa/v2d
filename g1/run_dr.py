"""Chạy một script của flash_chord (train / chấm / quay) với khối lượng vật và ma sát KHÁC NHAU ở mỗi thế giới, không sửa mã NVIDIA.
Vì sao: policy train với đúng một khối lượng giả định (0,3 kg) và một ma sát (1,0) rơi vật khi nồi nặng 1 kg hoặc tay trơn hơn (xem robust_eval.py); vật thật thì không biết trước hai số này.
  DR_MASS=0.2,1.0 DR_MU=0.5,1.2 DR_SEED=0 python g1/run_dr.py scripts/train_flash_sac.py experiment=…      (khối lượng tính bằng kg cho MỖI vật rời; ma sát cho mọi mặt va chạm trong thế giới đó)"""
import os, runpy, sys
import numpy as np, newton
import flash_chord.scene.builder as B

def rng(name): v = os.environ.get(name, ""); return tuple(float(x) for x in v.split(",")) if v else None
MASS, MU, SEED = rng("DR_MASS"), rng("DR_MU"), int(os.environ.get("DR_SEED", 0)); _orig = B._apply_object_scales; LAST = {}

def sample(n, k): g = np.random.default_rng(SEED); return (np.exp(g.uniform(*np.log(MASS), (n, k))) if MASS else None), (g.uniform(*MU, n) if MU else None)

def patched(builder, copy, objects, reference, scales, **kw):
    off = _orig(builder, copy, objects, reference, scales, **kw); n, k = scales.shape; M, F = sample(n, k); hit = int(newton.ShapeFlags.COLLIDE_SHAPES)
    for w in range(n):
        if M is not None:
            for o, b in enumerate(objects):
                ids = [w * copy.body_count + i for i in {x.body_id for x in b.bodies}]; s = float(M[w, o]) / sum(builder.body_mass[i] for i in ids)
                for i in ids: builder.body_mass[i] *= s; builder.body_inv_mass[i] /= s; I = builder.body_inertia[i]; builder.body_inertia[i] = type(I)(*(s * float(I[r, c]) for r in range(3) for c in range(3))); J = builder.body_inv_inertia[i]; builder.body_inv_inertia[i] = type(J)(*(float(J[r, c]) / s for r in range(3) for c in range(3)))
        if F is not None:
            for i in range(w * copy.shape_count, (w + 1) * copy.shape_count):
                if int(builder.shape_flags[i]) & hit: builder.shape_material_mu[i] = float(F[w])
    LAST.update(mass=M, mu=F); print(f"DR: {n} thế giới, khối lượng {MASS} kg, ma sát {MU}, seed {SEED}", flush=True); return off

if MASS or MU: B._apply_object_scales = patched
if __name__ == "__main__": sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0]))); runpy.run_path(sys.argv[0], run_name="__main__")
