"""Kiểm động tác mẫu G1 có làm được thật không: giới hạn khớp, tốc độ, cẳng tay/cổ tay chạm bàn, tay hoặc vật đâm vào thân. CPU, vài giây, ~/v2d:
  m3/.venv/bin/python g1/check_ref.py outputs/g1/ep28 outputs/g1/ep37
Khối va chạm = ống trụ trong URDF G1 coi như viên nang; bàn = mặt phẳng rộng (chặt hơn bàn tròn nhỏ trong mô phỏng)."""
import sys, os, glob, json, numpy as np, xml.etree.ElementTree as E, pyarrow.parquet as pq, trimesh
from scipy.spatial.transform import Rotation as Rt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g1_kin import Robot, URDF, SIDES, f

def caps():
    out = {}
    for l in E.parse(URDF).getroot().findall("link"):
        for c in l.findall("collision"):
            g = c.find("geometry")[0]; o = c.find("origin")
            if g.tag == "cylinder": out.setdefault(l.get("name"), []).append((f(o.get("xyz") if o is not None else None), Rt.from_euler("xyz", f(o.get("rpy") if o is not None else None)).as_matrix()[:, 2], float(g.get("radius")), float(g.get("length")) / 2))
    return out
def pts(X, c, n=9): p, a, r, h = c; loc = p + np.linspace(-h, h, n)[:, None] * a; return X[0][:, None] + np.einsum("tij,nj->tni", X[1], loc), r
rob = Robot(); C = caps(); ARMS = [l for l in C if any(k in l for k in ("shoulder", "elbow", "wrist"))]; BODY = [l for l in C if l == "torso_link"]
print("ống va chạm:", {k: [(round(c[2], 3), round(2 * c[3], 3)) for c in v] for k, v in C.items()})
for D in sys.argv[1:]:
    rep = json.load(open(f"{D}/g1_report.json")); tab = rep["table_m"]; d = pq.read_table(glob.glob(f"{D}/processed/*/robot_name=g1_sharpa/data.parquet")[0]).to_pylist()[0]; J = np.array(d["robot_joint_positions"]); N = d["robot_joint_names"]; Q = {n: J[:, i] for i, n in enumerate(N)}; fps = d["fps"]
    lim = np.array([rob.lim[n] for n in N]); over = np.maximum(lim[:, 0] - J, J - lim[:, 1]).max(); v = np.abs(np.diff(J, axis=0)) * fps; hl = [l for l in rob.J if any(l == f"{s}_{x}" for s in SIDES for x in [f"{g}_{k}" for g in ("thumb", "index", "middle", "ring", "pinky") for k in ("DP", "PP", "MP", "MC")] + ["hand_C_MC"])]
    X = rob.fk(Q, ARMS + BODY + hl); low = {l: min((pts(X[l], c)[0][..., 2] - c[2]).min(1) for c in C[l]) - tab for l in ARMS}; worst = np.min(list(low.values()), 0)
    B = [pts(X[b], c, 15) for b in BODY for c in C[b]]
    def body(P, r): return np.min([np.linalg.norm(P[:, :, None] - b[:, None], axis=-1).min((1, 2)) - r - br for b, br in B], 0)
    arm = np.min([body(*pts(X[l], c)) for l in ARMS if "shoulder" not in l for c in C[l]], 0); hand = body(np.stack([X[l][0] for l in hl], 1), .012); ob = {}
    for i, (nm, m) in enumerate(zip(d["object_body_names"], d["object_mesh_paths"])):
        V = np.asarray(trimesh.load(m, force="mesh").vertices); V = V[:: max(len(V) // 400, 1)]; R = Rt.from_quat(np.array(d["object_body_wxyz"])[:, i][:, [1, 2, 3, 0]]).as_matrix(); ob[nm] = body(np.einsum("tij,nj->tni", R, V) + np.array(d["object_body_position"])[:, i][:, None], 0)
    pc = lambda x: f"{100 * np.mean(x < 0):.0f}% frame, sâu nhất {max(-x.min(), 0) * 100:.1f} cm"
    print(f"{os.path.basename(D)}: vượt giới hạn khớp {max(over, 0):.4f} rad | tốc độ tay tối đa {v[:, [i for i, n in enumerate(N) if n.endswith('_joint')]].max():.1f} rad/s | cẳng/cổ tay chạm bàn: {pc(worst)} ({min(low, key=lambda l: low[l].min())}) | tay–thân: {pc(arm)} | bàn tay–thân: {pc(hand)} | vật–thân: " + ", ".join(f"{k} {pc(x)}" for k, x in ob.items()))
