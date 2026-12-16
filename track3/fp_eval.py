#!/usr/bin/env python3
"""Track 3 — đo pose vật FoundationPose (từ video) so với mocap trên episode public, theo cách chấm của Kaggle (xấp xỉ):
  ADD (cốc: ADD-S = điểm gần nhất, vì xoay quanh trục cốc không bị chấm), AUC trên ngưỡng 1–9 cm, sai số tâm, sai số hướng
  (cốc: góc giữa trục đối xứng), SP-SR (tâm TB ≤ 10 cm và hướng TB ≤ 0.5 rad), MP-SR (< 3 cm và < 30°).
So sánh trong hệ camera: pose mocap đưa về camera bằng camera của recon.npz (camera này neo theo mocap → chỉ dùng để KIỂM TRA).
  python fp_eval.py --ep-dir outputs/track3/ep11 --episode 11 [--objects beige_cup]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp_prep import DATA, mesh_file  # noqa: E402

SYM_AXIAL = {"beige_cup", "blue_cup"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True); ap.add_argument("--episode", type=int, required=True); ap.add_argument("--objects", nargs="*")
    a = ap.parse_args()
    import trimesh
    ep = Path(a.ep_dir); r = np.load(ep / "recon.npz")
    Rcw = np.transpose(r["cam_R_wc"], (0, 2, 1)); tcw = -np.einsum("tij,tj->ti", Rcw, r["cam_t_wc"])
    rows = pq.read_table(DATA / f"data/chunk-000/episode_{a.episode:06d}.parquet").column("observation.objects").to_pylist()
    names = [o["name"] for o in rows[0]]; P = np.array([[o["pose"] for o in rw] for rw in rows], float); vis = np.array([[o["visible"] for o in rw] for rw in rows])
    res = {}
    objs = a.objects or [n for n in names if (ep / "fp" / n / "poses").exists()]
    # căn kiểu Kaggle ("one rigid world transform from the initial scene"): pose dự đoán đưa ra THẾ GIỚI bằng camera VO (Tcw),
    # rồi 1 phép biến đổi cứng duy nhất khớp vật đầu tiên ở frame đầu với GT → loại sai số neo camera, giữ sai số trôi VO + FP
    def pred_world(nm, i):
        f = ep / "fp" / nm / "poses" / f"{i:06d}.json"
        if not f.exists():
            return None
        j = json.load(open(f)); q = j["rotation"]; Rp = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); tp = np.array(j["translation"])
        return Rcw[i].T @ Rp, Rcw[i].T @ (tp - tcw[i])
    k0 = names.index(objs[0]); i0 = int(np.flatnonzero(vis[:, k0])[0]); Rw0, tw0 = pred_world(objs[0], i0)
    Rg0 = Rot.from_quat(P[i0, k0, 3:7], scalar_first=True).as_matrix(); tg0 = P[i0, k0, :3]
    RA = Rg0 @ Rw0.T; tA = tg0 - RA @ tw0                                     # T_align: thế giới dự đoán → thế giới GT
    for nm in objs:
        k = names.index(nm); pd = ep / "fp" / nm / "poses"; T = len(rows)
        mesh = trimesh.load(str(mesh_file(nm)), force="mesh"); pts = np.asarray(trimesh.sample.sample_surface(mesh, 2000, seed=0)[0])
        ev, evec = np.linalg.eigh(np.cov((pts - pts.mean(0)).T)); gaps = [abs(ev[0] - ev[1]) + abs(ev[0] - ev[2]), abs(ev[1] - ev[0]) + abs(ev[1] - ev[2]), abs(ev[2] - ev[0]) + abs(ev[2] - ev[1])]
        axis = evec[:, int(np.argmax(gaps))]                                   # trục đối xứng (cốc): trị riêng khác biệt nhất
        sym = nm in SYM_AXIAL; add, pe, oe, fr, addw, pew = [], [], [], [], [], []
        for i in range(T):
            f = pd / f"{i:06d}.json"
            if not (f.exists() and vis[i, k]):
                continue
            j = json.load(open(f)); q = j["rotation"]; Rp = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); tp = np.array(j["translation"])
            Rg = Rcw[i] @ Rot.from_quat(P[i, k, 3:7], scalar_first=True).as_matrix(); tg = Rcw[i] @ P[i, k, :3] + tcw[i]
            A = pts @ Rp.T + tp; B = pts @ Rg.T + tg
            add.append(cKDTree(B).query(A)[0].mean() if sym else np.linalg.norm(A - B, axis=1).mean())
            pe.append(np.linalg.norm(tp - tg))
            oe.append(np.arccos(np.clip((Rp @ axis) @ (Rg @ axis), -1, 1)) if sym
                      else Rot.from_matrix(Rp.T @ Rg).magnitude()); fr.append(i)
            # thế giới, căn 1 lần theo cảnh đầu
            Rw, tw = pred_world(nm, i); Ra_, ta_ = RA @ Rw, RA @ tw + tA
            Rgw = Rot.from_quat(P[i, k, 3:7], scalar_first=True).as_matrix(); tgw = P[i, k, :3]
            A2 = pts @ Ra_.T + ta_; B2 = pts @ Rgw.T + tgw
            addw.append(cKDTree(B2).query(A2)[0].mean() if sym else np.linalg.norm(A2 - B2, axis=1).mean()); pew.append(np.linalg.norm(ta_ - tgw))
        add, pe, oe, addw, pew = map(np.array, (add, pe, oe, addw, pew))
        th = np.linspace(0.01, 0.09, 81); auc = float(np.mean([(add <= t).mean() for t in th])); aucw = float(np.mean([(addw <= t).mean() for t in th]))
        res[nm] = {"frames": len(fr), "auc_world_aligned": round(aucw, 3), "pos_err_world_cm": round(float(pew.mean()) * 100, 2),
                   "auc": round(auc, 3), "add_cm_median": round(float(np.median(add)) * 100, 2), "pos_err_cm_mean": round(float(pe.mean()) * 100, 2),
                   "rot_err_deg_mean": round(float(np.degrees(oe.mean())), 1), "sp_success": bool(pe.mean() <= 0.10 and oe.mean() <= 0.5),
                   "mp_success": bool(pe.mean() < 0.03 and np.degrees(oe.mean()) < 30),
                   "worst_frames": [int(fr[x]) for x in np.argsort(-add)[:5]]}
        print(nm, json.dumps(res[nm], ensure_ascii=False), flush=True)
    json.dump(res, open(ep / "fp" / "eval.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
