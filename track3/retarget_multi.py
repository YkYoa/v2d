#!/usr/bin/env python3
"""Track 3 (agent B) — retarget NHIỀU VẬT: keypoint 2 tay + quỹ đạo K vật (recon.npz theo hợp đồng chung) → tham chiếu FlashCHORD
cho tay Sharpa Wave, mỗi vật là 1 body cứng độc lập có URDF riêng (FlashCHORD: object_urdf_paths dài bằng object_body_names;
tiếp xúc part_id = chỉ số body + 1). Dùng lại IK / tiếp xúc / mặt đỡ của phone_demo/retarget_sharpa.py (không đổi đường 1 vật).

recon.npz cần: fps, kp_right, kp_left, objects [K], obj_pos_all [T,K,3], obj_wxyz_all [T,K,4] (w trước), mesh_paths_all [K], main_index,
table_z (mặt bàn thật), tuỳ chọn obj_valid_all, origin + cam_height (rút tay về phía camera), support_boxes.
Chạy trong venv FlashCHORD trên server:
  python track3/retarget_multi.py --recon outputs/track3/ep11/recon_multi.npz --seq t3m11 --out outputs/phone_demo/t3m11/task
Ghi: <out>/processed/sequence_id=<seq>/robot_name=sharpa_wave/data.parquet, <out>/processed/<seq>_<vật>{.obj,_visual.stl,_rigid.urdf},
     <out>/reconstructed_stage/<seq>_support.usda, <out>/retarget_report.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import trimesh
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phone_demo"))
import retarget_sharpa as rs  # noqa: E402

USDA_MULTI = """#usda 1.0
(
    defaultPrim = "support_surfaces"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "support_surfaces"
{{
    def Cylinder "{name}_0" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        uniform token axis = "Z"
        double height = 0.01
        double radius = {radius}
        double3 xformOp:translate = ({x}, {y}, {z})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
{extra}}}
"""


def safe(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


def inertia(mass, ext, ratio):
    I = np.array([mass / 12 * (ext[j] ** 2 + ext[k] ** 2) for j, k in ((1, 2), (0, 2), (0, 1))]); raw = I.copy(); i0 = int(I.argmin())
    if ratio > 0 and I.mean() / I[i0] > ratio:                              # như retarget_sharpa: ổn định VOC (mean/I_min ≤ ratio)
        I[i0] = (I.sum() - I[i0]) / (3 * ratio - 1)
    return I, raw


def snap_tips(tg, tip_idx, surfs, P, Q, hold, thr, depth=0.004, window=9, human=None):
    """Phóng tay ×1.2 đẩy ngón cái ra xa vật → tham chiếu không có lực kẹp. Lúc cầm: đích đầu ngón = điểm gần nhất trên mặt vật, lún `depth`.
    human [T, 5, 3]: đo điểm gần nhất từ đầu ngón NGƯỜI (chưa phóng) → ngón robot chạm đúng chỗ, đúng phía của vật như tay người (vật mỏng: đo từ tay đã phóng hay nhảy sang phía kia)."""
    from scipy.signal import savgol_filter
    tg = tg.copy(); tips = tg[:, tip_idx]; d = np.zeros_like(tips); lim = np.full(len(tip_idx), thr); lim[0] = 2 * thr          # tip_idx[0] = ngón cái
    for k, sf in enumerate(surfs):
        R = Rot.from_quat(Q[:, k], scalar_first=True).as_matrix(); loc = np.einsum("tji,tkj->tki", R, tips - P[:, k, None]); src = loc if human is None else np.einsum("tji,tkj->tki", R, human - P[:, k, None])
        dist, i = sf.tree.query(src.reshape(-1, 3)); v = (sf.p[i] - depth * sf.n[i]).reshape(loc.shape) - loc
        d += np.einsum("tij,tkj->tki", R, v) * ((dist.reshape(loc.shape[:2]) < lim) & hold[:, k, None])[..., None]
    w = min(window, len(tg) - (1 - len(tg) % 2)); w -= 1 - w % 2
    tg[:, tip_idx] = tips + (savgol_filter(d, w, 2, axis=0, mode="nearest") if w >= 5 else d)
    return tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True); ap.add_argument("--seq", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--xml-dir", default=rs.DEFAULT_XML_DIR); ap.add_argument("--scale", type=float, default=1.2)
    ap.add_argument("--smooth", type=int, default=9); ap.add_argument("--mass", type=float, default=0.3)
    ap.add_argument("--contact-thr", type=float, default=0.02); ap.add_argument("--palm-thr", type=float, default=0.035)
    ap.add_argument("--min-visible", type=float, default=0.3); ap.add_argument("--max-pen", type=float, default=0.01)
    ap.add_argument("--w-prev", type=float, default=0.02); ap.add_argument("--inertia-ratio", type=float, default=1.5)
    ap.add_argument("--retreat", type=float, default=0.2)
    ap.add_argument("--heavy-resting", type=float, default=0.0, help="khối lượng (kg) cho vật NẰM YÊN (dịch < 3 cm, xoay < 15° cả clip) — gần như đứng yên trong sim mà vẫn là body động (FlashCHORD chỉ nhận gốc FREE); 0 = tắt")
    ap.add_argument("--snap-depth", type=float, default=0.004, help="m: đích đầu ngón lún vào mặt vật bao nhiêu (âm = đứng ngoài; đích là TRỤC ngón, bán kính ngón ~7 mm → vật mỏng nên ≤ 0)")
    ap.add_argument("--snap-human", action="store_true", help="--tip-snap đo từ đầu ngón NGƯỜI thay vì đầu ngón đã phóng ×scale (giữ đúng phía của vật; dùng cùng track3/grip_side_fix.py)")
    ap.add_argument("--tip-snap", type=float, default=0.0, help="m (vd 0.03; 0 = tắt): lúc đang cầm vật (hold_right/left của track3/hand_contact_fix.py) kéo đích đầu ngón robot cách vật dưới mức này (ngón cái: gấp đôi) tới mặt vật, lún 4 mm")
    ap.add_argument("--objects", nargs="*", help="chỉ giữ các vật này (mặc định: tất cả)")
    ap.add_argument("--declare-fps", type=float, default=0.0, help="ghi fps này vào parquet thay cho fps thật (Track 3 nộp bài: 20 = sim.fps, kèm task.motion_speed=1 → evaluator không lấy mẫu lại, bước i = frame video i)")
    ap.add_argument("--use-support-boxes", action="store_true", help="dùng support_boxes của recon (bệ đỡ cho bản 1 vật; nhiều vật thì vật đỡ đã có trong sim)")
    a = ap.parse_args()
    out = Path(a.out).resolve(); proc = out / "processed"; proc.mkdir(parents=True, exist_ok=True)
    rec = dict(np.load(a.recon))                                              # chỉ mảng số / chuỗi (file của chính pipeline)
    names = [str(n) for n in rec["objects"]]; keep = [i for i, n in enumerate(names) if not a.objects or n in a.objects]
    names = [names[i] for i in keep]; K = len(names)
    P = np.asarray(rec["obj_pos_all"], float)[:, keep]; Q = np.asarray(rec["obj_wxyz_all"], float)[:, keep]
    Q /= np.linalg.norm(Q, axis=-1, keepdims=True); T = len(P); fps = float(rec["fps"])
    assert np.isfinite(P).all() and np.isfinite(Q).all(), "pose vật phải hữu hạn ở mọi frame (lấp frame thiếu trước)"
    mi = int(rec.get("main_index", 0)); mi = keep.index(mi) if mi in keep else 0
    meshes = [trimesh.load(str(np.asarray(rec["mesh_paths_all"])[i]), force="mesh", process=False) for i in keep]
    table_z = float(rec["table_z"])

    # ---- tay (như retarget_sharpa): lấp + làm mượt, rút về phía camera ở đầu/cuối
    kps, vis = {}, {}; retreat = None
    if "origin" in rec and "cam_height" in rec and a.retreat > 0:
        cam = -np.asarray(rec["origin"], float); d = cam[:2] - P[0, mi, :2]
        retreat = np.r_[a.retreat * d / (np.linalg.norm(d) + 1e-9), 0.05]
    for s in rs.SIDES:
        kps[s], vis[s] = rs.fill_and_smooth(np.asarray(rec[f"kp_{s}"], float), a.smooth, retreat)
    used = [s for s in rs.SIDES if kps[s] is not None and vis[s] >= a.min_visible]
    assert used, "không tay nào đủ dữ liệu"
    for s in rs.SIDES:
        if s not in used:
            o = used[0]; c = P[0, mi]; park = kps[o][:1].copy(); park[..., 0] = 2 * c[0] - park[..., 0]
            away = np.sign(park[0, 0, 0] - c[0]) or (1.0 if s == "left" else -1.0); park[..., 0] += away * 0.25; park[..., 2] += 0.05
            kps[s] = np.repeat(park, T, 0); print(f"tay {s}: chỉ thấy {vis[s]:.0%} → đứng yên bên cạnh")

    # ---- IK, đẩy đầu ngón ra khỏi MỌI vật
    surfs = [rs.Surface(m) for m in meshes]; cols, stats = {}, {}
    tip_idx = [i for i, (n, _, _) in enumerate(rs.TASKS) if n.endswith("tip_site")]
    for s in rs.SIDES:
        h = rs.Hand(a.xml_dir, s); q = None; QQ, E = [], []
        tg = h.targets(kps[s], a.scale); pushed = 0
        if a.tip_snap > 0 and f"hold_{s}" in rec:
            tg = snap_tips(tg, tip_idx, surfs, P, Q, np.asarray(rec[f"hold_{s}"])[:, keep], a.tip_snap, depth=a.snap_depth, human=kps[s][:, [4, 8, 12, 16, 20]] if a.snap_human else None)
        if a.max_pen >= 0 and s in used:
            for k in range(K):
                tg, pk = rs.limit_penetration(tg, tip_idx, surfs[k], P[:, k], Q[:, k], a.max_pen); pushed += pk
        for t in range(T):
            q, e = h.solve(kps[s][t], a.scale, tg[t], q_prev=q, iters=200 if q is None else 40, w_prev=a.w_prev if s in used else 1.0)
            QQ.append(q); E.append(e)
        QQ = np.array(QQ); E = np.array(E); frames = np.stack([h.frame_poses(q) for q in QQ])
        cols[f"{s}_robot_finger_joint_names"] = h.finger_names
        cols[f"{s}_robot_frame_names"] = [n for n, _ in h.frames]
        cols[f"{s}_robot_frame_task_names"] = [f"{s}_{n}" for n, _, _ in rs.TASKS]
        cols[f"robot_{s}_wrist_position"] = QQ[:, :3]; cols[f"robot_{s}_wrist_wxyz"] = QQ[:, 3:7]
        cols[f"robot_{s}_finger_joints"] = QQ[:, h.qadr]; cols[f"robot_{s}_frames"] = frames
        cols[f"robot_{s}_frame_task_errors"] = E
        stats[s] = {"used": s in used, "visible": round(vis[s], 3), "task_err_cm_mean": round(float(E.mean() * 100), 2),
                    "tip_err_cm_mean": round(float(E[:, tip_idx].mean() * 100), 2), "frames_pushed_out": pushed}

    # ---- tiếp xúc: mỗi ô (đốt) gán vào vật GẦN NHẤT; part_id = chỉ số vật + 1
    for s in rs.SIDES:
        lp = rs.link_points(kps[s]); res = [surfs[k].contacts(lp, P[:, k], Q[:, k], a.contact_thr, a.palm_thr) for k in range(K)]
        D = np.stack([r_[3] for r_ in res], 0); best = D.argmin(0)                # [T,16]
        cp = np.take_along_axis(np.stack([r_[0] for r_ in res], 0), best[None, ..., None], 0)[0]
        cn = np.take_along_axis(np.stack([r_[1] for r_ in res], 0), best[None, ..., None], 0)[0]
        lim = np.full(lp.shape[1], a.contact_thr); lim[0] = a.palm_thr
        act = rs.debounce(np.take_along_axis(D, best[None], 0)[0] < lim[None]) if s in used else np.zeros(best.shape, bool)
        cn = cn / np.linalg.norm(cn, axis=-1, keepdims=True).clip(min=1e-9)
        cols[f"mano_{s}_object_contact_positions"] = cp * act[..., None]
        cols[f"mano_{s}_object_contact_normals"] = cn * act[..., None]
        cols[f"mano_{s}_object_contact_part_ids"] = ((best + 1) * act).astype(np.int64)
        stats[s]["contact_frames_frac_per_object"] = {names[k]: round(float((act & (best == k)).any(1).mean()), 3) for k in range(K)}

    # ---- asset từng vật
    body, mpaths, upaths, radii, obj_rep = [], [], [], [], {}
    for k, (nm, m) in enumerate(zip(names, meshes)):
        b = f"{safe(a.seq)}_{safe(nm)}"; body.append(safe(nm))
        m.export(proc / f"{b}.obj"); m.export(proc / f"{b}_visual.stl")
        v = np.asarray(m.vertices); r_ = float(np.linalg.norm(v, axis=1).max()); ext = m.bounding_box.extents
        tr_ = float(np.linalg.norm(P[:, k] - P[0, k], axis=1).max()); rt_ = float(np.degrees((Rot.from_quat(Q[0, k], scalar_first=True).inv() * Rot.from_quat(Q[:, k], scalar_first=True)).magnitude()).max())
        resting = tr_ < 0.03 and rt_ < 15.0; mass = a.heavy_resting if (a.heavy_resting > 0 and resting) else a.mass
        I, raw = inertia(mass, ext, a.inertia_ratio)
        (proc / f"{b}_rigid.urdf").write_text(rs.URDF.format(name=b, mass=mass, ixx=I[0], iyy=I[1], izz=I[2]))
        mpaths.append(str(proc / f"{b}.obj")); upaths.append(str(proc / f"{b}_rigid.urdf")); radii.append(r_)
        R0 = Rot.from_quat(Q[0, k], scalar_first=True).as_matrix(); bot = float((v @ R0.T + P[0, k])[:, 2].min())
        obj_rep[nm] = {"resting": resting, "mass_kg": mass, "radius_m": round(r_, 4), "extents_m": np.round(ext, 3).tolist(), "bottom_minus_table_cm": round((bot - table_z) * 100, 2),
                       "travel_m": round(float(np.linalg.norm(P[:, k].max(0) - P[:, k].min(0))), 3), "inertia_used": np.round(I, 8).tolist()}
    # mặt bàn: đĩa phủ mọi vật ở frame đầu (đặt ở mặt bàn THẬT — vật nằm chồng lên vật khác vẫn đúng)
    c0 = P[0, :, :2].mean(0); rad = max(0.10, max(float(np.linalg.norm(P[0, k, :2] - c0)) + radii[k] for k in range(K)))
    (out / "reconstructed_stage").mkdir(exist_ok=True)
    extra, sup_info = rs.support_cubes(rec["support_boxes"]) if (a.use_support_boxes and "support_boxes" in rec and len(rec["support_boxes"])) else ("", [])
    (out / "reconstructed_stage" / f"{a.seq}_support.usda").write_text(
        USDA_MULTI.format(name=a.seq, radius=rad, x=float(c0[0]), y=float(c0[1]), z=table_z - 0.005, extra=extra))

    cols.update({
        "raw_motion_file": str(Path(a.recon).resolve()), "fps": a.declare_fps or fps,
        "object_name": a.seq, "safe_object_name": safe(a.seq), "object_body_names": body, "safe_object_body_names": body,
        "object_mesh_paths": mpaths, "object_urdf_paths": upaths, "object_mesh_radius": radii, "object_articulation": np.zeros(T),
        "object_root_position": P[:, mi], "object_root_axis_angle": Rot.from_quat(Q[:, mi], scalar_first=True).as_rotvec(),
        "object_body_position": P, "object_body_wxyz": Q,
        "source_kind": "keypoints21_no_mano_multi", "hand_to_robot_scale": a.scale,
    })
    pdir = proc / f"sequence_id={a.seq}" / "robot_name=sharpa_wave"; pdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: [v.tolist() if isinstance(v, np.ndarray) else v] for k, v in cols.items()}), pdir / "data.parquet")
    rep = {"frames": T, "fps": fps, "objects": names, "main": names[mi], "table_z": round(table_z, 4), "table_radius_m": round(rad, 3),
           "per_object": obj_rep, **stats}
    if sup_info:
        rep["support_boxes"] = sup_info
    (out / "retarget_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False)); print("→", pdir / "data.parquet")


if __name__ == "__main__":
    main()
