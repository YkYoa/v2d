"""Patch 16/11: chọn hệ số mét + hướng hộp theo IoU hình chiếu với mask SAM2 (ICP e/k thiên k lớn → hộp vẽ nhỏ hơn thật 15–20 %),
giữ yên vật lúc nằm im đầu/cuối clip, thống kê khớp tay nằm trong vật. Chạy một lần: python iou_scale_patch.py <hands_object_from_video.py>"""
import sys

p = sys.argv[1]; s = open(p, encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70]); s = s.replace(old, new)


rep('def init_box(obs, size, table_z, ups=(0, 1, 2)):\n    """Hộp nằm trên bàn ở frame đầu: thử 3 mặt úp xuống × các góc yaw, lấy nghiệm ICP tốt nhất."""',
    'def init_box(obs, size, table_z, ups=(0, 1, 2), sil=None):\n    """Hộp nằm trên bàn ở frame đầu: thử 3 mặt úp xuống × các góc yaw, lấy nghiệm ICP tốt nhất.\n'
    '    sil(R, t) → IoU hình chiếu hộp với mask SAM2: khi có, chọn nghiệm theo IoU (ICP chỉ thấy 2–3 mặt nên hay chọn sai yaw/tỉ lệ)."""')
rep('            cost = e + 0.002 * tilt + abs((t[2] - size[up] / 2) - table_z)   # hộp đang nằm yên: phẳng và chạm bàn\n'
    '            if best is None or cost < best[0]:\n                best = (cost, R, t, e, up, tilt)\n'
    '    return best[1], best[2], best[3], best[4], best[5], model, tree',
    '            cost = e + 0.002 * tilt + abs((t[2] - size[up] / 2) - table_z)   # hộp đang nằm yên: phẳng và chạm bàn\n'
    '            iou = sil(R, t) if sil is not None else np.nan\n'
    '            if sil is not None:\n                cost = (1 - iou) + 0.5 * cost\n'
    '            if best is None or cost < best[0]:\n                best = (cost, R, t, e, up, tilt, iou)\n'
    '    init_box.last_iou = best[6]\n'
    '    return best[1], best[2], best[3], best[4], best[5], model, tree')
rep('            sup_pts = pts[sm].astype(np.float64) if sm.sum() > 200 else None\n',
    '            sup_pts = pts[sm].astype(np.float64) if sm.sum() > 200 else None\n'
    '            mask0 = {1: lab == 1, 2: lab == 2}; valid0 = hand_d == 0             # mask SAM2 frame đầu (bỏ vùng tay) cho IoU hình chiếu\n')
rep('    ks = [a.metric_scale] if a.metric_scale else ([1.0] if a.no_box_scale else np.linspace(0.75, 1.35, 25)); trials = []\n',
    '    corners_u = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2.0\n'
    '\n'
    '    def make_sil(sz, lab_id, kk):\n'
    '        """IoU (vùng không có tay) giữa đa giác chiếu của hộp (hệ thế giới chưa trừ origin, tỉ lệ kk) và mask SAM2 frame đầu."""\n'
    '        m = mask0[lab_id] & valid0; area = m.sum()\n'
    '\n'
    '        def f(Rb, tb):\n'
    '            pw = (corners_u * sz) @ Rb.T + tb; pc = (pw - np.array([0, 0, d0 * kk + a.table_z])) @ Rwc\n'
    '            if (pc[:, 2] <= 1e-6).any() or not area:\n'
    '                return 0.0\n'
    '            uvp = np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], -1)\n'
    '            poly = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(poly, cv2.convexHull(uvp.round().astype(np.int32)), 1)\n'
    '            poly = poly.astype(bool) & valid0\n'
    '            return float((poly & m).sum() / max((poly | m).sum(), 1))\n'
    '        return f\n'
    '    ks = [a.metric_scale] if a.metric_scale else ([1.0] if a.no_box_scale else np.linspace(0.70, 1.20, 26)); trials = []\n')
rep('        st = [(lambda r: (r[2] / kk, kk))(init_box(to_world(qs, kk), ssz, a.table_z, (2,))) for kk in ks]\n'
    '        ks = [min(st)[1]]; log(f"k theo bệ đỡ: {ks[0]:.3f} (ICP bệ đỡ {min(st)[0] * ks[0] * 1000:.1f} mm)")\n',
    '        st = []\n'
    '        for kk in ks:\n'
    '            r = init_box(to_world(qs, kk), ssz, a.table_z, (2,), sil=make_sil(ssz, 2, kk)); st.append((-init_box.last_iou, kk, r[2]))\n'
    '        best_s = min(st); ks = [best_s[1]]\n'
    '        log(f"k theo bệ đỡ (IoU hình chiếu): {ks[0]:.3f}, IoU {-best_s[0]:.3f}, ICP {best_s[2] * 1000:.1f} mm")\n')
rep('        R, t, e, up, tilt, model, tree = init_box(to_world(q0, k), size, a.table_z, (a.box_up_axis,) if a.box_up_axis is not None else (0, 1, 2))\n'
    '        trials.append((e / k, k, R, t, up, tilt))                            # e/k: so sánh công bằng giữa các tỉ lệ\n'
    '    e0, k, R, t, up, tilt = min(trials, key=lambda x: x[0]); e0 *= k\n',
    '        R, t, e, up, tilt, model, tree = init_box(to_world(q0, k), size, a.table_z, (a.box_up_axis,) if a.box_up_axis is not None else (0, 1, 2),\n'
    '                                                  sil=make_sil(size, 1, k))\n'
    '        trials.append((-init_box.last_iou, k, R, t, up, tilt, e))           # chọn theo IoU hình chiếu (ICP e/k thiên k lớn: hộp vẽ nhỏ hơn thật)\n'
    '    iou0, k, R, t, up, tilt, e0 = min(trials, key=lambda x: x[0]); iou0 = -iou0\n'
    '    log(f"k theo IoU hình chiếu vật: {k:.3f}, IoU {iou0:.3f} (ICP {e0 * 1000:.1f} mm)")\n')
rep('        Rs_, ts_, es_, _, tilt_s, _, _ = init_box(to_world(sup_pts * scale[0], k, origin), ssz, a.table_z, (2,))\n',
    '        Rs_, ts_, es_, _, tilt_s, _, _ = init_box(to_world(sup_pts * scale[0], k), ssz, a.table_z, (2,), sil=make_sil(ssz, 2, k)); ts_ = ts_ - origin\n'
    '        log(f"bệ đỡ IoU hình chiếu {init_box.last_iou:.3f}")\n')
rep('    w = min(11, T - (1 - T % 2)); w -= 1 - w % 2\n    if w >= 5:\n        ts = savgol_filter(ts, w, 2, axis=0, mode="nearest")\n        rv = Rot.from_matrix(Rs[0]).inv()',
    '    # vật nằm yên đầu / cuối clip: ICP từng frame rung vài mm–độ → giữ một tư thế (đầu: tư thế khởi tạo theo IoU; cuối: trung vị)\n'
    '    from scipy.ndimage import median_filter as _mf\n'
    '    tm = _mf(ts, size=(5, 1), mode="nearest"); mv = np.linalg.norm(tm - t, axis=1) > a.rest_tol\n'
    '    n_rest0 = int(np.argmax(mv)) if mv.any() else T\n'
    '    if n_rest0 > 2:\n'
    '        ts[:n_rest0 - 1] = t; Rs[:n_rest0 - 1] = R\n'
    '    tail = tm[-max(3, T // 20):].mean(0); mv_end = np.linalg.norm(tm - tail, axis=1) > a.rest_tol\n'
    '    n_rest1 = T - 1 - int(np.flatnonzero(mv_end)[-1]) if mv_end.any() else 0\n'
    '    if n_rest1 > 2:\n'
    '        j = T - n_rest1 + 1; jm = j + int(np.argmin(np.linalg.norm(ts[j:] - np.median(ts[j:], 0), axis=1)))\n'
    '        ts[j:] = np.median(ts[j:], 0); Rs[j:] = Rs[jm]\n'
    '    log(f"vật nằm yên: {max(n_rest0 - 1, 0)} frame đầu, {max(n_rest1 - 1, 0)} frame cuối (ngưỡng {a.rest_tol * 100:.1f} cm)")\n'
    '    w = min(11, T - (1 - T % 2)); w -= 1 - w % 2\n    if w >= 5:\n        ts = savgol_filter(ts, w, 2, axis=0, mode="nearest")\n        rv = Rot.from_matrix(Rs[0]).inv()')
rep('    ap.add_argument("--hand-depth"',
    '    ap.add_argument("--rest-tol", type=float, default=0.015, help="vật lệch khỏi tư thế nằm yên đầu/cuối quá ngưỡng này (m) mới coi là đang bị cầm")\n'
    '    ap.add_argument("--hand-depth"')
rep('"hands": rep_h,', '"box_iou_frame0": round(float(iou0), 3), "hand_in_object": pen_stats, "hands": rep_h,')
rep('    q_wxyz = Rot.from_matrix(Rs).as_quat(scalar_first=True)\n',
    '    pen_stats = {}                                                           # khớp tay nằm TRONG vật (cm): tay không thể xuyên hộp\n'
    '    for name in ("right", "left"):\n'
    '        kk_ = kp[name]; okf = np.isfinite(kk_[:, 0, 0])\n'
    '        if not okf.any():\n'
    '            continue\n'
    '        loc = np.einsum("tji,tkj->tki", Rs, kk_ - ts[:, None])[okf]          # về hệ vật: R^T (p - t)\n'
    '        dmax = np.min(size / 2 - np.abs(loc), axis=-1).max(1)              # > 0: khớp sâu nhất nằm trong hộp bao nhiêu\n'
    '        pen_stats[name] = {"frames_gt1cm_frac": round(float((dmax > 0.01).mean()), 3), "max_cm": round(float(dmax.max() * 100), 1)}\n'
    '    log(f"tay trong vật: {pen_stats}")\n'
    '    q_wxyz = Rot.from_matrix(Rs).as_quat(scalar_first=True)\n')
open(p, "w", encoding="utf-8").write(s); print("patched", p)
