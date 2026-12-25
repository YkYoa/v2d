"""Track 1 — đặc trưng cho mô hình sửa khoảng cách (chỉ thứ có ở clip thi thật). Dùng bởi t1_depth_rel.py."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
L = np.log
def prep(F, E, track):
    F.TR = track; d = F.load(E)
    if d is None: return None
    c, r = d["f_c"], d["f_rel"]; b = np.stack([F.fill(d["f_box_p"][:, i]) for i in range(4)], 1); up = d["f_up"]; h = (r + c[:, None]) @ up; hc = c @ up
    # khoảng cách tới đường ngắm của mép hộp: chiều cao hộp mask × khoảng cách so với chiều cao chiếu của thân (đo "thân vẽ ra to hơn hay nhỏ hơn mask")
    v = (r[..., 1] + c[:, None, 1]) / (r[..., 2] + c[:, None, 2]) * d["f_K"][1]; u = (r[..., 0] + c[:, None, 0]) / (r[..., 2] + c[:, None, 2]) * d["f_K"][0]
    d["X"] = np.stack([L(c[:, 2]), c[:, 0] / c[:, 2], c[:, 1] / c[:, 2], d["rp"], d["fk"], hc, h.min(1), np.ptp(h, axis=1), np.ptp(r[..., 2], axis=1), np.ptp(r[..., 0], axis=1),
                       gf(L(np.maximum(b[:, 1] - b[:, 0], 5) / np.maximum(np.ptp(u, axis=1), 5)), 3, mode="nearest"), gf(L(np.maximum(b[:, 3] - b[:, 2], 5) / np.maximum(np.ptp(v, axis=1), 5)), 3, mode="nearest"), b[:, 3] / 576, F.fill(d["f_edge_p"])], 1)
    d["R"] = r.reshape(len(c), -1); e = gf(d["eb"], 3, mode="nearest"); d["yb"] = np.clip(e - e[:4].mean(), -.2, .2); q = gf(d["eo"] - d["eb"], 3, mode="nearest"); d["yr"] = np.clip(q, -.2, .2)
    o = d["f_obj_" + track]; d["XO"] = np.concatenate([np.stack([d["ro"], d["rp"], d["ro"] - d["rp"], L(np.maximum(d["zo"], .2)) - L(d["zb"]), L(np.maximum(d["zo"], .2)), o[:, 1] / np.maximum(o[:, 2], .2), F.fill(d["f_edge_o"]), F.fill(d["f_edge_p"]), L(np.maximum(F.fill(d["f_area_o"]), 1e-5)), (o @ up) - h.min(1)], 1)], 1)
    return d
