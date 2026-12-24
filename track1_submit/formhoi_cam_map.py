"""Xác định camera edex c0..c7 ứng với video front/back/left/right của FORM-HOI: chiếu đỉnh người GT (hệ c0) qua từng camera,
   so với mask người từng view (tỉ lệ điểm chiếu rơi vào mask). In ma trận điểm + chiều transform đúng.
   python track1_submit/formhoi_cam_map.py <seq_dir>"""
import sys, json, numpy as np, torch, h5py, os
d = sys.argv[1]
E = json.load(open(os.path.join(d, 'edex'))); E = E[0] if isinstance(E, list) else E
V = torch.load(os.path.join(d, 'mhr_mesh_mv.pt'), map_location='cpu', weights_only=False)['pred_vertices'].numpy()
views = ['front', 'back', 'left', 'right']
M = {v: h5py.File(os.path.join(d, 'human_masks', f'{v}_stereo_camera_left.h5'))['frames'] for v in views}
frames = np.linspace(30, V.shape[0] - 30, 6).astype(int)
def score(i, inv, v):
    c = E['cameras'][i]; K = np.array(c['intrinsics']['projection'])[:, :3]; T = np.eye(4); T[:3] = np.array(c['transform'])
    if inv: T = np.linalg.inv(T)
    s = []
    for f in frames:
        X = V[f][::20]; Xc = X @ T[:3, :3].T + T[:3, 3]; ok = Xc[:, 2] > 0.1
        uv = (Xc[ok] @ K.T); uv = uv[:, :2] / uv[:, 2:3]; u, w = uv[:, 0].astype(int), uv[:, 1].astype(int)
        inb = (u >= 0) & (u < 1536) & (w >= 0) & (w < 1152)
        m = M[v][f]
        s.append(0 if inb.sum() < 50 else (m[w[inb], u[inb]] > 0).mean() * inb.mean())
    return np.mean(s)
best = {}
for inv in (False, True):
    print('transform', 'nghịch đảo' if inv else 'trực tiếp')
    for i in range(0, 8, 2):
        r = [score(i, inv, v) for v in views]; print(f'  c{i}', ' '.join(f'{v}={x:.2f}' for v, x in zip(views, r)))
        for v, x in zip(views, r):
            if x > best.get(v, (0,))[0]: best[v] = (x, i, inv)
print('KẾT LUẬN:', {v: f'c{b[1]} {"inv" if b[2] else "dir"} ({b[0]:.2f})' for v, b in best.items()})
