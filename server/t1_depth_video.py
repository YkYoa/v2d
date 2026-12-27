"""Track 1 — video trước / sau của mô hình sửa khoảng cách (đóng băng) trên clip test. Chỉ CPU, chạy ở ~/v2d/m3 (PYTHONPATH=../tmp/skl):
  .venv/bin/python -W ignore ../server/t1_depth_video.py ../outputs/t1_depth_test.mp4
Clip chọn theo luật: giảm nhiều nhất, trung vị, và kém đi nhiều nhất. Nhìn TỪ BÊN HÔNG (camera ở bên trái, trục ngang = khoảng cách tới camera): xám = đáp án, đỏ = trước, xanh = sau."""
import sys; out = sys.argv[1]; sys.argv = [sys.argv[0], "body"]; sys.path.insert(0, "../server")
import json, subprocess, pathlib, numpy as np, cv2, t1_depth_fit as F, t1_depth_feat as Z, t1_depth_train as T, imageio_ffmpeg
from scipy.spatial import cKDTree
if __name__ == "__main__":
    z = json.load(open("outputs/t1_depth/frozen_0500.json")); te = [Z.prep(F, e, "body") for e, r in T.roles.items() if r["role"] == "test"]; tr = [Z.prep(F, e, "body") for e in z["train"]]; P = T.predict(z["kind"], tr, te)
    def fit(d, k):                                                     # giống F.score: sửa dọc tia → căn Sim(3) theo thân frame 0 → CD-H từng frame
        m = (np.exp(k) - 1)[:, None] * d["f_c"]; S = F.M.fit_similarity_transform(d["s_pv0"] + m[0], d["s_gv0"]); X = d["s_pv"] + m[:, None]; X = F.M.apply_similarity_transform(X.reshape(-1, 3), S).reshape(X.shape)
        return X, np.array([100 * F.CF * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) for a, b in zip(X, d["s_gv"])])
    A = [fit(d, np.zeros(len(d["zb"]))) for d in te]; B = [fit(d, p) for d, p in zip(te, P)]; g = np.array([a[1].mean() - b[1].mean() for a, b in zip(A, B)]); o = np.argsort(-g); print("giam:", {te[i]["E"]: round(float(g[i]), 2) for i in o}, flush=True)
    def cam(d): g = json.load(open(f"data/formhoi_views/gt/episode_{d['E']:06d}.json")); ed = json.load(open(pathlib.Path(g["seq_dir"]) / "edex")); Tc = np.array((ed[0] if isinstance(ed, list) else ed)["cameras"][g["cam_idx"]]["transform"], float)[:3]; return lambda X: (X - Tc[:, 3]) @ Tc[:, :3]     # c0 → camera của clip
    chk = [float(np.abs(cam(d)(d["s_gv"].mean(1)) - d["g_c"]).max()) for d in te]; print("kiem he camera: lech tam than toi da %.3f m" % max(chk), flush=True)
    pick = [(o[0], "giam nhieu nhat"), (o[len(o) // 2], "o giua"), (o[-1], "kem di nhieu nhat")]; W, H = 560, 420; w = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{3 * W}x{H + 60}", "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", out], stdin=subprocess.PIPE); tx = lambda im, s, x, y, c=(30, 30, 30), k=.6: cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, k, c, 1, cv2.LINE_AA)
    for j, (i, nm) in enumerate(pick):
        d = te[i]; vf = d["f_frames"].astype(int); cap = cv2.VideoCapture(f"data/formhoi_views/videos/chunk-000/observation.images.exo_camera/episode_{d['E']:06d}.mp4"); fps = cap.get(5) or 30; tc = cam(d); G = tc(d["s_gv"]); XA, XB = tc(A[i][0]), tc(B[i][0]); al = np.concatenate([G.reshape(-1, 3), XA.reshape(-1, 3), XB.reshape(-1, 3)]); lo, hi = np.percentile(al[:, 1:], .05, 0), np.percentile(al[:, 1:], 99.95, 0); sc = min((W - 40) / (hi[1] - lo[1]), (H - 60) / (hi[0] - lo[0])); mid = (lo + hi) / 2; cur, img = -1, None
        for t in np.unique(np.round(np.arange(0, len(vf) - 1e-6, fps / 15 / max(1, vf[1] - vf[0]))).astype(int).clip(0, len(vf) - 1)):
            while cur < vf[t]:
                ok, im = cap.read(); cur += 1
                if not ok: break
                img = im
            c = np.full((H + 60, 3 * W, 3), 255, np.uint8); s = min(W / img.shape[1], H / img.shape[0]); r = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); c[60:60 + r.shape[0], :r.shape[1]] = r[:H, :W]; tx(c, f"test ep{d['E']} ({d['obj']}) - {nm}", 10, 36)
            for q, (X, e), col, lab in ((1, (XA, A[i][1]), (40, 40, 220), "TRUOC"), (2, (XB, B[i][1]), (60, 150, 30), "SAU")):
                for pts, cc in ((G[t], (170, 170, 170)), (X[t], col)):
                    u, v = (W / 2 + (pts[:, 2] - mid[1]) * sc).astype(int) + q * W, (60 + H / 2 + (pts[:, 1] - mid[0]) * sc).astype(int); ok = (u > q * W + 2) & (u < (q + 1) * W - 2) & (v > 62) & (v < H + 58)
                    for a, b in zip(u[ok], v[ok]): cv2.circle(c, (int(a), int(b)), 2, cc, -1)
                tx(c, f"{lab}: CD-H {e[t]:.1f} cm (ca clip {e.mean():.1f})", q * W + 10, 24, col); tx(c, "nhin ben hong: camera <- trai | xam = dap an", q * W + 10, 48, (110, 110, 110), .45); c[60:, q * W] = 200
            w.stdin.write(c.tobytes())
            if t <= len(vf) * .6: cv2.imwrite(out.replace(".mp4", f"_{j}.jpg"), c)          # khung ở 60 % clip, để xem nhanh
        print(d["E"], nm, "%.1f > %.1f" % (A[i][1].mean(), B[i][1].mean()), flush=True)
    w.stdin.close(); w.wait(); print("VIDEO_DONE", w.returncode)
