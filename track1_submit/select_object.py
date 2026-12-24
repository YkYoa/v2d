#!/usr/bin/env python3
"""Chọn VẬT đang được thao tác, một quy tắc chung cho mọi clip (thay cách dò 1 frame đầu trong run_perception.py).
  1. Grounding DINO base trên N frame rải đều, chỉ dùng mô tả + tên vật (không dùng từ chung "object").
  2. Lấy lần lượt box điểm cao nhất chưa được giải thích → SAM2 bám cả clip → tối đa K ứng viên.
     Thêm ứng viên từ VÙNG CHUYỂN ĐỘNG cạnh người (camera đứng yên: ảnh − nền trung vị − người), cho vật mà bộ dò không nhận ra.
  3. Điểm ứng viên = (độ khớp mô tả trung bình + w·(vật có di chuyển, phủ đủ phần chuyển động))·(1 − phần mask chồng lên người) − phạt nếu cả clip KHÔNG lúc nào ở sát người (3D, từ MoGe).
  4. Bám lại vật thắng CÙNG LƯỢT với người (pixel thuộc bên có logit cao hơn, tránh dính nhau), thêm mồi ở frame nó bị mất / DINO thấy rõ ở chỗ khác sát người.
Không đọc GT. Ghi <run>/sam2_sel (người 1, vật 2); --apply: sam2 → sam2_v1, sam2_sel → sam2.
  python track1_submit/select_object.py --run outputs/formhoi/ep122_moge --prompt "a small pink doll stroller." --name "toy stroller" [--apply]"""
import argparse, json, shutil, time
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--prompt", required=True); ap.add_argument("--name", default="")
ap.add_argument("--n", type=int, default=24); ap.add_argument("--k", type=int, default=5); ap.add_argument("--thr", type=float, default=0.2)
ap.add_argument("--w-near", type=float, default=0.5, help="phạt mỗi mét xa người quá --reach"); ap.add_argument("--reach", type=float, default=0.5)
ap.add_argument("--w-move", type=float, default=0.6, help="thưởng vật có di chuyển; 0 = bản đầu 23/12 trưa"); ap.add_argument("--k-move", type=int, default=2)
ap.add_argument("--out", default="sam2_sel")
ap.add_argument("--dino", default="IDEA-Research/grounding-dino-base"); ap.add_argument("--sam2", default="facebook/sam2.1-hiera-small")
ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
t0 = time.time(); run = Path(a.run); F = sorted((run / "frames").glob("*.jpg")); T = len(F); H, W = cv2.imread(str(F[0])).shape[:2]
src = run / "sam2_v1" if (run / "sam2_v1" / "objects.json").exists() else run / "sam2"
pbox0 = json.load(open(src / "objects.json"))["boxes"].get("a person")
S = np.unique(np.linspace(0, T - 1, a.n).round().astype(int))

def iou(b, c):
    I = max(0., min(b[2], c[2]) - max(b[0], c[0])) * max(0., min(b[3], c[3]) - max(b[1], c[1])); A = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return I / (A(b) + A(c) - I + 1e-9), I / (A(c) + 1e-9)          # IoU, phần của c nằm trong b
def mbox(m):
    ys, xs = np.nonzero(m); return None if len(xs) < 15 else [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]

# --- 1. DINO trên nhiều frame
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
proc = AutoProcessor.from_pretrained(a.dino); dino = AutoModelForZeroShotObjectDetection.from_pretrained(a.dino).cuda().eval()
q = [p.rstrip(".").lower() for p in (a.prompt, a.name.replace("_", " ")) if p]
def detect(img, text, thr):
    inp = proc(images=img, text=text, return_tensors="pt").to("cuda")
    with torch.no_grad(): o = dino(**inp)
    r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=thr, text_threshold=thr, target_sizes=[(H, W)])[0]
    return sorted(zip(r["scores"].tolist(), r["boxes"].tolist()), reverse=True)
det = {}
for i in S:
    img = Image.open(F[i]).convert("RGB")
    if pbox0 is None and (p := detect(img, "a person .", .3)) and i == S[0]: pbox0 = p[0][1]
    keep = []
    for sc, b in sorted((d for t in q for d in detect(img, t + " .", a.thr)), reverse=True):
        if (b[2] - b[0]) * (b[3] - b[1]) < .25 * W * H and all(iou(b, c)[0] < .6 for _, c in keep): keep.append((sc, b))
    det[int(i)] = keep
del dino; torch.cuda.empty_cache()

# --- 2. SAM2: người, rồi từng ứng viên
from sam2.sam2_video_predictor import SAM2VideoPredictor
pred = SAM2VideoPredictor.from_pretrained(a.sam2, device="cuda")
def negs(i, b):                                                      # tối đa 3 điểm "không phải vật" nằm sâu trong người, trong box
    p = np.zeros((H, W), np.uint8); x0, y0, x1, y1 = np.clip(np.round(b).astype(int), 0, [W, H, W, H]); p[y0:y1, x0:x1] = M(per, i)[y0:y1, x0:x1]; out = []
    for _ in range(3):
        d = cv2.distanceTransform(p, cv2.DIST_L2, 3); y, x = np.unravel_index(d.argmax(), d.shape)
        if d[y, x] < 4: break
        out.append([x, y]); cv2.circle(p, (int(x), int(y)), int(max(12, d[y, x] * 2)), 0, -1)
    return out
def seed(st, i, b, oid, neg):
    n = negs(i, b) if neg else []
    kw = dict(points=np.array(n, np.float32), labels=np.zeros(len(n), np.int32)) if n else {}
    pred.add_new_points_or_box(st, frame_idx=int(i), obj_id=oid, box=np.array(b, np.float32), **kw)
def track(st, seeds, neg=True):                                      # seeds [(frame, box)] → T×(packed bits)
    pred.reset_state(st); out = np.zeros((T, H * W // 8), np.uint8)
    for i, b in seeds: seed(st, i, b, 1, neg)
    for rev in (False, True):
        s = min(i for i, _ in seeds) if not rev else max(i for i, _ in seeds)
        for fi, _, lg in pred.propagate_in_video(st, start_frame_idx=int(s), reverse=rev): out[fi] = np.packbits((lg[0, 0] > 0).cpu().numpy())
        if len(seeds) > 1 and not rev: fwd = out.copy()
    if len(seeds) > 1:                                                # đoạn sau mồi đầu: giữ lượt xuôi
        out[int(min(i for i, _ in seeds)):] = fwd[int(min(i for i, _ in seeds)):]
    return out
M = lambda tr, i: np.unpackbits(tr[i]).reshape(H, W).astype(bool)
P3 = {}
def pts(i):
    if i not in P3: d = np.load(run / "moge" / f"{F[i].stem}.npz"); P3[i] = np.where(d["mask"][..., None], d["points"], np.nan)
    return P3[i]
def cloud(m, i):
    e = cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0; p = pts(i)[e if e.sum() > 30 else m]; p = p[np.isfinite(p).all(1)]
    return p[np.abs(p[:, 2] - np.median(p[:, 2])) < .5][::3] if len(p) > 10 else p[:0]   # bỏ điểm viền rơi sang nền
def near(m, i):                                                       # khoảng cách vật–người (m) ở frame i
    o, h = cloud(m, i), hc(i)
    return np.nan if len(o) < 4 or len(h) < 30 else float(np.percentile(cKDTree(h).query(o)[0], 20))
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    st = pred.init_state(video_path=str(run / "frames"), offload_video_to_cpu=True, offload_state_to_cpu=True, async_loading_frames=False)
    if pbox0 is None: raise SystemExit("không thấy người")
    per = track(st, [(0, pbox0)], neg=False); HC = {}
    def hc(i):
        if i not in HC: HC[i] = cloud(M(per, i), i)
        return HC[i]
    pb = {int(i): mbox(M(per, i)) for i in S}
    pool = [(sc, i, b) for i, L in det.items() for sc, b in L if pb[i] is None or (iou(b, pb[i])[0] < .8 and iou(b, pb[i])[1] < .7)]
    # vùng chuyển động: khác nền trung vị, không phải người
    im = {int(i): cv2.GaussianBlur(cv2.imread(str(F[i])), (5, 5), 0).astype(np.int16) for i in S}
    bg = np.median(np.stack(list(im.values())), 0)
    MV = {}
    for i in map(int, S):
        fg = np.abs(im[i] - bg).max(-1) > 25; pm = cv2.dilate(M(per, i).astype(np.uint8), np.ones((9, 9))) > 0
        MV[i] = (cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0, pm)
    blobs = []
    for i in MV:
        g = cv2.morphologyEx((MV[i][0] & ~MV[i][1]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7))); nc, lb, stt, _ = cv2.connectedComponentsWithStats(g)
        for c in range(1, nc):
            x, y, w0, h0, ar = stt[c]
            if ar < 200 or w0 * h0 > .25 * W * H: continue
            d = near((lb == c) & MV[i][0], i)
            if d == d and d < .5: blobs.append((ar / 1e6, i, [float(x), float(y), float(x + w0), float(y + h0)]))   # điểm ~0: chỉ xét sau ứng viên có mô tả
    def moved(tr):                                                     # phần mask vật nằm trên vùng khác nền, phân vị 80 theo thời gian
        v = [(MV[j][0] & m).sum() / m.sum() for j in MV for m in [M(tr, j) & ~MV[j][1]] if m.sum() > 30]
        return (float(np.percentile(v, 80)) if len(v) >= 3 else 0.), sum(int((MV[j][0] & ~MV[j][1] & M(tr, j)).sum()) for j in MV)   # + tổng pixel chuyển động nó giải thích được
    C = []
    for kind, todo, lim in (("mô tả", sorted(pool, reverse=True), a.k), ("chuyển động", sorted(blobs, reverse=True), a.k_move if a.w_move > 0 else 0)):
        k = 0
        for c in C: todo = [t for t in todo if not (c["bx"][t[1]] is not None and iou(t[2], c["bx"][t[1]])[0] > .5)]
        while todo and k < lim:
            sc, i, b = todo[0]; tr = track(st, [(i, b)]); bx = {int(j): mbox(M(tr, j)) for j in S}; k += 1
            hit = {j: max([s for s, c in det[j] if bx[j] is not None and iou(c, bx[j])[0] > .5], default=0.) for j in bx}
            vis = sum(v is not None for v in bx.values()); sup = sum(hit.values()) / max(vis, len(S) / 3); mv, cov = moved(tr)
            ov = [(m & M(per, j)).sum() / m.sum() for j in map(int, S) for m in [M(tr, j)] if m.sum() >= 15]; ov = float(np.median(ov)) if ov else 1.
            dn = np.array([near(M(tr, j), j) for j in S if bx[int(j)] is not None]); dn = dn[np.isfinite(dn)]; nd = float(np.percentile(dn, 10)) if len(dn) else 9.
            C.append(dict(score=0., cov=cov, support=sup, moved=mv, on_person=ov, near_m=nd, kind=kind, frame=int(i), box=[float(v) for v in b], dino=sc, vis=vis, tr=tr, bx=bx))
            todo = [t for t in todo[1:] if not (bx[t[1]] is not None and iou(t[2], bx[t[1]])[0] > .5)]
    if not C: raise SystemExit("không có ứng viên vật")
    top = max([c["cov"] for c in C if c["near_m"] <= a.reach and c["on_person"] < .5], default=0) or 1
    for c in C:                                                       # phủ càng ít phần chuyển động (chỉ là một mảnh của vật) thì thưởng di chuyển càng ít
        c["cov"] = min(c["cov"] / top, 1.); c["score"] = (c["support"] + a.w_move * c["moved"] * (.5 + .5 * c["cov"])) * (1 - c["on_person"]) - a.w_near * min(max(c["near_m"] - a.reach, 0), 1.5)
    C.sort(key=lambda c: -c["score"]); w = C[0]
    for c in C: print(f"  ứng viên điểm {c['score']:.2f} = khớp {c['support']:.2f}, di chuyển {c['moved']:.2f} ({c['kind']}), phủ {c['cov']:.2f}, chồng người {c['on_person']:.2f}, gần người nhất {c['near_m']:.2f} m | frame {c['frame']} box {np.round(c['box']).astype(int).tolist()} thấy {c['vis']}/{len(S)}")
    # --- 4. mồi thêm khi vật thắng bị mất hoặc trôi
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1]); seeds = [(w["frame"], w["box"])]; others = [c["bx"] for c in C[1:] if c["near_m"] > 1.]
    for sc, i, b in sorted(pool, reverse=True):
        cur = w["bx"][i]; lost = cur is None or (sc >= .5 and iou(b, cur)[0] < .1)
        if sc < .35 or not lost or not 1 / 3 < area(b) / area(w["box"]) < 3 or any(abs(i - j) < 40 for j, _ in seeds): continue
        if any(o[i] is not None and iou(b, o[i])[0] > .5 for o in others): continue
        m = np.zeros((H, W), bool); x0, y0, x1, y1 = np.round(b).astype(int); m[max(y0, 0):y1, max(x0, 0):x1] = True; m &= ~M(per, i)
        if (d := near(m, i)) == d and d < 1.: seeds.append((i, b))
    # bám chung người + vật; mồi người tại đúng các frame mồi vật
    pred.reset_state(st); LAB = np.zeros((T, H, W), np.uint8); done = np.zeros(T, bool); s0 = min(i for i, _ in seeds)
    for i, b in seeds:
        seed(st, i, b, 2, True); p = M(per, i) & ~M(w["tr"], i)
        pred.add_new_mask(st, frame_idx=int(i), obj_id=1, mask=torch.from_numpy(p))
    for rev in (False, True):
        for fi, ids, lg in pred.propagate_in_video(st, start_frame_idx=int(s0), reverse=rev):
            if done[fi]: continue
            L = {int(o): lg[k, 0] for k, o in enumerate(ids)}; o, p = L[2], L[1]; done[fi] = True
            LAB[fi] = torch.where((o > 0) & (o >= p), 2, torch.where(p > 0, 1, 0)).byte().cpu().numpy()
out = run / a.out; shutil.rmtree(out, ignore_errors=True); out.mkdir(); n = []
for i, f in enumerate(F):
    lab = LAB[i]; n.append((lab == 2).sum()); cv2.imwrite(str(out / f"{f.stem}.png"), lab)
info = dict(prompt=a.prompt, name=a.name, seeds=[[int(i), [float(v) for v in b]] for i, b in seeds], candidates=[{k: v for k, v in c.items() if k not in ("tr", "bx")} for c in C])
json.dump({"obj_ids": {"1": "a person", "2": a.prompt}, "boxes": {"a person": pbox0, a.prompt: w["box"]}, "select": info}, open(out / "objects.json", "w"), indent=1)
if a.apply:
    if (run / "sam2_v1").exists(): shutil.rmtree(run / "sam2")
    else: (run / "sam2").rename(run / "sam2_v1")
    out.rename(run / "sam2")
print(f"CHỌN {run.name}: frame mồi {sorted(int(i) for i, _ in seeds)}, có vật {int((np.array(n) > 15).sum())}/{T} frame, {time.time() - t0:.0f}s, VRAM {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
