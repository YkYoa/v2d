"""Track 1 — tải CHỌN LỌC từ FORM-HOI (CC BY 4.0) bằng HTTP Range, không tải cả gói 1.1 GB/chuỗi. Chạy ở ~/v2d (đọc HF_TOKEN trong .env):
  m3/.venv/bin/python server/t1_form_get.py [n_train=60]
val / test (data/form_hoi/split.json): đúng 1 camera đã chốt + mesh, pose vật; train: 4 camera, chỉ cần thân. Lấy theo thứ tự trong split (md5), mỗi người ≤ 8, mỗi loại vật ≤ 3.
→ data/form_hoi/lite/<chuỗi>/… ; danh sách file tự tải: data/form_hoi/lite/files.txt (chỉ được xoá những file này)."""
import json, os, re, sys, time, hashlib, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60; R = Path("data/form_hoi"); O = R / "lite"; O.mkdir(exist_ok=True); tok = [l.split("=", 1)[1].strip().strip("\"'") for l in open(".env") if l.startswith("HF_TOKEN=")][0]
f = pd.read_parquet(R / "manifest/files.parquet"); a = pd.read_parquet(R / "manifest/archives.parquet").set_index("sequence_id"); pad = lambda n: (n + 511) // 512 * 512; f["step"] = 512 + pad(f["size"]); f["off"] = f.groupby("sequence_id")["step"].cumsum() - f["step"]; f = f.set_index(["sequence_id", "member_path"]).sort_index(); sha = next((c for c in f.columns if "sha256" in c), None)
def rng(seq, lo, n):
    for k in range(6):
        try: return urllib.request.urlopen(urllib.request.Request("https://huggingface.co/datasets/nvidia/form-hoi/resolve/main/" + a.archive_path[seq], headers={"Authorization": "Bearer " + tok, "Range": f"bytes={lo}-{lo + n - 1}"}), timeout=120).read()
        except Exception as x: err = x; time.sleep(4 * (k + 1))
    raise err
def get(job):
    s, m = job; dst = O / s / m; n = int(f.loc[(s, m), "size"])
    if dst.exists() and dst.stat().st_size == n: return 0
    lo = int(f.loc[(s, m), "off"]); b = rng(s, lo, 131072); full = (s + "/" + m).encode(); i = -1
    for x in re.finditer(rb"ustar", b):                                                     # quét đầu mục tar 512 byte (offset tính từ manifest hụt ~20 KB; tên đủ 100 ký tự không có \0 ở cuối)
        h = b[max(0, x.start() - 257):x.start() + 255]
        nm = (h[345:500].rstrip(b"\0") + b"/" + h[:100].rstrip(b"\0")).lstrip(b"/")
        if x.start() >= 257 and h[156:157] in (b"0", b"\0") and (nm == full or (len(nm) >= 100 and full.startswith(nm))): i = x.start() - 257; break    # tên > 100 ký tự: tar PAX cắt còn 100
    if i < 0: return "KHONG THAY %s %s" % job
    d = b[i + 512:i + 512 + n]; d = d if len(d) == n else rng(s, lo + i + 512, n)
    if len(d) != n or (sha and isinstance(f.loc[(s, m), sha], str) and hashlib.sha256(d).hexdigest() != f.loc[(s, m), sha]): return "SAI NOI DUNG %s %s" % job
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(d); return n
S = json.load(open(R / "split.json")); cp, co, tr = {}, {}, []
for r in S["train_pool"]:
    if r["local"] or cp.get(r["person"], 0) >= 8 or co.get(r["obj"], 0) >= 3 or len(tr) >= N: continue
    cp[r["person"]] = cp.get(r["person"], 0) + 1; co[r["obj"]] = co.get(r["obj"], 0) + 1; tr.append(r["seq"])
(O / "train_new.txt").write_text("\n".join(tr) + "\n"); mem = {s: list(f.loc[s].index) for s in tr + [r["seq"] for r in S["val"] + S["test"]]}; vid = lambda c: f"videos/{c}_stereo_camera_left.mp4"; J = []
for s in tr: J += [(s, m) for m in ["edex", "hoi_metadata.yaml", "mhr_params_mv.pt"] + [vid(c) for c in ("front", "back", "left", "right")]]
for r in S["val"] + S["test"]: s = r["seq"]; J += [(s, m) for m in ["edex", "hoi_metadata.yaml", "mhr_params_mv.pt", "poses.npy", vid(r["cam"])] + [m for m in mem[s] if m.startswith("object_mesh/") and m.endswith("output_aligned.glb")]]
miss = [j for j in J if j[1] not in mem[j[0]]]; print("cot sha:", sha, "| train moi", len(tr), "nguoi", cp, "| file", len(J), "= %.1f GB" % (sum(int(f.loc[j, "size"]) for j in J if j not in miss) / 1e9), "| thieu trong manifest", miss[:3], flush=True); J = [j for j in J if j not in miss]
t0 = time.time(); tot = 0; bad = []
with ThreadPoolExecutor(8) as ex:
    for k, r in enumerate(ex.map(get, J)):
        if isinstance(r, str): bad.append(r); print(r, flush=True)
        else: tot += r
        if k % 60 == 0: print("%d/%d file, %.2f GB, %.0f s" % (k, len(J), tot / 1e9, time.time() - t0), flush=True)
(O / "files.txt").write_text("\n".join(f"{s}/{m}" for s, m in J) + "\n"); print("XONG", len(J) - len(bad), "file, loi", len(bad), "%.2f GB" % (tot / 1e9))
