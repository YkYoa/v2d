"""Track 1 — lập danh sách góc nhìn để học sửa khoảng cách thân (chạy ở ~/v2d/m3 sau t1_split.py + t1_form_get.py):  .venv/bin/python ../server/t1_views_list.py
ep 2000+: (A) 30 chuỗi đã có × các camera chưa dùng, (B) 60 chuỗi train mới × 2 camera (vòng 1 rồi vòng 2, thứ tự camera theo md5), (C) 10 clip val, (D) 12 clip test. → data/formhoi_views/{meta,gt,videos,roles.json}"""
import glob, hashlib, json, subprocess, sys
from pathlib import Path
R = Path("../data/form_hoi"); S = json.load(open(R / "split.json")); C = ["front", "back", "left", "right"]; h = lambda s: hashlib.md5(s.encode()).hexdigest()
used = {(Path(g["seq_dir"]).name, g["camera"]) for g in (json.load(open(p)) for p in glob.glob("data/formhoi_t1/gt/episode_*.json"))}; loc = sorted(r["seq"] for r in S["train_pool"] if r["local"]); assert len(loc) == 30
A = [(f"../data/form_hoi/seq/{s}/{s}", c, "A") for s in loc for c in C if (s, c) not in used]; new = (R / "lite/train_new.txt").read_text().split(); o = {s: sorted(C, key=lambda c: h(s + c)) for s in new}; B = [(f"../data/form_hoi/lite/{s}", o[s][k], "B%d" % (k + 1)) for k in (0, 1) for s in new]
L = A + B + [(f"../data/form_hoi/lite/{r['seq']}", r["cam"], k) for k in ("val", "test") for r in S[k]]; bad = [x for x in L if not (Path(x[0]) / f"videos/{x[1]}_stereo_camera_left.mp4").exists()]; assert not bad, bad[:3]
subprocess.run([sys.executable, "track1_submit/formhoi_make_t1.py", "--root", "data/formhoi_views", "--start", "2000"] + [f"{d}:{c}" for d, c, _ in L], check=True, stdout=subprocess.DEVNULL)
per = {r["seq"]: r for r in S["train_pool"] + S["val"] + S["test"]}; json.dump({2000 + i: dict(seq=Path(d).name, cam=c, role=k, person=per[Path(d).name]["person"], obj=per[Path(d).name]["obj"]) for i, (d, c, k) in enumerate(L)}, open("data/formhoi_views/roles.json", "w"), indent=0)
n = {}; [n.setdefault(k, []).append(2000 + i) for i, (_, _, k) in enumerate(L)]; print({k: (len(v), v[0], v[-1]) for k, v in n.items()})
