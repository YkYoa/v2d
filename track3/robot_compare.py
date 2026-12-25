"""Video robot TRƯỚC | SAU (policy chạy thật trong mô phỏng, cùng góc nhìn) cho 1 episode Track 3.
  m3/.venv/bin/python track3/robot_compare.py EP SEQ_CU SEQ_MOI OUT.mp4 [--cam x,y,z] [--tgt x,y,z]
Policy chép từ server cũ còn ghi /data2/huyhoang trong metadata → vá trên BẢN SAO ở tmp/, không đụng bản gốc."""
import argparse, json, os, shutil, struct, subprocess, glob
import cv2, numpy as np, pandas as pd
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OLD, NEW = [p for p in ("/data2/huyhoang/v2d", "/home/hoangpham/v2d") if p != W][0], W      # chạy được trên cả lab_3 và lab_1
FC = f"{W}/video_to_data/robotic_grounding/flash_chord"

def like_eval(c):   # y hệt apply_evaluation_composition của evaluator: không ngắt/chạy lại khi vật lệch, không trợ lực ảo
    e = c["env"]; e["auto_reset"] = False; e["voc_scale"] = 0.0; e["voc"]["max_force"] = e["voc"]["max_torque"] = 0.0
    e["reset"].update(always_reset_to_first_frame=True, voc_decay_steps=0, seed=42)
    for t in [e["termination"]] + ([c["termination"]] if isinstance(c.get("termination"), dict) else []):
        for k in ("wrist_position", "wrist_orientation", "object_position", "object_orientation"):
            if k in t: t[k]["enabled"] = False

def swap(x):
    if isinstance(x, str): return x.replace(OLD, NEW)
    if isinstance(x, (list, np.ndarray)) and len(x) and isinstance(x[0], str): return [swap(i) for i in x]
    return x

def last_ck(seq):
    return max(glob.glob(f"{W}/outputs/phone_demo/{seq}/policy/policy_*.safetensors"), key=lambda p: int(p.split("_")[-1].split(".")[0]))

def patched(seq):
    ck = last_ck(seq); raw = open(ck, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]; head = raw[8:8 + n].decode()
    d = f"{W}/tmp/robotvid/{seq}"; shutil.rmtree(d, ignore_errors=True); shutil.copytree(f"{W}/outputs/phone_demo/{seq}/task", f"{d}/task")
    for p in glob.glob(f"{d}/task/**/*.parquet", recursive=True):
        df = pd.read_parquet(p)
        for c in df.columns: df[c] = df[c].map(swap)
        df.to_parquet(p)
    H = json.loads(head.replace(f"{OLD}/outputs/phone_demo/{seq}/task", f"{d}/task").replace(OLD, NEW)); hit = 0
    for k, v in H["__metadata__"].items():
        try: c = json.loads(v)
        except ValueError: continue
        if isinstance(c, dict) and "env" in c: like_eval(c); H["__metadata__"][k] = json.dumps(c); hit += 1
    assert hit, "không thấy cấu hình trong checkpoint"
    h = json.dumps(H).encode()
    h += b" " * (-len(h) % 8); out = f"{d}/{os.path.basename(ck)}"
    open(out, "wb").write(struct.pack("<Q", len(h)) + h + raw[8 + n:]); return out

def render(seq, frames, cam, tgt):
    out = f"{W}/tmp/robotvid/{seq}.mp4"; os.makedirs(os.path.dirname(out), exist_ok=True)
    env = dict(os.environ, PYGLET_HEADLESS="1", PYOPENGL_PLATFORM="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false", TMPDIR=f"{W}/tmp", WARP_CACHE_PATH=f"{W}/tmp/warp_cache")
    return out, subprocess.Popen([f"{FC}/.venv/bin/python", "scripts/view_policy.py", f"evaluation.checkpoint={patched(seq)}", "markers.enabled=false", "viewer.backend=mp4",
        f"viewer.num_frames={frames}", f"viewer.output_path={out}", f"viewer.camera_position=[{cam}]", f"viewer.camera_target=[{tgt}]",
        "viewer.width=960", "viewer.height=720", "viewer.headless=true"], cwd=FC, env=env, stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument(k) for k in ("ep", "cu", "moi", "out")]
    a.add_argument("--cam", default="0.45,-0.6,1.0"); a.add_argument("--tgt", default="0.0,0.0,0.72"); a = a.parse_args()
    T = len(np.load(f"{W}/outputs/track3/eval_ep{a.ep}/recon.npz", allow_pickle=True)["obj_pos_all"])
    jobs = [render(s, T, a.cam, a.tgt) for s in (a.cu, a.moi)]
    for o, p in jobs:
        if p.wait(): raise SystemExit(open(o + ".log").read()[-1500:])
    caps = [cv2.VideoCapture(o) for o, _ in jobs]; vw = None
    for i in range(T):
        fr = [c.read()[1] for c in caps]
        if any(f is None for f in fr): break
        for f, t in zip(fr, ("TRUOC", "SAU")): cv2.putText(f, f"ep{a.ep} {t}  {i/20:.1f}s", (20, 45), 0, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        im = np.hstack(fr)
        if vw is None: vw = cv2.VideoWriter(a.out + ".raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, im.shape[1::-1])
        vw.write(im)
        if i == T // 3: cv2.imwrite(a.out[:-4] + ".jpg", im)
    vw.release()
    ff = (glob.glob(f"{W}/m3/.venv/lib/python3.1*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux*") + glob.glob(f"{FC}/.venv/lib/python3.1*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux*") + [shutil.which("ffmpeg")])[0]
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", a.out + ".raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", a.out], check=True); os.remove(a.out + ".raw.mp4")
    print("xong", a.out, i + 1, "frame, phát chậm 0.5x")
