"""Video hai policy G1 + Sharpa của cùng một bài, cùng khối lượng vật và ma sát, mỗi bên MỘT lượt (seed 42, không chọn lượt đẹp, không trợ lực, không chạy lại khi rơi).
Trong flash_chord/.venv, ở ~/v2d:  python g1/compare_video.py ep28 p1 p2 0.6 0.6 438      (bài, policy trái, policy phải, kg, ma sát, số frame)"""
import glob, json, os, struct, subprocess, sys
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FC = f"{W}/video_to_data/robotic_grounding/flash_chord"; ep, A, B, kg, mu, N = sys.argv[1:7]
def like_eval(c):   # như bộ chấm: không ngắt, không trợ lực
    e = c["env"]; e["auto_reset"] = False; e["voc_scale"] = 0.0; e["voc"]["max_force"] = e["voc"]["max_torque"] = 0.0; e["reset"].update(always_reset_to_first_frame=True, voc_decay_steps=0, seed=42)
    for t in [e["termination"]] + ([c["termination"]] if isinstance(c.get("termination"), dict) else []):
        for k in ("wrist_position", "wrist_orientation", "object_position", "object_orientation"):
            if k in t: t[k]["enabled"] = False
def run(tag):
    ck = max(glob.glob(f"{W}/outputs/g1/{ep}/policy_{tag}/policy_*.safetensors"), key=lambda p: int(p.split("_")[-1].split(".")[0])); raw = open(ck, "rb").read(); n = struct.unpack("<Q", raw[:8])[0]; H = json.loads(raw[8:8 + n]); hit = 0
    for k, v in H["__metadata__"].items():
        try: c = json.loads(v)
        except ValueError: continue
        if isinstance(c, dict) and "env" in c: like_eval(c); H["__metadata__"][k] = json.dumps(c); hit += 1
    assert hit; h = json.dumps(H).encode(); h += b" " * (-len(h) % 8); d = f"{W}/tmp/g1cmp/{ep}_{tag}"; os.makedirs(d, exist_ok=True); q = f"{d}/{os.path.basename(ck)}"; open(q, "wb").write(struct.pack("<Q", len(h)) + h + raw[8 + n:])
    env = dict(os.environ, DR_MASS=f"{kg},{kg}", DR_MU=f"{mu},{mu}", PYGLET_HEADLESS="1", PYOPENGL_PLATFORM="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false", TMPDIR=f"{W}/tmp", WARP_CACHE_PATH=f"{W}/tmp/warp_cache")
    return f"{d}.mp4", subprocess.Popen([sys.executable, f"{W}/g1/run_dr.py", "scripts/view_policy.py", f"evaluation.checkpoint={q}", "markers.enabled=false", "viewer.backend=mp4", "viewer.headless=true", "viewer.width=960", "viewer.height=720", f"viewer.num_frames={N}", f"viewer.output_path={d}.mp4",
        "viewer.camera_position=[1.35,-0.75,1.45]", "viewer.camera_target=[0.35,0.0,0.95]"], cwd=FC, env=env, stdin=subprocess.DEVNULL, stdout=open(f"{d}.log", "w"), stderr=subprocess.STDOUT)
J = [run(t) for t in (A, B)]
for o, p in J:
    if p.wait(): raise SystemExit(open(o[:-4] + ".log").read()[-1500:])
out = f"{W}/outputs/g1/{ep}_{A}_vs_{B}_{kg}kg_mu{mu}.mp4"
subprocess.run([f"{W}/m3/.venv/bin/python", "-c", f"""
import cv2, numpy as np
c=[cv2.VideoCapture(f) for f in {[o for o,_ in J]!r}]; w=cv2.VideoWriter('{W}/tmp/g1cmp/raw.mp4',cv2.VideoWriter_fourcc(*'mp4v'),20,(1280,480)); S=[]
for i in range({N}):
    f=[x.read()[1] for x in c]
    if any(x is None for x in f): break
    f=[cv2.resize(x,(640,480)) for x in f]
    for x,t in zip(f,('TRUOC ({A})','SAU ({B})')): cv2.putText(x,f'{{t}}  noi {kg} kg, ma sat {mu}',(14,30),0,.7,(255,255,255),2,cv2.LINE_AA)
    v=np.hstack(f); w.write(v)
    if i%55==20: S.append(v)
w.release(); cv2.imwrite('{W}/tmp/g1cmp/m.jpg',np.vstack([np.hstack(S[k:k+2]) for k in range(0,len(S)//2*2,2)]))"""], check=True)
ff = glob.glob(f"{W}/m3/.venv/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux*")[0]
subprocess.run([ff, "-nostdin", "-y", "-loglevel", "error", "-i", f"{W}/tmp/g1cmp/raw.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], check=True); print("XONG", out)
