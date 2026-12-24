"""Biến seq FORM-HOI thành "episode Track 1" để chạy nguyên pipeline Track 1 (run_perception … pack) trên 1 camera.
   Ghi <root>/meta/episodes_metadata.jsonl + episodes.jsonl + videos/chunk-000/observation.images.exo_camera/episode_XXXXXX.mp4 (symlink)
   và <root>/gt/episode_XXXXXX.json (seq_dir, camera, K thật) cho formhoi_eval.py.
   python track1_submit/formhoi_make_t1.py --root data/formhoi_t1 --start 100 <seq_dir>:<camera> [...]
   camera ∈ front/back/left/right."""
import argparse, json, os, re
from pathlib import Path

CAM_IDX = {"front": 0, "back": 2, "left": 4, "right": 6}   # edex c0..c7 (formhoi_cam_map.py, 21/12)

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--start", type=int, default=100)
ap.add_argument("items", nargs="+"); a = ap.parse_args()
root = Path(a.root); (root / "meta").mkdir(parents=True, exist_ok=True); (root / "gt").mkdir(exist_ok=True)
vid = root / "videos" / "chunk-000" / "observation.images.exo_camera"; vid.mkdir(parents=True, exist_ok=True)
metas, eps = [], []
for k, it in enumerate(a.items):
    seq, cam = it.rsplit(":", 1); seq = Path(seq).resolve(); e = a.start + k
    y = (seq / "hoi_metadata.yaml").read_text()
    prompt = re.search(r"prompt:\s*(.+)", y).group(1).strip(); obj = re.search(r"\bid:\s*(\S+)", y).group(1)
    task = re.search(r"action_desc:\s*(.+?)\n\S", y, re.S).group(1).replace("\n", " ").split()
    E = json.load(open(seq / "edex")); E = E[0] if isinstance(E, list) else E
    c = E["cameras"][CAM_IDX[cam]]["intrinsics"]
    K = [c["focal"][0], c["focal"][1], c["principal"][0], c["principal"][1]]
    dst = vid / f"episode_{e:06d}.mp4"
    if dst.is_symlink() or dst.exists(): dst.unlink()
    dst.symlink_to(seq / "videos" / f"{cam}_stereo_camera_left.mp4")
    metas.append({"episode_index": e, "sequence_id": seq.name, "camera": f"{cam}_stereo_camera_left", "object": obj,
                  "object_prompt": prompt, "video_key": "observation.images.exo_camera"})
    eps.append({"episode_index": e, "tasks": [" ".join(task)]})
    json.dump({"seq_dir": str(seq), "camera": cam, "cam_idx": CAM_IDX[cam], "K": K}, open(root / "gt" / f"episode_{e:06d}.json", "w"))
    print(e, seq.name, cam, "K=", [round(x, 1) for x in K], "prompt=", prompt)
with open(root / "meta" / "episodes_metadata.jsonl", "w") as f: f.writelines(json.dumps(m) + "\n" for m in metas)
with open(root / "meta" / "episodes.jsonl", "w") as f: f.writelines(json.dumps(m) + "\n" for m in eps)
