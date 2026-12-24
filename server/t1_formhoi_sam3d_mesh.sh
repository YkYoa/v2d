#!/usr/bin/env bash
# MD=<thư mục> RF=<frame>: dựng từ frame chỉ định, ghi thư mục khác (t1_mesh_multi.sh dùng).
# Mesh kín của vật bằng SAM 3D Objects từ 1 frame (sam2/ref.txt do clean_mask.py ghi; không có thì frame có mask vật lớn nhất) + point map MoGe, cho harness FORM-HOI (lab_3).
#   bash ~/v2d/server/t1_formhoi_sam3d_mesh.sh 102 105 …  → outputs/formhoi/c4d_s3d/ep<N>/fp/mesh_fp.ply (thang MoGe; t1_formhoi_c4d.sh s3d nhân tỉ lệ --ref depth)
set -uo pipefail
V=$HOME/v2d; cd $V/m3; PY=$V/m3/.venv/bin/python; HP=$V/v2dhost/.venv/bin/python
for EP in "$@"; do
  W=outputs/formhoi/${MD:-c4d_s3d}/ep$EP; D=$PWD/$W/fp; mkdir -p $D/sam3d; SECONDS=0
  for x in frames sam2 moge clouds.npz; do ln -sfn ../../ep${EP}_moge/$x $W/$x; done
  { $HP track1_submit/prep_fp_inputs.py --run $W; REF=$([ -n "${RF:-}" ] && echo $RF || cat $W/sam2/ref.txt 2>/dev/null || $PY -c "import cv2,glob,numpy as np;print(int(np.argmax([(cv2.imread(f,0)>127).sum() for f in sorted(glob.glob('$D/masks/*.png'))])))"); $PY track1_submit/sam3d_obj_inputs.py --run $W --ref $REF; } > $D/obj_log.txt 2>&1 || { echo "FAIL input ep$EP"; continue; }
  n=0; while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 20000 ]; do sleep 20; n=$((n+1)); [ $n -ge 540 ] && break; done; [ $n -ge 540 ] && { echo "FAIL chờ VRAM ep$EP"; continue; }
  docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/data/weights_dir/sam3d/torch_home -e HF_HOME=/data/weights_dir/sam3d/hf_home -e HF_HUB_OFFLINE=1 \
    -v $D/sam3d_in:/data/image_path -v $V/weights:/data/weights_dir -v $D/sam3d:/data/mesh_path v2d_sam3d python -m v2d.sam3d.lib.image_to_mesh \
    --image_path /data/image_path/image.png --mask_path /data/image_path/mask.png --weights_dir /data/weights_dir/sam3d --pointmap_path /data/image_path/points.npy \
    --pointmap_intrinsics_path /data/image_path/intrinsics.json --mesh_path /data/mesh_path/object.glb --transform_path /data/mesh_path/transform.json \
    --intrinsics_path /data/mesh_path/intrinsics_out.json --seed 0 --use_vertex_color >> $D/obj_log.txt 2>&1 && $PY track1_submit/make_fp_mesh.py --dir $D --faces 20000 >> $D/obj_log.txt 2>&1 || { echo "FAIL SAM3D ep$EP"; grep -E "Error|error" $D/obj_log.txt | tail -3 | cut -c1-300; continue; }
  [ ! -f data/formhoi_t1/gt/episode_$(printf %06d $EP).json ] || $PY - $EP $D <<'P'
import sys,json,trimesh,numpy as np
e,D=sys.argv[1:]; ob=lambda m:np.round(np.sort(m.bounding_box_oriented.primitive.extents)[::-1]*100,1)
r=float(np.load(f"outputs/formhoi/ep{e}_moge/object_track_s3d_full.npz")["object_scale"]); g=json.load(open(f"data/formhoi_t1/gt/episode_{int(e):06d}.json"))
m=trimesh.load(D+"/mesh_fp.ply",force="mesh"); m.apply_scale(r); G=trimesh.load(g["seq_dir"]+"/object_mesh/output_aligned.glb",force="mesh")
print(f"MESH ep{e}: SAM3D ×{r:.3f} OBB cm {ob(m)} | GT {ob(G)} | ref {open(D+'/sam3d_in/ref.txt').read()}")
P
  echo "$(date +%T) SAM3D ep$EP xong ${SECONDS}s"
done; echo SAM3D_MESH_DONE
