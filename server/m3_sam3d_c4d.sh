#!/usr/bin/env bash
# M3 v9b — episode chưa có mesh: SAM 3D Objects bản offload (model ở CPU, lên GPU khi gọi; sam3d_offload.py) → mesh mét
# → (sau khi xong hết SAM 3D) CARI4D chính thức cho các episode có mesh (cari4d_run.sh; NO_C4D=1 để bỏ). Dừng hẳn nếu SAM 3D lỗi ngay episode đầu (offload không vừa VRAM).
#   EPISODES="4 5 6" setsid -f bash sam3d_c4d.sh > outputs/sam3d_c4d.log 2>&1
cd /home/hoangpham/v2d/m3; W=/home/hoangpham/v2d/weights; M=/home/hoangpham/v2d/m3/outputs
wait_free() { local need=$1 n=0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$need" ]; do sleep 10; n=$((n+1)); [ $n -ge 360 ] && return 1; done; return 0; }
first=1; OKS=""
for EP in ${EPISODES:-4}; do
  E2=$(printf %02d $EP); D=$M/ep$E2/fp
  if [ ! -s $D/sam3d/transform.json ]; then
    .venv/bin/python track1_submit/sam3d_obj_inputs.py --run outputs/ep$E2 >> $D/obj_log.txt 2>&1 || { echo "ep $EP: inputs lỗi"; continue; }
    wait_free ${NEED_S3D:-8500} || { echo "ep $EP: hết giờ chờ VRAM"; continue; }
    mkdir -p $D/sam3d; SECONDS=0
    (while sleep 3; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; done) > $D/sam3d/vram_total.txt & SP=$!
    docker run --rm --runtime=nvidia --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -e TORCH_HOME=/data/weights_dir/sam3d/torch_home -e HF_HOME=/data/weights_dir/sam3d/hf_home -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -v $D/sam3d_in:/data/image_path -v $W:/data/weights_dir -v $D/sam3d:/data/mesh_path -v $PWD/cari4d_scripts:/s v2d_sam3d \
      python /s/sam3d_offload.py --image_path /data/image_path/image.png --mask_path /data/image_path/mask.png \
      --weights_dir /data/weights_dir/sam3d --pointmap_path /data/image_path/points.npy --pointmap_intrinsics_path /data/image_path/intrinsics.json \
      --mesh_path /data/mesh_path/object.glb --transform_path /data/mesh_path/transform.json --intrinsics_path /data/mesh_path/intrinsics_out.json \
      --seed 0 --use_vertex_color > $D/sam3d/offload_log.txt 2>&1; rc=$?; kill $SP
    pk=$(sort -n $D/sam3d/vram_total.txt | tail -1); b0=$(head -1 $D/sam3d/vram_total.txt)
    if [ $rc != 0 ] || [ ! -s $D/sam3d/transform.json ]; then
      echo "$(date +%T) ep $EP: SAM3D offload lỗi rc=$rc (VRAM tổng đỉnh $pk, lúc đầu $b0): $(grep -E "Error|error" $D/sam3d/offload_log.txt | tail -1 | cut -c1-200)"
      [ $first = 1 ] && { echo "dừng: offload không chạy được ngay episode đầu"; exit 1; }; continue
    fi
    echo "$(date +%T) ep $EP: SAM3D offload OK ${SECONDS}s, VRAM tổng đỉnh $pk MiB (lúc đầu $b0); $(grep "đỉnh do PyTorch" $D/sam3d/offload_log.txt)"
  fi
  [ $D/mesh_fp.ply -nt $D/sam3d/transform.json ] || .venv/bin/python track1_submit/make_fp_mesh.py --dir $D --faces 20000 >> $D/obj_log.txt 2>&1 || { echo "ep $EP: make_fp_mesh lỗi"; continue; }
  first=0; OKS="$OKS $EP"
done
echo "SAM3D xong: $OKS"
[ -n "${NO_C4D:-}" ] || EPISODES="$OKS" bash cari4d_run.sh 2>&1 | grep -E "rc=|lỗi|hết giờ"
echo SAM3D_C4D_DONE
