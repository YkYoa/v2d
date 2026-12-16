#!/usr/bin/env bash
# M3 v8 — vật: SAM 3D Objects (mesh từ 1 frame + point map MoGe) → mesh mét → FoundationPose bám cả clip.
# GPU dùng chung, người khác bật/tắt job liên tục → trước mỗi bước ĐỢI đủ VRAM trống, thử lại tối đa 3 lần / episode.
# 1 worker (SAM 3D Objects đỉnh ~15.5 GB).   EPISODES="4 5 ..." nohup setsid bash obj_batch.sh > outputs/obj_w1.log 2>&1 &
cd /home/hoangpham/v2d/m3
R=/home/hoangpham/v2d/video_to_data/reconstruction; W=/home/hoangpham/v2d/weights
wait_free() { local need=$1 n=0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$need" ]; do sleep 10; n=$((n+1)); [ $n -ge 360 ] && return 1; done; return 0; }
for EP in ${EPISODES:-$(seq 0 29)}; do
  E2=$(printf %02d $EP); D=/home/hoangpham/v2d/m3/outputs/ep$E2/fp; N=$(ls outputs/ep$E2/frames/*.jpg | wc -l)
  [ "$(ls $D/poses 2>/dev/null | wc -l)" -ge "$N" ] && { echo "$(date +%T) ep $EP: đã có"; continue; }
  mkdir $D/.objlock 2>/dev/null || { echo "$(date +%T) ep $EP: worker khác"; continue; }
  ok=0
  for try in 1 2 3; do
    SECONDS=0; : > $D/obj_log.txt
    if [ ! -s $D/sam3d/transform.json ]; then
      .venv/bin/python track1_submit/sam3d_obj_inputs.py --run outputs/ep$E2 >> $D/obj_log.txt 2>&1 || continue
      wait_free 16500 || { echo "$(date +%T) ep $EP: hết giờ chờ VRAM"; continue; }
      mkdir -p $D/sam3d
      docker run --rm --runtime=nvidia --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
        -e TORCH_HOME=/data/weights_dir/sam3d/torch_home -e HF_HOME=/data/weights_dir/sam3d/hf_home -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v $D/sam3d_in:/data/image_path -v $W:/data/weights_dir -v $D/sam3d:/data/mesh_path v2d_sam3d \
        python -m v2d.sam3d.lib.image_to_mesh --image_path /data/image_path/image.png --mask_path /data/image_path/mask.png \
        --weights_dir /data/weights_dir/sam3d --pointmap_path /data/image_path/points.npy --pointmap_intrinsics_path /data/image_path/intrinsics.json \
        --mesh_path /data/mesh_path/object.glb --transform_path /data/mesh_path/transform.json --intrinsics_path /data/mesh_path/intrinsics_out.json \
        --seed 0 --use_vertex_color >> $D/obj_log.txt 2>&1 || { echo "$(date +%T) ep $EP: SAM3D lỗi lần $try: $(grep -m1 -o 'out of memory\|Error[^ ]*' $D/obj_log.txt)"; continue; }
    fi
    .venv/bin/python track1_submit/make_fp_mesh.py --dir $D --faces 20000 >> $D/obj_log.txt 2>&1 || continue
    wait_free 8000 || continue
    if (cd $R && . /home/hoangpham/v2d/v2dhost/.venv/bin/activate && python -m v2d.foundation_pose.docker.run_video_to_poses --video_path $D/video.mp4 \
          --depth_folder $D/depth --masks_folder $D/masks --camera_intrinsics_path $D/intrinsics.json --mesh_path $D/mesh_fp.ply --poses_dir $D/poses \
          --weights_dir $W/foundationpose --backend nvlabs_pytorch --reference_frame $(cat $D/reference_frame.txt)) > $D/fp_log.txt 2>&1 \
       && [ "$(ls $D/poses | wc -l)" -ge "$N" ]; then
      echo "$(date +%T) ep $EP: OK lần $try ${SECONDS}s $(grep "mặt;" $D/obj_log.txt | tail -1 | cut -c1-80)"; ok=1; break
    else
      echo "$(date +%T) ep $EP: FoundationPose lỗi lần $try: $(grep -m1 -o 'out of memory\|Error[^ ]*' $D/fp_log.txt)"
    fi
  done
  [ $ok = 1 ] || echo "$(date +%T) ep $EP: FAIL sau 3 lần"
  rmdir $D/.objlock
done
echo OBJ_BATCH_DONE
