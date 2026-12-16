#!/usr/bin/env bash
# M3 v9 — pipeline CARI4D chính thức của NVIDIA (MoGe2 → SAM 3D Body → FoundationPose → CoCoNet → refine tiếp xúc),
# batch nhỏ để vừa phần VRAM còn trống trên GPU dùng chung. Không truyền HF_TOKEN (weights đã tải sẵn).
#   EPISODES="16" nohup setsid bash cari4d_run.sh > outputs/cari4d_w1.log 2>&1 &
cd /home/hoangpham/v2d/m3; M=/home/hoangpham/v2d/m3/outputs; R=/home/hoangpham/v2d/video_to_data/reconstruction
wait_free() { local need=$1 n=0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$need" ]; do sleep 10; n=$((n+1)); [ $n -ge ${WAIT_MAX:-1080} ] && return 1; done; return 0; }   # return 0: không có thì until trả 1 sau khi đã phải chờ (lỗi bỏ qua episode 15–16/11)
for EP in ${EPISODES:-16}; do
  E2=$(printf %02d $EP); I=$M/ep$E2/cari4d_in; O=$M/ep$E2/cari4d_out; N=$(ls $M/ep$E2/frames/*.jpg | wc -l)
  [ -s $I/ep${E2}_masks_k0.h5 ] || { .venv/bin/python track1_submit/cari4d_inputs.py --run outputs/ep$E2 && (cd $R && . /home/hoangpham/v2d/v2dhost/.venv/bin/activate && python -m v2d.cari4d.docker.run_pack_masks --video_path $I/ep$E2.0.color.mp4 --human_masks_path $I/masks/0 --object_masks_path $I/masks/1 --output_path $I/ep${E2}_masks_k0.h5) || { echo "ep $EP: chuẩn bị lỗi"; continue; }; }
  echo "$(date +%T) ep $EP: chờ ≥ ${NEED_MB:-8000} MiB trống"; wait_free ${NEED_MB:-8000} || { echo "$(date +%T) ep $EP: hết giờ chờ VRAM"; continue; }
  if [ $N -le 360 ]; then PO="--postopt_batch_size 0 --postopt_num_steps 300"; else PO="--postopt_batch_size 300 --postopt_num_steps $N"; fi   # cửa sổ 300 frame, số bước ∝ T
  mkdir -p $O; SECONDS=0
  (while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; done) > $O/vram_total.txt & SP=$!
  (cd $R && . /home/hoangpham/v2d/v2dhost/.venv/bin/activate && python -m v2d.cari4d.docker.run_inference --video_path $I/ep$E2.0.color.mp4 --mask_h5_path $I/ep${E2}_masks_k0.h5 \
     --object_mesh_path $I/object.glb --weights_path /home/hoangpham/v2d/weights/cari4d --output_dir $O --skip_weight_download --expected_frames $N \
     --moge_batch_size 2 --sam3d_chunk_size 4 --sam3d_refit_batch_size 128 --depth_alignment_render_batch_size 2 --coconet_render_batch_size 8 --coconet_crop_workers 2 --depth_alignment_encoding_workers 4 --render_batch_size 2 $PO ${EXTRA:-}) > $O/run_log.txt 2>&1
  rc=$?; kill $SP
  [ $rc = 0 ] && docker run --rm --entrypoint python --user "$(id -u):$(id -g)" -e HOME=/tmp -v $O:/d -v /home/hoangpham/v2d/weights:/w -v $PWD/cari4d_scripts:/s      -w /workspace/v2d_cari4d/lib/cari4d v2d_cari4d /s/cari4d_export.py --seq /d/ep$E2 --assets /w/cari4d/sam3d_body -o /d/ep$E2/cari4d_fit.npz 2>&1 | grep "sai số" >> $O/run_log.txt
  echo "$(date +%T) ep $EP: rc=$rc ${SECONDS}s, $(grep -o "sai số.*" $O/run_log.txt | tail -1 | cut -c1-60), VRAM tổng đỉnh $(sort -n $O/vram_total.txt | tail -1) MiB (gồm job khác ~$(head -1 $O/vram_total.txt) lúc đầu)"
done
echo CARI4D_DONE
