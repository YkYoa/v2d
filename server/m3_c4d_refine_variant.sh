#!/usr/bin/env bash
# Chạy lại riêng stage 7 (refine theo tiếp xúc) của CARI4D với cờ khác, dùng lại coconet.pth của stage 6
# → inference/refined_<TAG>.pth → export CPU → cari4d_fit_<TAG>.npz. Tự chờ ≥ NEED_MB trống trước mỗi episode.
#   TAG=rot FLAGS="--optimize-object-rotation" bash c4d_refine_variant.sh 8 17 23
cd /home/hoangpham/v2d/m3; M=$PWD/outputs; W=/home/hoangpham/v2d/weights
wait_free() { local need=$1 n=0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$need" ]; do sleep 10; n=$((n+1)); [ $n -ge 1080 ] && return 1; done; return 0; }
for EP in "$@"; do
  E2=$(printf %02d $EP); O=$M/ep$E2/cari4d_out; S=$O/ep$E2; N=$(ls $M/ep$E2/frames/*.jpg | wc -l)
  [ -s $S/cari4d_fit_$TAG.npz ] && { echo "ep $EP: $TAG đã có"; continue; }
  mkdir $S/.ref_$TAG.lock 2>/dev/null || continue
  if [ $N -le 360 ]; then B=0; ST=300; else B=300; ST=$N; fi
  wait_free ${NEED_MB:-9000}; SECONDS=0
  docker run --rm --runtime=nvidia --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
    -e PYTHONPATH=/workspace/v2d_cari4d/lib/cari4d:/workspace/v2d_sam3d_body/lib:/workspace/v2d_foundation_pose/lib/FoundationPose \
    -e MHR_ASSETS_ROOT=/w/cari4d/sam3d_body -e HF_HOME=/w/cari4d/hf_home -e TORCH_HOME=/w/cari4d/sam3d_body/torch_home \
    -e SAM3D_BODY_ROOT=/workspace/v2d_sam3d_body/lib -e PYOPENGL_PLATFORM=egl -e HDF5_USE_FILE_LOCKING=FALSE \
    -v $S:/d -v $W:/w -w /workspace/v2d_cari4d/lib/cari4d --entrypoint python v2d_cari4d \
    -m learning.training.mhr_opt_refineout --bundle /d/inference/coconet.pth --object-mesh /d/export/ep$E2/object_mesh/output_aligned.glb \
    --out /d/inference/refined_$TAG.pth --mode smplh_parity --num-steps $ST --batch-size $B --device cuda \
    --postopt-checkpoint /d/inference/refinement_checkpoint_$TAG.pth --mhr-assets-root /w/cari4d/sam3d_body \
    --w-temporal 100 --w-human-pose-prior 200 --contact-activation-distance-m 0.05 --report-every 10 --diagnostics-every 500 $FLAGS > $S/refine_$TAG.log 2>&1
  rc=$?
  if [ $rc = 0 ] && [ -s $S/inference/refined_$TAG.pth ]; then
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v $O:/d -v $W:/w -v $PWD/cari4d_scripts:/s -w /workspace/v2d_cari4d/lib/cari4d --entrypoint python v2d_cari4d \
      /s/cari4d_export.py --seq /d/ep$E2 --assets /w/cari4d/sam3d_body --refined inference/refined_$TAG.pth -o /d/ep$E2/cari4d_fit_$TAG.npz > /dev/null 2>&1
  fi
  [ -s $S/cari4d_fit_$TAG.npz ] && echo "$(date +%T) ep $EP: $TAG XONG ${SECONDS}s" || echo "$(date +%T) ep $EP: $TAG LỖI rc=$rc $(grep -E "Error" $S/refine_$TAG.log | tail -1 | cut -c1-150)"
  rmdir $S/.ref_$TAG.lock
done
echo "VARIANT_${TAG}_DONE"
