#!/usr/bin/env bash
# Track 3 — pose vật từ video bằng FoundationPose cho từng (episode, vật), rồi đo với mocap (episode public có recon.npz).
#   nohup setsid bash t3_fp_batch.sh 11 21 41 44 40 > outputs/track3/fp_batch.log 2>&1 &
# Cần sẵn outputs/track3/epNN/{frames,depth,sam2} từ ego_recon.py. Vật = tên trong parquet (thứ tự = nhãn SAM2).
W=/home/hoangpham/v2d; cd $W; M3=$W/m3/.venv/bin/python; HOST=$W/v2dhost/.venv/bin/python
for E in "$@"; do
  D=outputs/track3/ep$E
  OBJS=$($M3 -c "import pyarrow.parquet as pq;r=pq.read_table('data/v2d_challenge/track_3/public/data/chunk-000/episode_$(printf %06d $E).parquet').column('observation.objects').to_pylist()[0];print(' '.join(o['name'] for o in r))")
  echo "$(date +%T) ep$E: vật $OBJS"
  $M3 track3/fp_prep.py --ep-dir $D --objects $OBJS --mesh-only > $D/fp_prep.log 2>&1 && $HOST track3/fp_prep.py --ep-dir $D --objects $OBJS >> $D/fp_prep.log 2>&1 \
    || { echo "  fp_prep LỖI"; tail -3 $D/fp_prep.log; continue; }
  for O in $OBJS; do
    F=$W/$D/fp/$O; SECONDS=0
    (cd $W/video_to_data/reconstruction && . $W/v2dhost/.venv/bin/activate && python -m v2d.foundation_pose.docker.run_video_to_poses --video_path $F/video.mp4 \
       --depth_folder $F/depth --masks_folder $F/masks --camera_intrinsics_path $F/intrinsics.json --mesh_path $F/mesh_fp.ply --poses_dir $F/poses \
       --weights_dir $W/weights/foundationpose --backend nvlabs_pytorch --reference_frame $(cat $F/reference_frame.txt)) > $F/fp_log.txt 2>&1
    echo "  $O: FoundationPose rc=$? ${SECONDS}s, $(ls $F/poses 2>/dev/null | wc -l) pose"
  done
  [ -f $D/recon.npz ] && $M3 track3/fp_eval.py --ep-dir $D --episode $E 2>&1 | grep -v Warning | sed 's/^/  /'
done
echo FP_BATCH_DONE
