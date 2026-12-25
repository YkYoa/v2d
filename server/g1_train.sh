#!/usr/bin/env bash
# G1 + Sharpa: train policy "thầy" cho 1 bài (FlashSAC, khung g1_sharpa) → chấm → quay video. Chạy trên lab_3, ~/v2d:
#   EP=ep28 nohup setsid bash g1_train.sh > outputs/g1/ep28_train.log 2>&1 &
#   EP=ep28 TAG=p2 INIT=outputs/g1/ep28/policy_p1/state_19999744.safetensors STEPS=40000000 DR_MASS=0.2,1.0 DR_MU=0.5,1.2 WAIT_MIB=17000 bash g1_train.sh
#                                          # train TIẾP từ state cũ (STEPS = tổng cộng dồn), mỗi thế giới một khối lượng + ma sát (g1/run_dr.py); chờ GPU trống đủ WAIT_MIB mới chạy
#   EP=ep28 STEP=eval bash g1_train.sh      # chỉ chấm + quay video từ checkpoint mới nhất
# WORLDS robot song song, STEPS tổng bước, SPEED tốc độ phát (0.5 = chậm 2 lần), UPD số lần cập nhật mạng mỗi lượt thu (8 = như bài tay bay đã thành công)
set -uo pipefail; W=/home/hoangpham/v2d; EP=${EP:?}; STEP=${STEP:-all}; WORLDS=${WORLDS:-512}; STEPS=$(( ${STEPS:-20000000} / WORLDS * WORLDS )); SPEED=${SPEED:-0.5}; UPD=${UPD:-8.0}; TAG=${TAG:-p1}; O=$W/outputs/g1; P=$O/$EP/policy_$TAG
cd $W/video_to_data/robotic_grounding/flash_chord; . .venv/bin/activate; export XLA_PYTHON_CLIENT_PREALLOCATE=false PYGLET_HEADLESS=1 PYOPENGL_PLATFORM=egl TMPDIR=$W/tmp WARP_CACHE_PATH=$W/tmp/warp_cache
THR=$(python -c "
T=[19660800,34406400,49152000,63897600,78643200,93388800,108134400,122880000,137625600,200007680,250003456]
S,W=$STEPS,$WORLDS; print('['+','.join(str(max(W,round(t/T[-1]*S/W)*W)) if t!=T[-1] else str(S) for t in T)+']')")   # giảm dần trợ lực ảo cho vật theo đúng tỉ lệ công thức 250M của NVIDIA
RUN="python"; [ -n "${DR_MASS:-}${DR_MU:-}" ] && { export DR_MASS DR_MU DR_SEED=${DR_SEED:-0}; RUN="python $W/g1/run_dr.py"; }
RES=(); [ -n "${INIT:-}" ] && { RES=(training.resume=true "training.checkpoint_path=$W/$INIT"); THR="[512,1024,1536,2048,2560,3072,3584,4096,4608,5120,$STEPS]"; }      # train tiếp: không trợ lực ảo nữa
if [ $STEP = all ]; then
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt "${WAIT_MIB:-0}" ]; do sleep 10; done; echo "$(date +%T) bắt đầu train"
  $RUN scripts/train_flash_sac.py experiment=g1_sharpa_flash_sac "task.parquet='$O/$EP/processed/sequence_id=g1$EP/robot_name=g1_sharpa'" task.motion_speed=$SPEED reset.seed=${SEED:-42} logging.mode=disabled output_dir=$P scene.world_count=$WORLDS "curriculum.thresholds=$THR" training.total_environment_steps=$STEPS training.updates_per_collection=$UPD \
    training.replay.capacity=${REPLAY:-524288} training.replay.minimum_size=51200 training.checkpoint.save_interval_environment_steps=$(( STEPS / 4 / WORLDS * WORLDS )) ${RES[@]+"${RES[@]}"} ${TRAIN_ARGS:-} || { echo G1_TRAIN_FAIL; exit 1; }
  ls $P/state_* | sort -t_ -k3 -V | head -n -1 | xargs -r rm -f                                  # chỉ giữ state cuối để train tiếp
fi
unset DR_MASS DR_MU                                                                           # chấm ở điều kiện gốc; điều kiện khác: g1/robust_eval.py
CK=$(ls $P/policy_*.safetensors | sort -V | tail -1); echo "checkpoint $CK"
python scripts/evaluate_policy.py "evaluation.checkpoint=$CK" evaluation.world_count=${EVAL_WORLDS:-256} "evaluation.metrics_output=$CK.metrics.json" logging.mode=disabled && cat $CK.metrics.json
python scripts/view_policy.py "evaluation.checkpoint=$CK" markers.enabled=false viewer.backend=mp4 viewer.headless=true viewer.width=1280 viewer.height=720 viewer.num_frames=${FRAMES:-700} viewer.output_path=$O/${EP}_$TAG.mp4 "viewer.camera_position=[1.35,-0.75,1.45]" "viewer.camera_target=[0.35,0.0,0.95]"
echo G1_TRAIN_DONE
