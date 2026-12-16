#!/usr/bin/env bash
# Track 3 — chỉ ĐÁNH GIÁ 1 episode đã train xong (vd bị dừng giữa bước eval): phone_demo eval → evaluator chính thức → results/.
#   bash t3_eval_only.sh 35 [2stage]
W=/home/hoangpham/v2d; cd $W; . $W/gpu_lock.sh; E=$1; S=t3e$E; L=outputs/phone_demo/$S.log; RES=$W/outputs/track3/submission/results
export TMPDIR=$W/tmp WARP_CACHE_PATH=$W/tmp/warp_cache XLA_PYTHON_CLIENT_PREALLOCATE=false
touch outputs/phone_demo/.t3e$E.running; trap "rm -f outputs/phone_demo/.t3e$E.running" EXIT
SEQ=$S bash phone_demo.sh eval >> $L 2>&1
CK=$(ls outputs/phone_demo/$S/policy/policy_*.safetensors | sort -t_ -k2 -V | tail -1); echo "{\"$E\": \"$W/$CK\"}" > outputs/phone_demo/$S/checkpoints.json
gpu_run 3000 video_to_data/robotic_grounding/flash_chord/.venv/bin/python kit/v2d_submission_kit/examples/run_policy_evaluation.py \
  --checkpoints outputs/phone_demo/$S/checkpoints.json --results $RES >> $L 2>&1 || { echo "$(date +%T) ep$E: evaluator LỖI"; exit 1; }
[ "${2:-}" = 2stage ] && touch $RES/episode_$(printf %06d $E).2stage
echo "$(date +%T) ep$E: xong (chỉ eval) $(grep -oE '"evaluation/(chord_sr|mppe_cm)": [0-9.]+' $L | tail -2 | tr '\n' ' ')"
