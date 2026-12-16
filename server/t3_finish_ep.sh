#!/usr/bin/env bash
# Hoàn tất 1 episode chấm đã train xong (checkpoint sẵn): eval 512 world → evaluator CHÍNH THỨC → dọn cờ .t3eE.running.
#   nohup setsid bash t3_finish_ep.sh 1 > outputs/track3/finish_ep1.log 2>&1 &
W=/home/hoangpham/v2d; cd $W; . $W/gpu_lock.sh; E=$1; S=t3e$E; L=outputs/phone_demo/$S.log
export TMPDIR=$W/tmp WARP_CACHE_PATH=$W/tmp/warp_cache XLA_PYTHON_CLIENT_PREALLOCATE=false
SEQ=$S bash phone_demo.sh eval >> $L 2>&1
CK=$(ls outputs/phone_demo/$S/policy/policy_*.safetensors | sort -t_ -k2 -V | tail -1); echo "{\"$E\": \"$W/$CK\"}" > outputs/phone_demo/$S/checkpoints.json
GPU_SETTLE=30 gpu_run 3000 video_to_data/robotic_grounding/flash_chord/.venv/bin/python kit/v2d_submission_kit/examples/run_policy_evaluation.py --checkpoints outputs/phone_demo/$S/checkpoints.json --results outputs/track3/submission/results >> $L 2>&1
echo "$(date +%T) ep$E: rc=$? $(grep -oE "\"evaluation/(chord_sr|mppe_cm)\": [0-9.]+" $L | tail -2 | tr "\n" " ")"
rm -f outputs/phone_demo/.t3e$E.running
