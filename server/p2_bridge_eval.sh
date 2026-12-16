#!/usr/bin/env bash
# P2: vòng kín sim ↔ board qua TCP. Dùng: bash bridge_eval.sh <onnx> <tag> [board_cmd_prefix]
set -uo pipefail
W=/home/hoangpham/v2d; D=$W/deploy; ONNX=$1; TAG=$2; PORT=${PORT:-25555}
CK=$W/outputs/phone_demo/userclip2/policy/policy_19999744.safetensors
cd $D
if [[ "${BOARD:-x86}" == arm64 ]]; then
  docker run --rm -d --name hp_v2d_board_$TAG --platform linux/arm64 --network host -v $D:/d -w /d hp_v2d_board_arm64 \
    python board_runtime/policy_server.py --onnx /d/$ONNX --host 127.0.0.1 --port $PORT --threads ${THREADS:-4} --once > /dev/null
  sleep 20; docker logs hp_v2d_board_$TAG
else
  nohup .venv/bin/python board_runtime/policy_server.py --onnx $ONNX --host 127.0.0.1 --port $PORT --threads ${THREADS:-4} --once > bridge_$TAG.server.log 2>&1 &
  sleep 3
fi
cd $W/video_to_data/robotic_grounding/flash_chord
V2D_BOARD_ADDR=127.0.0.1:$PORT .venv/bin/python $D/eval_bridge_in_sim.py scripts/evaluate_policy.py "evaluation.checkpoint=$CK" \
  evaluation.world_count=${EVAL_WORLDS:-512} "evaluation.metrics_output=$D/bridge_$TAG.metrics.json" logging.mode=disabled 2>&1 \
  | grep -v "Module\|Warning" | tail -n 5
python3 -c "import json;m=json.load(open('$D/bridge_$TAG.metrics.json'))['metrics'];print('$TAG', 'chord_sr', m['evaluation/chord_sr'], 'mppe_cm', round(m['evaluation/mppe_cm'],3))"
[[ "${BOARD:-x86}" == arm64 ]] && { sleep 2; docker logs hp_v2d_board_$TAG 2>&1 | tail -n 2; }
echo BRIDGE_DONE_$TAG
