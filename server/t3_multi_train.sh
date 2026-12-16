#!/usr/bin/env bash
# Track 3 (agent B) — train → eval → render nhiều SEQ SONG SONG (task đã retarget sẵn trong outputs/phone_demo/<SEQ>/task).
#   nohup setsid bash t3_multi_train.sh t3m11 t3m21 t3m12 > outputs/phone_demo/t3_multi_train.log 2>&1 &
# Mỗi SEQ chờ cổng t3_gate.sh (GPU trống ≥ 16.5 GB, < 2 bản train của $USER) rồi mới bắt đầu.
W=/home/hoangpham/v2d; cd $W; . $W/t3_gate.sh   # chừa ≥ 9.5 GB VRAM + tối đa 2 bản train (yêu cầu user)
wait_free() { gate_wait; }
run_one() {
  S=$1; L=outputs/phone_demo/$S.log
  TA="$(cat outputs/phone_demo/$S/train_args.txt 2>/dev/null)"   # tham số train riêng từng SEQ (vd sim.njmax, task.motion_speed)
  SEQ=$S TRAIN_ARGS="$TA" bash phone_demo.sh train > $L 2>&1 && SEQ=$S bash phone_demo.sh eval >> $L 2>&1 && SEQ=$S bash phone_demo.sh render >> $L 2>&1
  echo "$(date +%T) $S: xong rc=$? $(grep -oE '"evaluation/(chord_sr|mppe_cm)": [0-9.]+' $L | head -2 | tr '\n' ' ')"
}
for S in "$@"; do
  wait_free || { echo "$(date +%T) $S: chờ GPU quá 12 h, bỏ"; continue; }
  echo "$(date +%T) $S: train"; run_one $S & sleep 150   # đợi tiến trình train hiện lên trước khi xét bản sau
done
wait; echo MULTI_TRAIN_DONE
