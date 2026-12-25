#!/usr/bin/env bash
# Track 3 (agent B) — 20 episode CHẤM: chờ recon của agent A (outputs/track3/eval_epNN/recon.npz) → retarget nhiều vật (fps khai báo 20,
# motion_speed 1 → bước i = frame video i) → train → evaluator CHÍNH THỨC (1 world, deterministic) → results/episode_XXXXXX.parquet.
# Song song theo cổng t3_gate.sh (chính sách t3_gate_policy.sh: VRAM trống đủ cho job, giới hạn số bản train của $USER).
#   nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train.log 2>&1 &
#   EPS="1 3 5" STEPS=20000000 bash t3_eval_train.sh
#   TWO_STAGE=1 RETRAIN=1 MAXJ=3 WAIT_FLAG= EPS="6 32 …" bash t3_eval_train.sh   # 2 bước (chậm 20M → thời gian thực +10M), train lại ep chỉ có bản 1 bước
#   SEQP=t3L RES=…/results_long FT_ITERS=39063 TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="36 14" bash t3_eval_train.sh   # bản bước 2 dài gấp đôi (+20M), thư mục riêng
#   RECON_NAME=recon_fixz.npz SEQP=t3z RES=…/results_fixz TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="14 36 37" bash t3_eval_train.sh   # recon đã sửa độ cao (track3/recon_fix_z.py)
#   RECON_NAME=recon_grip.npz RT_EXTRA="--tip-snap 0.03" SEQP=t3g RES=…/results_grip TWO_STAGE=1 … bash t3_eval_train.sh   # tay chạm vật (track3/hand_contact_fix.py)
W=/home/hoangpham/v2d; cd $W; FCPY=$W/video_to_data/robotic_grounding/flash_chord/.venv/bin/python
WAIT_FLAG=${WAIT_FLAG-$W/outputs/track3/eval_spoon_final.flag}   # rỗng = không chờ
. $W/t3_gate.sh; . $W/gpu_lock.sh; MAXJ=${MAXJ:-1}; RES=${RES:-$W/outputs/track3/submission/results};   # RES=… ghi kết quả vào thư mục khác (so sánh trước khi thay) mkdir -p $RES
EPS=${EPS:-$($W/m3/.venv/bin/python -c "import json;print(' '.join(sorted(json.load(open('$W/data/track3_kaggle/roster.json')), key=int)))")}
export TMPDIR=$W/tmp WARP_CACHE_PATH=$W/tmp/warp_cache XLA_PYTHON_CLIENT_PREALLOCATE=false
TA="sim.njmax=1024 sim.nconmax=512 task.motion_speed=1.0"
declare -A PID
flag_ok() { [ -z "$WAIT_FLAG" ] || [ -f "$WAIT_FLAG" ]; }   # WAIT_FLAG rỗng = không chờ (trước 19/11: [ -f "" ] luôn sai → kẹt)
one() {   # retarget → train → eval (phone_demo, 512 world) → evaluator chính thức
  E=$1; S=${SEQP:-t3e}$E; L=outputs/phone_demo/$S.log; R=$W/outputs/track3/eval_ep$E/${RECON_NAME:-recon.npz}; MK=$W/outputs/phone_demo/.t3e$E.running
  trap "rm -f $MK" RETURN
  MULTI=1 SEQ=$S RECON=$R RETARGET_ARGS="--declare-fps 20 ${RT_EXTRA:-}" bash phone_demo.sh retarget > $L 2>&1 || { echo "$(date +%T) ep$E: retarget LỖI"; return 1; }
  if [ -n "${TWO_STAGE:-}" ]; then   # 2 bước (t3m21f: AUC local 0.828 vs 0.474 khi 1 bước): phát chậm 0.5 20M giữ state → resume thời gian thực +10M
    rm -rf outputs/phone_demo/$S/policy
    SEQ=$S STEPS=${STEPS:-20000000} KEEP_STATE=1 TRAIN_ARGS="sim.njmax=1024 sim.nconmax=512 task.motion_speed=0.5" bash phone_demo.sh train >> $L 2>&1 \
      || { echo "$(date +%T) ep$E: train chậm LỖI"; return 1; }
    local ST RS TOT; ST=$(ls outputs/phone_demo/$S/policy/state_*.safetensors 2>/dev/null | sort -t_ -k2 -V | tail -1)
    [ -n "$ST" ] || { echo "$(date +%T) ep$E: không có state_* sau bước chậm"; return 1; }
    RS=$(basename "$ST" | grep -oE '[0-9]+' | tail -1); TOT=$(( RS + 512 * ${FT_ITERS:-19532} ))
    SEQ=$S STEPS=$TOT THR_OVERRIDE="[512,1024,1536,2048,2560,3072,3584,4096,4608,5120,$TOT]" \
      TRAIN_ARGS="$TA training.resume=true training.checkpoint_path=$W/$ST" bash phone_demo.sh train >> $L 2>&1 \
      || { echo "$(date +%T) ep$E: fine-tune thời gian thực LỖI"; return 1; }   # không KEEP_STATE → phone_demo tự xoá state_*
  else
    SEQ=$S STEPS=${STEPS:-20000000} TRAIN_ARGS="$TA" bash phone_demo.sh train >> $L 2>&1 || { echo "$(date +%T) ep$E: train LỖI"; return 1; }
  fi
  SEQ=$S bash phone_demo.sh eval >> $L 2>&1
  CK=$(ls outputs/phone_demo/$S/policy/policy_*.safetensors | sort -t_ -k2 -V | tail -1)
  echo "{\"$E\": \"$W/$CK\"}" > outputs/phone_demo/$S/checkpoints.json
  gpu_run 3000 $FCPY kit/v2d_submission_kit/examples/run_policy_evaluation.py --checkpoints outputs/phone_demo/$S/checkpoints.json --results $RES >> $L 2>&1 \
    || { echo "$(date +%T) ep$E: evaluator LỖI"; return 1; }
  [ -n "${TWO_STAGE:-}" ] && touch $RES/episode_$(printf %06d $E).2stage
  echo "$(date +%T) ep$E: xong $(grep -oE '"evaluation/(chord_sr|mppe_cm)": [0-9.]+' $L | head -2 | tr '\n' ' ')"
}
left="$EPS"; echo "$(date +%T) episode: $EPS (MAXJ=$MAXJ, cổng t3_gate_policy.sh)"
while [ -n "$(echo $left | tr -d ' ')" ] || [ ${#PID[@]} -gt 0 ]; do
  for E in "${!PID[@]}"; do kill -0 ${PID[$E]} 2>/dev/null || unset "PID[$E]"; done
  for E in $left; do
    [ "$(ls $W/outputs/phone_demo/.t3e*.running 2>/dev/null | wc -l)" -ge $MAXJ ] && break   # đếm cả episode của lượt trước
    TJ=$RES/episode_$(printf %06d $E).parquet
    # RETRAIN=1 (+TWO_STAGE): quỹ đạo cũ chưa có dấu .2stage coi như chưa xong; file cũ giữ nguyên tới khi evaluator ghi đè
    if [ -n "${RETRAIN:-}" ] && [ -f $TJ ] && [ ! -f ${TJ%.parquet}.2stage ]; then TJ=$TJ.retrain; fi
    if [ -f $TJ ] && flag_ok && [ $W/outputs/track3/eval_ep$E/recon.npz -nt $W/outputs/phone_demo/t3e$E/task/retarget_report.json ] && [ ! -f $W/outputs/phone_demo/.t3e$E.running ] \
       && $W/m3/.venv/bin/python $W/track3/submit_recon_changed.py --ep $E; then   # recon đổi > 1.5 cm sau hậu xử lý lại → train lại, xếp cuối
      mv $TJ $TJ.stale; left=$(echo " $left " | sed "s/ $E / /")" $E"; echo "$(date +%T) ep$E: recon đổi → train lại (xếp cuối)"; continue
    fi
    if [ -f $TJ ]; then                                                       # có quỹ đạo: chỉ chốt "xong" khi đã có cờ (recon bản cuối)
      flag_ok && { left=$(echo " $left " | sed "s/ $E / /"); echo "$(date +%T) ep$E: đã có quỹ đạo, bỏ qua"; }
      continue
    fi
    [ -f $W/outputs/track3/eval_ep$E/recon.npz ] || continue
    [ -f $W/outputs/phone_demo/.t3e$E.running ] && continue                 # đang chạy ở tiến trình khác (vd lượt trước)
    flag_ok || break                                             # chờ agent A hậu xử lý lại xong (cờ thìa = bản cuối)
    gate_ok || break
    echo "$(date +%T) ep$E: bắt đầu"; touch $W/outputs/phone_demo/.t3e$E.running; one $E & PID[$E]=$!; left=$(echo " $left " | sed "s/ $E / /"); sleep 240   # retarget ~1–2 phút rồi mới hiện tiến trình train
  done
  sleep 60
done
echo "EVAL_TRAIN_DONE: $(ls $RES/episode_*.parquet 2>/dev/null | wc -l) quỹ đạo"
