#!/usr/bin/env bash
# Track 3 (agent B) — 1 thí nghiệm khắc phục "thời gian thực": retarget → train → evaluator CHÍNH THỨC → chấm local kiểu Kaggle,
# ghi 1 dòng vào outputs/track3/exp_table.tsv. Đi qua cổng t3_gate (VRAM chừa datdang, ≤ 1/2 bản train) + khoá gpu_run.
#   bash t3_exp.sh SEQ EP RECON "RETARGET_ARGS" STEPS "TRAIN_ARGS" [THR_OVERRIDE] [GHI_CHÚ]
# ví dụ: bash t3_exp.sh t3s21L 21 outputs/track3/ep21/recon_multi.npz "--declare-fps 20 --objects water_pitcher" 40000000 "task.motion_speed=1.0"
W=/home/hoangpham/v2d; cd $W; . $W/t3_gate.sh; . $W/gpu_lock.sh
S=$1; EP=$2; RECON=$3; RA=$4; ST=$5; TA=$6; THR=${7:-}; NOTE=${8:-}
L=outputs/phone_demo/$S.log; TAB=outputs/track3/exp_table.tsv; R=outputs/track3/exp/$S
export TMPDIR=$W/tmp WARP_CACHE_PATH=$W/tmp/warp_cache XLA_PYTHON_CLIENT_PREALLOCATE=false
[ -f $TAB ] || printf 'seq\tep\tsteps\ttrain_args\tnote\tchord_sr\tadd_auc\tsp_sr\tmp_sr\tmppe_cm\trpe_cm\tobjects\n' > $TAB
gate_wait || { echo "$(date +%T) $S: chờ cổng quá lâu"; exit 1; }
echo "$(date +%T) $S: retarget + train ($ST bước; $TA)"
MULTI=1 SEQ=$S RECON=$W/$RECON RETARGET_ARGS="$RA" bash phone_demo.sh retarget > $L 2>&1 || { echo "$S: retarget LỖI"; exit 1; }
rm -rf outputs/phone_demo/$S/policy
SEQ=$S STEPS=$ST TRAIN_ARGS="$TA" THR_OVERRIDE="$THR" bash phone_demo.sh train >> $L 2>&1 || { echo "$(date +%T) $S: train LỖI: $(grep -m1 -E 'Error|error:' $L | cut -c1-200)"; exit 1; }
SEQ=$S bash phone_demo.sh eval >> $L 2>&1
CK=$(ls outputs/phone_demo/$S/policy/policy_*.safetensors | sort -t_ -k2 -V | tail -1); mkdir -p $R
echo "{\"$EP\": \"$W/$CK\"}" > $R/ck.json
GPU_SETTLE=30 gpu_run 3000 video_to_data/robotic_grounding/flash_chord/.venv/bin/python kit/v2d_submission_kit/examples/run_policy_evaluation.py \
  --checkpoints $R/ck.json --results $R > $R/eval.log 2>&1 || { echo "$S: evaluator LỖI"; exit 1; }
OBJ=$(m3/.venv/bin/python -c "import json,sys;print(' '.join(json.load(open('$W/outputs/phone_demo/$S/task/retarget_report.json'))['objects']))")
J=$(m3/.venv/bin/python track3/submit_local_score.py --traj $R/episode_$(printf %06d $EP).parquet --episode $EP --objects $OBJ 2>/dev/null | tail -1)
CH=$(grep -oE '"evaluation/chord_sr": [0-9.]+' $L | head -1 | grep -oE '[0-9.]+$')
echo "$J" | m3/.venv/bin/python -c "
import json,sys; j=json.loads(sys.stdin.read())
print('\t'.join(map(str,['$S',$EP,$ST,'$TA','$NOTE','$CH',j['add_auc'],j['spider_sr'],j['maniptrans_sr'],j['mppe_cm'],j['rpe_cm'],' '.join(j['objects'])])))" >> $TAB
echo "$(date +%T) $S: xong → $(tail -1 $TAB)"
