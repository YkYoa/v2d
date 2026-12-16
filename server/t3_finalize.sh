#!/usr/bin/env bash
# Track 3 (agent B) — chờ t3_eval_train.sh xong (EVAL_TRAIN_DONE) rồi đóng gói CẢ HAI biến thể mesh (KHÔNG nộp):
#   outputs/track3/submission/track3_submission_{scan,recon}.parquet + log pack_{scan,recon}.log
#   nohup setsid bash t3_finalize.sh > outputs/track3/finalize.log 2>&1 &
W=/home/hoangpham/v2d; cd $W; RES=$W/outputs/track3/submission/results; OUT=$W/outputs/track3/submission
until grep -q EVAL_TRAIN_DONE outputs/track3/eval_train.log 2>/dev/null; do sleep 120; done
echo "$(date +%T) quỹ đạo: $(ls $RES/episode_*.parquet 2>/dev/null | wc -l)/20"
for V in scan recon; do
  M=$W/outputs/track3/submit_meshes/$V
  [ -d $M ] || { echo "$(date +%T) $V: chưa có $M, bỏ"; continue; }
  bash t3_pack.sh $RES $M $OUT/track3_submission_$V.parquet > $OUT/pack_$V.log 2>&1
  echo "$(date +%T) $V: $(tail -1 $OUT/pack_$V.log)"; grep -E 'MESH WARNING|error' $OUT/pack_$V.log | head -20
done
echo FINALIZE_DONE
