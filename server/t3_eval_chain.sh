#!/usr/bin/env bash
# Track 3 (agent B) — chuỗi tự động 20 episode chấm, 2 lượt t3_eval_train.sh TUẦN TỰ (thìa trước), 1 slot qua cờ .t3eE.running:
#   lượt THÌA  (log eval_train_spoon.log): 3 5 6 15 16 32 33 35 36 37 — chờ cờ spoon_flip_fixed.flag (A: đã sửa FP lật thìa)
#   lượt KHÔNG THÌA (log eval_train_nonspoon.log): 1 8 10 14 19 20 25 28 30 38 — chờ cờ nonspoon_final.flag (A: đã sửa lỗi bậc thang +
#     báo thay đổi); ep1/ep8 đã có quỹ đạo → tự train lại nếu recon đổi > 1.5 cm (submit_recon_changed.py)
#   rồi đóng gói (KHÔNG nộp): bản SCAN = bài chính (mesh scan public + thìa dựng của agent A), bản RECON nếu có
#   nohup setsid bash t3_eval_chain.sh > outputs/track3/eval_chain.log 2>&1 &
W=/home/hoangpham/v2d; cd $W; T3=$W/outputs/track3; RES=$T3/submission/results; OUT=$T3/submission
WAIT_FLAG=$T3/spoon_flip_fixed.flag EPS="3 5 6 15 16 32 33 35 36 37" bash t3_eval_train.sh > $T3/eval_train_spoon.log 2>&1   # thìa TRƯỚC (tuần tự: 2 lượt song song thì lượt nào tới trước giành slot)
WAIT_FLAG=$T3/nonspoon_final.flag EPS="1 8 10 14 19 20 25 28 30 38" bash t3_eval_train.sh > $T3/eval_train_nonspoon.log 2>&1
echo "$(date +%T) thìa: $(tail -1 $T3/eval_train_spoon.log) | không thìa: $(tail -1 $T3/eval_train_nonspoon.log)"
echo "$(date +%T) quỹ đạo: $(ls $RES/episode_*.parquet 2>/dev/null | wc -l)/20"
for V in scan recon; do
  M=$T3/submit_meshes/$V
  [ -d $M ] || { echo "$(date +%T) $V: chưa có $M, bỏ"; continue; }
  bash t3_pack.sh $RES $M $OUT/track3_submission_$V.parquet > $OUT/pack_$V.log 2>&1
  echo "$(date +%T) $V: $(tail -1 $OUT/pack_$V.log)"; grep -E 'MESH WARNING|error' $OUT/pack_$V.log | head -20
done
echo EVAL_CHAIN_DONE
