#!/usr/bin/env bash
# Track 3 — bộ cuối: MỘT công thức cho cả 20 bài (công thức cũ thắng phép so 7 bài 25/12: 0,465 vs 0,434). Chạy trên lab_1, mỗi lúc 1 bài.
#   recon_buoc3.npz (thìa đã sửa phía, tay chạm vật) + --tip-snap 0.03, 2 bước, seed 42 → submission/results_old20
# 13 bài: 10 bài chưa train + 6 15 36 (bản results_grip train với thìa lật 180°). 7 bài kia chép từ results_grip (14 16 28 38) và results_side (33 35 37).
#   nohup setsid nice -n 5 bash server/t3_old20.sh > outputs/track3/eval_train_t3o.log 2>&1 < /dev/null &
W=$(cd "$(dirname "$0")/.." && pwd); cd $W
SEQP=t3o RECON_NAME=recon_buoc3.npz RT_EXTRA="--tip-snap 0.03" RES=$W/outputs/track3/submission/results_old20 TWO_STAGE=1 MAXJ=30 MAX_TRAIN=1 WAIT_FLAG= EPS="${EPS:-6 15 36 3 5 32 8 19 30 1 10 20 25}" bash t3_eval_train.sh
