#!/usr/bin/env bash
# Track 3 — so CÔNG THỨC MỚI với công thức cũ (cùng seed 42, 2 bước), rồi chạy nốt. Kết quả → submission/results_final.
#   Mới = ngón đúng phía của vật (track3/grip_side_fix.py → recon_grip3.npz) + robot chạm đúng chỗ tay người chạm (--snap-human --snap-depth=-0.004: trục ngón cách mặt vật 4 mm, ép 3.5 mm)
#   Cũ  = recon_buoc3.npz + --tip-snap 0.03 (đích lún 4 mm tính từ tay đã phóng ×1.2) → results_grip (38 16 28 14) và results_side (33 35 37)
#   nohup setsid bash ~/v2d/server/t3_final_queue.sh > ~/v2d/outputs/track3/eval_train_final.log 2>&1 < /dev/null &
# LUẬT chốt trước khi có số (25/12): AUC trung bình 7 bài (track3/score_common_ref.py) của công thức mới > cũ → cả 20 bài dùng mới; ngược lại cả 20 dùng cũ.
W=/home/hoangpham/v2d; cd $W; EPS=${EPS:-"38 16 28 14 33 35 37"}
for e in ${HOLD-3 6 5 36 15}; do touch outputs/phone_demo/.t3e$e.running; done      # giữ các bài đang chờ ở lượt results_side tới khi có kết luận (bỏ giữ: xoá các file này)
SEQP=t3f RECON_NAME=recon_final.npz RT_EXTRA="--tip-snap 0.03 --snap-human --snap-depth=-0.004" RES=$W/outputs/track3/submission/results_final TWO_STAGE=1 MAXJ=30 MAX_TRAIN=3 WAIT_FLAG= EPS="$EPS" bash t3_eval_train.sh
