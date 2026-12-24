#!/usr/bin/env bash
# Chờ t1_real_run.sh xong rồi chạy lại một lượt; phần đã xong tự bỏ qua, chỉ đoạn hỏng (thường do hết VRAM) được làm lại. Chạy trên lab_3.
#   nohup setsid bash ~/v2d/server/t1_real_retry.sh > ~/v2d/m3/outputs/t1real_retry.log 2>&1 < /dev/null &
while pgrep -u "$USER" -f '[/]server/t1_real_run.sh' > /dev/null; do sleep 60; done
bash "$HOME/v2d/server/t1_real_run.sh" "$@"
R=$HOME/v2d/m3/outputs/t1real; echo "RETRY_END | thân+vật $(ls $R/ep*_moge/object_track_s3d_full.npz 2>/dev/null | wc -l)/30, CARI4D $(ls $R/ep*_moge/track_c4d_s3dreg_obj.npz 2>/dev/null | wc -l)/30"
