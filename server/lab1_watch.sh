#!/usr/bin/env bash
# Canh VRAM trên lab_1 (4090 dùng chung): nếu VRAM trống < 4 GB trong 3 lần kiểm liên tiếp (90 s) thì dừng ĐÚNG các bản train Track 3 của mình
# (nhận ra bằng output_dir=…/phone_demo/$PRE…), không đụng tiến trình nào khác. Dừng xong ghi outputs/.t3_max_train=0 để không tự chạy lại.
#   nohup setsid bash /data2/huyhoang/v2d/server/lab1_watch.sh > /data2/huyhoang/v2d/outputs/track3/lab1_watch.log 2>&1 < /dev/null &
W=/data2/huyhoang/v2d; PRE=${PRE:-"t3[fho]"}; MINF=${MINF:-4000}; n=0; k=0
while :; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ -n "$f" ] && [ "$f" -lt "$MINF" ]; then n=$((n + 1)); else n=0; fi
  [ $((k % 20)) -eq 0 ] && echo "$(date '+%F %T') trong $f MiB, load $(cut -d' ' -f1 /proc/loadavg)"
  k=$((k + 1))
  if [ $n -ge 3 ]; then
    P=$(pgrep -u "$USER" -f "output_dir=$W/outputs/phone_demo/$PRE[0-9]+/policy")
    echo "$(date '+%F %T') trong $f MiB < $MINF: dung ban train cua minh: $P"
    if [ -n "$P" ]; then echo 0 > $W/outputs/.t3_max_train; kill $P; fi
    n=0
  fi
  sleep 30
done
