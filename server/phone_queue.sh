#!/usr/bin/env bash
# Hàng đợi train Demo A: chạy lần lượt các SEQ (train → eval → render), mỗi bản chờ bản trước xong + GPU trống ≥ NEED MB.
#   nohup setsid bash phone_queue.sh userclip3 userclip4 > outputs/phone_demo/queue.log 2>&1 &
W=/home/hoangpham/v2d; cd $W; NEED=${NEED:-7000}
wait_free() { local n=0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$NEED" ]; do sleep 20; n=$((n+1)); [ $n -ge 540 ] && return 1; done; return 0; }
while pgrep -u "$USER" -f "train_flash_sac.py" > /dev/null; do sleep 30; done      # chờ bản đang train (vd userclip2z)
for S in "$@"; do
  wait_free || { echo "$(date +%T) $S: GPU không trống sau 3 giờ, bỏ"; continue; }
  echo "$(date +%T) bắt đầu $S"
  SEQ=$S bash phone_demo.sh train > outputs/phone_demo/$S.log 2>&1 && SEQ=$S bash phone_demo.sh eval >> outputs/phone_demo/$S.log 2>&1 \
    && SEQ=$S bash phone_demo.sh render >> outputs/phone_demo/$S.log 2>&1
  echo "$(date +%T) xong $S rc=$?"
done
echo QUEUE_DONE
