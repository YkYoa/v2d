#!/usr/bin/env bash
# Chạy hàng đợi thí nghiệm CHỈ khi cổng cho 2 bản train (đủ 20 recon chấm) → không giành slot của 20 episode chấm.
#   nohup setsid bash t3_after20.sh t3s21r t3n12 > outputs/phone_demo/t3_after20.log 2>&1 &
W=/home/hoangpham/v2d; cd $W
until [ "$(. $W/t3_gate_policy.sh; _gate_max)" -ge 2 ]; do sleep 120; done
echo "$(date +%T) đủ 20 recon → chạy: $*"
bash t3_mtrain.sh "$@"
