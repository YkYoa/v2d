#!/usr/bin/env bash
# Theo dõi train Track 3 trên lab_3 + 4090: in & thoát khi có dòng "xong"/"LỖI" mới, chuỗi ngừng chạy, hoặc hết MAXMIN phút.
#   bash server/watch_train.sh [MAXMIN=180] [NEV=1]
cd "$(dirname "$0")/.."; MAX=${1:-180}; NEV=${2:-1}; T0=$(date +%s)   # NEV: số sự kiện mới tối thiểu trước khi báo (lỗi/chuỗi ngừng vẫn báo ngay)
l3() { timeout 60 bash server/ssh_lab3.sh 'cd ~/v2d/outputs/track3; cat eval_train_fixz_s7.log 2>/dev/null | grep -aE "xong|LỖI|DONE"; echo "RUN=$(pgrep -u hoangpham -fc "phone_demo.sh|t3_eval_train") GPU=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"'; }
o4() { timeout 60 bash server/ssh.sh "cd /data2/huyhoang/v2d/outputs/track3; grep -aE 'xong|LỖI|DONE' eval_train_fixz_s13_4090.log; echo RUN=\$(pgrep -u hoangpham -fc 'phone_demo.sh|t3_eval_train') GPU=\$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" < /dev/null; }
snap() { echo "[lab_3]"; l3; [ -n "${WITH4090:-}" ] && { echo "[4090]"; o4; }; }
base=$(snap | grep -cE "xong|LỖI|DONE")
while :; do
  sleep 300; s=$(snap); n=$(echo "$s" | grep -cE "xong|LỖI|DONE")
  dead=$(echo "$s" | grep -cE "RUN=0 ")
  if [ $((n - base)) -ge "$NEV" ] || echo "$s" | grep -q "LỖI" && [ "$n" -ne "$base" ] || [ "$dead" -gt 0 ] || [ $(( ($(date +%s) - T0) / 60 )) -ge "$MAX" ]; then
    echo "$(date +%H:%M) thay đổi (dòng sự kiện $base→$n, chuỗi ngừng: $dead)"; echo "$s"; exit 0
  fi
done
