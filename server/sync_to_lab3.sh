#!/usr/bin/env bash
# Chép dự án v2d từ server cũ (10.231.20.16) sang lab_3 (RTX 5090, 10.231.20.59) — chạy TRÊN server cũ.
# Bỏ m3/outputs (216 GB kết quả Track 1), tmp/, tmp_docker/, cache tạm. Đích: ~/v2d trên lab_3 → sau đó mv sang /data2/huyhoang/v2d
# (đường dẫn gốc được ghi cứng trong script và venv). Chạy lại được (rsync chỉ chép phần thiếu/đổi).
#   nohup setsid bash sync_to_lab3.sh > ~/sync_lab3.log 2>&1 &
set -u; K=~/.ssh/id_ed25519_to_lab3; H=hoangpham@10.231.20.59; DST=${DST:-/home/hoangpham/v2d}
E="ssh -i $K -o BatchMode=yes"
echo "$(date +%T) bắt đầu → $H:$DST"
rsync -aH --info=progress2 --no-inc-recursive -e "$E" \
  --exclude 'm3/outputs/' --exclude 'tmp/' --exclude 'tmp_docker/' --exclude 'torchinductor_*/' --exclude '__pycache__/' \
  /data2/huyhoang/v2d/ $H:$DST/ && echo "$(date +%T) v2d xong"
rsync -aH -e "$E" /data2/huyhoang/uv_python/ $H:/home/hoangpham/uv_python/ && echo "$(date +%T) uv_python xong"   # venv trỏ tới python ở đây
rsync -aH -e "$E" /data2/huyhoang/hf_cache/ $H:/home/hoangpham/hf_cache/ && echo "$(date +%T) hf_cache xong"
echo SYNC_DONE
