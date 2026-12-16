#!/usr/bin/env bash
# Watchdog đêm 16/11: mỗi 5 phút ghi 1 dòng trạng thái vào outputs/watch.log (GPU theo user, stage đang chạy, số episode xong, lỗi).
# Khi chain_v9c xong (V9B_DONE) → chạy lại 1 lần các episode CARI4D lỗi còn thiếu kết quả (có mesh). Tự dừng 07:30.
cd /home/hoangpham/v2d/m3; L=outputs/watch.log; retried=0
while :; do
  ts=$(date +%H:%M)
  gpu=$(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d " ")
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d " ")
  users=$(echo "$apps" | while IFS=, read p m; do [ -n "$p" ] && echo -n "$(ps -o user= -p $p 2>/dev/null | cut -c1-8):${m} "; done)
  fit=$(ls outputs/ep*/cari4d_out/ep*/cari4d_fit.npz 2>/dev/null | wc -l); mesh=$(ls outputs/ep*/fp/mesh_fp.ply 2>/dev/null | wc -l)
  cur=$(for f in $(find outputs -path "*cari4d_out/run_log.txt" -mmin -3 2>/dev/null); do e=$(echo $f | grep -oE "ep[0-9]+" | head -1); s=$(grep -oE "CARI4D_STAGE_(STARTED|COMPLETED) [0-9]+" $f | tail -1 | awk '{print $2}'); echo -n "$e:$s "; done)
  s3d=$(docker ps --format "{{.Image}}" | grep -c v2d_sam3d)
  fails=$(cat outputs/cari4d_w[2-6].log outputs/sam3d_c4d.log 2>/dev/null | grep -E "rc=[1-9]|hết giờ|lỗi" | grep -oE "ep [0-9]+" | awk '{print $2}' | sort -un | tr "\n" " ")
  echo "$ts gpu(used,free,util)=$gpu | $users| fit $fit/30, mesh $mesh/30, sam3d chạy $s3d | đang: $cur| từng lỗi: $fails" >> $L
  if [ $retried = 0 ] && grep -q V9B_DONE outputs/cari4d_w45.txt 2>/dev/null; then
    retried=1; R=""
    for e in $fails; do E2=$(printf %02d $e); [ -s outputs/ep$E2/cari4d_out/ep$E2/cari4d_fit.npz ] && continue; [ -s outputs/ep$E2/fp/mesh_fp.ply ] || continue
      mv outputs/ep$E2/cari4d_out outputs/ep$E2/cari4d_out_fail$(date +%H%M) 2>/dev/null; R="$R $e"; done
    echo "$ts chạy lại các episode lỗi:${R:- (không có)}" >> $L
    ( [ -n "$R" ] && EPISODES="$R" bash cari4d_run.sh > outputs/cari4d_w6.log 2>&1; echo "$(date +%H:%M) RETRY_DONE" >> $L ) &
  fi
  t=$(date +%H%M); [ $((10#$t)) -ge 730 ] && [ $((10#$t)) -lt 1200 ] && { echo "$(date +%H:%M) watchdog dừng" >> $L; break; }
  sleep 300
done
