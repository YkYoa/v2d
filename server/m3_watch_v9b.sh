#!/usr/bin/env bash
# Watchdog đêm 16/11: mỗi 5 phút ghi 1 dòng trạng thái vào outputs/watch.log (GPU theo user, stage đang chạy, số episode xong, lỗi).
# Bản b: worker 5/4 xong → chạy lại ngay (song song, tối đa 2 worker) các episode lỗi thiếu kết quả. Tự dừng 07:30.
cd /home/hoangpham/v2d/m3; L=outputs/watch.log; done4=0; done5=0
while :; do
  ts=$(date +%H:%M)
  gpu=$(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d " ")
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d " ")
  users=$(echo "$apps" | while IFS=, read p m; do [ -n "$p" ] && echo -n "$(ps -o user= -p $p 2>/dev/null | cut -c1-8):${m} "; done)
  fit=$(ls outputs/ep*/cari4d_out/ep*/cari4d_fit.npz 2>/dev/null | wc -l); mesh=$(ls outputs/ep*/fp/mesh_fp.ply 2>/dev/null | wc -l)
  cur=$(for f in $(find outputs -path "*cari4d_out/run_log.txt" -mmin -3 2>/dev/null); do e=$(echo $f | grep -oE "ep[0-9]+" | head -1); s=$(grep -oE "CARI4D_STAGE_(STARTED|COMPLETED) [0-9]+" $f | tail -1 | awk '{print $2}'); echo -n "$e:$s "; done)
  s3d=$(docker ps --format "{{.Image}}" | grep -c v2d_sam3d)
  fails=$(cat outputs/cari4d_w[2-6].log outputs/cari4d_r[45].log outputs/sam3d_c4d.log 2>/dev/null | grep -E "rc=[1-9]|hết giờ|lỗi" | grep -oE "ep [0-9]+" | awk '{print $2}' | sort -un | tr "\n" " ")
  echo "$ts gpu(used,free,util)=$gpu | $users| fit $fit/30, mesh $mesh/30, sam3d chạy $s3d | đang: $cur| từng lỗi: $fails" >> $L
  # chạy lại song song, tối đa 2 worker: worker 5 xong → "1 7" + episode lỗi của w5; worker 4 xong → "2 0" + episode lỗi của w4
  for w in 5 4; do
    eval "dn=\$done$w"; [ "$dn" = 1 ] && continue
    grep -q CARI4D_DONE outputs/cari4d_w$w.log 2>/dev/null || continue
    eval "done$w=1"; [ $w = 5 ] && base="1 7" || base="2 0"
    mine=$(sed -E "s/.*worker $w:([^|]*).*/\1/" outputs/cari4d_w45.txt | head -1); [ $w = 4 ] && mine=$(sed -E "s/worker 4:([^|]*)\|.*/\1/" outputs/cari4d_w45.txt | head -1)
    R=""; for e in $base $mine; do E2=$(printf %02d $e); [ -s outputs/ep$E2/cari4d_out/ep$E2/cari4d_fit.npz ] && continue; [ -s outputs/ep$E2/fp/mesh_fp.ply ] || continue
      mv outputs/ep$E2/cari4d_out outputs/ep$E2/cari4d_out_fail$(date +%H%M) 2>/dev/null; R="$R $e"; done
    echo "$ts worker $w xong → chạy lại:${R:- (không có)}" >> $L
    ( [ -n "$R" ] && EPISODES="$R" bash cari4d_run.sh > outputs/cari4d_r$w.log 2>&1; echo "$(date +%H:%M) RETRY_DONE r$w" >> $L ) &
  done
  t=$(date +%H%M); [ $((10#$t)) -ge 730 ] && [ $((10#$t)) -lt 1200 ] && { echo "$(date +%H:%M) watchdog dừng" >> $L; break; }
  sleep 300
done
