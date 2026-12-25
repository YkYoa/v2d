#!/usr/bin/env bash
# Chạy trên LAPTOP: đợi từng bài Track 3 xong trên lab_1 (4090) → chép kết quả + policy sang lab_3 → rồi mới bỏ khoá .t3e<E>.running (lab_3 thấy đã có quỹ đạo nên không train lại).
#   bash server/lab1_pull.sh "t3o:results_old20:6 t3o:results_old20:15"      mục = tiền tố:thư mục:bài; bài results_side không đụng khoá
# Thoát khi chép đủ, hoặc khi có bài lỗi / bị dừng vì thiếu VRAM.
A=/data2/huyhoang/v2d; cd "$(dirname "$0")/.."; T=${TEMP:-/tmp}/kg; mkdir -p "$T"; left=" $1 "; bad=""
for i in $(seq 1 900); do
  for J in $left; do
    IFS=: read -r S RES E <<< "$J"; P=outputs/track3/submission/$RES/episode_$(printf %06d $E); L=outputs/phone_demo/$S$E; Z="$T/pull_$S$E.tgz"
    st=$(timeout 60 bash server/ssh.sh "cd $A; [ -f $P.2stage ] && echo CO; grep -hE 'ep$E: .*LỖI|ep$E: không có state' outputs/track3/eval_train_$S.log 2>/dev/null | tail -1; tail -1 outputs/track3/lab1_watch.log | grep 'dung ban train'" 2>/dev/null)
    if echo "$st" | grep -q '^CO$'; then
      timeout 300 bash server/ssh.sh "cd $A; K=\$(ls $L/policy/policy_*.safetensors | sort -t_ -k2 -V | tail -1); [ -f $L/checkpoints.json ] && tar -czf - $P.* $L/task $L/checkpoints.json \$K \$K.metrics.json" 2>/dev/null > "$Z"
      gzip -t "$Z" 2>/dev/null || continue; n=$(stat -c %s "$Z"); [ "$n" -gt 100000 ] || continue
      timeout 300 bash server/ssh_lab3.sh --put v2d/tmp/pull_$S$E.tgz < "$Z" >/dev/null 2>&1
      u=""; [ "$RES" = results_side ] || u="rm -f outputs/phone_demo/.t3e$E.running;"
      timeout 120 bash server/ssh_lab3.sh "cd v2d && [ \$(stat -c %s tmp/pull_$S$E.tgz) = $n ] && tar -xzf tmp/pull_$S$E.tgz && echo lab_1 > $P.may && { $u rm -f tmp/pull_$S$E.tgz; ls $P.parquet; }" 2>/dev/null | grep -q parquet && { left=$(echo "$left" | sed "s/ $J / /"); echo "$(date +%T) $J da chep lab_1 -> lab_3 ($n byte)"; }
    elif [ -n "$st" ]; then echo "$(date +%T) $J: $st"; bad=1; fi
  done
  [ -z "$(echo $left | tr -d ' ')" ] && { echo PULL_DONE; break; }; [ -n "$bad" ] && { echo "DUNG VI LOI, con: $left"; break; }
  sleep 60
done
