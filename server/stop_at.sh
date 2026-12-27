#!/usr/bin/env bash
# Hẹn giờ dừng MỌI bài GPU của mình trên máy này (chạy trên server nên laptop tắt vẫn đúng giờ). Chỉ dừng tiến trình của chính user này, khớp tên script của dự án, kèm con cháu.
#   cd <thư mục v2d>; nohup setsid bash server/stop_at.sh 06:00 > outputs/stop_at.log 2>&1 < /dev/null &        DRY=1 bash server/stop_at.sh now  → chỉ liệt kê, không dừng
# Để lại cờ outputs/.stop_gpu: script/agent nào định chạy GPU phải xem cờ này trước. Muốn chạy lại: xoá cờ đó và m3/outputs/formhoi_views/STOP.
set -u; T=${1:?giờ, ví dụ 06:00 hoặc now}; PAT='g1_train\.sh|g1_two_stage\.sh|train_flash_sac\.py|t3_eval_train\.sh|t3_old20\.sh|t3_final_queue\.sh|phone_demo\.sh|t1_body_views\.sh|tmp/bv[0-9]\.sh|t1_depth_train\.py|evaluate_policy\.py|view_policy\.py|robust_eval\.py|fail_phase\.py|g1_seeds\.sh|run_policy_evaluation\.py'
if [ "$T" != now ]; then t=$(date -d "$T" +%s); [ $t -le $(date +%s) ] && t=$(date -d "tomorrow $T" +%s); echo "$(date '+%F %T') hẹn dừng lúc $(date -d @$t '+%F %T')"; while [ $(date +%s) -lt $t ]; do sleep 15; done; fi
roots() { pgrep -u "$(id -u)" -f "$PAT" | grep -vx $$; }
tree() { local p; for p in "$@"; do echo $p; tree $(pgrep -P $p); done; }
L=$(tree $(roots) | sort -un | grep -vx $$); echo "$(date '+%F %T') dừng:"; [ -n "$L" ] && ps -o pid,etime,args -p $(echo $L | tr ' ' ,) | cut -c1-130
[ -n "${DRY:-}" ] && exit 0
touch outputs/.stop_gpu; [ -d m3/outputs/formhoi_views ] && touch m3/outputs/formhoi_views/STOP
[ -n "$L" ] && kill $L 2>/dev/null; sleep 15; L=$( { for p in $L; do kill -0 $p 2>/dev/null && echo $p; done; tree $(roots); } | sort -un | grep -vx $$); [ -n "$L" ] && kill -9 $L 2>/dev/null; sleep 5
echo "$(date '+%F %T') còn lại: $(roots | wc -l) tiến trình | GPU trống $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"; echo STOP_DONE
