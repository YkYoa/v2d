#!/usr/bin/env bash
# Khởi chạy tiến trình GPU có KHOÁ CHUNG với agent A (source vào script khác):
#   gpu_run NEED_MIB cmd args…   → giữ flock outputs/.gpu_launch.lock trong lúc [chờ đủ VRAM → chạy → chờ 60 s cấp phát xong] rồi nhả;
#                                  sau đó đợi tiến trình xong, trả mã thoát của nó.
# Đủ VRAM = free ≥ NEED + max(0, RESERVE − VRAM datdang) [RESERVE=0 từ 19/11] + 1000 (chính sách t3_gate_policy.sh). Không đụng tiến trình người khác.
GPU_LOCK=/home/hoangpham/v2d/outputs/.gpu_launch.lock
gpu_run() {
  local need=$1; shift; local pid rc t=0
  exec 9>>"$GPU_LOCK"; flock 9
  # đọc lại chính sách ở MỖI lần kiểm (19/11: job chờ từ trước khi đổi RESERVE bị kẹt theo giá trị cũ)
  until . /home/hoangpham/v2d/t3_gate_policy.sh; [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$(JOB_NEED=$need _gate_need)" ]; do
    sleep 30; t=$((t + 30)); [ $((t % 600)) -eq 0 ] && echo "[gpu_run] chờ VRAM ${t}s (cần $(JOB_NEED=$need _gate_need) MiB)"
  done
  "$@" 9>&- & pid=$!
  sleep "${GPU_SETTLE:-60}"; flock -u 9; exec 9>&-
  wait $pid; rc=$?; return $rc
}
