#!/usr/bin/env bash
# Track 3 — CHÍNH SÁCH khởi chạy bản train (t3_gate.sh đọc lại file này ở MỖI lần kiểm tra → sửa là có hiệu lực ngay).
#  - Chừa VRAM cho đồng đội datdang: free ≥ JOB_NEED + max(0, RESERVE − VRAM datdang đang dùng) + MARGIN   (MiB)
#  - Đường găng perception (agent A): chưa đủ 20 outputs/track3/eval_epNN/recon.npz → tối đa 1 bản train của $USER, đủ → 2.
#  - Không bao giờ đụng tiến trình của người khác.
#  - 19/11 user: "không cần giữ 9,5Gb cứ chạy đi" → RESERVE=0 (trước 9500), tối đa 3 bản train (trước 2); vẫn kiểm VRAM trống để tránh OOM.
JOB_NEED=7000; RESERVE=0; MARGIN=${GATE_MARGIN:-10500}; TEAMMATE=datdang   # lab_3 (5090 32 GB, 15/12 user "train thêm đi còn dư nhiều"): chừa 2 GB (server cũ: 6000 theo yêu cầu 11/12)
FP_SLOT=5000   # còn chờ perception 20 ep → bản train mới phải chừa thêm chỗ cho 1 job FoundationPose của agent A
_gate_teammate_mib() {
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    while IFS=', ' read -r p m; do [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$TEAMMATE" ] && echo "$m"; done |
    awk '{s += $1} END {print s + 0}'
}
_gate_need() { local u; u=$(_gate_teammate_mib); echo $(( JOB_NEED + (RESERVE > u ? RESERVE - u : 0) + MARGIN )); }
_gate_max() {
  local cap; cap=$(cat /home/hoangpham/v2d/outputs/.t3_max_train 2>/dev/null)   # trần chung đổi được khi đang chạy (vd echo 3 > outputs/.t3_max_train để chừa VRAM)
  [ -n "$cap" ] && { [ -n "${MAX_TRAIN:-}" ] && [ "$MAX_TRAIN" -lt "$cap" ] && cap=$MAX_TRAIN; echo "$cap"; return; }
  [ -n "${MAX_TRAIN:-}" ] && { echo "$MAX_TRAIN"; return; }
  local W=/home/hoangpham/v2d n
  n=$(for e in $($W/m3/.venv/bin/python -c "import json;print(' '.join(json.load(open('$W/data/track3_kaggle/roster.json'))))"); do
        [ -f $W/outputs/track3/eval_ep$e/recon.npz ] && echo x; done | wc -l)
  [ "$n" -ge 20 ] && echo 3 || echo 1   # user 19/11: tối đa 3 bản train (trước: 2)
}
_gate_ok_impl() {
  local free n
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  n=$(pgrep -u "$USER" -af "scripts/train_flash_sac.py|track3/retarget_multi.py" | grep -vc "experiment=g1_")      # bài G1 của phiên khác không tính vào trần; VRAM nó dùng đã nằm trong phép kiểm free
  local mx extra=0; mx=$(_gate_max); [ "$mx" -lt 2 ] && extra=$FP_SLOT
  [ "$free" -ge $(( $(_gate_need) + extra )) ] && [ "$n" -lt "$mx" ]
}
