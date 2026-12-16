#!/usr/bin/env bash
# Track 3 — cổng khởi chạy bản train (source vào script khác). Chính sách nằm ở t3_gate_policy.sh, đọc lại ở mỗi lần kiểm tra.
gate_ok() { . /home/hoangpham/v2d/t3_gate_policy.sh && _gate_ok_impl; }
gate_wait() {   # chờ tối đa $1 giây (mặc định 12 h); 0 = được chạy
  local lim=${1:-43200} t=0
  until gate_ok; do sleep 60; t=$((t + 60)); [ $t -ge $lim ] && return 1; done
  return 0
}
