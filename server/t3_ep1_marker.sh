#!/usr/bin/env bash
# dọn cờ .t3e1.running của bản ep1 chạy bằng code cũ (không tự dọn) khi quỹ đạo hoặc tiến trình của nó kết thúc
W=/home/hoangpham/v2d
while kill -0 2308554 2>/dev/null && [ ! -f $W/outputs/track3/submission/results/episode_000001.parquet ]; do sleep 60; done
rm -f $W/outputs/phone_demo/.t3e1.running; echo "$(date +%T) đã dọn cờ ep1"
