#!/usr/bin/env bash
# Pool CARI4D 2 slot dùng chung GPU một cách lịch sự: trước mỗi episode, nếu user khác đang dùng > 8 GB VRAM thì giữ khoá
# flock outputs/.c4d_serial.lock (chỉ 1 episode của mình chạy một lúc); GPU rảnh thì 2 slot chạy song song.
# Mỗi episode khoá bằng mkdir outputs/epXX/.c4dlock; lỗi "rerun with --overwrite" → cất cari4d_out sang _stale rồi chạy lại 1 lần.
#   setsid -f bash c4d_pool.sh 4 5 8 ... > /dev/null 2>&1
cd /home/hoangpham/v2d/m3; Q="$*"; ME=$(whoami)
others() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d " " | while IFS=, read p m; do [ -n "$p" ] && [ "$(ps -o user= -p $p 2>/dev/null)" != "$ME" ] && echo $m; done | awk '{s+=$1} END{print s+0}'; }
run1() { local EP=$1 S=$2; local E2=$(printf %02d $EP)
  if [ "$(others)" -gt 8000 ]; then echo "$(date +%T) [$S] ep $EP: user khác $(others) MiB → chạy nối tiếp (khoá)"; flock outputs/.c4d_serial.lock env EPISODES="$EP" bash cari4d_run.sh
  else echo "$(date +%T) [$S] ep $EP: GPU rảnh → chạy song song"; EPISODES="$EP" bash cari4d_run.sh; fi; }
slot() { local S=$1
  for EP in $Q; do E2=$(printf %02d $EP)
    [ -s outputs/ep$E2/cari4d_out/ep$E2/cari4d_fit.npz ] && continue
    mkdir outputs/ep$E2/.c4dlock 2>/dev/null || continue
    run1 $EP $S
    if [ ! -s outputs/ep$E2/cari4d_out/ep$E2/cari4d_fit.npz ] && grep -q "rerun with --overwrite" outputs/ep$E2/cari4d_out/run_log.txt 2>/dev/null; then
      mv outputs/ep$E2/cari4d_out outputs/ep$E2/cari4d_out_stale$(date +%H%M); echo "$(date +%T) [$S] ep $EP: lệch chữ ký stage → chạy lại sạch"; run1 $EP $S; fi
    [ -s outputs/ep$E2/cari4d_out/ep$E2/cari4d_fit.npz ] && echo "$(date +%T) [$S] ep $EP: XONG" || echo "$(date +%T) [$S] ep $EP: LỖI"
    rmdir outputs/ep$E2/.c4dlock
  done; }
slot A > outputs/c4d_pool_A.log 2>&1 &
sleep 240
slot B > outputs/c4d_pool_B.log 2>&1
wait; echo "$(date +%T) POOL_DONE" >> outputs/c4d_pool_A.log
