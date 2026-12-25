#!/usr/bin/env bash
# Track 3 — chạy lại FoundationPose CÓ bắt lại vật khi mất bám (IoU mask < THR → đăng ký lại), rồi dựng lại recon. Không đụng thư mục cũ.
#   nohup setsid bash ~/v2d/server/t3_fp_rereg.sh public 31 21 > ~/v2d/outputs/track3/fp_rereg_pub.log 2>&1 < /dev/null &   → outputs/track3/rr_ep31 (đo với mocap)
#   nohup setsid bash ~/v2d/server/t3_fp_rereg.sh eval 8 19 30 > … &                                                      → outputs/track3/rr_eval_ep8
# THR=0 = không bao giờ bắt lại (đối chứng cùng image), khi đó đặt PRE=rb.
# Nhường GPU (team cần ≥ 10 GB trống, 25/12): chỉ bắt đầu khi trống ≥ 5000 + GPU_RESERVE_MB + 1000 MB (FP đỉnh ~6.4 GB); đang chạy mà trống < MINF trong 30 s → tự dừng ĐÚNG container của mình rồi chờ lại.
W=/home/hoangpham/v2d; cd $W; PY=$W/m3/.venv/bin/python; MODE=$1; shift; THR=${THR:-0.5}; PRE=${PRE:-rr}; MINF=${MINF:-10300}
export FP_IMAGE=${FP_IMAGE:-v2d_cari4d:cu128base} GPU_RESERVE_MB=${GPU_RESERVE_MB:-14000}
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
guard() { local n=0 c; while sleep 15 && kill -0 $1 2>/dev/null; do
    if [ "$(free)" -lt $MINF ]; then n=$((n + 1)); else n=0; fi; [ $n -ge 2 ] || continue; n=0
    for c in $(docker ps -q); do docker inspect $c --format '{{range .Mounts}}{{.Source}} {{end}}' 2>/dev/null | grep -q "$W/outputs/track3/${PRE}_" && { echo "$(date +%T) trống $(free) MB < $MINF → dừng container của mình $c, chờ lại"; docker stop -t 5 $c > /dev/null; }; done
  done; }
guard $$ & G=$!; trap "kill $G 2>/dev/null" EXIT
full() { local o n p; n=$(ls $1/depth/ | wc -l); for o in $1/fp/*/; do p=$(ls $o/poses 2>/dev/null | grep -c json); [ "$p" -ge "$n" ] || return 1; done; }      # đủ pose cho mọi vật (dừng giữa chừng thì ego_recon có thể dùng nhầm phần thiếu)
for E in "$@"; do
  if [ $MODE = public ]; then S=outputs/track3/ep$E; D=outputs/track3/${PRE}_ep$E; X="--no-mocap"; else S=outputs/track3/eval_ep$E; D=outputs/track3/${PRE}_eval_ep$E; X="--split evaluation"; fi
  mkdir -p $D; for f in depth frames hands2d.npz sam2; do ln -sfn $W/$S/$f $D/$f; done
  if [ ! -d $D/fp ]; then cp -al $S/fp $D/fp && rm -rf $D/fp/*/poses $D/fp/*/fp_log.txt; fi      # liên kết cứng đầu vào, bỏ pose cũ (chỉ gỡ tên trong thư mục mới)
  ok=""; for t in $(seq 1 12); do $PY track3/ego_recon.py --episode $E --out $D $X --rereg $THR > $D/recon.log 2>&1 && full $D && { ok=1; break; }; tail -n 1 $D/recon.log; done
  [ -n "$ok" ] && touch $D/DU_POSE || { rm -f $D/DU_POSE; echo "$(date +%T) $D: CHƯA ĐỦ pose → không dùng"; }
  echo "$(date +%T) $D: $(cat $D/fp/*/fp_log.txt | grep -c 'Re-registered') lần bắt lại"; grep -E "pose |FoundationPose|vật chính" $D/recon.log | cut -c1-230 | sed 's/^/  /'
done
echo FP_REREG_DONE
