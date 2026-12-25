#!/usr/bin/env bash
# Track 1 — chỉ phần THÂN cho nhiều góc nhìn FORM-HOI (học sửa khoảng cách): frame thưa 1/3 → MoGe + SAM2 + MediaPipe → SAM 3D Body → làm mượt → trích số liệu, xoá file nặng.
#   cd ~/v2d; nohup setsid bash server/t1_body_views.sh 2000 2226 > m3/outputs/formhoi_views/a.log 2>&1 < /dev/null &      (nhiều tiến trình cùng dải được: mỗi ep một khoá)
# Nhường GPU: chỉ bắt đầu clip khi trống ≥ NEED_MB (16000); đang chạy mà trống < MINF (10300) trong 20 s → tự dừng clip của mình, chờ rồi làm lại. STOP: touch m3/outputs/formhoi_views/STOP
# Bỏ qua ep đã có m3/outputs/t1_depth/ep<E>.npz.
set -uo pipefail
V=$(cd "$(dirname "$0")/.." && pwd); M3=$V/m3; cd $M3; O=outputs/formhoi_views; mkdir -p $O outputs/t1_depth; NEED=${NEED_MB:-16000}; MINF=${MINF:-10300}; export T1_DATA=$M3/data/formhoi_views HF_HUB_OFFLINE=1 ST=${STRIDE:-3} V M3 O; [ -d $HOME/hf_cache ] && export HF_HOME=$HOME/hf_cache
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
clip() { set -e; local E=$1 R=$O/ep$1_moge PY=$M3/.venv/bin/python W; mkdir -p $R; W=$(ls ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--Ruicheng--moge-2-vitl-normal/snapshots/*/model.pt | head -1)
  $PY demo_track1/run_perception.py --episode $E --stride $ST --max-frames 400 --moge $W --out $R; $PY track1_submit/prep_clouds.py --run $R
  MOMENTUM_ENABLED=0 PYTHONPATH=$V/video_to_data/reconstruction/modules/v2d_sam3d_body/lib $V/sam3db/.venv/bin/python track1_submit/sam3d_body_run.py --run $R --weights checkpoints/sam3d_body --mhr checkpoints/mhr/mhr_model.pt -o mhr_fit_s3d.npz
  $PY track1_submit/smooth_fit.py --run $R --fit mhr_fit_s3d.npz --smooth 3 -o mhr_fit_s3d_sm9.npz; $PY -W ignore ../server/t1_depth_extract.py $E; }
export -f clip
for E in $(seq $1 $2); do
  [ -f outputs/t1_depth/ep$E.npz ] && continue; mkdir $O/lock_$E 2>/dev/null || continue; L=$O/ep$E.log
  for t in 1 2 3 4 5 6 7 8; do
    [ -f $O/STOP ] && { rmdir $O/lock_$E; echo "$(date +%T) dung theo STOP"; exit 0; }
    until [ "$(free)" -ge $NEED ]; do sleep 30; done
    t0=$(date +%s); setsid nice -n 5 bash -c "clip $E" > $L 2>&1 < /dev/null & P=$!; n=0; y=""; pk=99999
    while sleep 10; kill -0 $P 2>/dev/null; do f=$(free); [ "$f" -lt $pk ] && pk=$f; [ "$f" -lt $MINF ] && n=$((n + 1)) || n=0; [ $n -ge 2 ] && { y=1; kill -- -$P 2>/dev/null; break; }; done
    wait $P 2>/dev/null; [ -n "$y" ] && { echo "$(date +%T) ep$E: trong $f MB < $MINF -> nhuong, cho lai"; sleep 60; continue; }; break
  done
  R=$O/ep${E}_moge; if [ -f outputs/t1_depth/ep$E.npz ]; then ok=xong; rm -rf $R/moge $R/frames/*.jpg $R/clouds.npz $R/*.ply $R/overlay $R/pointclouds; else ok="LỖI: $(grep -vE '^\s*$' $L | tail -1 | cut -c1-160)"; fi; rmdir $O/lock_$E
  echo "$(date +%T) ep$E $ok $(( $(date +%s) - t0 )) s, trong thap nhat $pk MB"
done
echo BODY_VIEWS_DONE
