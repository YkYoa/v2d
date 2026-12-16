#!/usr/bin/env bash
# Track 3 — dựng KHÔNG mocap cho các episode chấm (track_3/evaluation): ego_recon --split evaluation (vật từ roster.json)
# → outputs/track3/eval_epNN/recon.npz + viz4 (mọi vật). Episode có wooden_spoon chờ mesh tự dựng outputs/track3/meshes/wooden_spoon/.
#   nohup setsid bash t3_eval_recon.sh 1 8 10 > outputs/track3/eval_w1.log 2>&1 &
W=/home/hoangpham/v2d; cd $W; PY=$W/m3/.venv/bin/python
SPOON=$W/outputs/track3/meshes/wooden_spoon/wooden_spoon.ply
for E in "$@"; do
  D=outputs/track3/eval_ep$E; mkdir -p $D
  if $PY -c "import json,sys;sys.exit(0 if 'wooden_spoon' in json.load(open('data/track3_kaggle/roster.json'))['$E'] else 1)"; then
    $PY track3/ego_recon.py --episode $E --out $D --split evaluation --prep-only > $D/prep.log 2>&1
    n=0; until [ -s $SPOON ]; do sleep 30; n=$((n+1)); [ $n -ge 480 ] && break; done
    [ -s $SPOON ] || { echo "$(date +%T) ep$E: chưa có mesh wooden_spoon, bỏ"; continue; }
  fi
  echo "$(date +%T) ep$E: dựng"
  $PY track3/ego_recon.py --episode $E --out $D --split evaluation > $D/recon.log 2>&1 || { echo "  LỖI"; tail -3 $D/recon.log; continue; }
  grep -E "pose |vật chính|VO cảnh|CẢNH BÁO" $D/recon.log | cut -c1-220 | sed 's/^/  /'
  CUDA_VISIBLE_DEVICES= $PY track3/viz_ego4.py --recon $D > /dev/null 2>&1 && /usr/bin/ffmpeg -loglevel error -y -i $D/viz4.mp4 -c:v libx264 -pix_fmt yuv420p $D/viz4_h264.mp4
done
echo EVAL_RECON_DONE
