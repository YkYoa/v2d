#!/usr/bin/env bash
# Track 3 hàng loạt (chạy TRÊN SERVER): mỗi episode  ego_recon → retarget → (chờ GPU) train → eval → render.
#   nohup setsid bash t3_batch.sh 12 13 21 22 > outputs/phone_demo/t3_batch.log 2>&1 &
# Camera render = vị trí camera ego frame đầu, nhìn vào vật chính (lấy từ recon.npz).
W=/home/hoangpham/v2d; cd $W; NEED=${NEED:-7000}; PY=$W/m3/.venv/bin/python
wait_free() { local n=0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$NEED" ]; do sleep 30; n=$((n+1)); [ $n -ge 480 ] && return 1; done; return 0; }
while pgrep -u "$USER" -f "train_flash_sac.py" > /dev/null; do sleep 30; done
for E in "$@"; do
  S=t3ep$E; R=outputs/track3/ep$E; mkdir -p $R
  echo "$(date +%T) $S: dựng"
  $PY track3/ego_recon.py --episode $E --out $R > $R/recon.log 2>&1 || { echo "$(date +%T) $S: ego_recon LỖI"; tail -3 $R/recon.log; continue; }
  grep -E 'neo camera|camera VO|bệ đỡ' $R/recon.log | cut -c1-200
  CUDA_VISIBLE_DEVICES= $PY track3/viz_ego4.py --recon $R > /dev/null 2>&1 && /usr/bin/ffmpeg -loglevel error -y -i $R/viz4.mp4 -c:v libx264 -pix_fmt yuv420p $R/viz4_h264.mp4
  SEQ=$S RECON=$W/$R/recon.npz bash phone_demo.sh retarget > outputs/phone_demo/${S}_retarget.log 2>&1 || { echo "$(date +%T) $S: retarget LỖI"; continue; }
  read CP CT < <($PY -c "import numpy as np;r=np.load('$R/recon.npz');c=r['cam_t_wc'][0];o=r['obj_pos'][0];f=lambda v:'['+','.join(f'{x:.3f}' for x in v)+']';print(f(c),f(o))")
  wait_free || { echo "$(date +%T) $S: GPU không trống sau 4 giờ, bỏ"; continue; }
  echo "$(date +%T) $S: train (CAM_POS=$CP CAM_TGT=$CT)"
  SEQ=$S bash phone_demo.sh train > outputs/phone_demo/$S.log 2>&1 && SEQ=$S bash phone_demo.sh eval >> outputs/phone_demo/$S.log 2>&1 \
    && SEQ=$S CAM_POS=$CP CAM_TGT=$CT bash phone_demo.sh render >> outputs/phone_demo/$S.log 2>&1
  echo "$(date +%T) $S: xong rc=$? $(grep -oE '"evaluation/(chord_sr|mppe_cm)": [0-9.]+' outputs/phone_demo/$S.log | tr '\n' ' ')"
done
echo BATCH_DONE
