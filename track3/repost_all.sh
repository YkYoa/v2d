#!/usr/bin/env bash
# sau khi làm lại thìa: hậu xử lý lại 20 episode chấm bằng tiêu chí hợp-mask-chỉ-đầu/cuối (CPU, pose FP đã có), đo thay đổi, rồi tạo flag cho agent B
cd /home/hoangpham/v2d; PY=m3/.venv/bin/python
until grep -q REDO_SPOON_DONE outputs/track3/redo_spoon.log 2>/dev/null; do sleep 30; done
for e in 1 3 5 6 8 10 14 15 16 19 20 25 28 30 32 33 35 36 37 38; do
  D=outputs/track3/eval_ep$e; cp $D/recon.npz $D/recon_prev.npz
  CUDA_VISIBLE_DEVICES= $PY track3/ego_recon.py --episode $e --out $D --split evaluation > $D/recon.log 2>&1 || { echo "ep$e LỖI"; cp $D/recon_prev.npz $D/recon.npz; continue; }
  $PY -c "
import numpy as np
a=np.load('$D/recon_prev.npz'); b=np.load('$D/recon.npz'); d=np.linalg.norm(a['obj_pos_all']-b['obj_pos_all'],axis=-1)
print('ep$e thay đổi vị trí vật: TB %.1f cm, max %.1f cm' % (d.mean()*100, d.max()*100), {str(n): round(float(d[:,k].mean()*100),1) for k,n in enumerate(b['objects'])})"
  CUDA_VISIBLE_DEVICES= $PY track3/viz_ego4.py --recon $D > /dev/null 2>&1 && /usr/bin/ffmpeg -loglevel error -y -i $D/viz4.mp4 -c:v libx264 -pix_fmt yuv420p $D/viz4_h264.mp4
done
ok=1; for e in 1 3 5 6 8 10 14 15 16 19 20 25 28 30 32 33 35 36 37 38; do [ -s outputs/track3/eval_ep$e/recon.npz ] || ok=0; done
[ $ok = 1 ] && touch outputs/track3/eval_spoon_final.flag && echo "FLAG_TOUCHED $(date +%T)"
echo REPOST_ALL_DONE
