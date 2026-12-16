#!/usr/bin/env bash
# bỏ "giữ pose gần nhất" (bậc thang) ở chế độ không mocap: hậu xử lý lại 10 episode KHÔNG có thìa (CPU), đo thay đổi vị trí + hướng
cd /home/hoangpham/v2d; PY=m3/.venv/bin/python
for e in ${EPS:-1 8 10 14 19 20 25 28 30 38}; do
  D=outputs/track3/eval_ep$e; [ -s $D/recon_prehold.npz ] || cp $D/recon.npz $D/recon_prehold.npz
  CUDA_VISIBLE_DEVICES= $PY track3/ego_recon.py --episode $e --out $D --split evaluation > $D/recon.log 2>&1 || { echo "ep$e LỖI"; cp $D/recon_prehold.npz $D/recon.npz; continue; }
  $PY -c "
import numpy as np; from scipy.spatial.transform import Rotation as R
a=np.load('$D/recon_prehold.npz'); b=np.load('$D/recon.npz'); out=[]
for k,n in enumerate(b['objects']):
    d=np.linalg.norm(a['obj_pos_all'][:,k]-b['obj_pos_all'][:,k],axis=-1)*100
    dr=np.degrees((R.from_quat(a['obj_wxyz_all'][:,k],scalar_first=True).inv()*R.from_quat(b['obj_wxyz_all'][:,k],scalar_first=True)).magnitude())
    out.append(f'{n}: {d.mean():.1f}/{d.max():.1f} cm, {dr.mean():.0f}/{dr.max():.0f}°')
print('ep$e (TB/max):', '; '.join(out))"
  CUDA_VISIBLE_DEVICES= $PY track3/viz_ego4.py --recon $D > /dev/null 2>&1 && /usr/bin/ffmpeg -loglevel error -y -i $D/viz4.mp4 -c:v libx264 -pix_fmt yuv420p $D/viz4_h264.mp4
done
echo REPOST_OTHER_DONE
