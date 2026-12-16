#!/usr/bin/env bash
# sửa lật 180° của thìa (chọn liên tục trong {I, Rπ quanh trục chính} + loại bước nhảy > 50°), hậu xử lý lại CPU, đo thay đổi
cd /home/hoangpham/v2d; PY=m3/.venv/bin/python
for e in ${EPS:-3 5 6 15 16 32 33 35 36 37}; do
  D=outputs/track3/eval_ep$e; [ -s $D/recon_preflip.npz ] || cp $D/recon.npz $D/recon_preflip.npz
  CUDA_VISIBLE_DEVICES= $PY track3/ego_recon.py --episode $e --out $D --split evaluation > $D/recon.log 2>&1 || { echo "ep$e LỖI"; cp $D/recon_preflip.npz $D/recon.npz; continue; }
  $PY -c "
import numpy as np; from scipy.spatial.transform import Rotation as R
a=np.load('$D/recon_preflip.npz'); b=np.load('$D/recon.npz'); names=[str(x) for x in b['objects']]; k=names.index('wooden_spoon')
d=np.linalg.norm(a['obj_pos_all']-b['obj_pos_all'],axis=-1)
ra=R.from_quat(a['obj_wxyz_all'][:,k],scalar_first=True); rb=R.from_quat(b['obj_wxyz_all'][:,k],scalar_first=True)
dr=np.degrees((ra.inv()*rb).magnitude()); sb=np.degrees((rb[:-1].inv()*rb[1:]).magnitude()); sa=np.degrees((ra[:-1].inv()*ra[1:]).magnitude())
print('ep$e: vị trí vật thay đổi TB %.1f / max %.1f cm; hướng thìa thay đổi TB %.0f° / max %.0f°; bước xoay thìa max trước %.0f° → sau %.0f°' % (d.mean()*100, d.max()*100, dr.mean(), dr.max(), sa.max(), sb.max()))"
done
echo REPOST_SPOON_DONE
