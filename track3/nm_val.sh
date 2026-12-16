#!/usr/bin/env bash
# kiểm chứng chế độ không mocap trên episode public (dùng lại frames/depth/sam2/hands/fp của epNN), rồi chấm bằng hàm kit
cd /home/hoangpham/v2d; PY=m3/.venv/bin/python
for E in "$@"; do
  S=outputs/track3/ep$E; D=outputs/track3/nm_ep$E; mkdir -p $D
  for x in frames depth sam2 hands2d.npz fp; do [ -e $D/$x ] || ln -s $(realpath $S/$x) $D/$x; done
  $PY track3/ego_recon.py --episode $E --out $D --no-mocap ${EXTRA:-} > $D/recon.log 2>&1 || { echo "ep$E LỖI"; tail -3 $D/recon.log; continue; }
  grep -E "pose |vật chính|camera \+ pose" $D/recon.log | cut -c1-200
  $PY track3/t3_score.py --episode $E --recon $D 2>&1 | grep "^ep"
done
echo NMVAL_DONE
