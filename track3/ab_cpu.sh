#!/usr/bin/env bash
# A/B từng yếu tố (CPU, cùng pose FP): VO keyframe/chain × tiêu chí hợp mask; chấm bằng hàm kit
cd /home/hoangpham/v2d; PY=m3/.venv/bin/python; E=$1
for V in "kf_union:" "chain_union:--vo chain" "kf_nounion:--no-union" "chain_nounion:--vo chain --no-union"; do
  N=${V%%:*}; F=${V#*:}; D=outputs/track3/ab_ep${E}_$N; mkdir -p $D
  for x in frames depth sam2 hands2d.npz fp; do [ -e $D/$x ] || ln -s $(realpath outputs/track3/ep$E/$x) $D/$x; done
  CUDA_VISIBLE_DEVICES= $PY track3/ego_recon.py --episode $E --out $D --no-mocap $F > $D/recon.log 2>&1 || { echo "$N LỖI"; continue; }
  echo "$N $($PY track3/t3_score.py --episode $E --recon $D 2>&1 | grep '^ep' | cut -d: -f2- | cut -c1-260)"
done
echo AB_CPU_DONE
