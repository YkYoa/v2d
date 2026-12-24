#!/usr/bin/env bash
# Thay mesh HỎNG NẶNG (luật trong mesh_pool.py) bằng mesh tốt nhất của nhóm cùng vật, dời kết quả CARI4D cũ vào ep<N>_moge/old_mesh_<giờ> (không xoá). Chạy sau t1_mesh_pool.sh t1real.
#   bash ~/v2d/server/t1_mesh_swap.sh 0 3 6 … 27   (đoạn đầu mỗi nhóm) → in "SWAP: <các đoạn cần chạy lại>"; rồi: bash ~/v2d/server/t1_real_run.sh <các đoạn đó>
set -euo pipefail; cd $HOME/v2d/m3 && . .venv/bin/activate; O=outputs/t1real; L=""
for g in "$@"; do T=$(python track1_submit/mesh_pool.py $O/pool/$g.log); P=$(echo "$T" | awk '/^chọn/{print $2}')
  for E in $(echo "$T" | grep -oP '→ thay ep\K\d+' || true); do D=$O/c4d_s3d/ep$E/fp; [ -e $D/mesh_fp_own.ply ] && { echo "ep$E đã đổi rồi, bỏ qua"; continue; }
    [ -s $P ] || { echo "FAIL thiếu $P"; exit 1; }; B=$O/ep${E}_moge/old_mesh_$(date +%s); mkdir -p $B
    [ ! -e $O/c4d_s3dreg/ep$E ] || mv $O/c4d_s3dreg/ep$E $B/c4d_s3dreg; for x in $O/ep${E}_moge/*c4d_s3dreg*; do [ ! -e $x ] || mv $x $B/; done; cp $D/mesh_fp.ply $D/mesh_fp_own.ply; cp $P $D/mesh_fp.ply; echo "ep$E ← $P"; L="$L $E"; done; done
echo "SWAP:$L"
