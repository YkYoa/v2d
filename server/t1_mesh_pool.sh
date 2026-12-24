#!/usr/bin/env bash
# Gom mesh ứng viên (c4d_s3d + c4d_s3d_r*) của các đoạn CÙNG VẬT, chấm từng mesh trên từng đoạn bằng mesh_judge (không GT, chỉ CPU). Chọn mesh: mesh_pool.py. Chạy sau t1_mesh_multi.sh.
#   bash ~/v2d/server/t1_mesh_pool.sh formhoi 101 109 114 119 120 122     # một nhóm = một vật
#   bash ~/v2d/server/t1_mesh_pool.sh t1real 9 10 11                      → outputs/<gốc>/pool/<đoạn đầu>.log
set -uo pipefail; O=$1; shift; cd $HOME/v2d/m3 && . .venv/bin/activate; mkdir -p outputs/$O/pool; L=outputs/$O/pool/$1.log
dir() { [ $O = formhoi ] && [ -d outputs/formhoi_sel/ep$1_moge ] && echo formhoi_sel || echo $O; }
R=""; M=""; for E in "$@"; do Q=$(dir $E); R="$R outputs/$Q/ep${E}_moge"; M="$M $(ls outputs/$Q/c4d_s3d/ep$E/fp/mesh_fp.ply outputs/$Q/c4d_s3d_r?/ep$E/fp/mesh_fp.ply 2>/dev/null)"; done
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for r in $R; do for m in $M; do echo "$r $m"; done; done | xargs -P ${P:-16} -L1 sh -c 'python -W ignore track1_submit/mesh_judge.py --run $0 --mesh $1' > $L; sort -V -o $L $L; echo "POOL_END $1 $(wc -l < $L)"
