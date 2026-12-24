#!/usr/bin/env bash
# Thử bước giữ hướng vật (track1_submit/fix_rot.py) trên 14 đoạn có GT mà CARI4D chưa học, chỉ CPU. Chạy trên lab_3:   bash ~/v2d/server/t1_formhoi_fixrot.sh
cd $HOME/v2d/m3 && . .venv/bin/activate; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
printf '%s\n' ${*:-101 102 108 109 112 113 114 116 117 118 119 120 121 122} | xargs -P ${P:-14} -I{} sh -c 'python -W ignore track1_submit/fix_rot_test.py {} 2>&1 | tail -1'
echo FIXROT_END
