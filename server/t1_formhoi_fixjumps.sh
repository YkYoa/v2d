#!/usr/bin/env bash
# Thử bước sửa giật (track1_submit/fix_jumps.py) trên 14 đoạn có GT mà CARI4D chưa học: CD-O gốc / mặc định / nới lỏng / chỉ trung vị / chỉ mask.
# Chỉ dùng CPU để không giành VRAM với việc đang chạy. Chạy trên lab_3:   bash ~/v2d/server/t1_formhoi_fixjumps.sh
cd $HOME/v2d/m3 && . .venv/bin/activate; export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
printf '%s\n' 101 102 108 109 112 113 114 116 117 118 119 120 121 122 | xargs -P ${P:-6} -I{} sh -c 'python -W ignore track1_submit/fix_jumps_test.py {} 2>&1 | tail -1'
echo FIXTEST_END
