#!/usr/bin/env bash
# M3 v9 — ghép: thân SAM 3D Body sm9 + vật v8a; episode có kết quả CARI4D chính thức thì lấy VẬT CARI4D chở sang thân sm9
# (Umeyama khớp CARI4D → khớp sm9), chỉ khi qua kiểm tra nội bộ (không dùng điểm Kaggle): khoảng cách vật ↔ thân trung vị
# ≤ ${MAXD:-0.3} m và không xa hơn bản cũ quá ${SLACK:-0.1} m (loại ca vòng mảnh bị đặt theo depth nền).
#   bash m3_v9_assemble.sh v9
set -euo pipefail
cd /home/hoangpham/v2d/m3; . .venv/bin/activate
N=${1:-v9}; S=data/track_1_sample_submission.parquet; BASE=${BASE:-outputs/var_v8a}
EPS=$(ls outputs/ep*/cari4d_out/ep*/cari4d_fit.npz 2>/dev/null | sed -E 's#.*/ep([0-9]+)/cari4d_fit.npz#\1#' | sort -u | sed 's/^0//' | paste -sd, -)
echo "episode có CARI4D: $EPS"
python track1_submit/cari4d_to_episode.py --base $BASE --episodes "$EPS" --mode object -o outputs/var_${N}_all > outputs/${N}_c4d.log
CUDA_VISIBLE_DEVICES= python track1_submit/diag_contact.py --dirs $BASE,outputs/var_${N}_all --episodes "$EPS" 2>/dev/null | tee outputs/${N}_contact.log
SEL=$(python -c "
import re
sel=[]
for l in open('outputs/${N}_contact.log'):
    m=re.match(r' *(\d+) \| ([0-9.]+) / .*\| ([0-9.]+) / ', l)
    if m and float(m.group(3)) <= ${MAXD:-0.3} and float(m.group(3)) <= float(m.group(2)) + ${SLACK:-0.1}: sel.append(m.group(1))
print(','.join(sel))")
echo "episode dùng vật CARI4D: $SEL"
python track1_submit/swap_objects.py --base $BASE --objsrc outputs/var_${N}_all --episodes "$SEL" -o outputs/var_$N
(cd kit/v2d_submission_kit && python eval_reconstruction.py --episodes /home/hoangpham/v2d/m3/outputs/var_$N --sample /home/hoangpham/v2d/m3/$S \
  --commit https://github.com/YkYoa/v2d/commit/c3a14dc60ea79d1eddfd82f0bbaa86f42cbe1004 --out /home/hoangpham/v2d/m3/outputs/var_$N.parquet | tail -1)
