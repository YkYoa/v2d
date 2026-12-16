#!/usr/bin/env bash
# M3 v8 — ghép bài nộp: thân SAM 3D Body (làm mượt 9 frame) + vật FoundationPose/SAM 3D Objects cho episode bám tốt
# (IoU chiếu/mask trung vị ≥ IOU_MIN, tiêu chí NỘI BỘ, không dùng điểm Kaggle để chọn); episode khác giữ vật v6.
#   IOU_MIN=0.5 bash m3_v8_assemble.sh <tên>
set -euo pipefail
cd /home/hoangpham/v2d/m3; . .venv/bin/activate
N=${1:-v8}; IOU_MIN=${IOU_MIN:-0.5}; S=data/track_1_sample_submission.parquet
python track1_submit/fp_to_episode.py --src outputs/track1_episodes_v2fix -o outputs/track1_episodes_fp_$N > outputs/${N}_fp.log
cat outputs/${N}_fp.log
python track1_submit/variant_transport.py --all-frames --new outputs/var_s3dbody_sm9 --new-fit mhr_fit_s3d_sm9.npz --old outputs/track1_episodes_fp_$N --old-fit mhr_fit.npz --sample $S -o outputs/var_${N}_t > /dev/null
SEL=$(python -c "
import re
sel=[int(m.group(1)) for l in open('outputs/${N}_fp.log') for m in [re.match(r'ep +(\d+): vật FP.*trung vị ([0-9.]+)', l)] if m and float(m.group(2))>=$IOU_MIN]
print(','.join(map(str,sel)))")
echo "episode dùng vật FP (IoU ≥ $IOU_MIN): $SEL"
python track1_submit/swap_objects.py --base outputs/var_s3d_sm9 --objsrc outputs/var_${N}_t --episodes "$SEL" -o outputs/var_$N
(cd kit/v2d_submission_kit && python eval_reconstruction.py --episodes /home/hoangpham/v2d/m3/outputs/var_$N --sample /home/hoangpham/v2d/m3/$S \
  --commit https://github.com/YkYoa/v2d/commit/c3a14dc60ea79d1eddfd82f0bbaa86f42cbe1004 --out /home/hoangpham/v2d/m3/outputs/var_$N.parquet | tail -1)
