#!/usr/bin/env bash
# Video so sánh baseline vs final cho các episode harness FORM-HOI (chạy trên lab_3, sau t1_formhoi_s3d.sh).
#   bash ~/v2d/server/t1_formhoi_video.sh 100 101 …   → ~/v2d/m3/outputs/formhoi/ep<N>_compare.mp4
set -uo pipefail
cd $HOME/v2d/m3 && . .venv/bin/activate
for EP in "$@"; do
  R=outputs/formhoi/ep${EP}_moge
  python track1_submit/formhoi_video.py --run $R --gt data/formhoi_t1/gt/episode_$(printf %06d $EP).json \
    --var "baseline:mhr_fit.npz:object_track.npz" --var "final:mhr_fit_s3d_sm9.npz:object_track_s3d_full.npz" \
    -o outputs/formhoi/ep${EP}_compare.mp4 2>&1 | grep "→" || echo "FAIL video ep$EP"
done
