#!/usr/bin/env bash
# Chấm lại bản cuối khi chỉ đổi bước vật (không chạy lại SAM 3D Body), 4 episode song song (lab_3). Bản cuối đầu tiên giữ ở *_v1.
#   bash ~/v2d/server/t1_formhoi_refinal.sh 100 101 …   → formhoi_eval_final.json + outputs/formhoi/summary.md
set -uo pipefail
cd $HOME/v2d/m3 && . .venv/bin/activate; export OMP_NUM_THREADS=4
one() {
  R=outputs/formhoi/ep${1}_moge
  [ -f $R/formhoi_eval_final_v1.json ] || { cp $R/formhoi_eval_final.json $R/formhoi_eval_final_v1.json; cp $R/object_track_s3d_full.npz $R/object_track_s3d_full_v1.npz; }
  python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --how full --ref depth --guard 1.5 -o object_track_s3d_full.npz 2>/dev/null | tail -1 &&
  python track1_submit/formhoi_eval.py --run $R --gt data/formhoi_t1/gt/episode_$(printf %06d $1).json --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit \
    --fit $R/mhr_fit_s3d_sm9.npz --track $R/object_track_s3d_full.npz --stride 2 --scan-align 0,30,60,120 >/dev/null 2>&1 &&
  cp $R/formhoi_eval.json $R/formhoi_eval_final.json || echo "FAIL ep$1"
}
export -f one; printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one {}'
python track1_submit/formhoi_summary.py; echo REFINAL_DONE
