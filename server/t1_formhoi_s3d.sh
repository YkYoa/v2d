#!/usr/bin/env bash
# Thân SAM 3D Body (như Track 1 v7–v10) trên 1 run FORM-HOI đã có perception (từ t1_formhoi_run.sh), rồi làm mượt sm9 và chấm.
# Chạy trên lab_3:  bash server/t1_formhoi_s3d.sh <episode> [mode=moge]
set -euo pipefail
EP=$1; MODE=${2:-moge}; V=$HOME/v2d; M3=$V/m3; cd $M3
RUN=outputs/formhoi/ep${EP}_$MODE; GT=data/formhoi_t1/gt/episode_$(printf %06d $EP).json
[ -f $RUN/clouds.npz ] || $M3/.venv/bin/python track1_submit/prep_clouds.py --run $RUN   # depth ổn định theo nền + K (SAM 3D Body cần)
echo "$(date +%T) ep$EP SAM 3D Body"
MOMENTUM_ENABLED=0 PYTHONPATH=$V/video_to_data/reconstruction/modules/v2d_sam3d_body/lib \
  $V/sam3db/.venv/bin/python track1_submit/sam3d_body_run.py --run $RUN \
  --weights checkpoints/sam3d_body --mhr checkpoints/mhr/mhr_model.pt -o mhr_fit_s3d.npz
. .venv/bin/activate
python track1_submit/smooth_fit.py --run $RUN --fit mhr_fit_s3d.npz --smooth 9 -o mhr_fit_s3d_sm9.npz
for F in mhr_fit_s3d mhr_fit_s3d_sm9; do
  python track1_submit/formhoi_eval.py --run $RUN --gt $GT --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit \
    --fit $RUN/$F.npz --stride 2 --scan-align 0,30,60,120
  cp $RUN/formhoi_eval.json $RUN/formhoi_eval_$F.json
done
# vật (depth MoGe) về thang độ sâu của thân SAM3DB (--ref depth: tỉ lệ đo thẳng mặt trước thân / depth MoGe trên người) + chốt: lệch thân > 1.5 m thì kéo về z thân (vật bay khi mất mask), chấm lại → formhoi_eval_final.json (kết quả chính)
python track1_submit/obj_depth_rescale.py --run $RUN --new mhr_fit_s3d_sm9.npz --how full --ref depth --guard 1.5 -o object_track_s3d_full.npz
python track1_submit/formhoi_eval.py --run $RUN --gt $GT --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit \
  --fit $RUN/mhr_fit_s3d_sm9.npz --track $RUN/object_track_s3d_full.npz --stride 2 --scan-align 0,30,60,120
cp $RUN/formhoi_eval.json $RUN/formhoi_eval_final.json
echo "$(date +%T) T1_S3D_DONE ep$EP"
