#!/usr/bin/env bash
# Track 1 pipeline (đường cơ bản: MoGe-2 + SAM2 + MediaPipe → fit MHR → vật từ depth) trên 1 episode FORM-HOI giả lập, rồi chấm CD-H/CD-O
# với pseudo-GT FORM-HOI. Chạy trên lab_3, thư mục ~/v2d/m3.
#   bash server/t1_formhoi_run.sh <episode> [moge|truek]
#   moge  = MoGe tự đoán tiêu cự (giống Track 1 đã nộp); truek = tiêu cự + tâm ảnh thật từ calib rig
set -euo pipefail
EP=$1; MODE=${2:-moge}; M3=$HOME/v2d/m3; cd $M3; . .venv/bin/activate
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 T1_DATA=$M3/data/formhoi_t1
GT=$T1_DATA/gt/episode_$(printf %06d $EP).json; RUN=outputs/formhoi/ep${EP}_$MODE; mkdir -p $RUN
if [ "$MODE" = truek ]; then export T1_TRUE_K=$(python -c "import json;print(','.join(map(str,json.load(open('$GT'))['K'])))"); fi
N=$(python -c "import cv2,sys;print(int(cv2.VideoCapture(sys.argv[1]).get(7)))" "$T1_DATA/videos/chunk-000/observation.images.exo_camera/episode_$(printf %06d $EP).mp4")
echo "$(date +%T) ep$EP $MODE: $N frame, K=${T1_TRUE_K:-MoGe}"
python demo_track1/run_perception.py --episode $EP --stride 1 --max-frames $N --moge $(ls $HF_HOME/hub/models--Ruicheng--moge-2-vitl-normal/snapshots/*/model.pt | head -1) --out $RUN
python track1_submit/fit_mhr_keypoints.py --run $RUN --model checkpoints/mhr/mhr_model.pt -o $RUN/mhr_fit.npz --w-z 20 --w-smooth 20000 --w-prior 0.05
python track1_submit/object_from_depth.py --run $RUN -o $RUN/object
python track1_submit/formhoi_eval.py --run $RUN --gt $GT --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit
cp $RUN/formhoi_eval.json $RUN/formhoi_eval_base.json   # baseline (MediaPipe-fit) — t1_formhoi_s3d.sh ghi đè formhoi_eval.json
echo "$(date +%T) T1_FORMHOI_DONE ep$EP $MODE"
