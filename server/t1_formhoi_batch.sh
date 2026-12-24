#!/usr/bin/env bash
# Chạy harness FORM-HOI Track 1 cho nhiều episode giả lập liên tiếp (1 GPU, tuần tự): baseline + bản cuối + video so sánh,
# rồi in bảng tổng hợp. Cảnh báo nếu SAM2 không có người (dấu hiệu gán nhầm người thành vật → cần redetect_object --redo-person).
# Chạy trên lab_3:  nohup bash ~/v2d/server/t1_formhoi_batch.sh 101 102 103 > ~/v2d/m3/outputs/formhoi/batch.log 2>&1 &
set -uo pipefail
S=$HOME/v2d/server
for EP in "$@"; do
  bash $S/t1_formhoi_run.sh $EP moge && bash $S/t1_formhoi_s3d.sh $EP moge && bash $S/t1_formhoi_video.sh $EP || echo "FAIL ep$EP"
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('WARN ep$EP: n_person_pts=0 (người bị gán nhầm?)') if d.get('n_person_pts',1)==0 else None" \
    $HOME/v2d/m3/outputs/formhoi/ep${EP}_moge/summary.json 2>/dev/null
done
cd $HOME/v2d/m3 && .venv/bin/python track1_submit/formhoi_summary.py
echo "BATCH_DONE"
