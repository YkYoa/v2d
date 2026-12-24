#!/usr/bin/env bash
# So các cách đưa vật (depth MoGe) về thang độ sâu thân SAM 3D Body, trên nhiều episode harness FORM-HOI (lab_3).
#   none = giữ nguyên; full/trans = 1 tỉ lệ cả clip (cả scale / chỉ vị trí); pf*_W31 = tỉ lệ từng frame (lọc trung vị 31)
#   bash ~/v2d/server/t1_formhoi_ablate_obj.sh 100 101 …   → in "ep variant CD-H CD-O tâm_vật" và ghi outputs/formhoi/ablate_obj.tsv
set -uo pipefail
cd $HOME/v2d/m3 && . .venv/bin/activate
for EP in "$@"; do
  R=outputs/formhoi/ep${EP}_moge; GT=data/formhoi_t1/gt/episode_$(printf %06d $EP).json
  python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --how full -o abl_full.npz >/dev/null
  python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --how trans -o abl_trans.npz >/dev/null
  python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --how full --per-frame 31 -o abl_pffull.npz >/dev/null
  python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --how trans --per-frame 31 -o abl_pftrans.npz >/dev/null
  for V in none:object_track.npz full:abl_full.npz trans:abl_trans.npz pffull:abl_pffull.npz pftrans:abl_pftrans.npz; do
    python track1_submit/formhoi_eval.py --run $R --gt $GT --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit \
      --fit $R/mhr_fit_s3d_sm9.npz --track $R/${V#*:} --stride 2 2>/dev/null | tail -1 | \
      python -c "import json,sys;d=json.load(sys.stdin);print('$EP\t${V%%:*}\t%.1f\t%.1f\t%.1f'%(d['CD_H_cm'],d['CD_O_cm'],d['obj_center_err_cm']['median']))"
  done
  cp $R/formhoi_eval_final.json $R/formhoi_eval.json   # bộ chấm ghi đè formhoi_eval.json → trả lại bản cuối
done | tee -a outputs/formhoi/ablate_obj.tsv
