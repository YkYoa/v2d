#!/usr/bin/env bash
# So cách đưa vật về thang thân SAM 3D Body (lab_3), 4 episode song song, mỗi biến thể có/không --guard 1.5:
#   full = tỉ lệ z thân mới/thân MediaPipe-fit (cách cũ); dep = đo thẳng với depth MoGe trên người (--ref depth); pf* = theo từng frame W31
#   bash ~/v2d/server/t1_formhoi_ablate_guard.sh 100 101 …  → "ep variant CD-H CD-O tâm_vật số_frame_bị_chốt tỉ_lệ", ghi outputs/formhoi/ablate_guard.tsv
set -uo pipefail
cd $HOME/v2d/m3 && . .venv/bin/activate
export OUT=outputs/formhoi/ablate_guard.tsv OMP_NUM_THREADS=4; : > $OUT
one() {
  EP=$1; R=outputs/formhoi/ep${EP}_moge; GT=data/formhoi_t1/gt/episode_$(printf %06d $EP).json
  for V in "full:" "full_g:--guard 1.5" "pffull_g:--per-frame 31 --guard 1.5" "dep:--ref depth" "dep_g:--ref depth --guard 1.5" "pfdep_g:--ref depth --per-frame 31 --guard 1.5"; do
    L=$(python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --how full ${V#*:} -o abl_${V%%:*}.npz 2>/dev/null | tail -1)
    J=$(python track1_submit/formhoi_eval.py --run $R --gt $GT --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit \
      --fit $R/mhr_fit_s3d_sm9.npz --track $R/abl_${V%%:*}.npz --stride 4 2>/dev/null | tail -1)
    python -c "import json,sys,re;d=json.loads(sys.argv[1]);l=sys.argv[2];print('$EP\t${V%%:*}\t%.1f\t%.1f\t%.1f\t%s\t%s'%(d['CD_H_cm'],d['CD_O_cm'],d['obj_center_err_cm']['median'],re.search(r'guard (\d+)',l)[1],re.search(r'ratio ([\d.]+)',l)[1]))" "$J" "$L" >> $OUT || echo "FAIL ep$EP ${V%%:*}" >> $OUT
  done
  cp $R/formhoi_eval_final.json $R/formhoi_eval.json   # trả lại bản cuối
}
export -f one
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one {}'
echo ABL_DONE
