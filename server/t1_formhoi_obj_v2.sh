#!/usr/bin/env bash
# Vật dựng lại CÓ clouds.npz (depth ổn định theo nền + luật "depth vật lệch người > 0.7 m thì không tin") như Track 1 v2+,
# thêm/bớt --z-clamp 0.3 (v3: |z_vật − z_người| ≤ 0.3 m), rồi đưa về thang thân SAM 3D Body (full / pffull) và chấm.
# Harness gốc chạy object_from_depth TRƯỚC prep_clouds nên thiếu các luật này (thấy ở ep105: vật bay ra 6.8 m khi mất mask).
#   bash ~/v2d/server/t1_formhoi_obj_v2.sh 100 101 …   → outputs/formhoi/obj_v2.tsv (ep, vật, cách co giãn, CD-H, CD-O, tâm vật)
set -uo pipefail
cd $HOME/v2d/m3 && . .venv/bin/activate
for EP in "$@"; do
  R=outputs/formhoi/ep${EP}_moge; GT=data/formhoi_t1/gt/episode_$(printf %06d $EP).json
  [ -f $R/clouds.npz ] || python track1_submit/prep_clouds.py --run $R >/dev/null
  python track1_submit/object_from_depth.py --run $R -o $R/objc >/dev/null 2>&1
  python track1_submit/object_from_depth.py --run $R -o $R/objz --z-clamp 0.3 >/dev/null 2>&1
  for O in objc objz; do
    python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --track ${O}_track.npz --how full -o ${O}_full.npz >/dev/null
    python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --track ${O}_track.npz --how full --per-frame 31 -o ${O}_pffull.npz >/dev/null
    for V in none:${O}_track.npz full:${O}_full.npz pffull:${O}_pffull.npz; do
      python track1_submit/formhoi_eval.py --run $R --gt $GT --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit \
        --fit $R/mhr_fit_s3d_sm9.npz --track $R/${V#*:} --glb $R/$O.glb --stride 2 2>/dev/null | tail -1 | \
        python -c "import json,sys;d=json.load(sys.stdin);print('$EP\t$O\t${V%%:*}\t%.1f\t%.1f\t%.1f'%(d['CD_H_cm'],d['CD_O_cm'],d['obj_center_err_cm']['median']))"
    done
  done
  cp $R/formhoi_eval_final.json $R/formhoi_eval.json
done | tee -a outputs/formhoi/obj_v2.tsv
echo OBJV2_DONE
