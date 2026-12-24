#!/usr/bin/env bash
# Video bản cuối cũ (_v1: tỉ lệ thân/thân) | bản cuối mới (--ref depth), 4 episode song song (lab_3) → outputs/formhoi/ep<N>_ref.mp4
#   bash ~/v2d/server/t1_formhoi_video_v2.sh 107 109 110 112
cd $HOME/v2d/m3 && . .venv/bin/activate; export OMP_NUM_THREADS=5
one() { R=outputs/formhoi/ep${1}_moge; G=object.glb; [ -f $R/object_v1.glb ] && G=object_v1.glb
  python track1_submit/formhoi_video.py --run $R --gt data/formhoi_t1/gt/episode_$(printf %06d $1).json \
    --var "truoc:mhr_fit_s3d_sm9.npz:object_track_s3d_full_v1.npz:$G" --var "moi:mhr_fit_s3d_sm9.npz:object_track_s3d_full.npz" -o outputs/formhoi/ep${1}_ref.mp4 2>&1 | grep "→" || echo "FAIL video ep$1"; }
export -f one; printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one {}'; echo VIDEO_DONE
