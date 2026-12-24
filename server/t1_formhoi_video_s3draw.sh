#!/usr/bin/env bash
# Video của mình | CARI4D với mesh SAM 3D Objects cỡ gốc (cùng thân sm9), 3 episode song song (lab_3) → outputs/formhoi/ep<N>_s3draw.mp4
#   bash ~/v2d/server/t1_formhoi_video_s3draw.sh 105 107 113
cd $HOME/v2d/m3 && . .venv/bin/activate; export OMP_NUM_THREADS=5
one() { R=outputs/formhoi/ep${1}_moge
  python track1_submit/formhoi_video.py --run $R --gt data/formhoi_t1/gt/episode_$(printf %06d $1).json \
    --var "cua minh:mhr_fit_s3d_sm9.npz:object_track_s3d_full.npz:object.glb" --var "CARI4D+SAM3D:mhr_fit_s3d_sm9.npz:track_c4d_s3draw_obj.npz:object_c4d_s3draw.glb" -o outputs/formhoi/ep${1}_s3draw.mp4 2>&1 | tail -3; }
export -f one; printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'one {}'; echo VIDEO_DONE
