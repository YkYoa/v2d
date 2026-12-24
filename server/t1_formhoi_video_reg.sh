#!/usr/bin/env bash
# Video của mình | CARI4D bám vật cũ | CARI4D tìm lại vật mọi frame (cùng thân, cùng mesh) → outputs/formhoi/ep<N>_reg.mp4
#   bash ~/v2d/server/t1_formhoi_video_reg.sh 113
cd $HOME/v2d/m3 && . .venv/bin/activate; export OMP_NUM_THREADS=5; F=mhr_fit_s3d_sm9.npz
one() { python -W ignore track1_submit/formhoi_video.py --run outputs/formhoi/ep${1}_moge --gt data/formhoi_t1/gt/episode_$(printf %06d $1).json \
    --var "cua minh:$F:object_track_s3d_full.npz:object.glb" --var "CARI4D cu:$F:track_c4d_s3draw_obj.npz:object_c4d_s3draw.glb" \
    --var "CARI4D tim lai:$F:track_c4d_s3dreg_obj.npz:object_c4d_s3dreg.glb" -o outputs/formhoi/ep${1}_reg.mp4 2>&1 | tail -1; }
export -f one; export F; printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'one {}'
