#!/usr/bin/env bash
# Đóng gói 30 đoạn thi (thân sm9 + vật CARI4D tìm lại mọi frame + sửa giật + chỉnh hướng, một cách cho mọi đoạn) và làm video so với v10. Chạy trên lab_3, KHÔNG nộp.
#   [COMMIT=<url commit chứa code này>] bash ~/v2d/server/t1_real_pack.sh       → outputs/track1_submission_${TAG}.parquet, outputs/t1real/video/ep<N>_v10_${TAG}.mp4
export TAG=${TAG:-v12}; set -uo pipefail; cd $HOME/v2d/m3 && . .venv/bin/activate; export OMP_NUM_THREADS=2; O=$PWD/outputs/t1real; mkdir -p $O/pack $O/video
C=${COMMIT:-https://github.com/YkYoa/v2d/commit/c3a14dc60ea79d1eddfd82f0bbaa86f42cbe1004}
seq 0 29 | xargs -P 8 -I{} sh -c 'python -W ignore track1_submit/fix_jumps.py --run outputs/t1real/ep{}_moge --track track_c4d_s3dreg_obj.npz --glb object_c4d_s3dreg.glb -o track_c4d_s3dreg_fix.npz | tail -1' | sort -V > $O/fix.log
seq 0 29 | xargs -P 8 -I{} sh -c 'CUDA_VISIBLE_DEVICES= python -W ignore track1_submit/fix_rot.py --run outputs/t1real/ep{}_moge --track track_c4d_s3dreg_fix.npz --glb object_c4d_s3dreg.glb -o track_c4d_s3dreg_rot.npz | tail -1' | sort -V > $O/rot.log
python - <<'P' || exit 1
import numpy as np, shutil
for e in range(30):
    r=f"outputs/t1real/ep{e}_moge/"; f=np.load(r+"mhr_fit_s3d_sm9.npz"); k=np.load(r+"track_c4d_s3dreg_rot.npz"); assert len(f["pose"])==len(k["object_rotation"]),e
    b=f"outputs/t1real/pack/episode_{e:06d}"; np.savez(b+".npz",pose=f["pose"],scales=f["scales"],shape=f["shape"],**{n:k[n] for n in k.files}); shutil.copy(r+"object_c4d_s3dreg.glb",b+"_object.glb")
P
(cd kit/v2d_submission_kit && python eval_reconstruction.py --episodes $O/pack --sample $HOME/v2d/m3/data/track_1_sample_submission.parquet --commit $C --out $HOME/v2d/m3/outputs/track1_submission_${TAG}.parquet) 2>&1 | tail -4
seq 0 29 | xargs -P ${P:-4} -I{} sh -c 'python -W ignore track1_submit/real_video.py --ep {} --track track_c4d_s3dreg_rot.npz --old outputs/track1_submission_v10.parquet -o outputs/t1real/video/ep{}_v10_${TAG}.mp4 2>&1 | tail -1' | tee $O/video.log
echo PACK_END
