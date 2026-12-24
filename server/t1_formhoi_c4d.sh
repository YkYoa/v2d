#!/usr/bin/env bash
# CARI4D chính thức trên harness FORM-HOI (lab_3, image build bằng cari4d_cu128_build.sh), rồi chấm CD-H/CD-O.
#   bash ~/v2d/server/t1_formhoi_c4d.sh <own|gt|s3d|s3draw|s3dreg> 107 109 …
#   s3d = mesh SAM 3D Objects (chạy t1_formhoi_sam3d_mesh.sh trước), dùng được khi nộp
#   s3draw = như s3d nhưng giữ kích thước gốc SAM 3D (không nhân tỉ lệ depth)
#   s3dreg = như s3draw nhưng FoundationPose đăng ký lại MỌI frame (chế độ có sẵn của NVIDIA, TẮT oracle GT); chép khâu 1–4 từ c4d_s3draw nên phải chạy s3draw trước
#   own = mesh 2.5D của mình × tỉ lệ --ref depth (công bằng); gt = mesh vật thật của FORM-HOI (cận trên, KHÔNG dùng được khi nộp)
# DIRECT=1: s3dreg chạy thẳng từ đầu, không cần s3draw; NOEVAL=1: không có GT nên không chấm (30 đoạn thi thật)
# → outputs/formhoi/c4d_<mesh>/ep<N>/…, điểm: ep<N>_moge/formhoi_eval_c4d_<mesh>_{both,obj}.json
set -uo pipefail
KIND=$1; shift; V=$HOME/v2d; cd $V/m3; REC=$V/video_to_data/reconstruction; HP=$V/v2dhost/.venv/bin/python; PY=$V/m3/.venv/bin/python
for EP in "$@"; do
  R=outputs/formhoi/ep${EP}_moge; W=outputs/formhoi/c4d_$KIND/ep$EP; GT=data/formhoi_t1/gt/episode_$(printf %06d $EP).json; SECONDS=0; IMG=v2d_cari4d:latest
  if [ $KIND = s3dreg ]; then IMG=v2d_cari4d:regevery; fi
  if [ $KIND = s3dreg ] && [ -z "${DIRECT:-}" ]; then S=outputs/formhoi/c4d_s3draw/ep$EP; [ -s $S/cari4d_out/ep$EP/inference/refined.pth ] || { echo "FAIL ep$EP chưa có s3draw"; continue; }
    [ -d $W ] || { mkdir -p $(dirname $W) && cp -a $S $W && rm -rf $W/cari4d_out/ep$EP/{foundationpose,inference,pipeline_report.json,cari4d_fit.npz,*.mp4,.stages/05*,.stages/06*,.stages/07*,.stages/08*}; }; fi
  mkdir -p $W/cari4d_out
  for x in frames sam2 moge clouds.npz; do ln -sfn ../../ep${EP}_moge/$x $W/$x; done
  N=$(ls $W/frames/*.jpg | wc -l); I=$PWD/$W/cari4d_in; O=$PWD/$W/cari4d_out
  if [ $KIND = gt ]; then MESH=$(python3 -c "import json;print(json.load(open('$GT'))['seq_dir'])")/object_mesh/output_aligned.glb; SC=1.0
  elif [ $KIND = s3d ]; then MESH=$W/fp/mesh_fp.ply; [ -s $MESH ] || { echo "FAIL ep$EP thiếu mesh SAM3D"; continue; }; SC=$($PY -c "import numpy as np;print(float(np.load('$R/object_track_s3d_full.npz')['object_scale']))")
  elif [ $KIND = s3draw ] || [ $KIND = s3dreg ]; then MESH=outputs/formhoi/c4d_s3d/ep$EP/fp/mesh_fp.ply; [ -s $MESH ] || { echo "FAIL ep$EP thiếu mesh SAM3D"; continue; }; SC=1.0
  else MESH=$R/object.glb; SC=$($PY -c "import numpy as np;print(float(np.load('$R/object_track_s3d_full.npz')['object_scale']))"); fi
  [ -s $I/masks.h5 ] || { $HP track1_submit/prep_fp_inputs.py --run $W && $PY track1_submit/cari4d_inputs.py --run $W --mesh $MESH --mesh-scale $SC &&
    (cd $REC && $HP -m v2d.cari4d.docker.run_pack_masks --video_path $I/ep$EP.0.color.mp4 --human_masks_path $I/masks/0 --object_masks_path $I/masks/1 --output_path $I/masks.h5); } > $W/prep.log 2>&1 || { echo "FAIL prep ep$EP $KIND"; tail -3 $W/prep.log; continue; }
  if [ $N -le 360 ]; then PO="--postopt_batch_size 0 --postopt_num_steps 300"; else PO="--postopt_batch_size 300 --postopt_num_steps $N"; fi
  # GPU dùng chung: chờ đủ VRAM trống (mặc định 20 GB, tối đa 3 giờ) rồi mới chạy
  n=0; while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt ${NEED_MB:-20000} ]; do sleep 20; n=$((n+1)); [ $n -ge 540 ] && break; done; [ $n -ge 540 ] && { echo "FAIL chờ VRAM ep$EP"; continue; }
  echo "$(date +%T) ep$EP $KIND: $N frame, mesh ×$SC"
  (while sleep 10; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done) > $W/vram_total.txt & SP=$!; trap "kill $SP 2>/dev/null" EXIT
  (cd $REC && env -u HF_TOKEN $HP -c 'import sys,runpy,v2d.cari4d.docker._config as c; c.IMAGE_NAME=sys.argv.pop(1); runpy.run_module("v2d.cari4d.docker.run_inference",run_name="__main__")' $IMG --video_path $I/ep$EP.0.color.mp4 --mask_h5_path $I/masks.h5 --object_mesh_path $I/object.glb \
    --weights_path $V/weights/cari4d --output_dir $O --skip_weight_download --expected_frames $N --moge_batch_size 2 --sam3d_chunk_size 4 --sam3d_refit_batch_size 128 \
    --depth_alignment_render_batch_size 2 --coconet_render_batch_size 8 --coconet_crop_workers 2 --depth_alignment_encoding_workers 4 --render_batch_size 2 $PO) > $W/run.log 2>&1; rc=$?; kill $SP; [ $rc = 0 ] || { echo "FAIL run ep$EP $KIND (${SECONDS}s)"; tail -5 $W/run.log | cut -c1-300; continue; }
  docker run --rm --gpus all --entrypoint python --user "$(id -u):$(id -g)" -e HOME=/tmp -v $O:/d -v $V/weights:/w -v $PWD/cari4d_scripts:/s -w /workspace/v2d_cari4d/lib/cari4d v2d_cari4d \
    /s/cari4d_export.py --seq /d/ep$EP --assets /w/cari4d/sam3d_body -o /d/ep$EP/cari4d_fit.npz > $W/export.log 2>&1 || { echo "FAIL export ep$EP $KIND"; tail -3 $W/export.log; continue; }
  $PY track1_submit/formhoi_c4d_export.py --fit $O/ep$EP/cari4d_fit.npz --run $R --tag $KIND 2>/dev/null
  [ -n "${NOEVAL:-}" ] || for M in both obj; do F=mhr_fit_s3d_sm9.npz; [ $M = both ] && F=mhr_fit_c4d_$KIND.npz
    $PY track1_submit/formhoi_eval.py --run $R --gt $GT --model checkpoints/mhr/mhr_model.pt --kit kit/v2d_submission_kit --fit $R/$F --track $R/track_c4d_${KIND}_$M.npz --glb $R/object_c4d_$KIND.glb --stride 2 >/dev/null 2>&1 &&
    cp $R/formhoi_eval.json $R/formhoi_eval_c4d_${KIND}_$M.json &&
    $PY -c "import json;d=json.load(open('$R/formhoi_eval.json'));f=json.load(open('$R/formhoi_eval_final.json'));print('SCORE ep$EP $KIND $M: CD-H %.1f CD-O %.1f | của mình %.1f / %.1f'%(d['CD_H_cm'],d['CD_O_cm'],f['CD_H_cm'],f['CD_O_cm']))" || echo "FAIL eval ep$EP $KIND $M"
  done; [ -n "${NOEVAL:-}" ] || cp $R/formhoi_eval_final.json $R/formhoi_eval.json
  echo "$(date +%T) C4D ep$EP $KIND xong ${SECONDS}s, VRAM tổng đỉnh (cả người khác) $(sort -n $W/vram_total.txt | tail -1) MiB"
done; echo C4D_DONE_$KIND
