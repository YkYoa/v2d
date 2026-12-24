#!/usr/bin/env bash
# Chạy lại cả quy trình bằng mask của khâu chọn vật mới (sam2_sel), ghi vào outputs/formhoi_sel, kết quả cũ giữ nguyên. Chạy trên lab_3.
# Cần chạy t1_formhoi_select.sh trước. Tự bỏ qua phần đã xong. C4D=0: chỉ cách của mình, không chạy CARI4D.
#   nohup setsid bash ~/v2d/server/t1_formhoi_selrun.sh 116 119 122 > ~/v2d/m3/outputs/formhoi_sel.log 2>&1 < /dev/null &
set -uo pipefail
V=$HOME/v2d; cd $V/m3; export V O=outputs/formhoi_sel; mkdir -p $O; S=$(mktemp -d); export S; trap 'rm -rf $S' EXIT
for f in run s3d sam3d_mesh c4d video_reg; do sed "s#outputs/formhoi/#$O/#g" $V/server/t1_formhoi_$f.sh > $S/$f.sh; done
one() { E=$1; B=$PWD/outputs/formhoi/ep${E}_moge; R=$O/ep${E}_moge; [ -s $R/formhoi_eval_final.json ] && exit 0
  [ -d $B/sam2_sel ] || { echo "FAIL ep$E thiếu sam2_sel"; exit 0; }
  mkdir -p $R; for x in frames moge mediapipe; do ln -sfn $B/$x $R/$x; done; [ -d $R/sam2 ] || cp -r $B/sam2_sel $R/sam2
  { bash $S/run.sh $E moge && bash $S/s3d.sh $E moge; } > $O/ep$E.log 2>&1 || { echo "FAIL ep$E bước 1"; tail -3 $O/ep$E.log | cut -c1-300; exit 0; }
  .venv/bin/python -c "import json;f=lambda r:json.load(open(r+'/formhoi_eval_final.json'));a,b=f('$B'),f('$R');print('SEL ep$E cua minh: thân %.1f → %.1f, vật %.1f → %.1f'%(a['CD_H_cm'],b['CD_H_cm'],a['CD_O_cm'],b['CD_O_cm']))"; }
c4d() { E=$1; export NEED_MB=12000; [ -s $O/ep${E}_moge/formhoi_eval_final.json ] || exit 0
  exec 9>$O/lock; flock 9; sleep 90 9>&-; flock -u 9; exec 9>&-
  for K in s3draw s3dreg; do for t in 1 2; do [ -s $O/ep${E}_moge/formhoi_eval_c4d_${K}_obj.json ] && break; bash $S/c4d.sh $K $E; done; done; }
export -f one c4d
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one {}'
if [ "${C4D:-1}" = 1 ]; then
  for E in "$@"; do [ -s $O/c4d_s3d/ep$E/fp/mesh_fp.ply ] || bash $S/sam3d_mesh.sh $E; done
  printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'c4d {}'; bash $S/video_reg.sh "$@"
fi; echo SELRUN_END
