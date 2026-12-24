#!/usr/bin/env bash
# Kiểm chứng "CARI4D tìm lại vật mọi frame" (s3dreg) trên 7 seq mới 116–122: CARI4D chưa train, mình chưa từng chạy. Chạy trên lab_3.
# Chốt TRƯỚC khi chạy (23/12): seq xếp theo tên, camera xoay vòng front/back/left/right, không sửa mask bằng tay, báo đủ cả 7.
#   nohup setsid bash ~/v2d/server/t1_formhoi_fresh7.sh > ~/v2d/m3/outputs/formhoi/fresh7.log 2>&1 < /dev/null &
set -uo pipefail
V=$HOME/v2d; S=$V/server; cd $V/m3; PY=.venv/bin/python; O=outputs/formhoi; export S O V; EPS=$(seq 116 122)
say() { echo "$(date +%T) $*"; }; export -f say
if [ ! -f data/formhoi_t1/gt/episode_000122.json ]; then
  # make_t1 ghi đè meta nên truyền lại đủ 16 seq cũ (đọc từ gt) + 7 seq mới
  A=($($PY -c "import json;[print(d['seq_dir']+':'+d['camera']) for d in (json.load(open(f'data/formhoi_t1/gt/episode_{e:06d}.json')) for e in range(100,116))]"))
  while read -r n c; do A+=("$V/data/form_hoi/seq/$n/$n:$c"); done <<'L'
2026-04-29_11-33-01_yoga_block_push_left_foot_01 front
2026-05-14_16-23-19_yoga_block_low_lunge_with_block_05 back
2026-05-20_13-59-15_rainbow_hula_hoop_inside_through_06 left
2026-05-29_09-15-19_toy_stroller_touch_02 right
2026-06-01_16-18-13_toy_stroller_push_03 front
2026-06-05_11-17-00_yoga_block_push_left_foot_10 back
2026-06-09_14-31-50_toy_stroller_touch_07 left
L
  [ ${#A[@]} = 23 ] || { echo "FAIL danh sách ${#A[@]} seq, cần 23"; exit 1; }
  $PY track1_submit/formhoi_make_t1.py --root data/formhoi_t1 --start 100 "${A[@]}" || { echo "FAIL make_t1"; exit 1; }
fi
one() { E=$1; R=$O/ep${E}_moge; [ -s $R/formhoi_eval_final.json ] && exit 0; L=$O/fresh7_ep$E.log
  { bash $S/t1_formhoi_run.sh $E moge && bash $S/t1_formhoi_s3d.sh $E moge; } > $L 2>&1 || { say "FAIL cách của mình ep$E"; tail -3 $L | cut -c1-300; exit 0; }
  .venv/bin/python -c "import json;d=json.load(open('$R/formhoi_eval_final.json'));n=json.load(open('$R/summary.json')).get('n_person_pts',1);print('SCORE ep$E cua minh: CD-H %.1f CD-O %.1f%s'%(d['CD_H_cm'],d['CD_O_cm'],' WARN không thấy người' if n==0 else ''))"; say "ep$E bước 1 xong"; }
c4d() { E=$1; R=$O/ep${E}_moge; export NEED_MB=12000
  [ -s $R/formhoi_eval_final.json ] || { say "FAIL ep$E bỏ qua CARI4D (thiếu bước 1)"; exit 0; }
  # mỗi lượt cách nhau 90 s để lượt trước kịp chiếm VRAM rồi mới đo chỗ trống
  exec 9>$O/fresh7.lock; flock 9; sleep 90 9>&- ; flock -u 9; exec 9>&-
  for K in s3draw s3dreg; do for t in 1 2; do [ -s $R/formhoi_eval_c4d_${K}_obj.json ] && break; bash $S/t1_formhoi_c4d.sh $K $E; done; done; }
export -f one c4d
say "bước 1: thân + vật của mình, 2 đoạn song song"; printf '%s\n' $EPS | xargs -P 2 -I{} bash -c 'one {}'
say "bước 2: mesh SAM 3D Objects"; for E in $EPS; do [ -s $O/c4d_s3d/ep$E/fp/mesh_fp.ply ] || bash $S/t1_formhoi_sam3d_mesh.sh $E; done
say "bước 3: CARI4D cũ rồi tìm lại vật, 3 đoạn song song"; printf '%s\n' $EPS | xargs -P 3 -I{} bash -c 'c4d {}'
say "bước 4: video"; bash $S/t1_formhoi_video_reg.sh $EPS
echo FRESH7_END
