#!/usr/bin/env bash
# Tái lập kết quả Track 1 tốt nhất trên FORM-HOI (22/12/2026): 16 clip, thân 8.4 cm / vật 22.7 cm. Chạy trên lab_3.
#   bash ~/v2d/server/t1_repro_best.sh            # cả 16 clip, tuần tự, ~11 phút/clip
#   bash ~/v2d/server/t1_repro_best.sh 112 113    # chỉ vài clip
#   OUT=outputs/formhoi_repro bash ~/v2d/server/t1_repro_best.sh 113    # ghi ra thư mục khác, không đè kết quả cũ
# Cần sẵn: data/form_hoi/seq (server/formhoi_fetch.sh), m3/.venv, sam3db/.venv, checkpoints/{mhr,sam3d_body}.
set -euo pipefail
V=$HOME/v2d; cd $V/m3; OUT=${OUT:-outputs/formhoi}; mkdir -p $OUT; PY=$V/m3/.venv/bin/python; export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1
EPS="${*:-$(seq -s' ' 100 115)}"; S=$(mktemp -d); trap 'rm -rf $S' EXIT
for f in run s3d; do sed "s#outputs/formhoi/#$OUT/#g" $V/server/t1_formhoi_$f.sh > $S/$f.sh; done

# 1) 16 clip FORM-HOI + camera → "episode Track 1" 100..115 (thứ tự quyết định số episode, đừng đổi)
if [ ! -f data/formhoi_t1/gt/episode_000115.json ]; then
  D=$V/data/form_hoi/seq; A=()
  while read -r n c; do A+=("$D/$n/$n:$c"); done <<'L'
2026-04-07_17-19-17_rainbow_hula_hoop_inside_ground_01 back
2026-05-29_09-48-40_toy_stroller_push_02 front
2026-05-14_16-25-10_yoga_block_pick_and_place_left_hand_05 left
2026-05-01_14-10-32_rainbow_hula_hoop_throw_04 right
2026-04-15_19-18-26_snack_box_place_throw_place_06 front
2026-06-02_14-57-56_beige_bin_pick_place_round_table_09 back
2026-04-30_16-06-58_contigo_coffee_mug_ground_table_07 front
2026-06-01_09-46-30_skateboard_push_around_table_07 left
2026-06-01_13-46-33_keyboard_box_slide_round_table_04 right
2026-05-21_15-15-58_toy_stroller_pick_up_left_hand_01 back
2026-04-07_17-31-25_rainbow_hula_hoop_jump_in_out_01 front
2026-04-30_17-11-00_rainbow_hula_hoop_desk_crawl_03 left
2026-05-14_16-12-58_yoga_block_push_up_05 right
2026-03-13_11-52-58_snack_box_desk_ground_02 back
2026-05-21_15-21-39_toy_stroller_pull_01 left
2026-05-21_16-47-24_snack_box right
L
  $PY track1_submit/formhoi_make_t1.py --root data/formhoi_t1 --start 100 "${A[@]}"
fi

for EP in $EPS; do
  R=$OUT/ep${EP}_moge
  # 2) độ sâu MoGe + mask SAM2 + khớp MediaPipe + vật từ độ sâu
  bash $S/run.sh $EP moge
  # 3) hai clip SAM2 nhận nhầm: dò lại mask rồi dựng lại vật
  if [ $EP = 105 ]; then
    $PY track1_submit/redetect_object.py --run $R --prompt "beige color square container." --max-area 0.03 --redo-person; rm -f $R/clouds.npz; bash $S/run.sh $EP moge
  elif [ $EP = 109 ]; then
    $PY track1_submit/redetect_object.py --run $R --prompt "toy stroller." --min-area 0.002 --max-area 0.06 --redo-person --multi 60; rm -f $R/clouds.npz
    $PY track1_submit/object_from_depth.py --run $R -o $R/object
  fi
  # 4) thân SAM 3D Body → làm mượt 9 frame → vật về thang của thân (--ref depth --guard 1.5) → chấm
  bash $S/s3d.sh $EP moge
done
# 5) bảng điểm
for EP in $EPS; do $PY -c "import json,sys;d=json.load(open(sys.argv[1]));print('REPRO ep$EP: thân %.1f cm, vật %.1f cm'%(d['CD_H_cm'],d['CD_O_cm']))" $OUT/ep${EP}_moge/formhoi_eval_final.json; done
echo REPRO_DONE
