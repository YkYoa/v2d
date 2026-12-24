#!/usr/bin/env bash
# Vá mask small bằng SAM2.1 LARGE (small bỏ rơi mặt bàn ở ep27), cùng luật select_object.py + clean_mask.py; ghi sam2_L (thô), sam2_M (gốc small, chỉ lấy large chỗ small đột ngột rơi mảng, merge_mask.py) và sam2_v6 (đã làm sạch), không đụng mask cũ. Chạy trên lab_3, ~2 phút/đoạn, 2 GB VRAM/đoạn.
#   bash ~/v2d/server/t1_sam2_large.sh formhoi $(seq 100 122)     # có GT: in thêm lệch mask so với GT (sam2_v5 là bản small)
#   bash ~/v2d/server/t1_sam2_large.sh t1real $(seq 0 29)
set -uo pipefail; export O=$1; shift; cd $HOME/v2d/m3 && . .venv/bin/activate; export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 T1_DATA=$PWD/data/v2d_challenge/track_1
one() { E=$1; R=outputs/$O/ep${E}_moge; L=outputs/$O/sam2_L_ep$E.log; M=data/formhoi_t1/meta/episodes_metadata.jsonl; [ $O = t1real ] && M=$T1_DATA/meta/episodes_metadata.jsonl
  eval "$(python - $E $M <<'P'
import json,sys,shlex
m={x["episode_index"]:x for x in map(json.loads,open(sys.argv[2]))}[int(sys.argv[1])]; print(f"PR={shlex.quote(m['object_prompt'])} NM={shlex.quote(m['object'])}")
P
)"; [ -s $R/sam2_L/objects.json ] || python -W ignore track1_submit/select_object.py --run $R --prompt "$PR" --name "$NM" --sam2 facebook/sam2.1-hiera-large --out sam2_L > $L 2>&1 || { echo "FAIL ep$E"; tail -2 $L | cut -c1-300; return; }
  python track1_submit/merge_mask.py --run $R; python -W ignore track1_submit/clean_mask.py --run $R --src sam2_M --out sam2_v6 | tail -1
  [ $O = t1real ] || CUDA_VISIBLE_DEVICES= python -W ignore track1_submit/formhoi_mask_check.py --root outputs/$O --eps $E --dirs sam2_v4,sam2_v6 2>&1 | tail -1; }
export -f one; printf '%s\n' "$@" | xargs -P ${P:-6} -I{} bash -c 'one {}'; echo LARGE_END
