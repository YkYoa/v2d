#!/usr/bin/env bash
# Chọn lại vật bằng quy tắc chung (track1_submit/select_object.py) rồi so mask với GT; chỉ ghi sam2_sel, không đụng kết quả cũ. Chạy trên lab_3.
#   bash ~/v2d/server/t1_formhoi_select.sh $(seq 100 122)       (P=4 đoạn song song; OUT=sam2_v2 ghi ra thư mục khác)
set -uo pipefail; cd $HOME/v2d/m3 && . .venv/bin/activate; export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OUT=${OUT:-sam2_sel}
one() { eval "$(python - $1 <<'P'
import json,sys,shlex
m={x["episode_index"]:x for x in map(json.loads,open("data/formhoi_t1/meta/episodes_metadata.jsonl"))}[int(sys.argv[1])]
print(f"PR={shlex.quote(m['object_prompt'])} NM={shlex.quote(m['object'])}")
P
)"; L=outputs/formhoi/${OUT}_ep$1.log; python -W ignore track1_submit/select_object.py --run outputs/formhoi/ep${1}_moge --prompt "$PR" --name "$NM" --out $OUT > $L 2>&1 || { echo "FAIL ep$1"; tail -3 $L; exit 0; }
  python -W ignore track1_submit/formhoi_mask_check.py --eps $1 --dirs sam2,sam2_sel,$OUT 2>&1 | tail -1; }
export -f one; printf '%s\n' "$@" | xargs -P ${P:-4} -I{} bash -c 'one {}'; echo SELECT_END
