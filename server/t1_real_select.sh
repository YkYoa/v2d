#!/usr/bin/env bash
# Khâu chọn vật cho 30 đoạn thi thật (không có GT, chỉ xem ảnh). Tự chạy MoGe/SAM2 ban đầu nếu chưa có. → outputs/t1real/ep<N>_moge/$OUT. Chạy trên lab_3.
#   P=5 OUT=sam2_v2 bash ~/v2d/server/t1_real_select.sh 0 1 2 …
set -uo pipefail; V=$HOME/v2d; cd $V/m3 && . .venv/bin/activate; export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OUT=${OUT:-sam2_v2} T1_DATA=$V/m3/data/v2d_challenge/track_1 O=outputs/t1real
one() { E=$1; R=$O/ep${E}_moge; mkdir -p $R; L=$O/${OUT}_ep$E.log
  python - $E > $R/.meta <<'P'
import cv2,json,os,shlex,sys
e=int(sys.argv[1]); D=os.environ["T1_DATA"]; m={x["episode_index"]:x for x in map(json.loads,open(D+"/meta/episodes_metadata.jsonl"))}[e]
n=int(cv2.VideoCapture(D+"/videos/chunk-000/observation.images.exo_camera/episode_%06d.mp4"%e).get(7))
print(f"N={n} PR={shlex.quote(m['object_prompt'])} NM={shlex.quote(m['object'])}")
P
  . $R/.meta; [ -s $R/summary.json ] || python demo_track1/run_perception.py --episode $E --stride 1 --max-frames $N --moge $(ls $HF_HOME/hub/models--Ruicheng--moge-2-vitl-normal/snapshots/*/model.pt | head -1) --out $R > $L.perc 2>&1 || { echo "FAIL ep$E perception"; exit 0; }
  python -W ignore track1_submit/select_object.py --run $R --prompt "$PR" --name "$NM" --out $OUT > $L 2>&1 && tr '\r' '\n' < $L | grep CHỌN || { echo "FAIL ep$E chọn vật"; tail -2 $L | cut -c1-300; }; }
export -f one; printf '%s\n' "$@" | xargs -P ${P:-4} -I{} bash -c 'one {}'; echo REALSEL_END
