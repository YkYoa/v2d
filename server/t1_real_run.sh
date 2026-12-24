#!/usr/bin/env bash
# Quy trình tốt nhất (23/12) cho 30 đoạn THI THẬT của Track 1, cùng một cách cho mọi đoạn, không chọn theo điểm. Chạy trên lab_3.
#   nohup setsid bash ~/v2d/server/t1_real_run.sh > ~/v2d/m3/outputs/t1real.log 2>&1 < /dev/null &      (thêm số episode nếu chỉ chạy vài đoạn)
# 1) MoGe + SAM2 → chọn vật (select_object) → thân SAM 3D Body sm9 + vật từ độ sâu; 2) mesh SAM 3D Objects; 3) CARI4D tìm lại vật mọi frame.
# → outputs/t1real/ep<N>_moge/{mhr_fit_s3d_sm9.npz, track_c4d_s3dreg_obj.npz, object_c4d_s3dreg.glb}. Tự bỏ qua phần đã xong. KHÔNG đóng gói, KHÔNG nộp.
set -uo pipefail
V=$HOME/v2d; cd $V/m3; export V SEL=${SEL:-sam2_v5} O=outputs/t1real DIRECT=1 NOEVAL=1; mkdir -p $O; EPS="${*:-$(seq -s' ' 0 29)}"; S=$O/.scripts; mkdir -p $S; export S
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 T1_DATA=$V/m3/data/v2d_challenge/track_1 OMP_NUM_THREADS=4
for f in sam3d_mesh c4d; do sed "s#outputs/formhoi/#$O/#g" $V/server/t1_formhoi_$f.sh > $S/$f.sh; done
# Đưa mask bản chọn vật đã chốt ($SEL) vào làm sam2, một lần; kết quả làm từ mask cũ được dời vào old_<giờ>, không xoá.
use_sel() { local R=$O/ep$1_moge x B; [ -s $R/$SEL/objects.json ] || return 1; [ -d $R/sam2_v1 ] || cp -r $R/sam2 $R/sam2_v1; B=$R/old_$(date +%s); mkdir -p $B
  for x in $R/*; do case ${x##*/} in frames|moge|mediapipe|summary.json|sam2_*|old_*) ;; *) mv $x $B/ || return 1;; esac; done
  for x in c4d_s3d c4d_s3dreg; do [ ! -e $O/$x/ep$1 ] || mv $O/$x/ep$1 $B/$x || return 1; done
  cp -r $R/$SEL $R/sam2 && touch $R/.use_$SEL; }
one() ( E=$1; R=$O/ep${E}_moge; [ -e $R/.use_$SEL ] && [ -s $R/object_track_s3d_full.npz ] && exit 0; set -e; . .venv/bin/activate; mkdir -p $R
  { python - $E > $R/.meta <<'P'
import cv2,json,os,shlex,sys
e=int(sys.argv[1]); D=os.environ["T1_DATA"]; m={x["episode_index"]:x for x in map(json.loads,open(D+"/meta/episodes_metadata.jsonl"))}[e]
n=int(cv2.VideoCapture(D+"/videos/chunk-000/observation.images.exo_camera/episode_%06d.mp4"%e).get(7))
print(f"N={n} PR={shlex.quote(m['object_prompt'])} NM={shlex.quote(m['object'])}")
P
    . $R/.meta; perc() { python demo_track1/run_perception.py --episode $E --stride 1 --max-frames $N --moge $(ls $HF_HOME/hub/models--Ruicheng--moge-2-vitl-normal/snapshots/*/model.pt | head -1) --out $R; }
    [ -s $R/summary.json ] || perc
    [ -s $R/sam2_v4/objects.json ] || python -W ignore track1_submit/select_object.py --run $R --prompt "$PR" --name "$NM" --out sam2_v4
    [ -s $R/$SEL/objects.json ] || python -W ignore track1_submit/clean_mask.py --run $R --src sam2_v4 --out $SEL      # bỏ phần nền bị lấp trong vật rỗng
    [ -e $R/.use_$SEL ] || use_sel $E; perc
    python track1_submit/fit_mhr_keypoints.py --run $R --model checkpoints/mhr/mhr_model.pt -o $R/mhr_fit.npz --w-z 20 --w-smooth 20000 --w-prior 0.05
    python track1_submit/object_from_depth.py --run $R -o $R/object
    python track1_submit/prep_clouds.py --run $R
    MOMENTUM_ENABLED=0 PYTHONPATH=$V/video_to_data/reconstruction/modules/v2d_sam3d_body/lib $V/sam3db/.venv/bin/python track1_submit/sam3d_body_run.py --run $R --weights checkpoints/sam3d_body --mhr checkpoints/mhr/mhr_model.pt -o mhr_fit_s3d.npz
    python track1_submit/smooth_fit.py --run $R --fit mhr_fit_s3d.npz --smooth 9 -o mhr_fit_s3d_sm9.npz
    python track1_submit/obj_depth_rescale.py --run $R --new mhr_fit_s3d_sm9.npz --how full --ref depth --guard 1.5 -o object_track_s3d_full.npz; } > $O/ep$E.log 2>&1 )
s1() { one $1; local rc=$?; [ $rc = 0 ] && echo "$(date +%T) ep$1 bước 1 xong" || { echo "FAIL ep$1 bước 1"; tail -2 $O/ep$1.log | cut -c1-300; }; }
c4d() { E=$1; export NEED_MB=12000; [ -e $O/ep${E}_moge/.use_$SEL ] && [ -s $O/ep${E}_moge/object_track_s3d_full.npz ] || exit 0
  exec 9>$O/lock; flock 9; sleep 60 9>&-; flock -u 9; exec 9>&-
  for t in 1 2; do [ -s $O/ep${E}_moge/track_c4d_s3dreg_obj.npz ] && break; bash $S/c4d.sh s3dreg $E; done; }
export -f use_sel one s1 c4d
echo "$(date +%T) bước 1: thân + vật, 4 đoạn song song"; printf '%s\n' $EPS | xargs -P 4 -I{} bash -c 's1 {}'
echo "$(date +%T) bước 2: mesh"; for E in $EPS; do [ -e $O/ep${E}_moge/.use_$SEL ] || continue; [ -s $O/c4d_s3d/ep$E/fp/mesh_fp.ply ] || bash $S/sam3d_mesh.sh $E; done
[ -z "${NOC4D:-}" ] || { echo T1REAL_MESH_END; exit 0; }      # NOC4D=1: dừng trước CARI4D (để đổi mesh hỏng đã)
echo "$(date +%T) bước 3: CARI4D tìm lại vật, 3 đoạn song song"; printf '%s\n' $EPS | xargs -P 3 -I{} bash -c 'c4d {}'
echo T1REAL_END
