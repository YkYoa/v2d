#!/usr/bin/env bash
# G1: so hai cách train cho CÔNG BẰNG: train lại bước 2 (từ cùng một p1) với nhiều seed, chấm 10 điều kiện mỗi bản. ~55 phút mỗi seed trên lab_3, chạy lần lượt.
#   JOBS="ep37:2 ep37d:0 ep37d:1 ep37d:2" OBJ=wooden_spoon P1=ep37 nohup setsid bash server/g1_seeds.sh > outputs/g1/seeds.log 2>&1 < /dev/null &      (bài:số thứ tự seed → policy_p2sN, seed 42+N)
cd /home/hoangpham/v2d; W=$PWD; OBJ=${OBJ:-wooden_spoon}; P1=${P1:?bài có policy_p1 dùng chung}; MASS=${MASS:-0.05 0.1 0.2 0.3 0.4}
for J in ${JOBS:?}; do E=${J%:*}; N=${J#*:}; T=p2s$N; [ -e outputs/.stop_gpu ] && { echo "STOPPED (cờ .stop_gpu)"; exit 1; }
  EP=$E TAG=$T SEED=$((42 + N)) DR_SEED=$N WAIT_MIB=19500 INIT=outputs/g1/$P1/policy_p1/state_19999744.safetensors STEPS=40000000 DR_MASS=${DR_MASS:-0.05,0.4} DR_MU=${DR_MU:-0.5,1.2} bash g1_train.sh > outputs/g1/${E}_$T.log 2>&1
  [ -e outputs/.stop_gpu ] && { echo STOPPED; exit 1; }; [ -f outputs/g1/$E/policy_$T/policy_40000000.safetensors ] || { echo "$(date +%T) $J TRAIN_FAIL"; continue; }
  D=tmp/rb_${E}_$T; mkdir -p $D
  ( export XLA_PYTHON_CLIENT_PREALLOCATE=false PYGLET_HEADLESS=1 PYOPENGL_PLATFORM=egl TMPDIR=$W/tmp WARP_CACHE_PATH=$W/tmp/warp_cache; . video_to_data/robotic_grounding/flash_chord/.venv/bin/activate
    printf '%s\n' $MASS | xargs -P2 -I{} sh -c "python g1/robust_eval.py $E $OBJ --tag $T --mass {} --mu 1.0 0.6 > $D/rb_{}.log 2>&1" )
  python3 - $D $E $T <<'P'
import glob, json, sys
r = [json.loads(l[3:]) for f in sorted(glob.glob(sys.argv[1] + "/rb_*.log")) for l in open(f) if l.startswith("KQ ")]; json.dump(r, open(f"outputs/g1/{sys.argv[2]}/robust_{sys.argv[3]}.json", "w"), indent=1)
print(sys.argv[2], sys.argv[3], len(r), "dieu kien | NVIDIA trung binh %.1f %% | vi tri < 10 cm %.1f %%" % tuple(sum(x[k] for x in r) / len(r) for k in ("nvidia", "max10")) if r else "KHONG CO SO", flush=True)
P
done; echo SEEDS_DONE
