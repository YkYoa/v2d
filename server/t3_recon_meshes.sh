#!/usr/bin/env bash
# Track 3 — phương án CD-O (b): mesh tự dựng (SAM 3D Objects) cho mọi (episode chấm, vật), đặt vào hệ vật của mesh scan bằng pose FP
# ở frame tham chiếu (cần eval_epNN/fp/<vật>/poses từ ego_recon) → outputs/track3/meshes_ep/<ep6>/<vật>.glb; rồi submit_meshes.py --variant recon.
# Mỗi lần SAM 3D cần ~16 GB VRAM → chờ GPU trống.   nohup setsid bash t3_recon_meshes.sh 1 8 10 > outputs/track3/recon_meshes.log 2>&1 &
W=/home/hoangpham/v2d; cd $W; PY=$W/m3/.venv/bin/python
wait_free() { local n=0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 16500 ]; do sleep 30; n=$((n+1)); [ $n -ge 720 ] && return 1; done; }
for E in "$@"; do
  D=outputs/track3/eval_ep$E; E6=$(printf %06d $E)
  OBJS=$($PY -c "import json;print(' '.join(json.load(open('data/track3_kaggle/roster.json'))['$E']))"); k=0
  for O in $OBJS; do
    k=$((k+1)); [ "$O" = wooden_spoon ] && continue          # thìa: dùng chung mesh tự dựng (quỹ đạo FP tính trên đúng mesh đó)
    OUT=outputs/track3/meshes_ep/$E6/$O; mkdir -p $OUT
    [ -s outputs/track3/meshes_ep/$E6/$O.glb ] && { k=$k; continue; }
    wait_free || { echo "$(date +%T) ep$E $O: hết giờ chờ GPU"; continue; }
    AL=""; [ -d $D/fp/$O/poses ] && [ "$O" != wooden_spoon ] && AL="--align-fp $D/fp/$O/poses"
    $PY track3/obj_mesh_sam3d.py --ep-dir $D --label $k --name $O --out $OUT --search 15 $AL > $OUT/run.log 2>&1
    if [ -s $OUT/${O}_scanframe.glb ]; then cp $OUT/${O}_scanframe.glb outputs/track3/meshes_ep/$E6/$O.glb
    elif [ -s $OUT/$O.glb ] && [ "$O" = wooden_spoon ]; then cp $OUT/$O.glb outputs/track3/meshes_ep/$E6/$O.glb; fi
    echo "$(date +%T) ep$E $O: $(tail -1 $OUT/run.log | cut -c1-200)"
  done
done
$PY track3/submit_meshes.py --variant recon
echo RECON_MESHES_DONE
