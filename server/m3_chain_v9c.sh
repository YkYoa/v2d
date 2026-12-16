#!/usr/bin/env bash
# chờ worker CARI4D chính + ep17 xong → SAM 3D Objects (offload) cho 15 episode thiếu mesh → 2 worker CARI4D song song
# cho ep18, ep20 (chạy lại với mask đã lấp) + các episode mới có mesh. Mỗi episode cari4d_run.sh còn tự chờ ≥ 8 GB trống.
cd /home/hoangpham/v2d/m3
until [ -f outputs/cari4d_w3.log ] && grep -q CARI4D_DONE outputs/cari4d_w3.log; do sleep 30; done
NEED_S3D=14000 NO_C4D=1 EPISODES="4 5 6 8 9 10 11 12 13 23 24 25 26 27 28" bash sam3d_c4d.sh > outputs/sam3d_c4d.log 2>&1
L=(); for e in 18 20 4 5 6 8 9 10 11 12 13 23 24 25 26 27 28; do [ -s outputs/ep$(printf %02d $e)/fp/mesh_fp.ply ] && L+=($e); done
L1=""; L2=""; for i in "${!L[@]}"; do [ $((i % 2)) = 0 ] && L1="$L1 ${L[$i]}" || L2="$L2 ${L[$i]}"; done
echo "worker 4:$L1 | worker 5:$L2" > outputs/cari4d_w45.txt
EPISODES="$L1" bash cari4d_run.sh > outputs/cari4d_w4.log 2>&1 &
sleep 300
EPISODES="$L2" bash cari4d_run.sh > outputs/cari4d_w5.log 2>&1
wait
echo V9B_DONE >> outputs/cari4d_w45.txt
