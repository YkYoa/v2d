#!/usr/bin/env bash
# build image SAM 3D Objects → mesh các ep → CARI4D với mesh đó, 2 worker song song khi GPU trống (~13 GB/worker; NEED_MB = VRAM trống tối thiểu để bắt đầu) (lab_3)
#   bash ~/v2d/server/t1_formhoi_s3dobj_chain.sh 107 113 109 102 105
cd ~/v2d; export NEED_MB=${NEED_MB:-14000}; L=m3/outputs/formhoi
bash server/sam3d_cu128_build.sh > m3/outputs/sam3d_build.log 2>&1 || { echo BUILD_FAIL; exit 1; }
echo BUILD_DONE; bash server/t1_formhoi_sam3d_mesh.sh "$@"
A=(); B=(); i=0; for e in "$@"; do [ $((i++ % 2)) = 0 ] && A+=($e) || B+=($e); done
bash server/t1_formhoi_c4d.sh s3d "${A[@]}" & sleep 120; [ ${#B[@]} -gt 0 ] && bash server/t1_formhoi_c4d.sh s3d "${B[@]}" & wait; echo CHAIN_END
