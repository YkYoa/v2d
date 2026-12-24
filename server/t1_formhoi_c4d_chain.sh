#!/usr/bin/env bash
# build image cu128 → thử ep107 (mesh GT); dừng ở lỗi đầu tiên (lab_3)
cd ~/v2d; bash server/cari4d_cu128_build.sh > m3/outputs/cari4d_build.log 2>&1 || { echo BUILD_FAIL; exit 1; }
echo BUILD_DONE; bash server/t1_formhoi_c4d.sh gt 107; echo CHAIN_END
