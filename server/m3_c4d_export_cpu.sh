#!/usr/bin/env bash
# Export CARI4D → khuôn Track 1 bằng CPU (không chiếm VRAM) cho mọi episode đã có refined.pth mà thiếu cari4d_fit.npz.
cd /home/hoangpham/v2d/m3
for r in outputs/ep*/cari4d_out/ep*/inference/refined.pth; do
  S=$(dirname $(dirname $r)); E=$(basename $S); O=$(dirname $S)
  [ -s $S/cari4d_fit.npz ] && continue
  [ -n "$(find $r -mmin -1)" ] && continue   # đang ghi
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v $PWD/$O:/d -v /home/hoangpham/v2d/weights:/w -v $PWD/cari4d_scripts:/s \
    -w /workspace/v2d_cari4d/lib/cari4d --entrypoint python v2d_cari4d /s/cari4d_export.py --seq /d/$E --assets /w/cari4d/sam3d_body -o /d/$E/cari4d_fit.npz 2>&1 | grep -E "sai số|Error" | cut -c1-160
done
