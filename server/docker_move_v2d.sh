#!/usr/bin/env bash
# Chuyển image Docker v2d về thư mục user (giống drpai_tvm 11/12): docker save → /home/hoangpham/docker_images/<tên>.tar (+ .txt ID),
# kiểm tra tar (manifest có đủ tag, kích thước > 0) rồi mới docker rmi. Nạp lại: docker load -i <file>.tar
#   nohup setsid bash docker_move_v2d.sh > /home/hoangpham/docker_images/move_v2d.log 2>&1 &
set -u; D=/home/hoangpham/docker_images; cd $D
save() {   # save FILE TAG...
  local f=$1; shift; echo "$(date +%T) save $* → $f.tar"
  docker save -o $f.tar "$@" || { echo "  LỖI save"; rm -f $f.tar; return 1; }
  local man; man=$(tar -xOf $f.tar manifest.json 2>/dev/null) || { echo "  LỖI: tar hỏng"; return 1; }
  for t in "$@"; do echo "$man" | grep -q "\"$t\"" || { echo "  LỖI: thiếu tag $t trong manifest"; return 1; }; done
  for t in "$@"; do echo "$(docker image inspect --format '{{.Id}}' $t)  $t  saved $(date +%F)"; done > $f.txt
  echo "  OK $(du -h $f.tar | cut -f1)"; docker rmi "$@" && echo "  đã xoá image khỏi docker"
}
save v2d_foundation_pose_latest v2d_foundation_pose:latest
save v2d_sam3d_latest v2d_sam3d:latest
save v2d_cari4d_latest_orig v2d_cari4d:latest v2d_cari4d:orig   # 2 tag chung phần lớn layer → 1 file
ls -la $D; echo MOVE_V2D_DONE
