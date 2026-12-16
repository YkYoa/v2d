#!/usr/bin/env bash
# Chạy lệnh trên lab_3 (RTX 5090, user hoangpham, gốc /home/hoangpham) qua WSL (Host 'lab_3' trong ~/.ssh/config của WSL, dùng key).
#   bash server/ssh_lab3.sh "nvidia-smi"          # lệnh (đi qua stdin bash -s → không lỗi trích dẫn)
#   bash server/ssh_lab3.sh < script.sh           # chạy script cục bộ trên lab_3
#   bash server/ssh_lab3.sh --put ~/v2d/x.sh < x.sh   # tải file lên
S="wsl.exe -d Ubuntu-24.04 -- ssh -o BatchMode=yes -o ConnectTimeout=15 lab_3"
if [ "${1:-}" = --put ]; then $S "cat > $2"
elif [ $# -gt 0 ]; then printf '%s\n' "$*" | $S 'bash -s'
else $S 'bash -s'; fi
