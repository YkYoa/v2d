#!/usr/bin/env bash
# Tải tập con FORM-HOI (nvidia/form-hoi, gated — user đã chấp nhận điều khoản 17/12) theo danh sách data/form_hoi/subset.txt
# → data/form_hoi/raw/*.tar (tải tiếp được nếu đứt: curl -C -), rồi giải nén mỗi tar vào data/form_hoi/seq/<tên>/.
#   cd ~/v2d && nohup setsid bash server/formhoi_fetch.sh > data/form_hoi/fetch.log 2>&1 < /dev/null &
set -u; cd "$(dirname "$0")/.."
HF_TOKEN=$(grep -E '^HF_TOKEN=' .env | head -1 | cut -d= -f2- | tr -d '"'"'"' \r')   # chỉ đọc từ .env, không in ra
[ -n "$HF_TOKEN" ] || { echo "LỖI: thiếu HF_TOKEN trong .env"; exit 1; }
D=data/form_hoi; mkdir -p $D/raw $D/seq
n=0; while read -r f; do
  f=${f%$'\r'}; [ -n "$f" ] || continue; n=$((n+1)); out=$D/raw/$(basename "$f"); name=$(basename "$f" .tar)
  if [ -d "$D/seq/$name" ] && [ -f "$D/seq/$name/.ok" ]; then echo "$(date +%T) [$n] đã có $name"; continue; fi
  for try in 1 2 3; do
    curl -sSfL -C - -H "Authorization: Bearer $HF_TOKEN" -o "$out" \
      "https://huggingface.co/datasets/nvidia/form-hoi/resolve/main/$f" && break
    echo "$(date +%T) [$n] thử lại $try: $name"; sleep 10
  done
  mkdir -p "$D/seq/$name" && tar -xf "$out" -C "$D/seq/$name" && touch "$D/seq/$name/.ok" && rm -f "$out" \
    && echo "$(date +%T) [$n] xong $name ($(du -sh "$D/seq/$name" | cut -f1))" || echo "$(date +%T) [$n] LỖI $name"
done < $D/subset.txt
echo "FORMHOI_FETCH_DONE $(ls $D/seq | wc -l) seq, $(du -sh $D/seq | cut -f1)"
