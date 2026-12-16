#!/usr/bin/env bash
# Chạy TRÊN LAPTOP: đóng gói thư mục episode trên server (m3/outputs/var_<NAME>) → parquet, tải về, KIỂM PAR1 + kích thước, nộp Kaggle, in điểm.
#   bash track1_submit/kaggle_probe.sh v10a "mô tả"            (METRICS="cd-o" mặc định; "cd-h cd-o acc-h acc-o pen" để nộp đủ)
set -euo pipefail
cd "$(dirname "$0")/.."; NAME="$1"; MSG="${2:-$1}"; K="${KAGGLE_BIN:-$TEMP/claude/kagglecli/Scripts/kaggle}"
set -a; . ./.env; set +a
M3=/home/hoangpham/v2d/m3
if [ -z "${NOPACK:-}" ]; then
  bash server/ssh.sh "cd $M3 && . .venv/bin/activate && cd kit/v2d_submission_kit && python eval_reconstruction.py --episodes $M3/outputs/var_$NAME --sample $M3/data/track_1_sample_submission.parquet \
    --commit https://github.com/YkYoa/v2d/commit/c3a14dc60ea79d1eddfd82f0bbaa86f42cbe1004 --out $M3/outputs/var_$NAME.parquet | tail -1" < /dev/null
fi
bash server/ssh.sh "cat $M3/outputs/var_$NAME.parquet" < /dev/null > "outputs/m3/var_$NAME.parquet"
F="outputs/m3/var_$NAME.parquet"; SZ=$(stat -c %s "$F"); REF=$(stat -c %s outputs/m3/var_v9s.parquet)
[ "$(head -c 4 "$F")" = "PAR1" ] && [ "$(tail -c 4 "$F")" = "PAR1" ] || { echo "LỖI: $F không phải parquet hợp lệ"; exit 1; }
[ "$SZ" -gt $((REF / 2)) ] && [ "$SZ" -lt $((REF * 2)) ] || { echo "LỖI: kích thước $SZ lệch xa v9s ($REF)"; exit 1; }
for m in ${METRICS:-cd-o}; do "$K" competitions submit -c v2d-challenge-track1-$m -f "$F" -m "probe $NAME" >/dev/null 2>&1; done
for i in $(seq 1 20); do ping -n 20 127.0.0.1 >/dev/null
  o="$(for m in ${METRICS:-cd-o}; do "$K" competitions submissions -c v2d-challenge-track1-$m 2>/dev/null | grep "probe $NAME " | head -1 | awk -v m=$m '{print m, $(NF-2), $(NF-1), $NF}'; done)"
  echo "$o" | grep -qE "PENDING|RUNNING" || break; done
o="$(echo "$o" | sed "s/SubmissionStatus.COMPLETE//")"
echo "$NAME ($MSG): $(echo "$o" | tr '\n' ' ')" | tee -a outputs/m3/kaggle_probes.log
