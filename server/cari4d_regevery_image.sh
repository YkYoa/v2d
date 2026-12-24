#!/usr/bin/env bash
# Image v2d_cari4d:regevery = v2d_cari4d:latest, chỉ đổi 1 cờ ở khâu FoundationPose: đăng ký lại mọi frame thay vì đăng ký 1 lần rồi bám.
# Cờ --no-first-usable-frame-gt-rotation-oracle giữ nguyên → không dùng GT.   bash ~/v2d/server/cari4d_regevery_image.sh
set -euo pipefail
docker build -t v2d_cari4d:regevery - <<'D'
FROM v2d_cari4d:latest
USER root
RUN F=/workspace/v2d_cari4d/lib/run_inference.py && grep -q '"--register-first-then-track", "--no-first-usable-frame-gt-rotation-oracle"' $F && sed -i 's/"--register-first-then-track", "--no-first/"--register-every-frame", "--no-first/' $F && grep -c '"--register-every-frame", "--no-first-usable-frame-gt-rotation-oracle"' $F
D
