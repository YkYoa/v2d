#!/usr/bin/env bash
# Track 3 (agent B) — đóng gói bài nộp (KHÔNG nộp): quỹ đạo evaluator chính thức + mesh mỗi (episode, vật) → 1 parquet.
#   bash t3_pack.sh RESULTS_DIR MESH_DIR OUT.parquet [KIT_DIR]
# MESH_DIR: episode_XXXXXX/<vật>.glb (cùng hệ body với pose rollout). Link commit: COMMIT_URL (mặc định placeholder — PHẢI thay trước khi nộp).
W=/home/hoangpham/v2d; cd $W
RES=${1:?results}; MESH=${2:?meshes}; OUT=${3:?out.parquet}; KIT=${4:-$W/kit/v2d_submission_kit}
COMMIT_URL=${COMMIT_URL:-https://github.com/your-org/your-repo/commit/0000000000000000000000000000000000000000}
PY=$W/m3/.venv/bin/python
$PY -c "import pandas, pyarrow, trimesh" 2>/dev/null || PY=$W/video_to_data/robotic_grounding/flash_chord/.venv/bin/python
cd $KIT && $PY tools/pack_submission.py --track track_3 --results "$RES" --meshes "$MESH" --code-commit "$COMMIT_URL" \
  --eval-script $KIT/flash_chord/scripts/evaluate_policy.py -o "$OUT" ${PACK_ARGS:-}
echo "rc=$? → $OUT"
