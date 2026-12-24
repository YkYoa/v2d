#!/usr/bin/env bash
# Dựng thêm tối đa 3 mesh/đoạn từ các frame khác nhau (mesh_refs.py) rồi chấm bằng mesh_judge.py (không GT). Mesh gốc vẫn ở c4d_s3d. Chạy trên lab_3, ~1 phút/mesh.
#   bash ~/v2d/server/t1_mesh_multi.sh formhoi 101 102 …     # có GT: in thêm sai số dáng để kiểm chứng
#   bash ~/v2d/server/t1_mesh_multi.sh t1real $(seq 0 29)    → outputs/<gốc>/c4d_s3d_r<i>/ep<N>, bảng điểm outputs/<gốc>/mesh_judge.log
set -uo pipefail; O=$1; shift; cd $HOME/v2d/m3 && . .venv/bin/activate; S=$(mktemp -d); sed "s#outputs/formhoi/#outputs/$O/#g" $HOME/v2d/server/t1_formhoi_sam3d_mesh.sh > $S/m.sh
export O; dir() { [ $O = formhoi ] && [ -d outputs/formhoi_sel/ep$1_moge ] && echo formhoi_sel || echo $O; }; export -f dir
for E in "$@"; do Q=$(dir $E); sed "s#outputs/$O/#outputs/$Q/#g" $S/m.sh > $S/q.sh; i=0
  for F in $(python track1_submit/mesh_refs.py outputs/$Q/ep${E}_moge $(cat outputs/$Q/c4d_s3d/ep$E/fp/sam3d_in/ref.txt)); do i=$((i+1))
    [ -s outputs/$Q/c4d_s3d_r$i/ep$E/fp/mesh_fp.ply ] || MD=c4d_s3d_r$i RF=$F bash $S/q.sh $E 2>&1 | grep -E "FAIL|MESH|xong" | sed "s/^/r$i f$F /"; done; done
one() { E=$1; Q=$(dir $E); G=""; [ $O = formhoi ] && G="--gt $(python -c "import json;print(json.load(open('data/formhoi_t1/gt/episode_%06d.json'%$E))['seq_dir'])")/object_mesh/output_aligned.glb"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -W ignore track1_submit/mesh_judge.py --run outputs/$Q/ep${E}_moge --mesh $(ls outputs/$Q/c4d_s3d/ep$E/fp/mesh_fp.ply outputs/$Q/c4d_s3d_r?/ep$E/fp/mesh_fp.ply) $G; }
export -f one; printf '%s\n' "$@" | xargs -P 14 -I{} bash -c 'one {}' | sort -V | tee outputs/$O/mesh_judge.log; rm -rf $S; echo MESH_MULTI_END
