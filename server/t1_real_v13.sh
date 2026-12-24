#!/usr/bin/env bash
# v13: vá mask bằng SAM2 large (sam2_v6) cho các đoạn thi có mask đổi đáng kể → thân + mesh → chấm chéo và thay mesh hỏng nặng → CARI4D → đóng gói + video. Chạy sau `t1_sam2_large.sh t1real`, trên lab_3. Dựng mesh cần ~19 GB VRAM: đừng chạy cùng lúc với phần mask.
#   nohup setsid bash ~/v2d/server/t1_real_v13.sh > ~/v2d/m3/outputs/v13.log 2>&1 < /dev/null &      (kết quả cũ được dời vào old_*, không xoá; KHÔNG nộp)
#   NOPACK=1 bash ~/v2d/server/t1_real_v13.sh 27      # chỉ chạy đoạn 27, chưa đóng gói
set -uo pipefail; cd $HOME/v2d/m3 && . .venv/bin/activate; S=$HOME/v2d/server; export SEL=sam2_v6; die() { echo "FAIL $*"; echo V13_END; exit 1; }
pack() { [ -n "${NOPACK:-}" ] || TAG=v13 bash $S/t1_real_pack.sh; date; echo V13_END; exit 0; }
L="$*"; if [ -z "$L" ]; then for e in $(CUDA_VISIBLE_DEVICES= python track1_submit/mask_changed.py --old sam2_v5 --new $SEL); do { [ -e outputs/t1real/ep${e}_moge/.use_$SEL ] && [ -s outputs/t1real/ep${e}_moge/track_c4d_s3dreg_obj.npz ]; } || L="$L $e"; done; fi; date; echo "CHANGED: $L"; [ -n "$L" ] || pack
NOC4D=1 bash $S/t1_real_run.sh $L; for e in $L; do [ -s outputs/t1real/c4d_s3d/ep$e/fp/mesh_fp.ply ] || die "ep$e thiếu mesh"; done
G=$(for e in $L; do echo $((e / 3 * 3)); done | sort -un); for g in $G; do bash $S/t1_mesh_pool.sh t1real $g $((g+1)) $((g+2)); done
W=$(bash $S/t1_mesh_swap.sh $G) || die "đổi mesh: $W"; echo "$W"; L=$(echo $L $(echo "$W" | sed -n 's/^SWAP://p') | tr ' ' '\n' | sort -un | tr '\n' ' '); echo "CHẠY CARI4D: $L"
# đoạn chỉ đổi mesh (mask cũ) đã có marker sam2_v5: đánh dấu để bước 3 nhận
for e in $L; do [ -e outputs/t1real/ep${e}_moge/.use_$SEL ] || touch outputs/t1real/ep${e}_moge/.use_$SEL; done
bash $S/t1_real_run.sh $L; date; for e in $L; do [ -s outputs/t1real/ep${e}_moge/track_c4d_s3dreg_obj.npz ] || die "ep$e thiếu track"; done
pack
