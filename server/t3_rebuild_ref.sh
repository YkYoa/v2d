#!/usr/bin/env bash
# Track 3 — dựng lại mẫu trọn chuỗi cho bài KHÔNG có thìa từ một recon mới (vd sau t3_fp_rereg.sh) → recon_final.npz trong thư mục bài.
#   bash ~/v2d/server/t3_rebuild_ref.sh rr_eval_ep 8 19 30 [thu]     (thu = chỉ dựng trong thư mục nguồn để kiểm, chưa thay mẫu đang dùng)
# Chuỗi: recon.npz → recon_fix_z (độ cao) → hand_contact_fix (tay chạm vật) → grip_side_fix (ngón đúng phía).  Chỉ CPU.
W=/home/hoangpham/v2d; cd $W; PY="$W/m3/.venv/bin/python -W ignore"; PRE=$1; shift; APPLY=1; E=(); for x in "$@"; do [ "$x" = thu ] && APPLY=0 || E+=("$x"); done
for e in "${E[@]}"; do
  S=$W/outputs/track3/$PRE$e; D=outputs/track3/eval_ep${e}rr; [ -f $S/DU_POSE ] && [ -f $S/recon.npz ] || { echo "ep$e: chưa có $S/recon.npz đủ pose (DU_POSE)"; continue; }
  ln -sfn $S $D                                                          # các script nhận tên bài → bài tạm "<e>rr"
  $PY track3/recon_fix_z.py ${e}rr | tail -n 1
  $PY -c "
import sys; sys.path.insert(0,'track3'); import hand_contact_fix as h, grip_side_fix as g
print(h.one('${e}rr')[:300]); print(g.one('${e}rr','recon_grip.npz','recon_grip3.npz')[:300])"
  if [ $APPLY = 1 ] && [ -f $S/recon_grip3.npz ]; then T=outputs/track3/eval_ep$e; cp $S/recon_grip.npz $T/recon_buoc3_rr.npz; cp $S/recon_grip3.npz $T/recon_grip3_rr.npz; ln -sfn recon_grip3_rr.npz $T/recon_final.npz; echo "ep$e: recon_final → recon_grip3_rr"; fi
done
