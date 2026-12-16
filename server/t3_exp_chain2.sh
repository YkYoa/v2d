#!/usr/bin/env bash
# Track 3 (agent B) — chuỗi thí nghiệm slot 2, đợt 2: thủ phạm chính là 2 VẬT (t3s21r 1 vật thời gian thực AUC 0.897 vs t3m21r 2 vật 0.474).
# Chờ thí nghiệm đang chạy (t3s21f) xong, rồi tuần tự trên ep21 (cốc + bình, mocap) và ep11 (2 cốc, recon không mocap của A).
#   nohup setsid bash t3_exp_chain2.sh > outputs/track3/exp_chain2.log 2>&1 &
W=/home/hoangpham/v2d; cd $W
while pgrep -u "$USER" -f "bash t3_exp.sh " > /dev/null; do sleep 60; done
R21=outputs/track3/ep21/recon_multi.npz; R11=outputs/track3/eval_ep11/recon.npz; [ -f $R11 ] || R11=outputs/track3/nm_ep11/recon.npz
J="sim.njmax=1024 sim.nconmax=512 task.motion_speed=1.0"; LOOSE="termination.object_position.threshold=0.2 termination.object_orientation.threshold=1.0 termination.wrist_position.threshold=0.25"
bash t3_exp.sh t3m21t 21 $R21 "--declare-fps 20" 20000000 "$J $LOOSE" "" "2 vật, thời gian thực 20M, nới termination"
bash t3_exp.sh t3n11h 11 $R11 "--declare-fps 20 --heavy-resting 20" 20000000 "$J" "" "2 cốc (recon không mocap), cốc nằm yên nặng 20 kg (so t3n11 0.359)"
bash t3_exp.sh t3m21L 21 $R21 "--declare-fps 20" 40000256 "$J" "" "2 vật, thời gian thực 40M"
# (bản thắng sẽ áp lên ep11 sau khi có kết quả)
echo EXP_CHAIN2_DONE
