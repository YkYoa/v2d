#!/usr/bin/env bash
# Track 3 (agent B) — chuỗi thí nghiệm slot 2, đợt 4 (sau t3m21t đang chạy):
#  (b) cho 2 VẬT: t3m21s = 2 vật phát chậm 0.5 (giữ training_state) → t3m21f = resume + fine-tune thời gian thực +10M
#      (FlashSAC chỉ resume từ checkpoint 'training_state', không khởi tạo từ file policy → phải train bản chậm có giữ state)
#  rồi t3n11h (cốc nằm yên nặng 20 kg) và t3m21L (40M).
#   nohup setsid bash t3_exp_chain4.sh > outputs/track3/exp_chain4.log 2>&1 &
W=/home/hoangpham/v2d; cd $W
while pgrep -u "$USER" -f "bash t3_exp.sh " > /dev/null; do sleep 60; done
R21=outputs/track3/ep21/recon_multi.npz; R11=outputs/track3/nm_ep11/recon.npz
J="sim.njmax=1024 sim.nconmax=512"
KEEP_STATE=1 bash t3_exp.sh t3m21s 21 $R21 "--declare-fps 20" 20000000 "$J task.motion_speed=0.5" "" "2 vật, PHÁT CHẬM 0.5, 20M (giữ state)"
ST=$(ls outputs/phone_demo/t3m21s/policy/state_*.safetensors 2>/dev/null | sort -t_ -k2 -V | tail -1)
if [ -n "$ST" ]; then
  RS=$(basename "$ST" | grep -oE '[0-9]+' | tail -1); TOT=$(( RS + 512 * 19532 ))
  THR="[512,1024,1536,2048,2560,3072,3584,4096,4608,5120,$TOT]"
  bash t3_exp.sh t3m21f 21 $R21 "--declare-fps 20" $TOT "$J task.motion_speed=1.0 training.resume=true training.checkpoint_path=$W/$ST" "$THR" \
    "2 vật: khởi tạo từ t3m21s (phát chậm) → fine-tune thời gian thực +10M"
else
  echo "$(date +%T) t3m21s không có state_* → bỏ t3m21f"
fi
bash t3_exp.sh t3n11h 11 $R11 "--declare-fps 20 --heavy-resting 20" 20000000 "$J task.motion_speed=1.0" "" "2 cốc (recon không mocap), cốc nằm yên nặng 20 kg (so t3n11 0.359)"
bash t3_exp.sh t3m21L 21 $R21 "--declare-fps 20" 40000256 "$J task.motion_speed=1.0" "" "2 vật, thời gian thực 40M"
echo EXP_CHAIN4_DONE
