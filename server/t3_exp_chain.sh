#!/usr/bin/env bash
# Track 3 (agent B) — chuỗi thí nghiệm khắc phục "thời gian thực" ở SLOT 2 (từng cái một; cổng t3_gate tự chờ đủ 20 recon → 2 slot).
# Bảng kết quả: outputs/track3/exp_table.tsv.   nohup setsid bash t3_exp_chain.sh > outputs/track3/exp_chain.log 2>&1 &
W=/home/hoangpham/v2d; cd $W
until [ "$(. $W/t3_gate_policy.sh; _gate_max)" -ge 2 ]; do sleep 120; done           # slot 1 dành cho 20 episode chấm
R21=outputs/track3/ep21/recon_multi.npz; P21="--declare-fps 20 --objects water_pitcher"
SLOW=$W/outputs/phone_demo/t3ep21/policy/policy_19999744.safetensors                 # policy 1 vật phát chậm 0.5 (AUC local 0.976)
FT_THR="[512,1024,1536,2048,2560,3072,3584,4096,4608,5120,29999488]"                 # vào thẳng chặng VOC 0 khi resume ở 20M
bash t3_exp.sh t3s21r 21 $R21 "$P21" 20000000 "task.motion_speed=1.0" "" "1 vật, thời gian thực, 20M"
bash t3_exp.sh t3s21f 21 $R21 "$P21" 29999488 "task.motion_speed=1.0 training.resume=true training.checkpoint_path=$SLOW" "$FT_THR" \
  "khởi tạo từ policy phát chậm, fine-tune thời gian thực +10M"
bash t3_exp.sh t3s21t 21 $R21 "$P21" 20000000 "task.motion_speed=1.0 termination.object_position.threshold=0.2 termination.object_orientation.threshold=1.0 termination.wrist_position.threshold=0.25" "" \
  "thời gian thực 20M, nới ngưỡng termination (vật 0.2 m / 1.0 rad, cổ tay 0.25 m)"
bash t3_exp.sh t3s21L 21 $R21 "$P21" 40000256 "task.motion_speed=1.0" "" "1 vật, thời gian thực, 40M"
echo EXP_CHAIN_DONE
