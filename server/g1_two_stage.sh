#!/usr/bin/env bash
# G1 + Sharpa, 1 bài, 2 bước như ep28: (p1) 20M bước ở một điều kiện → (p2) train tiếp 20M bước với khối lượng + ma sát ngẫu nhiên. ~3 giờ. Luôn chừa ≥ 10 GB cho team.
#   EP=ep37 nohup setsid bash g1_two_stage.sh > outputs/g1/ep37_two.log 2>&1 &
cd /home/hoangpham/v2d; export EP=${EP:?} WAIT_MIB=17000
video_to_data/robotic_grounding/flash_chord/.venv/bin/python g1/settle_check.py $EP || { echo "TWO_FAIL mẫu có vật tự đổ, chạy track3/rest_pose_fix.py trước"; exit 1; }
TAG=p1 bash g1_train.sh > outputs/g1/${EP}_train.log 2>&1; ls outputs/g1/$EP/policy_p1/state_19999744.safetensors || { echo TWO_FAIL; exit 1; }
TAG=p2 INIT=outputs/g1/$EP/policy_p1/state_19999744.safetensors STEPS=40000000 DR_MASS=${DR_MASS:-0.2,1.0} DR_MU=${DR_MU:-0.5,1.2} bash g1_train.sh > outputs/g1/${EP}_p2.log 2>&1; tail -1 outputs/g1/${EP}_p2.log | grep -q G1_TRAIN_DONE && echo TWO_DONE || echo TWO_FAIL
