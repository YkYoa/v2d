# COMMANDS — sổ tay lệnh chạy lại + vì sao ra kết quả

File này gom **các lệnh đã thực sự tạo ra kết quả** của dự án V2D, theo đúng thứ tự pipeline, kèm bài học rút ra ở mỗi bước. Nhật ký chi tiết (giờ, VRAM, lỗi) vẫn ở `docs/RUNLOG.md`; tiến độ ở `PLAN.md`.

## ⭐ Chạy nhanh: chỉ các lệnh cho kết quả tốt nhất

Các mục sau giải thích từng bước và cả những thứ đã thử. Muốn chạy lại thì chỉ cần bảng này.

| Kết quả | Lệnh | Máy |
|---|---|---|
| **Track 1 trên FORM-HOI: thân 8.4 / vật 22.7 cm** (16 clip) | `bash server/ssh_lab3.sh 'nohup setsid bash ~/v2d/server/t1_repro_best.sh > ~/v2d/m3/outputs/repro.log 2>&1 < /dev/null &'` | laptop → lab_3, ~11 phút/clip |
| Thử 1 clip, không đè kết quả cũ | `bash server/ssh_lab3.sh 'OUT=outputs/formhoi_repro bash ~/v2d/server/t1_repro_best.sh 113'` | laptop → lab_3 |
| Xem điểm | `bash server/ssh_lab3.sh 'grep REPRO ~/v2d/m3/outputs/repro.log'` | laptop |
| Video so sánh | `bash server/ssh_lab3.sh 'bash ~/v2d/server/t1_formhoi_video.sh 107'` rồi `bash server/ssh_lab3.sh 'cat ~/v2d/m3/outputs/formhoi/ep107_compare.mp4' > ep107.mp4` | laptop |
| Track 1 trên Kaggle, bản tốt nhất (v12: 15.63 / 20.77) | `t1_real_run.sh` → `t1_mesh_multi/pool/swap.sh` → `t1_real_pack.sh` | lab_3 |
| Track 1 bản cũ (v10: 15.47 / 27.48) | mục 4.1 → 4.4 theo thứ tự | server |
| Track 3 (AUC 0.467) | mục "Track 3 — so sánh các bản train & chọn best-of" | lab_3 |

Nếu chưa có dữ liệu: `cd ~/v2d && bash server/formhoi_fetch.sh` (27 GB, cần `HF_TOKEN` trong `.env` và đã chấp nhận điều khoản trên Hugging Face).

## 0. Quy ước đọc file này

| Ký hiệu | Nghĩa |
|---|---|
| **[laptop]** | chạy trên máy Windows (Git Bash), từ thư mục gốc repo `v2d/` |
| **[server]** | chạy trên server RTX 4090. Từ laptop gõ `bash server/ssh.sh "<lệnh>"` (ssh.sh đọc `SSH_HOST`/`SSH_USER` trong `.env`). Thư mục làm việc server: `/data2/huyhoang/v2d` (gọi tắt `$W`) |
| (dựng lại) | lệnh dựng lại từ script/usage, **chưa chạy nguyên văn** đúng như vậy; các lệnh khác lấy từ RUNLOG/script đã chạy |

**Môi trường Python trên server** (đúng venv là nửa số lỗi tránh được):

| Venv / image | Dùng cho |
|---|---|
| `$W/m3/.venv` | Track 1 perception/fit/variant, Demo A perception, Track 3 `ego_recon.py`, `fp_prep.py --mesh-only`, `fp_eval.py` (torch, MoGe, SAM2, MediaPipe, trimesh, fast_simplification) |
| `$W/video_to_data/robotic_grounding/flash_chord/.venv` | FlashCHORD: replay / train / eval / render, `retarget_sharpa.py` (được `phone_demo.sh` tự kích hoạt) |
| `$W/v2dhost/.venv` | venv host của NVIDIA (`v2d.common`, launcher docker FoundationPose / CARI4D), `fp_prep.py` (không mesh) |
| `$W/sam3db/.venv` | SAM 3D Body (Track 1 v7) |
| `$W/deploy/.venv` | onnx / onnxruntime / pyzmq (M4, P2) |
| docker `v2d_foundation_pose`, `v2d_cari4d`, `v2d_sam3d` | image của NVIDIA (build từ `video_to_data/reconstruction`) |

**Bí mật**: không bao giờ gõ token vào lệnh. `HF_TOKEN`, `KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`, `SSH_*` chỉ nằm trong `.env`; script tự `source .env`. HF token đưa lên server qua stdin từng lệnh, không lưu trên server.

**Thói quen an toàn trên server dùng chung** (rút ra từ sự cố thật):
- Kiểm `nvidia-smi` trước khi chạy; chạy nền bằng `nohup setsid bash script.sh > log 2>&1 < /dev/null &`.
- Dừng tiến trình **bằng PID trong một lệnh ssh riêng**. Không `pkill -f <chuỗi>` khi chuỗi đó có trong chính lệnh ssh (sẽ tự giết phiên, ssh trả 255).
- `py_compile` file Python trước khi khởi động batch dài (một lỗi cú pháp từng làm hỏng 3 episode trong 1 giây).
- Hàm chờ VRAM `wait_free` phải kết thúc bằng `return 0` (thiếu thì `until` trả 1 sau khi đã chờ → bỏ qua episode oan).

---

## 1. Setup & truy cập server

```bash
# [laptop] kiểm kết nối (cần VPN lab)
bash server/ssh.sh "hostname; nvidia-smi --query-gpu=memory.used,memory.total --format=csv"
bash server/audit.sh            # kiểm GPU / Docker / đĩa / CPU (lần đầu phải bỏ CR: .gitattributes eol=lf)

# [laptop] tải dữ liệu challenge (HF, token trong .env)
hf download nvidia/video_to_data_challenge --repo-type dataset --include "track_1/*" --local-dir data/v2d_challenge
# Track 3: server có ở $W/data/v2d_challenge/track_3/{public,evaluation}

# [server] repo NVIDIA + FlashCHORD (không có sudo: git-lfs, uv ở /data2/huyhoang/tools)
export PATH=/data2/huyhoang/tools:$PATH UV_CACHE_DIR=/data2/huyhoang/uv_cache
cd $W && GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/nvidia-isaac/video_to_data
cd video_to_data && git lfs pull --include="robotic_grounding/**"
cd robotic_grounding/flash_chord && uv sync --python 3.11 --extra train --extra dev      # ~13 phút
```

Bài học:
- Mạng công ty chèn chứng chỉ TLS → Kaggle CLI cần `pip-system-certs`; curl cần `--ssl-no-revoke`.
- Ổ `/` server gần đầy → mọi cache (uv, HF) để ở `/data2`.

---

## 2. M2 — FlashCHORD baseline (tay Sharpa nhấc hộp khăn giấy)

**Kết quả**: `sharpa_mini` 512 world × 20M step → **chord_sr 93.4 %, MPPE 0.64 cm**, ~40 phút, 5.8 GB VRAM (RUNLOG 12/11 20:57).

```bash
# [server] smoke test (4 phút)
cd $W && OUT=smoke WORLDS=64 STEPS=131072 REPLAY=65536 REPLAY_MIN=6400 bash m2_flashchord.sh train && OUT=smoke bash m2_flashchord.sh eval
# [server] bản mini đã báo cáo
cd $W && OUT=sharpa_mini WORLDS=512 STEPS=20000000 REPLAY=524288 REPLAY_MIN=51200 EVAL_WORLDS=512 \
  nohup setsid bash -c "bash m2_flashchord.sh train && bash m2_flashchord.sh eval" > outputs/m2_run.log 2>&1 &
# kết quả: outputs/sharpa_mini/policy_19999744.safetensors(.metrics.json)

# [server] render policy ra mp4 không cần màn hình (trong venv flash_chord, cwd flash_chord/)
PYGLET_HEADLESS=1 PYOPENGL_PLATFORM=egl python scripts/view_policy.py evaluation.checkpoint=$W/outputs/sharpa_mini/policy_19999744.safetensors \
  viewer.backend=mp4 viewer.headless=true viewer.num_frames=520 viewer.width=1280 viewer.height=720 \
  "viewer.camera_position=[0.55,-0.65,1.45]" "viewer.camera_target=[0.0,0.0,1.05]"
```

Vì sao tốt / bài học:
- **Co curriculum 250M về đúng số step** (`curriculum.thresholds` tính trong script). Không co thì policy mini chỉ học ở giai đoạn còn "trợ lực ảo" lên vật.
- Render bắt buộc `PYGLET_HEADLESS=1`, `markers.enabled=false` (lỗi kernel `update_vbo_transforms_from_points`), và đặt camera tay (camera mặc định quá xa).
- G1 + Dex3 mini (6 % ngân sách gốc) ra 0 %: ngân sách train quá nhỏ cho body-level task.

---

## 3. M4 — Export ONNX / int8 + P2 cầu nối sim ↔ board

**Kết quả**:
- MoGe int8 (OpenVINO NNCF accuracy-control): 134 ms/frame CPU laptop, AbsRel 0.005.
- Policy ONNX 4.6 MB, sai khác 6.4e-6 so với JAX. Vòng kín ONNX 92.4 % so với JAX 93.4 %.
- Qua TCP bridge: 85.35 % so với JAX 84.96 % (userclip2).

```bash
# [laptop] MoGe → ONNX → int8 (venv laptop)
python deploy/export_onnx.py moge
python deploy/quantize_nncf_ac.py --max-drop 0.10          # bản đạt tiêu chí; quantize.py --mode dynamic là bản ORT

# [server] export actor FlashSAC (dump trong venv flash_chord, build bằng onnx/onnxruntime)
python deploy/export_flashsac_onnx.py dump --checkpoint outputs/sharpa_mini/policy_19999744.safetensors -o policy_dump.npz
uv run --no-project --with onnx --with onnxruntime --with numpy python deploy/export_flashsac_onnx.py build --dump policy_dump.npz -o policy_sharpa_mini.onnx

# [server] vòng kín: hành động sinh từ ONNX trong sim (cwd flash_chord/, venv flash_chord)
V2D_POLICY_ONNX=$W/deploy/policy_sharpa_mini.onnx python $W/deploy/eval_onnx_in_sim.py scripts/evaluate_policy.py \
  evaluation.checkpoint=$W/outputs/sharpa_mini/policy_19999744.safetensors evaluation.world_count=512 evaluation.metrics_output=$W/deploy/onnx.metrics.json

# [server] P2: policy_server (vai board) ↔ evaluate_policy qua TCP; BOARD=arm64 để chạy server trong container arm64
cd $W/deploy && bash bridge_eval.sh policy_userclip2.onnx x86     # bản server của server/p2_bridge_eval.sh; in chord_sr / mppe, BRIDGE_DONE_x86
```

Bài học:
- JAX trên GPU NVIDIA nhân ma trận bằng TF32. Muốn so "fp32" phải `jax.default_matmul_precision("float32")`.
- Policy train mixed-precision → lệch 7e-3 so với fp32 là không tránh được. Phải kiểm bằng **vòng kín** (success rate), không chỉ bằng sai khác số.
- Khoá metric là `metrics["evaluation/chord_sr"]`, không phải `success_rate`.

---

## 4. Track 1 (M3) — người + vật từ video exo → parquet Kaggle

**Tiến trình điểm** (cm, thấp = tốt; baseline NVIDIA CD-H 15.6 / CD-O 23.2):

| Bản | Thay đổi chính | CD-H | CD-O |
|---|---|---|---|
| v1 | MoGe + SAM2 + MediaPipe → fit MHR; vật = mặt nhìn thấy + ICP | 40.59 | 80.38 |
| v2 | hiệu chỉnh tỉ lệ depth theo nền, số hạng bề mặt khi fit | 34.91 | 67.49 |
| v3 | kẹp \|z_vật − z_người\| ≤ 0.3 m | 34.91 | 47.74 |
| v4 | thân NLF | 19.36 | 61.46 |
| v5/v6 | chở vật v3 sang thân v4 (`variant_transport`), sửa nhận diện vật, trung bình ±7 frame | 19.28 | 31.92 |
| v7 | **thân SAM 3D Body** | **15.46** | 30.89 |
| v8 | vật FoundationPose (mesh SAM 3D Objects) | 15.47 | 42.91 (hỏng) |
| v9s | **vật CARI4D chính thức** chở sang thân sm9, chọn theo luật tiếp xúc + probe từng episode | 15.47 | 27.58 |
| v10j | v9s + sửa scale mesh theo hình chiếu/mask | 15.47 | **27.48** |

### 4.1 Perception cơ sở (v1–v6)

```bash
# [server] 1 episode end-to-end (thư mục $W/m3, venv m3)
cd $W/m3 && bash m3_track1.sh 9           # run_perception → fit_mhr_keypoints → object_from_depth → pack
# [server] 30 episode, giữ point map để lặp nhanh phần fit
EPISODES="$(seq -s ' ' 0 29)" nohup setsid bash m3_perception_all.sh > outputs/perc_a.log 2>&1 &
# fit + vật bản v2 / v4 (khoá theo episode, chạy nhiều worker)
nohup setsid bash m3_v2_batch.sh > outputs/v2_a.log 2>&1 &
nohup setsid bash m3_v4_batch.sh > outputs/v4_w1.log 2>&1 &      # NLF: nlf_body.py → fit --clouds clouds_nlf.npz
# sửa vật bị nhận nhầm (ví dụ ep6 bàn ủi)
.venv/bin/python track1_submit/redetect_object.py --run outputs/ep06 --max-area 0.006      # (dựng lại; cờ theo RUNLOG)
```

### 4.2 Thân SAM 3D Body (v7)

```bash
# [server] env sam3db; MOMENTUM_ENABLED=0 → dùng mhr_model.pt TorchScript
cd $W/m3 && MOMENTUM_ENABLED=0 PYTHONPATH=$W/video_to_data/reconstruction/modules/v2d_sam3d_body/lib \
  $W/sam3db/.venv/bin/python track1_submit/sam3d_body_run.py --run outputs/ep03 \
  --weights checkpoints/sam3d_body --mhr checkpoints/mhr/mhr_model.pt -o mhr_fit_s3d.npz
# làm mượt 9 frame + chở vật cũ sang
.venv/bin/python track1_submit/body_from_fit.py --src outputs/track1_episodes_v4 --fit mhr_fit_s3d.npz --smooth 9 \
  --fit-out mhr_fit_s3d_sm9.npz -o outputs/var_s3d_sm9
```

### 4.3 Vật: SAM 3D Objects → FoundationPose → CARI4D (v8–v9)

```bash
# [server] đầu vào FP (venv v2dhost vì cần v2d.common) + mesh SAM 3D Objects + FP cho cả clip (1 worker, chờ VRAM)
$W/v2dhost/.venv/bin/python track1_submit/prep_fp_inputs.py --run outputs/ep03
EPISODES="0 1 2 3" nohup setsid bash obj_batch.sh > outputs/obj_w1.log 2>&1 &          # = server/m3_obj_batch.sh
#   bên trong: sam3d_obj_inputs.py → docker v2d_sam3d image_to_mesh → make_fp_mesh.py --faces 20000
#              → python -m v2d.foundation_pose.docker.run_video_to_poses ... --backend nvlabs_pytorch

# [server] CARI4D chính thức (MoGe2 → SAM 3D Body → FP → CoCoNet → refine theo tiếp xúc), pool 2 slot lịch sự
setsid -f bash c4d_pool.sh 6 7 1 0 2 25 28 > /dev/null 2>&1        # = server/m3_c4d_pool.sh, gọi cari4d_run.sh
#   cari4d_run.sh: cari4d_inputs.py → run_pack_masks → v2d.cari4d.docker.run_inference --skip_weight_download
#                  → cari4d_export.py (trong container) → cari4d_fit.npz
bash c4d_export_cpu.sh                                               # export bằng CPU khi GPU kín

# [server] ghép v9: vật CARI4D chở sang thân sm9 (Umeyama), luật tiếp xúc ≤ 0.3 m, đóng gói
cd $W/m3 && BASE=outputs/var_v8a bash m3_v9_assemble.sh v9s          # = server/m3_v9_assemble.sh
```

### 4.4 Hậu xử lý v10 + probe Kaggle

```bash
# [server] v10j = v9s + sửa scale vật theo hình chiếu
cd $W/m3 && .venv/bin/python track1_submit/variant_silscale.py --src outputs/var_v9s \
  --k 4:0.74,8:0.73,18:0.75,20:0.79,23:0.78,6:0.82,17:0.53,9:0.90,12:0.91,15:0.88,19:0.89 --how scale -o outputs/var_v10j

# [laptop] đóng gói trên server → tải về → KIỂM PAR1 + kích thước → nộp → in điểm (ghi outputs/m3/kaggle_probes.log)
bash track1_submit/kaggle_probe.sh v10j "silscale best"                         # mặc định chỉ CD-O
METRICS="cd-h cd-o acc-h acc-o pen" bash track1_submit/kaggle_probe.sh v10j "final v10"
# bản cũ (biến thể z-scale qua m3_variant.sh):  OBJ_B=1.0 OBJ_C=0.3 bash track1_submit/kaggle_try.sh v3 1.0
```

File nộp: `outputs/m3/track1_submission_v9.parquet` (v9s), `outputs/m3/track1_submission_v10.parquet` (v10j).

Vì sao tốt / bài học:
- **Đọc code chấm trước**. `CD-O.py` fit **một** Sim(3) trên thân ở frame chấm đầu rồi áp cho cả episode, nên vật phải nhất quán với **thân**. Do đó "chở vật sang thân" (Umeyama/transport) thắng mọi cách tối ưu vật riêng lẻ.
- **Điểm là trung bình theo episode** → probe tráo nhóm/1 episode trên Kaggle cho biết đóng góp chính xác từng episode (ep8 +48 cm, ep17 +26 cm, ep10 −13.6 cm…). Thiên lệch theo tập test là có thật; đã ghi chú trong RUNLOG.
- IoU 2D cao **không** bảo đảm đúng độ sâu: vật mảnh/vòng hula lấy depth nền (ví dụ ep19 lệch 2 m). Cần kiểm khoảng cách vật ↔ thân (`diag_contact.py`).
- Thay thân (NLF → SAM 3D Body) là đòn bẩy lớn nhất cho CD-H; thay vật (CARI4D) cho CD-O. Hậu xử lý sau đó gần như cạn: v10 chỉ được −0.10 cm, và mọi chỉnh độ sâu theo tay đều hại.
- Luôn kiểm file trước khi nộp (PAR1 đầu/cuối, kích thước). Một file lỗi từng tốn 1 lượt nộp.

---

## 5. Demo A — video điện thoại → hai tay Sharpa (không MANO / SAM 3)

**Kết quả**:

| SEQ | Dữ liệu | chord_sr | MPPE |
|---|---|---|---|
| selftest_box | 21 khớp tay của mẫu NVIDIA, tự retarget | **99.8 %** | 0.50 cm |
| phone_tissue_s15 | clip iPhone mẫu NVIDIA | 65.6 % | 8.8 cm |
| userclip2z | clip user, 2 tay, reference đã sửa | **73.2 %** | 11.5 cm |
| userclip2 | (reference sai — tay lật gương) | 85.0 % | 4.5 cm |
| ar1105, userclip1/3f/4f/2f… | 1 tay / tham chiếu yếu / chirality | 0 % | — |

```bash
# [server] 1) perception → recon.npz + overlay.mp4 (venv m3)
cd $W && HF_HOME=/data2/huyhoang/hf_cache m3/.venv/bin/python phone_demo/hands_object_from_video.py \
  --video data/phone/user_clip2.mp4 --object "a brown cardboard box" --box-size 0.155 0.10 0.04 --stride 2 \
  --right-on right --box-up-axis 2 --out outputs/phone_demo/clip2v_recon            # (cờ theo RUNLOG 16/11)
#   bệ đỡ đứng yên (clip 4 tuýp kem):  --support-object "a brown cardboard box" --support-size 0.155 0.10 0.04

# [server] 2) retarget → reference → train → eval → render (venv flash_chord tự kích hoạt)
SEQ=userclip2z RECON=$W/outputs/phone_demo/clip2z_recon/recon.npz RETARGET_ARGS="--smooth 15 --w-prev 0.1 --max-pen 0.005" bash phone_demo.sh retarget
SEQ=userclip2z bash phone_demo.sh replay            # XEM outputs/phone_demo/userclip2z/reference.mp4 trước khi train
SEQ=userclip2z nohup setsid bash -c "bash phone_demo.sh train && bash phone_demo.sh eval && bash phone_demo.sh render" \
  > outputs/phone_demo/userclip2z.log 2>&1 &
# hàng đợi nhiều SEQ, tự chờ GPU trống ≥ 7 GB
nohup setsid bash phone_queue.sh userclip3s userclip4s > outputs/phone_demo/queue.log 2>&1 &

# [server] video kiểm 4 ô (src cam + world top/side/front) — bắt lỗi chiều sâu mà overlay 2D che mất
m3/.venv/bin/python phone_demo/viz_recon4.py --recon outputs/phone_demo/clip2v_recon --span 0.7
/usr/bin/ffmpeg -i outputs/phone_demo/clip2v_recon/viz4.mp4 -c:v libx264 -pix_fmt yuv420p clip2v_viz4.mp4
```

Biến môi trường của `phone_demo.sh`:
- `SEQ`, `RECON`, `SELFTEST=1`, `RETARGET_ARGS`
- `WORLDS` (512), `STEPS` (20M), `EVAL_WORLDS`
- `CAM_POS`/`CAM_TGT` (camera render)
- `REPLAY_ARGS` (gain VOC cho bước replay), `TRAIN_ARGS`, `RENDER_FRAMES`

Vì sao tốt / bài học:
- **Dấu z của MediaPipe world landmarks = +1** (`--mp-z-sign 1`). Tự đoán theo depth bị sai khi ngón khuất sau hộp → tay robot lật gương. Đây là lỗi user phát hiện ("reference sai").
- **Tay đi vào/rút ra** (`--retreat 0.2`). Đầu/cuối clip không thấy tay thì `np.interp` giữ tư thế ôm hộp → reference sai.
- **Nổ mô phỏng với vật dẹt/mảnh**: VOC dùng quán tính trung bình, nên mất ổn định khi d·dt·(I_mean/I_min) > 2. Cách sửa: gain replay thấp (k 2500/d 100) và `--inertia-ratio 1.5` khi train.
- **Hệ số mét theo IoU hình chiếu** (patch `iou_scale_patch.py`): ICP e/k thiên về k lớn → khung hộp nhỏ 15–20 %, tay lọt vào hộp. Chọn k theo IoU với mask SAM2 frame đầu thì khớp.
- Chọn chiều sâu tay theo chirality từng frame cho reference "nhìn đúng hơn" nhưng train **0 %** ở cả 4 bản (A/B đã loại trừ yếu tố quán tính). Giữ dấu chung +1: một reference nhất quán quan trọng hơn từng frame đúng.

---

## 6. Track 3 — camera ego + tay tự dựng → policy Sharpa (pose vật mocap)

**Kết quả** (20M step, 512 world, ~35–50 phút/episode):

| Episode (task) | chord_sr | MPPE | Ghi chú |
|---|---|---|---|
| **ep11** Cup_Stack | **87.7 %** | 2.57 cm | neo camera bằng mọi vật + IoU từng vật; bệ đỡ tự động 2.9 cm |
| **ep44** Pan_Solo (xoay 24°) | **81.8 %** | 2.01 cm | cùng nồi với ep41 |
| **ep21** Water_Can_Blue_Cup | **80.7 %** | 2.61 cm | sau khi sửa prompt bình tưới |
| ep41 Pan_Solo (xoay ~90°) | 0 % | 7.18 cm | task khó: nghiêng ~90°, 2 tay, cán dài |
| ep12 Cup_In_Dish_Rack | 0 % | 26.2 cm | cốc úp ngược, lật 180° trong tay |
| ep31 Brush_Dishrack | 0 % | 19.7 cm | chổi cầm sẵn từ frame 0, không nằm trên bàn |
| ep0/ep2 Pot_with_lid | bỏ | — | 2 vật cùng di chuyển, nắp nằm trên nồi lúc đầu |
| ep40 Dustpan_Solo | dừng | — | overlay lệch có hệ thống (nghi hệ mesh ≠ hệ mocap) |

```bash
# [server] 1) dựng: khung hình cam_a khử méo 0.5× + depth stereo + SAM2 mọi vật + MediaPipe + camera VO + neo mocap
cd $W && m3/.venv/bin/python track3/ego_recon.py --episode 11 --out outputs/track3/ep11      # [--object beige_cup] [--faces 4000]
#   → outputs/track3/ep11/{frames,depth,sam2,hands2d.npz,recon.npz,report.json}; xem report.json:
#     camera_anchor_iou, camera_icp_mm_median (< 15 mm tốt), camera_track_ok_frac, hands.*.visible_frac

# [server] 2) video kiểm 4 ô (mesh tại pose mocap chiếu qua camera đã giải — trùng vật thật ⇒ camera đúng)
m3/.venv/bin/python track3/viz_ego4.py --recon outputs/track3/ep11
# [server] (chẩn đoán) lệch thời gian mocap ↔ video: ICP 3D + IoU 2D theo độ lệch ±30 frame
m3/.venv/bin/python track3/sync_check.py --episode 41 --recon outputs/track3/ep41 --max-lag 30

# [server] 3) retarget + train + eval + render (camera render = camera ego frame 0 nhìn vào vật)
SEQ=t3ep11 RECON=$W/outputs/track3/ep11/recon.npz bash phone_demo.sh retarget
CAM_POS='[0.256,0.051,1.125]' CAM_TGT='[0.0,0.06,0.68]' nohup setsid bash phone_queue.sh t3ep11 > outputs/phone_demo/queue_t3ep11.log 2>&1 &

# [server] cả chuỗi cho nhiều episode (tự lấy CAM_POS/CAM_TGT từ recon.npz, chờ GPU ≥ 7 GB)
nohup setsid bash t3_batch.sh 44 40 21 > outputs/phone_demo/t3_batch4.log 2>&1 &
```

**Chọn episode trước khi tốn GPU** (khảo sát từ parquet, chạy trong m3 venv). Sim chỉ học tốt khi:
1. vật chính **nằm yên trên bàn ở đầu và cuối clip**;
2. **chỉ 1 vật di chuyển**;
3. góc xoay lớn nhất vừa phải (ep11 ~22°, ep44 24°; ep21 91° vẫn được).

Lật 180° (ep12/13/26/27/43) và vật cầm sẵn (ep31) đều thất bại.

Vì sao tốt / bài học:
- **Camera từ cảnh tĩnh, không từ vật**. ICP bám nồi chỉ đúng 39 % frame và trôi. VO stereo (ORB + depth + PnP RANSAC, loại vùng tay + vật) cho ~1300 inlier/frame.
- **Neo vào hệ mocap bằng MỌI vật + IoU riêng từng vật (½ từng vật + ½ hợp)**:
  - một cốc tròn không cho biết yaw;
  - hai cốc giống nhau đổi chỗ khi xoay 180° (IoU gộp không phân biệt);
  - nắp chồng nồi làm SAM2 lẫn nhãn (IoU hợp vẫn đúng).
- **Prompt Grounding DINO quyết định**. "a white pot" bỏ cán → neo lệch 180°. "a watering can" trả box của cốc xanh. Nay có cảnh báo khi box 2 vật trùng nhau (IoU > 0.7).
- **Bệ đỡ tự động**: cuối clip đáy vật cao hơn bàn > 1 cm → hộp `support_boxes` dưới đáy vật (cốc chồng cốc).
- **Lấp khe tay trong hệ vật** khi đang cầm (MediaPipe mất tay trái ~50 % frame ở ep41). `retarget_sharpa.py` dùng `fix_normals` + một dấu chung để không lật pháp tuyến thành trong của vật rỗng.
- **Chẩn đoán trước khi train lại**: `sync_check.py` loại giả thuyết lệch thời gian trong 2 phút. Video 4 ô chỉ ra lỗi mask/camera. Dừng train ngay khi `camera_icp_mm_median` xấu (tiết kiệm 45 phút GPU mỗi lần).

---

## 7. Track 3 — pose vật từ video bằng FoundationPose (không mocap)

**Kết quả** (AUC kiểu Kaggle, thế giới căn 1 lần theo cảnh đầu, chưa qua policy):

| Vật (episode) | AUC | Sai số tâm |
|---|---|---|
| cốc be / cốc xanh (ep11) | 0.989 / 0.969 | 1.3 / 2.4 cm |
| cốc xanh (ep12, ep21) | 0.982 / 0.960 | 1.8 / 2.2 cm |
| nồi (ep41 / ep44) | 0.882 / 0.608 | 1.8 / 4.1 cm |
| chổi (ep31) | 0.812 | 2.4 cm |
| giá bát (ep12 / ep31) | 0.795 / 0.720 | 2.6 / 2.3 cm |
| bình tưới (ep21) | 0.521 | 8.5 cm |
| xẻng (ep40) | 0.488 | 5.0 cm |

Trung bình ≈ 0.80. FoundationPose ~25–30 s/vật.

```bash
# [server] cần sẵn outputs/track3/epNN/{frames,depth,sam2} từ ego_recon.py
# mesh FP (venv m3 có fast_simplification) + video/depth/mask/intrinsics (venv v2dhost có v2d.common)
m3/.venv/bin/python track3/fp_prep.py --ep-dir outputs/track3/ep11 --objects blue_cup beige_cup --mesh-only
v2dhost/.venv/bin/python track3/fp_prep.py --ep-dir outputs/track3/ep11 --objects blue_cup beige_cup
# FoundationPose 1 vật (cwd reconstruction/, venv v2dhost)
D=$W/outputs/track3/ep11/fp/beige_cup
cd $W/video_to_data/reconstruction && . $W/v2dhost/.venv/bin/activate && python -m v2d.foundation_pose.docker.run_video_to_poses \
  --video_path $D/video.mp4 --depth_folder $D/depth --masks_folder $D/masks --camera_intrinsics_path $D/intrinsics.json \
  --mesh_path $D/mesh_fp.ply --poses_dir $D/poses --weights_dir $W/weights/foundationpose --backend nvlabs_pytorch \
  --reference_frame $(cat $D/reference_frame.txt)
# đo với mocap (hệ camera + thế giới căn kiểu Kaggle)
cd $W && m3/.venv/bin/python track3/fp_eval.py --ep-dir outputs/track3/ep11 --episode 11

# cả chuỗi nhiều episode (tự lấy danh sách vật từ parquet, thứ tự = nhãn SAM2)
nohup setsid bash t3_fp_batch.sh 11 21 41 44 40 12 31 > outputs/track3/fp_batch.log 2>&1 &
```

Vì sao tốt / bài học:
- FoundationPose + **depth stereo thật** (không phải depth đơn ảnh) + mesh scan cho cốc gần như hoàn hảo (ADD trung vị 6.5 mm).
- Pose FP là quaternion **w-first** (`v2d.common` ghi `[w,x,y,z]`); file nộp Track 3 lại dùng **xyzw**. Phải đọc code nguồn, đừng đoán.
- Đo theo đúng cách chấm (`align_initial_pose`) mới tách được lỗi neo camera khỏi lỗi FP. Đo trong hệ camera neo mocap làm ep44 trông tệ hơn thực tế.
- Điểm yếu còn lại: bình tưới (đăng ký sai ở frame 0–3), xẻng (nghi lệch hệ mesh), nồi khi camera bám kém.

---

## 8. Kaggle Track 3 — roster + file mẫu

**Phải chấp nhận luật cả 6 cuộc thi trên web trước** (user tự bấm):
- https://www.kaggle.com/competitions/v2d-challenge-track3-auc/rules
- cùng mẫu link cho `sp-sr`, `mp-sr`, `rpe`, `mppe`, `cd-o`

```bash
# [laptop] Kaggle CLI trong venv tạm (token đọc từ .env)
K="$TEMP/claude/kagglecli/Scripts/kaggle"; set -a; . ./.env; set +a
"$K" competitions files v2d-challenge-track3-auc
for c in auc cd-o; do mkdir -p data/track3_kaggle/$c; "$K" competitions download v2d-challenge-track3-$c -p data/track3_kaggle/$c; done
(cd data/track3_kaggle/auc && unzip -o *.zip); (cd data/track3_kaggle/cd-o && unzip -o *.zip)
# đưa lên server
bash server/ssh.sh "cat > $W/data/track3_kaggle/auc_sample.parquet" < data/track3_kaggle/auc/sample_submission.parquet
bash server/ssh.sh "cat > $W/data/track3_kaggle/cd-o_sample.parquet" < data/track3_kaggle/cd-o/sample_submission.parquet
# roster (episode → vật) rút từ row_id của sample CD-O (t3m_<ep>_<vật>_<i>_<đỉnh>) → $W/data/track3_kaggle/roster.json   (dựng lại)
```

Phát hiện:
- 20 episode chấm (1, 3, 5, 6, 8, 10, 14, 15, 16, 19, 20, 25, 28, 30, 32, 33, 35, 36, 37, 38), **chỉ có video**; 19/20 có 2 vật.
- **`wooden_spoon` có ở 8 episode nhưng không có mesh public** → phải tự dựng.
- Bài nộp = quỹ đạo rollout policy (evaluator chính thức) + mesh mỗi (episode, vật); quaternion xyzw; cần URL commit GitHub.

---

## 9. Đang làm (agent A / agent B, 18/11)

> Lệnh của phần này **sẽ được bổ sung khi các agent xong** — chưa ghi để tránh lệnh chưa chạy thật.

- **Agent A — perception**: lệnh đã chạy ở mục 9.A bên dưới.
- **Agent B — sim/policy**: lệnh đã chạy ở mục 9.B bên dưới.
- Chờ user: chọn mesh CD-O (scan hay tự dựng), repo + quyền commit/push cho URL commit.

### 9.A Agent A — perception không mocap cho 20 episode chấm (lệnh đã chạy, theo thứ tự pipeline)

Mọi lệnh là **[server]** trong `$W`, venv `m3/.venv` (gọi tắt `PY=m3/.venv/bin/python`). File nằm ở `track3/` và `server/` trên laptop, chép lên bằng `bash server/ssh.sh "cat > $W/track3/<file>" < track3/<file>` rồi `py_compile`.

**GPU dùng chung (yêu cầu user 18/11)** — tự động bên trong `ego_recon.py`, không cần gõ:
- `gpu_slot(need)` = chờ trống ≥ need + max(0, 9500 − VRAM datdang đang giữ) + 1000 MiB **không giữ khoá**, rồi lấy `flock outputs/.gpu_launch.lock`, kiểm lại, khởi động, chờ cấp phát (≤ 45 s) rồi nhả khoá (khoá chung với agent B).
- Nhu cầu: Grounding DINO + SAM2 2500 MiB; FoundationPose 4000 MiB (ở 640×480). SAM 3D Objects (~16 GB) **không bao giờ vừa** dưới mức chừa → không dùng.
- Ổ gốc server đầy 100 % (18/11) → docker gắn `-v $W/tmp_docker:/tmp`; đừng ghi file vào `/tmp` của host.

```bash
# 1. Chỉ chuẩn bị (khung hình cam_a khử méo + độ sâu stereo + Grounding DINO/SAM2 + MediaPipe) — dùng khi chưa có mesh vật
$PY track3/ego_recon.py --episode 35 --out outputs/track3/eval_ep35 --split evaluation --prep-only

# 2. Mesh wooden_spoon (không có mesh public) từ độ sâu stereo, CPU: thìa nằm yên trên bàn ở frame đầu
#    mặt bàn RANSAC cục bộ → dấu chân mask chiếu xuống mặt bàn (lưới 2 mm) → độ cao mặt trên từ stereo → mesh kín → gốc tâm hộp bao
CUDA_VISIBLE_DEVICES= $PY track3/spoon_mesh_stereo.py --ep-dir outputs/track3/eval_ep35 --label 1 --name wooden_spoon --out outputs/track3/meshes/spoon_try_ep35
cp outputs/track3/meshes/spoon_try_ep35/wooden_spoon.{ply,glb} outputs/track3/meshes/wooden_spoon/     # 31.8 × 6.2 × 2.9 cm, kín

# 3. Dựng không mocap 1 episode chấm (vật lấy từ data/track3_kaggle/roster.json; tự chạy FoundationPose nếu chưa có pose)
#    thế giới: z lên theo mặt bàn frame đầu (bàn ở z = 0.60), gốc xy dưới vật chính, camera = VO keyframe (khớp frame 0 / keyframe)
#    FP: docker v2d_foundation_pose trực tiếp, --target_width 640 --target_height 480, frame tham chiếu trong 15 frame đầu,
#        thìa: --reregister_iou_thresh 0.5 (mất bám khi lật nhanh)
#    hậu xử lý: giữ frame IoU hình chiếu ≥ 0.35 HOẶC ≥ 80 % hình chiếu nằm trong hợp mask mọi vật (SAM2 lẫn nhãn vật chồng nhau),
#               loại nhảy > 8 cm, chuẩn hoá đối xứng (cốc xoay trục / nắp 180°), nội suy slerp, đóng băng đoạn đứng yên, SavGol, hạ vật nằm yên về bàn
$PY track3/ego_recon.py --episode 1 --out outputs/track3/eval_ep1 --split evaluation
#    → outputs/track3/eval_ep1/recon.npz (khoá 1 vật cũ + objects / obj_pos_all / obj_wxyz_all (w-first) / obj_valid_all / mesh_paths_all / main_index)

# 4. Cả 20 episode chấm, tuần tự (episode có thìa chờ mesh thìa), kèm viz4 (mọi vật) + h264
nohup setsid bash t3_eval_recon.sh 1 8 10 14 19 20 25 28 30 38 3 5 6 15 16 32 33 35 36 37 > outputs/track3/eval_recon.log 2>&1 < /dev/null &
python3 track3/eval_summary.py 1 8 10 14 19 20      # tóm tắt: frame tốt / IoU / đứng yên mỗi vật, ICP kiểm tra, tay thấy được

# 5. Chẩn đoán pose 1 vật: viền mask SAM2 (xanh) + mesh tại pose FP (đỏ) [+ mocap qua camera (vàng) nếu có --episode public]
CUDA_VISIBLE_DEVICES= $PY track3/fp_overlay.py --ep-dir outputs/track3/eval_ep35 --object wooden_spoon --label 1 --frames 0 50 100 150 -o outputs/track3/diag/ov.jpg
CUDA_VISIBLE_DEVICES= $PY track3/viz_ego4.py --recon outputs/track3/eval_ep1      # video 4 ô: cam gốc + 3 góc thế giới, mọi vật

# 6. Mesh nộp CD-O (user chọn: scan public cho 9 vật + thìa tự dựng), cùng hệ vật với quỹ đạo
$PY track3/submit_meshes.py --variant scan          # → outputs/track3/submit_meshes/scan/episode_XXXXXX/<vật>.glb (đủ 39 cặp)

# 7. Kiểm chứng chế độ không mocap trên episode public (mocap chỉ dùng để chấm), bằng ĐÚNG hàm chấm của kit
#    (v2dlb.track3_pose: _align_registered_scene = 1 phép cứng theo cảnh đầu, rồi AUC / SP-SR / MP-SR / MPPE / RPE)
bash track3/nm_val.sh 11 21 41 44 40 12 31           # symlink frames/depth/sam2/fp từ epNN → nm_epNN, ego_recon --no-mocap, t3_score.py
$PY track3/t3_score.py --episode 11 --recon outputs/track3/nm_ep11
# Chế độ mocap (episode public, cho agent B kiểm task): cũng ghi khoá nhiều vật
$PY track3/ego_recon.py --episode 11 --out outputs/track3/ep11
# A/B 1 yếu tố (CPU, cùng pose FP): VO kf/chain × tiêu chí hợp mask — `--vo chain`, `--no-union`; `--fp-res full` (FP 1014×760, cần ~7 GB)
bash track3/ab_cpu.sh 11

# 8. Kiểm lật 180° của vật không đối xứng (thìa): bước xoay giữa 2 frame FP thô + trục quay trong hệ vật (so trục chính mesh)
CUDA_VISIBLE_DEVICES= $PY track3/spoon_flip_check.py --ep-dir outputs/track3/eval_ep32 --object wooden_spoon
#    sửa nằm trong ego_recon (SYM_FLIP: chọn liên tục trong {I, Rπ quanh trục chính}; loại bước > 50°) → chỉ cần hậu xử lý lại (CPU):
bash track3/repost_spoon.sh                         # 10 episode thìa, đo thay đổi vị trí / hướng / bước xoay lớn nhất
bash track3/repost_other.sh                         # 10 episode không thìa (bug bậc thang), đo thay đổi
CUDA_VISIBLE_DEVICES= $PY track3/fp_overlay.py --ep-dir outputs/track3/eval_ep32 --object wooden_spoon --label 2 --frames 30 75 140 240 --from-recon -o outputs/track3/diag/ov.jpg   # pose ĐÃ hậu xử lý (tím)
```

**Kết quả agent A** (perception không mocap, hàm chấm kit, căn 1 lần theo cảnh đầu, chưa qua policy):

| Episode public | AUC | SP-SR | MP-SR | MPPE (cm) | RPE (cm) |
|---|---|---|---|---|---|
| 11 cốc xanh + cốc be | 0.964 | 1 | 1 | 0.94 | 1.45 |
| 12 cốc xanh + giá bát | 0.934 | 1 | 1 | 1.53 | 1.26 |
| 21 cốc xanh + bình tưới | 0.914 | 1 | 1 | 1.34 | 1.43 |
| 31 chổi + giá bát | 0.799 | 1 | 1 | 2.13 | 3.14 |
| 40 xẻng | 0.775 | 1 | 1 | 2.60 | — |
| 41 nồi | 0.972 | 1 | 1 | 0.89 | — |
| 44 nồi | 0.975 | 1 | 1 | 0.73 | — |
| **TB** | **0.905** | **1** | **1** | **1.45** | |

20/20 episode chấm có `recon.npz` (IoU hình chiếu FP/mask phần lớn 0.75–0.97; thìa 0.67–0.76). Flag `outputs/track3/eval_spoon_final.flag` cho agent B.

Vì sao / bài học (agent A):
- **`cv2.fillPoly` với danh sách tam giác tô chẵn-lẻ** → mesh kín bị thủng ~½; mọi IoU hình chiếu cũ đều thấp sai. Tô từng tam giác (`raster_sil`).
- Kaggle căn thế giới theo **pose frame đầu của vật không đối xứng** → pose ban đầu sai (bình tưới đăng ký ở frame đang bay) làm sụp cả episode (AUC 0.006). Frame tham chiếu FP phải ở đầu clip.
- VO nối chuỗi t−1 → t trôi tịnh tiến ~6 cm / 13 s; khớp thẳng frame 0 / keyframe (90 % frame ep11 khớp frame 0) mới giữ được.
- Mask SAM2 hỏng khi vật chồng nhau (nắp đậy nồi, cốc lồng cốc) nhưng pose FP vẫn đúng → ở **đầu/cuối clip** nhận frame theo hợp mask mọi vật; ở **giữa clip** thì không (pose bị kéo sang vật kia: ep11 0.954 → 0.882), để nội suy. Luôn A/B từng yếu tố trước khi đổ lỗi cho thứ khác (độ phân giải FP không phải nguyên nhân).
- FoundationPose không tự bắt lại khi mất bám (vật mảnh lật nhanh, vật ra khỏi khung) → `--reregister_iou_thresh 0.5` cho thìa và bình tưới (ep21 AUC 0.60 → 0.915).
- Nhưng đăng ký lại làm **thìa dẹt (gần đối xứng gương) lật 180° quanh trục chính** — Kaggle không coi thìa là đối xứng → phải chọn tư thế tương đương liên tục theo thời gian; kiểm bước xoay giữa 2 frame (> 50°/frame = lỗi, không phải chuyển động thật).
- Code viết cho chế độ mocap ("giữ pose gần nhất" khi pose = 0) lọt sang chế độ không mocap thành bậc thang → mỗi khối hậu xử lý phải ghi rõ áp dụng cho chế độ nào.
- Prompt Grounding DINO quyết định tất cả: "a watering can" → cốc xanh; "a wooden board" → cả mặt bàn; 2 vật cùng prompt cần box khác nhau (`distinct_boxes`).
- FoundationPose bộ nhớ ∝ 252 giả thuyết × H × W → chạy 640×480 giảm ~2.5×.

### 9.B Agent B — task nhiều vật, train, evaluator chính thức, đóng gói (lệnh đã chạy, theo thứ tự pipeline)

Mọi lệnh là **[server]** trong `$W`. Script server nằm ở `server/` trên laptop, được chép lên `$W/` (lên bằng file tạm + `mv` khi script cùng tên đang chạy — ghi đè `cat >` lúc bash đang đọc là nguy hiểm).

**Quy tắc GPU dùng chung (bắt buộc, yêu cầu user 18/11)** — mọi bước dưới đều đi qua đây:

```bash
. $W/gpu_lock.sh; gpu_run 3000 <lệnh GPU>     # flock outputs/.gpu_launch.lock quanh [chờ VRAM → chạy → chờ 60 s cấp phát]; khoá chung với agent A
. $W/t3_gate.sh;  gate_ok && echo "được mở thêm 1 bản train"
# chính sách: $W/t3_gate_policy.sh (đọc lại mỗi lần kiểm) — free ≥ 7000 + max(0, 9500 − VRAM datdang) + 1000 MiB (+5000 cho 1 job FoundationPose
# khi chưa đủ 20 recon chấm); tối đa 1 bản train của $USER khi chưa đủ 20 eval_epNN/recon.npz, đủ → 2
```
`phone_demo.sh` tự bọc train (7000) / eval (5000) / render, replay (3000) bằng `gpu_run`, và để file tạm JAX/warp ở `$W/tmp` (ổ `/` dùng chung từng đầy 100 % → JAX lỗi "No space left on device").

**1. Recon nhiều vật** (episode public có mocap — chỉ để kiểm; episode chấm dùng `eval_epNN/recon.npz` của agent A):
```bash
m3/.venv/bin/python track3/make_multi_recon.py --recon outputs/track3/ep11/recon.npz --episode 11 --out outputs/track3/ep11/recon_multi.npz
```
Thêm `objects`, `obj_pos_all`, `obj_wxyz_all`, `obj_valid_all`, `mesh_paths_all`, `main_index`; `table_z` = đáy thấp nhất các vật ở frame đầu.

**2. Retarget nhiều vật → task FlashCHORD** (venv FlashCHORD, `phone_demo.sh` tự kích hoạt):
```bash
MULTI=1 SEQ=t3n11 RECON=$W/outputs/track3/nm_ep11/recon.npz RETARGET_ARGS='--declare-fps 20' bash phone_demo.sh retarget
# = python track3/retarget_multi.py --recon … --seq t3n11 --out outputs/phone_demo/t3n11/task --declare-fps 20 [--objects water_pitcher]
```
Mỗi vật 1 body cứng + URDF riêng (FlashCHORD nhận `object_urdf_paths` dài bằng `object_body_names`; tiếp xúc `part_id` = body + 1); tên body = tên vật roster (packer kiểm tên + thứ tự). **`--declare-fps 20`** (kèm `task.motion_speed=1.0` khi train) để evaluator không lấy mẫu lại → bước i = frame video i (mặc định 20 Hz × speed 0.5 cho ~2T bước, packer vẫn nhận nhưng lệch thời gian).

**3. Train → eval → render song song có cổng** (tham số train riêng từng SEQ trong `outputs/phone_demo/<SEQ>/train_args.txt`):
```bash
echo 'sim.njmax=1024 sim.nconmax=512 task.motion_speed=1.0' > outputs/phone_demo/t3n11/train_args.txt   # 2 vật tràn njmax 512
nohup setsid bash t3_mtrain.sh t3n11 t3n12 t3n41 > outputs/phone_demo/t3_mtrain_n.log 2>&1 < /dev/null &
nohup setsid bash t3_after20.sh t3s21r > outputs/phone_demo/t3_after20.log 2>&1 < /dev/null &              # thí nghiệm: chỉ chạy khi cổng mở 2 slot
```

**4. Evaluator CHÍNH THỨC → quỹ đạo nộp** (1 world, deterministic; ghi `episode_XXXXXX.parquet` có hash provenance):
```bash
echo '{"11": "/data2/huyhoang/v2d/outputs/phone_demo/t3n11/policy/policy_19999744.safetensors"}' > ck.json
gpu_run 3000 video_to_data/robotic_grounding/flash_chord/.venv/bin/python kit/v2d_submission_kit/examples/run_policy_evaluation.py \
  --checkpoints ck.json --results outputs/track3/submission_test/res_n11
```

**5. Chấm LOCAL kiểu Kaggle** (episode public, rollout vs mocap; dùng hàm của `metric_code/track_3/AUC.py`: căn cảnh đầu, đối xứng cốc/nắp):
```bash
m3/.venv/bin/python track3/submit_local_score.py --traj outputs/track3/submission_test/res_n11/episode_000011.parquet --episode 11 [--objects water_pitcher]
```

**6. 20 episode chấm (tự động)**:
```bash
# (t3_eval_chain.sh tự chạy 2 lượt: WAIT_FLAG=…/spoon_flip_fixed.flag EPS="3 5 6 15 16 32 33 35 36 37" và WAIT_FLAG=…/nonspoon_final.flag EPS="1 8 10 14 19 20 25 28 30 38")
nohup setsid bash t3_eval_chain.sh > outputs/track3/eval_chain.log 2>&1 < /dev/null &
touch outputs/track3/eval_spoon_final.flag      # (agent A) recon 20 ep bản cuối → t3_eval_train mới được khởi chạy episode chấm
touch outputs/track3/spoon_flip_fixed.flag      # (agent A) đã sửa FP lật thìa → lượt 10 ep thìa
touch outputs/track3/nonspoon_final.flag        # (agent A) recon không thìa bản cuối (sửa lỗi bậc thang) → lượt không thìa; ep1/ep8 train lại nếu đổi > 1.5 cm
```
`t3_eval_train.sh`: chờ `eval_epNN/recon.npz` + cổng → retarget (fps 20) → train (njmax 1024, speed 1) → eval → evaluator chính thức → `outputs/track3/submission/results/`.

**6b. Thí nghiệm khắc phục "thời gian thực" / 2 vật (slot 2, từng cái một)** — 1 dòng mỗi thí nghiệm vào `outputs/track3/exp_table.tsv`:
```bash
m3/.venv/bin/python track3/classify_objects.py        # vật "manipulated" / "resting" (dịch < 3 cm, xoay < 15°) mỗi ep chấm → outputs/track3/object_classes.json
nohup setsid bash t3_exp_chain4.sh > outputs/track3/exp_chain4.log 2>&1 < /dev/null &   # t3m21s (2 vật chậm, KEEP_STATE=1) → t3m21f (resume, thời gian thực +10M) → t3n11h (--heavy-resting 20) → t3m21L (40M)
# resume CHỈ từ checkpoint training_state (state_*.safetensors, cần KEEP_STATE=1 khi train bản gốc); file policy_* không resume được
# retarget_multi.py --heavy-resting 20 : vật nằm yên nặng 20 kg trong URDF (FlashCHORD không cho cố định body — gốc luôn FREE)
# = lần lượt: bash t3_exp.sh SEQ EP RECON "RETARGET_ARGS" STEPS "TRAIN_ARGS" [THR_OVERRIDE] [ghi chú]  (retarget → train → evaluator chính thức → chấm local)
# fine-tune: TRAIN_ARGS="task.motion_speed=1.0 training.resume=true training.checkpoint_path=<state_*.safetensors>",
#   STEPS=29999488 (phần còn lại phải chia hết cho 512 world), THR_OVERRIDE="[512,…,5120,29999488]" để vào thẳng chặng VOC 0
```

**Trạng thái dừng (18/11 15:34, user yêu cầu dừng train — chỉ chạy tiếp khi main báo "resume")**:
- Quỹ đạo chính thức đã có **4/20**: ep1, ep3, ep8, ep10 (`outputs/track3/submission/results/episode_*.parquet`). Không episode nào dở dang.
- Còn **16**: thìa 5 6 15 16 32 33 35 36 37; không thìa 14 19 20 25 28 30 38. Recon cả 20 đã là bản cuối (cờ `eval_spoon_final`, `spoon_flip_fixed`, `nonspoon_final` đều có).
- Thí nghiệm slot 2 chưa chạy: t3m21s → t3m21f → t3n11h → t3m21L (bảng hiện có: `outputs/track3/exp_table.tsv`).

Lệnh chạy tiếp (**[server]**, chỉ khi được phép; cả hai tự đi qua cổng VRAM + khoá GPU, tự bỏ qua episode đã có quỹ đạo):
```bash
ls outputs/phone_demo/.t3e*.running 2>/dev/null && echo "XOÁ cờ cũ trước nếu không còn tiến trình nào"   # cờ mồ côi làm hàng đợi kẹt
MAXJ=2 nohup setsid bash t3_eval_chain.sh  > outputs/track3/eval_chain.log  2>&1 < /dev/null &   # MAXJ=2 = 2 episode song song khi server trống (mặc định 1); slot 1: 9 ep thìa → 7 ep không thìa (ep1/ep8 tự xét train lại) → đóng gói scan (+recon)
EPS=6 WAIT_FLAG= MAXJ=3 nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_ep6.log 2>&1 < /dev/null &   # chạy lại 1 episode lẻ (vd ep6 bị kill) song song với chuỗi chính; WAIT_FLAG rỗng = không chờ cờ
# CHẠY LẠI SAU KHI USER CHO PHÉP (19/11): 2 bước cho mọi ep chấm — 13 ep chưa có trước, rồi train lại 7 ep bản 1 bước (bản cũ lưu ở submission/results_1stage/)
TWO_STAGE=1 RETRAIN=1 MAXJ=3 WAIT_FLAG= EPS="6 32 33 35 36 37 14 19 20 25 28 30 38 1 3 5 8 10 15 16" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_2stage.log 2>&1 < /dev/null &
bash t3_eval_only.sh 35 2stage   # chỉ đánh giá 1 ep đã train xong (bị dừng trước bước eval) → results/ + dấu .2stage
SEQP=t3L RES=$PWD/outputs/track3/submission/results_long FT_ITERS=39063 TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="36 14 35 33 20 5 19 32 6 25 38 3 8 15 1 10 16 30 37 28" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_long.log 2>&1 < /dev/null &   # từng ep một, bước 2 dài gấp đôi, ep tệ nhất trước, ghi results_long/ (không đè bản cũ)
bash t3_pack.sh outputs/track3/submission/results outputs/track3/submit_meshes/scan outputs/track3/submission/track3_submission_scan.parquet   # đóng gói khi đủ 20 (KHÔNG nộp)
nohup setsid bash t3_exp_chain4.sh  > outputs/track3/exp_chain4.log  2>&1 < /dev/null &   # slot 2: t3m21s → t3m21f → t3n11h → t3m21L
```
Kiểm PID trước khi dừng lại lần sau: vòng chính = cha 1 và KHÔNG có con `phone_demo.sh` (`ps -o pid,ppid,cmd -u $USER | grep t3_`); `setsid` tách tiến trình nên đừng đoán theo thứ tự PID.

**7. Đóng gói (KHÔNG nộp)**:
```bash
m3/.venv/bin/python track3/submit_prepare_kit.py --real                       # kit data/: sample Kaggle + roster 20 ep
m3/.venv/bin/python track3/submit_prepare_kit.py --test 11 --out outputs/track3/submission_test/k11   # kit thử trên ep public
COMMIT_URL=https://github.com/<org>/<repo>/commit/<sha> bash t3_pack.sh <results> outputs/track3/submit_meshes/scan <out.parquet> [<kit>]
```
Thử ep11 (2 cốc, recon không mocap): rc 0, 274 dòng (137 × 2), 2 mesh, không MESH WARNING. Bài chính = mesh SCAN (+ thìa dựng của agent A). Link commit để placeholder tới khi main commit/push.

---

## 10. Vì sao kết quả tốt — tóm tắt bài học

1. **Kiểm bằng hình 3D, không chỉ overlay 2D.** Video 4 ô (src cam + world top/side/front) lộ ngay tay lật gương, tay xuyên hộp, camera lệch. Overlay 2D trông vẫn "khớp" dù depth sai.
2. **Đọc code chấm điểm trước khi tối ưu.** Track 1: 1 Sim(3) theo thân frame đầu → vật phải bám thân. Track 3: căn 1 lần theo cảnh đầu, không rescale tịnh tiến → đo local đúng kiểu đó.
3. **Neo hình học + IoU riêng từng vật.** Camera theo cảnh tĩnh (VO), neo vào thế giới bằng tất cả vật cùng lúc, chấm ½ IoU từng vật + ½ IoU hợp. Cách này chịu được vật đối xứng, vật giống nhau và vật chồng nhau.
4. **Chọn task mà sim biểu diễn được.** Vật nằm yên trên bàn ở đầu/cuối, 1 vật di chuyển, xoay vừa phải. Ba task như vậy đạt 80–88 %; các task lật/cầm sẵn/2 vật di chuyển đều 0 %, dù perception tốt.
5. **Chẩn đoán trước khi train lại.** Mỗi lần train tốn 45–80 phút GPU. Một script chẩn đoán 2 phút (sync_check, diag_contact, ảnh mask) thường chỉ ra nguyên nhân thật: prompt sai, mask lẫn nhãn, nổ VOC.
6. **Dừng sớm run hỏng.** Nếu `report.json` báo camera ICP > 20 mm hoặc IoU neo < 0.3 thì kill train ngay, sửa rồi chạy lại.
7. **Probe từng episode khi điểm là trung bình.** Tráo 1 nhóm episode rồi nộp cho biết chính xác ai kéo điểm lên/xuống (Track 1 v9: chọn vật CARI4D theo từng episode).
8. **Thay mô hình mạnh đúng chỗ là đòn bẩy lớn nhất.**
   - Thân SAM 3D Body: CD-H 19.3 → 15.5.
   - Vật CARI4D: CD-O 30 → 27.6.
   - FoundationPose + stereo cho Track 3.

   Hậu xử lý sau đó chỉ còn lợi nhỏ.
9. **Reference nhất quán > reference "đúng từng frame".** Chirality từng frame cho 0 %, dấu chung +1 cho 73 %. Retreat, inertia floor, gain VOC thấp đều nhằm giữ mô phỏng ổn định.
10. **Vận hành GPU dùng chung một cách lịch sự và an toàn.** Hàng đợi chờ VRAM (`wait_free` có `return 0`), khoá theo episode (mkdir/flock), kill bằng PID, `py_compile` trước batch, không đưa token lên dòng lệnh docker.
11. **Ghi lại mọi thứ.** RUNLOG có lệnh + số + lỗi, nên mỗi lần quay lại đều biết chính xác bản nào tốt nhất và vì sao.

## Docker image v2d — lưu về thư mục user (12/2026)
```bash
# trên server: save → /data2/huyhoang/docker_images/*.tar (+ .txt ID), kiểm manifest rồi docker rmi (giải phóng docker dùng chung)
nohup setsid bash docker_move_v2d.sh > /data2/huyhoang/docker_images/move_v2d.log 2>&1 &
# cần dùng lại (FoundationPose docker / SAM 3D / CARI4D) → nạp lại trước:
docker load -i /data2/huyhoang/docker_images/v2d_foundation_pose_latest.tar
docker load -i /data2/huyhoang/docker_images/v2d_sam3d_latest.tar
docker load -i /data2/huyhoang/docker_images/v2d_cari4d_latest_orig.tar   # 2 tag: v2d_cari4d:latest, :orig
```

## Kiểm tra dung lượng Docker (server)
```bash
docker system df                      # tổng: image / container / volume / build cache, phần thu hồi được
docker system df -v                   # chi tiết từng image, container, volume
docker ps -as --format 'table {{.Names}}\t{{.Image}}\t{{.Size}}\t{{.Status}}'   # dung lượng từng container (lớp ghi + "virtual" gồm image)
docker images --format 'table {{.Repository}}:{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}' | sort -k2 -h   # image theo dung lượng
du -sh /data2/huyhoang/docker_images/*    # file tar image đã save về thư mục user
df -h /data2 /var/lib/docker              # ổ còn trống
```

## Track 3 — sửa độ cao recon (14/12) rồi train lại từng ep
```bash
m3/.venv/bin/python track3/recon_diag.py                          # chẩn đoán 20 ep: khe đáy mesh ↔ bàn, cờ NỔI (cảnh lơ lửng) / CẮM (vật lọt bàn)
m3/.venv/bin/python track3/recon_fix_z.py 1 3 5 6 8 10 14 15 16 19 20 25 28 30 32 33 35 36 37 38   # → eval_epNN/recon_fixz.npz
RECON_NAME=recon_fixz.npz SEQP=t3z RES=$PWD/outputs/track3/submission/results_fixz TWO_STAGE=1 MAXJ=1 WAIT_FLAG= \
  EPS="14 36 37 33 15 16 32 5 25 30 19 1 35 6 3 8 28 38 20" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_fixz.log 2>&1 < /dev/null &
# Train thêm ep yếu: recon đã sửa + seed khác (thư mục kết quả riêng, so bằng compare_results.py)
RECON_NAME=recon_fixz.npz SEED=7 SEQP=t3y RES=$PWD/outputs/track3/submission/results_fixz_s7 TWO_STAGE=1 MAXJ=3 WAIT_FLAG= \
  EPS="36 33 32 20 35 5 25 3" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_fixz_s7.log 2>&1 < /dev/null &        # lab_3
RECON_NAME=recon_fixz.npz SEED=13 SEQP=t3x RES=$PWD/outputs/track3/submission/results_fixz_s13 TWO_STAGE=1 MAXJ=1 WAIT_FLAG= \
  EPS="36 33 32 20" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_fixz_s13_4090.log 2>&1 < /dev/null &               # 4090
```

## Chuyển sang lab_3 (RTX 5090) — 12/2026
```bash
# server cũ: chép thẳng sang lab_3 (rsync, chạy lại được)
nohup setsid bash sync_to_lab3.sh > ~/sync_lab3.log 2>&1 &
# lab_3 không có /data2 → dự án ở ~/v2d (= /home/hoangpham/v2d), đổi đường dẫn:
bash ~/v2d/lab3_fix_paths.sh                     # /data2/huyhoang → /home/hoangpham trong file văn bản, symlink, .npz
bash server/ssh_lab3.sh "nvidia-smi"              # (laptop) chạy lệnh trên lab_3 qua WSL; --put ĐÍCH < file để tải file lên
```


## Track 3 — so sánh các bản train & chọn best-of (lab_3)
```bash
# So 5 thư mục kết quả theo từng episode (SR rồi AUC), ghi best_of.json
python3 track3/compare_results.py outputs/track3/submission   # thêm tên thư mục làm đối số để so cả results_fixz_s7/_s13
# Tay chạm vật (25/12, lab_3, ở ~/v2d): thử cách tính độ sâu tay trên bài public có mocap → sửa 20 bài chấm (recon_grip.npz, 13 giây) → đo lực kẹp của tay robot mẫu → train
m3/.venv/bin/python -W ignore track3/hand_depth_test.py public
OMP_NUM_THREADS=1 m3/.venv/bin/python -W ignore track3/hand_contact_fix.py
m3/.venv/bin/python -W ignore track3/grip_check.py tmp/rg/cu tmp/rg/snap   # tham chiếu từng bài: retarget_multi.py --recon … --out tmp/rg/snap<ep> --declare-fps 20 --tip-snap 0.03
RECON_NAME=recon_grip.npz RT_EXTRA="--tip-snap 0.03" SEQP=t3g RES=$PWD/outputs/track3/submission/results_grip TWO_STAGE=1 MAXJ=4 MAX_TRAIN=4 WAIT_FLAG= EPS="37 33 6 28" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_grip.log 2>&1 < /dev/null &
m3/.venv/bin/python track3/lift_check.py   # [lab_3] robot có thật sự nhấc vật không, lệch khỏi mẫu lúc nào (đọc results_best/)
m3/.venv/bin/python track3/robot_compare.py 37 t3z37 t3g37 outputs/track3/grip/ep37_robot.mp4   # [lab_3] video robot sau train: trước | sau, cùng góc nhìn, phát chậm 0.5x (~30 giây)
video_to_data/robotic_grounding/flash_chord/.venv/bin/python track3/obj_pen_check.py recon_grip.npz   # [lab_3] hai vật trong mẫu có xuyên nhau không, theo đúng khối va chạm của mô phỏng (CPU, ~100 giây)
m3/.venv/bin/python -W ignore track3/inhand_check.py recon_grip.npz   # [lab_3] vật có xoay/trượt trong lòng tay ở động tác mẫu không (dấu hiệu pose vật dựng sai; CPU, vài giây)
ROLL=-90 m3/.venv/bin/python -W ignore track3/g1_reach.py tmp/rg/snap28/ tmp/rg2/snap37/   # [lab_3] tay G1 có với tới động tác mẫu không (ROLL = góc gắn tay Sharpa cố định; CPU, 20 bài ~15 giây)
# Thìa bị lật 180° quanh cán (25/12): sửa mặt → chỉnh độ cao → sửa tay → recon_grip2.npz (cả chuỗi < 1 phút, CPU)
E="3 5 6 15 16 32 33 35 36 37"; m3/.venv/bin/python track3/spoon_side_fix.py recon.npz recon_side0.npz $E
m3/.venv/bin/python track3/recon_fix_z.py $E --src recon_side0.npz --dst recon_sidez.npz && m3/.venv/bin/python -W ignore track3/hand_contact_fix.py recon_sidez.npz recon_grip2.npz $E
m3/.venv/bin/python track3/spoon_side_view.py 35 tmp/thia35.jpg 20 recon_grip2.npz   # nhìn kiểm: cục đánh dấu của mô hình phải trùng cục trên ảnh
# train: lệnh ở trên với RECON_NAME=recon_grip2.npz SEQP=t3h RES=…/results_side EPS="33 35 37 3 6 5 36 15"; các bài không có thìa dùng recon_grip.npz (SEQP=t3g)
# Gom bản tốt nhất mỗi episode vào results_best/
cd outputs/track3/submission && mkdir -p results_best && python3 -c "import json,shutil,glob;[shutil.copy2(f,'results_best/') for e,d in json.load(open('best_of.json')).items() for f in glob.glob(f'{d}/episode_{int(e):06d}.*')]"
# [lab_3] đóng gói bản tốt nhất với link commit thật → tách file riêng cho bảng CD-O (cần data/track_3_mesh_sample_submission.parquet = sample_submission.parquet tải từ trang Kaggle track3-cd-o)
COMMIT_URL=https://github.com/YkYoa/v2d/commit/69decd7f1128c9439ef43b2633aacf16cddb98c5 bash ~/v2d/t3_pack.sh ~/v2d/outputs/track3/submission/results_best ~/v2d/outputs/track3/submit_meshes/scan ~/v2d/outputs/track3/submission/track3_best_final.parquet
cd ~/v2d/kit/v2d_submission_kit && ~/v2d/m3/.venv/bin/python ~/v2d/track3/make_cdo_file.py ~/v2d/outputs/track3/submission/track3_best_final.parquet
# [laptop] nộp Kaggle (CHỈ khi user duyệt): 5 bảng dùng file chung, bảng CD-O dùng file .cd-o
for m in auc sp-sr mp-sr rpe mppe; do <tmp>/kg/Scripts/kaggle competitions submit -c v2d-challenge-track3-$m -f outputs/track3/track3_best_final.parquet -m "best run per episode chosen by local evaluator"; done
<tmp>/kg/Scripts/kaggle competitions submit -c v2d-challenge-track3-cd-o -f outputs/track3/track3_best_final.cd-o.parquet -m "mesh file"
```

## FORM-HOI (nvidia/form-hoi, gated — chấp nhận điều khoản trên HF bằng tài khoản của HF_TOKEN)
```bash
# Tải tập con theo data/form_hoi/subset.txt (30 seq ~28 GB: hula hoop, xe đẩy, khối yoga, bàn tròn, hộp snack) → data/form_hoi/seq/<tên>/
cd ~/v2d && nohup setsid bash server/formhoi_fetch.sh > data/form_hoi/fetch.log 2>&1 < /dev/null &
tail -f data/form_hoi/fetch.log     # tiến độ; dòng cuối FORMHOI_FETCH_DONE
```

## Track 1 — chấm CD-H/CD-O local trên FORM-HOI (lab_3, ~/v2d/m3)
```bash
.venv/bin/python track1_submit/formhoi_cam_map.py <seq_dir>      # kiểm tra: camera edex c0..c7 ↔ front/back/left/right
# seq FORM-HOI + camera → "episode Track 1" giả lập (ep 100, 101, …) + file GT cho bộ chấm
.venv/bin/python track1_submit/formhoi_make_t1.py --root data/formhoi_t1 --start 100 <seq_dir>:back [<seq_dir2>:left …]
# pipeline Track 1 (MoGe + SAM2 + MediaPipe → MHR → vật từ depth) rồi chấm; moge = tiêu cự MoGe đoán, truek = calib thật
bash ~/v2d/server/t1_formhoi_run.sh 100 moge ; bash ~/v2d/server/t1_formhoi_run.sh 100 truek
cat outputs/formhoi/ep100_*/formhoi_eval.json                   # CD_H_cm, CD_O_cm, lỗi tâm vật, tỉ lệ kích thước vật
# bản cuối (như v7–v10): prep_clouds → SAM 3D Body → smooth_fit sm9 → obj_depth_rescale (vật về thang độ sâu thân) → chấm
# → formhoi_eval_final.json (cần dinov3 clone sẵn ở ~/.cache/torch/hub/facebookresearch_dinov3_main)
bash ~/v2d/server/t1_formhoi_s3d.sh 100
# nhiều episode tuần tự (baseline + bản cuối) rồi in bảng outputs/formhoi/summary.md
nohup bash ~/v2d/server/t1_formhoi_batch.sh 101 102 103 104 105 > outputs/formhoi/batch.log 2>&1 &
.venv/bin/python track1_submit/formhoi_summary.py
# video so sánh baseline | final chiếu lên camera thật (GT xanh, pred cam/hồng, có CD từng frame) — user muốn xem video mỗi lần cải thiện
# (cần imageio-ffmpeg trong m3/.venv: cài bằng robot_team uv)
bash ~/v2d/server/t1_formhoi_video.sh 100 101 102 103 104 105    # → outputs/formhoi/ep<N>_compare.mp4
# sửa episode SAM2 gán nhầm người thành vật (ep105): dò lại vật + người, rồi chạy lại từ đầu (cache MoGe/MediaPipe giữ nguyên)
.venv/bin/python track1_submit/redetect_object.py --run outputs/formhoi/ep105_moge --prompt "beige color square container." --max-area 0.03 --redo-person
rm outputs/formhoi/ep105_moge/clouds.npz; bash ~/v2d/server/t1_formhoi_run.sh 105 moge && bash ~/v2d/server/t1_formhoi_s3d.sh 105
# thử nghiệm cách đưa vật về thang thân (none/full/trans/per-frame) và vật dựng có clouds ± z-clamp → .tsv (kết luận: full + --guard 1.5)
bash ~/v2d/server/t1_formhoi_ablate_obj.sh 100 101 102 103 104
bash ~/v2d/server/t1_formhoi_obj_v2.sh 100 101 102 103 104 105
# mở rộng ep106–115 (make_t1 phải truyền lại đủ 16 seq:camera từ --start 100, xem bảng FORMHOI_T1.md)
nohup bash ~/v2d/server/t1_formhoi_batch.sh $(seq 106 115) > outputs/formhoi/batch2.log 2>&1 &
# lỗi vật theo thời gian: tách độ sâu / lệch ngang so với GT, để biết hỏng do tỉ lệ hay do mask
.venv/bin/python track1_submit/formhoi_obj_diag.py --run outputs/formhoi/ep107_moge --gt data/formhoi_t1/gt/episode_000107.json
# so tỉ lệ cũ (full) với đo thẳng depth (dep), có/không chốt, 4 ep song song → outputs/formhoi/ablate_guard.tsv (kết luận: --ref depth --guard 1.5)
bash ~/v2d/server/t1_formhoi_ablate_guard.sh $(seq 100 115)
# ep109: vật khuất sau người rồi bị gộp vào mask người → mồi SAM2 ở nhiều frame (≥60 frame/lần), rồi dựng lại vật + clouds
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1
.venv/bin/python track1_submit/redetect_object.py --run outputs/formhoi/ep109_moge --prompt "toy stroller." --min-area 0.002 --max-area 0.06 --redo-person --multi 60
rm outputs/formhoi/ep109_moge/clouds.npz; .venv/bin/python track1_submit/object_from_depth.py --run outputs/formhoi/ep109_moge -o outputs/formhoi/ep109_moge/object
.venv/bin/python track1_submit/prep_clouds.py --run outputs/formhoi/ep109_moge
# chấm lại bản cuối khi chỉ đổi bước vật (không chạy lại SAM 3D Body), rồi video bản cuối cũ | mới → ep<N>_ref.mp4
bash ~/v2d/server/t1_formhoi_refinal.sh $(seq 100 115)
bash ~/v2d/server/t1_formhoi_video_v2.sh 107 109 110 112
# CARI4D chính thức trên harness: build image cho RTX 5090 (CUDA 12.8; ~40 phút), rồi chạy với mesh của mình (own) / mesh GT (gt = cận trên)
nohup bash ~/v2d/server/cari4d_cu128_build.sh > outputs/cari4d_build.log 2>&1 &
nohup bash ~/v2d/server/t1_formhoi_c4d.sh own 102 105 107 109 113 > outputs/formhoi/c4d_queue.log 2>&1 &     # NEED_MB=20000 (mặc định): chờ đủ VRAM trống
bash ~/v2d/server/t1_formhoi_c4d.sh gt 102 105 107 109 113
# mesh kín tự dựng bằng SAM 3D Objects (nộp được): build image cho 5090 → mesh từ frame có mask vật lớn nhất (~1 phút/ep) → CARI4D với mesh cỡ gốc (s3draw; s3d = × tỉ lệ depth, kém hơn)
nohup bash ~/v2d/server/sam3d_cu128_build.sh > outputs/sam3d_build.log 2>&1 &
bash ~/v2d/server/t1_formhoi_sam3d_mesh.sh 102 105 107 109 113
bash ~/v2d/server/t1_formhoi_c4d.sh s3draw 102 105 107 109 113
bash ~/v2d/server/t1_formhoi_video_s3draw.sh 105 107 113        # video của mình | CARI4D + mesh SAM 3D
# lỗi vật theo thời gian của CARI4D so với của mình
.venv/bin/python track1_submit/formhoi_obj_diag.py --run outputs/formhoi/ep102_moge --gt data/formhoi_t1/gt/episode_000102.json --tracks object_track_s3d_full.npz,track_c4d_gt_obj.npz --glbs object.glb,object_c4d_gt.glb
# seq nào của harness đã nằm trong tập train của checkpoint CARI4D (chỉ chấm CARI4D trên seq KHÔNG nằm trong đó)
python3 track1_submit/formhoi_leak_check.py
# khâu nào của CARI4D làm vật trôi: lỗi tâm vật sau mask / FoundationPose / CoCoNet / refine theo thời gian (CPU)
.venv/bin/python -W ignore track1_submit/formhoi_c4d_stages.py --kind s3draw --eps 102,105,107,109,113
# thử sửa khâu FoundationPose: đăng ký lại mọi frame (image chỉ đổi 1 cờ, không dùng GT); chép khâu 1–4 từ s3draw nên chạy s3draw trước
bash ~/v2d/server/cari4d_regevery_image.sh
bash ~/v2d/server/t1_formhoi_sam3d_mesh.sh 101 108 112 114 && bash ~/v2d/server/t1_formhoi_c4d.sh s3draw 101 108 112 114
bash ~/v2d/server/t1_formhoi_c4d.sh s3dreg 101 102 108 109 112 113 114
bash ~/v2d/server/t1_formhoi_video_reg.sh 101 102 108 109 112 113 114        # video 3 khung: của mình | CARI4D cũ | CARI4D tìm lại vật mọi frame → ep113_reg.mp4
# kiểm chứng trên 7 seq mới 116–122, từ video gốc tới điểm và video (tự bỏ qua phần đã xong nếu chạy lại)
nohup setsid bash ~/v2d/server/t1_formhoi_fresh7.sh > ~/v2d/m3/outputs/formhoi/fresh7.log 2>&1 < /dev/null &
# chọn lại vật bằng một quy tắc chung cho mọi clip (tránh bắt nhầm đồ ở nền) và so mask với GT; ghi sam2_sel, không đè mask cũ
P=3 OUT=sam2_v4 bash ~/v2d/server/t1_formhoi_select.sh $(seq 100 122)   # 23 đoạn có GT, tự chấm mask
P=4 OUT=sam2_v4 bash ~/v2d/server/t1_real_select.sh $(seq 0 29)      # 30 đoạn thi, xem ảnh bằng mắt vì không có GT
# chạy lại cả quy trình bằng mask mới, ghi ra outputs/formhoi_sel (C4D=0 nếu chỉ cần cách của mình)
nohup setsid bash ~/v2d/server/t1_formhoi_selrun.sh 116 119 122 > ~/v2d/m3/outputs/formhoi_sel.log 2>&1 < /dev/null &
# quy trình tốt nhất trên 30 đoạn thi thật (không có GT nên không chấm, chưa đóng gói); chạy lại sẽ bỏ qua phần đã xong
nohup setsid bash ~/v2d/server/t1_real_run.sh > ~/v2d/m3/outputs/t1real.log 2>&1 < /dev/null &
nohup setsid bash ~/v2d/server/t1_real_retry.sh > ~/v2d/m3/outputs/t1real_retry.log 2>&1 < /dev/null &   # chờ lượt trên xong rồi chạy bù đoạn hỏng
bash ~/v2d/server/t1_formhoi_fixjumps.sh   # thử bước sửa giật trên 14 đoạn có GT, chỉ dùng CPU
bash ~/v2d/server/t1_formhoi_fixrot.sh      # thử bước giữ hướng vật (fix_rot.py) trên 14 đoạn có GT, chỉ CPU, ~1 phút
bash ~/v2d/server/t1_mesh_multi.sh formhoi 101 102 108 109 112 113 114 116 117 118 119 120 121 122   # dựng thêm mesh từ frame khác + chấm không cần GT
bash ~/v2d/server/t1_mesh_multi.sh t1real $(seq 0 29)   # như trên cho 30 đoạn thi, ~1 giờ
bash ~/v2d/server/t1_mesh_pool.sh formhoi 101 109 114 119 120 122; bash ~/v2d/server/t1_mesh_pool.sh formhoi 102 112 116 117 121   # chấm chéo mesh giữa các đoạn cùng vật (có GT), chỉ CPU, ~1 phút/nhóm
python track1_submit/mesh_pool.py outputs/formhoi/pool/101.log --test outputs/formhoi/mesh_judge.log   # kiểm luật chọn mesh với GT
for g in 0 3 6 9 12 15 18 21 24 27; do bash ~/v2d/server/t1_mesh_pool.sh t1real $g $((g+1)) $((g+2)); done   # chấm chéo 10 vật thi
bash ~/v2d/server/t1_mesh_swap.sh 0 3 6 9 12 15 18 21 24 27   # chỉ thay mesh hỏng nặng, bản cũ giữ trong old_mesh_*; in danh sách SWAP
bash ~/v2d/server/t1_real_run.sh 5 7 8 11 18 25   # chạy lại CARI4D cho các đoạn vừa thay mesh, ~2 giờ
bash ~/v2d/server/t1_real_pack.sh   # sửa giật + chỉnh hướng 30 đoạn → đóng gói track1_submission_v12.parquet (đổi tên: TAG=…) → video so với v10. Trước khi nộp thật phải đặt COMMIT=<url commit chứa code này>
bash ~/v2d/server/t1_sam2_large.sh t1real $(seq 0 29)   # v13: mask SAM2 large để vá chỗ small rơi mảng (sam2_v6), ~2 giờ; kiểm trên đoạn có GT: thay t1real bằng formhoi, $(seq 100 122)
nohup setsid bash ~/v2d/server/t1_real_v13.sh > ~/v2d/m3/outputs/v13.log 2>&1 < /dev/null &   # v13: chạy lại các đoạn có mask đổi (ep27) → đóng gói track1_submission_v13.parquet + video. Đừng chạy cùng lúc với lệnh trên
python track1_submit/smooth_test.py 113 9 15 31   # thử cửa sổ làm mượt thân trên đoạn có GT (kết luận: giữ 9)
# [laptop] nộp Kaggle (CHỈ khi user duyệt): cài CLI rồi nộp 5 chỉ số; file phải được đóng gói với COMMIT đúng
python -m venv <tmp>/kg && <tmp>/kg/Scripts/python -m pip install kaggle pip-system-certs; set -a; . ./.env; set +a
for m in cd-h cd-o acc-h acc-o pen; do <tmp>/kg/Scripts/kaggle competitions submit -c v2d-challenge-track1-$m -f outputs/m3/track1_submission_v14_final.parquet -m "v14"; done
# video của mình | vật CARI4D
.venv/bin/python track1_submit/formhoi_video.py --run outputs/formhoi/ep107_moge --gt data/formhoi_t1/gt/episode_000107.json --var "cua minh:mhr_fit_s3d_sm9.npz:object_track_s3d_full.npz" --var "vat CARI4D (mesh GT):mhr_fit_s3d_sm9.npz:track_c4d_gt_obj.npz:object_c4d_gt.glb" -o outputs/formhoi/ep107_c4d.mp4
```

Track 1 v14: bước CUỐI cho mọi file nộp (giảm giật + tách tay khỏi vật), chạy ở lab_3 `~/v2d/m3`, chỉ CPU. Đổi độ sâu xong thì chạy lại, trước khi nộp nhớ đổi `code_commit_url`.
```bash
source .venv/bin/activate; pip install --target outputs/t1pen/site numba          # cài numba riêng (1 lần), không đụng .venv
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH=outputs/t1pen/site:$HOME/v2d/server
python ../server/t1_pen_apply.py --in outputs/track1_submission_v13_final.parquet --out outputs/track1_submission_v14_pen.parquet --jobs 8   # ~15 phút, 8 nhân
python ../server/t1_pen_floor.py                                                   # PEN và gia tốc của dữ liệu thật = mức thấp nhất hợp lý
python ../server/t1_pen_video.py --ep 22 --start 100 --max 200 --slow 0.5 --old outputs/track1_submission_v13_final.parquet --new outputs/track1_submission_v14_pen.parquet -o outputs/t1pen/video/ep22_v13_v14.mp4   # video trước/sau
```

## G1 + Sharpa — từ động tác mẫu Track 3 sang robot thật (lab_3, ~/v2d)
```bash
m3/.venv/bin/python g1/make_urdf.py --lean 0          # ghép G1 (chân + eo khoá) + 2 tay Sharpa → 1 URDF 58 khớp; ADAPTER trong file = bề dày tấm đỡ tay
F=video_to_data/robotic_grounding/flash_chord/src/flash_chord
cp g1/g1_sharpa.py $F/embodiments/; cp g1/g1_sharpa.yaml $F/configs/embodiment/; cp g1/g1_sharpa_flash_sac.yaml $F/configs/experiment/   # đăng ký robot mới với FlashCHORD
m3/.venv/bin/python g1/make_ref.py search tmp/rg/snap* tmp/rg2/snap*   # chọn 1 chiều cao bàn + độ nghiêng thân chung cho mọi bài (kết quả: 0.85 m, thẳng người)
m3/.venv/bin/python g1/make_ref.py make outputs/phone_demo/t3g28/task g1ep28 outputs/g1/ep28 --table 0.85   # mẫu tay bay → 58 khớp G1 (chọn chỗ đứng, giải khớp mượt, né bàn và thân) + báo cáo
m3/.venv/bin/python g1/check_ref.py outputs/g1/ep28 outputs/g1/ep37     # kiểm giới hạn khớp, tốc độ, chạm bàn, chạm thân
cd video_to_data/robotic_grounding/flash_chord; . .venv/bin/activate    # phát lại trong mô phỏng, quay video (replay=kinematic: chỉ động tác; replay=physical: có va chạm, vật có trợ lực)
PYGLET_HEADLESS=1 PYOPENGL_PLATFORM=egl python scripts/debug/replay.py "task.parquet='$HOME/v2d/outputs/g1/ep28/processed/sequence_id=g1ep28/robot_name=g1_sharpa'" task.motion_speed=1.0 replay=kinematic collision=kinematic action=residual_joint_position embodiment=g1_sharpa markers.enabled=false viewer.backend=mp4 viewer.headless=true viewer.num_frames=550 viewer.output_path=$HOME/v2d/outputs/g1/ep28_kin.mp4 "viewer.camera_position=[1.5,-1.3,1.75]" "viewer.camera_target=[0.3,0.0,0.95]"
cd ~/v2d; EP=ep28 nohup setsid bash g1_train.sh > outputs/g1/ep28_train.log 2>&1 &    # (server/g1_train.sh) train policy thầy 20M bước, phát chậm 0.5 → tự chấm + quay outputs/g1/ep28_p1.mp4
EP=ep28 STEP=eval bash g1_train.sh                                                        # chỉ chấm + quay lại từ checkpoint mới nhất
(. video_to_data/robotic_grounding/flash_chord/.venv/bin/activate; python g1/robust_eval.py ep28 white_pot --mass 0.3 0.6 1.0 --mu 1.0 0.6)   # cùng policy, chấm với nồi nặng hơn / trơn hơn (khối lượng thật của vật chưa biết)
EP=ep28 TAG=p2 INIT=outputs/g1/ep28/policy_p1/state_19999744.safetensors STEPS=40000000 DR_MASS=0.2,1.0 DR_MU=0.5,1.2 WAIT_MIB=17000 nohup setsid bash g1_train.sh > outputs/g1/ep28_p2.log 2>&1 &   # train tiếp với khối lượng + ma sát ngẫu nhiên (g1/run_dr.py), chỉ bắt đầu khi GPU trống ≥ 17 GB
python g1/robust_eval.py ep28 white_pot --tag p2 --mass 0.3 0.6 1.0 --mu 1.0 0.6      # (flash_chord/.venv) chấm bản p2 cùng 6 điều kiện
python g1/compare_video.py ep28 p1 p2 0.6 0.6 438                                     # (flash_chord/.venv) video trước/sau, cùng khối lượng + ma sát, mỗi bên một lượt
FP=video_to_data/robotic_grounding/flash_chord/.venv/bin/python                       # venv có MuJoCo
$FP track3/rest_pose_fix.py recon_final.npz recon_rest.npz                            # vật chưa ai cầm mà tự đổ → thế nằm vững khớp video nhất, một luật cho 20 bài (~10 giây; RA = "-" để chỉ kiểm)
$FP track3/retarget_multi.py --recon outputs/track3/eval_ep37/recon_rest.npz --seq t3r37 --out outputs/phone_demo/t3r37/task --tip-snap 0.03 --snap-human --snap-depth=-0.004   # recon đã sửa → mẫu tay bay
m3/.venv/bin/python g1/make_ref.py make outputs/phone_demo/t3r37/task g1ep37 outputs/g1/ep37 --table 0.85   # → mẫu G1
$FP g1/settle_check.py ep37                                                           # chốt chặn: vật ở frame 0 có tự đổ không (g1_two_stage.sh tự chạy bước này)
EP=ep37 DR_MASS=0.05,0.4 nohup setsid bash g1_two_stage.sh > outputs/g1/ep37_two.log 2>&1 &   # (server/g1_two_stage.sh) bài khác: p1 rồi p2 tự nối nhau
python g1/robust_eval.py ep37 wooden_spoon --tag p2 --mass 0.05 0.1 0.2 0.3 0.4 --mu 1.0 0.6   # (flash_chord/.venv) chấm 10 điều kiện; muốn nhanh thì chia --mass ra nhiều lệnh chạy song song (đừng chia --mu: dùng chung thư mục tạm)
python g1/compare_video.py ep37 p1 p2 0.1 1.0 296                                     # (flash_chord/.venv) video bước 1 | bước 2
EP=ep37 TAG=p3 INIT=outputs/g1/ep37/policy_p2/state_40000000.safetensors STEPS=60000000 DR_MASS=0.05,0.4 DR_MU=0.5,1.2 WAIT_MIB=17000 nohup setsid bash g1_train.sh > outputs/g1/ep37_p3.log 2>&1 &   # train tiếp bước 3 (~52 phút)
python g1/fail_phase.py ep37 wooden_spoon p2 0.1 1.0                                  # (flash_chord/.venv) hỏng lúc nhấc, lúc giữ hay sau khi đặt; vì lệch vị trí hay hướng
EP=ep6 DR_MASS=0.05,0.4 nohup setsid bash g1_two_stage.sh > outputs/g1/ep6_two.log 2>&1 &    # bài kế (nồi + thìa); mẫu tay: retarget_multi.py với recon_rest.npz → t3r6 → make_ref.py, như ep37
m3/.venv/bin/python g1/grip_slip.py outputs/phone_demo/t3r*                         # (CPU) cổ tay trong mẫu trôi bao nhiêu so với vật đang nắm; > 3 cm là đáng nghi
JOBS="ep37:1 ep37:2 ep37d:0 ep37d:1 ep37d:2" OBJ=wooden_spoon P1=ep37 nohup setsid bash server/g1_seeds.sh > outputs/g1/seeds.log 2>&1 < /dev/null &   # so hai cách train bằng nhiều seed (1 seed chênh tới 13 điểm nên không tin được); ep37d = mẫu làm bằng CALM=1
python g1/fail_when.py ep37 p2                                                        # (flash_chord/.venv) policy hỏng từ frame nào, vật lệch bao nhiêu theo thời gian
```

## Hẹn giờ dừng train (chạy trên từng server)
```bash
DRY=1 bash server/stop_at.sh now                                                      # chỉ liệt kê những bài sẽ bị dừng
nohup setsid bash server/stop_at.sh 06:00 > outputs/stop_at.log 2>&1 < /dev/null &    # dừng mọi bài GPU của mình lúc 06:00, để lại cờ outputs/.stop_gpu
rm -f outputs/.stop_gpu m3/outputs/formhoi_views/STOP                                 # xoá cờ khi muốn chạy lại
```

## Track 3 — công thức mới 25/12 (lab_3, ~/v2d): từ recon tới so sánh, theo thứ tự
```bash
m3/.venv/bin/python -W ignore track3/spoon_side_fix.py                                   # chọn đúng mặt thìa (recon → recon_side0)
m3/.venv/bin/python track3/recon_fix_z.py 3 5 6 15 16 32 33 35 36 37 --src recon_side0.npz --dst recon_sidez.npz   # sửa độ cao
m3/.venv/bin/python -W ignore track3/hand_contact_fix.py recon_sidez.npz recon_grip2.npz 3 5 6 15 16 32 33 35 36 37 # tay chạm vật (bài không có thìa: recon_fixz → recon_grip)
m3/.venv/bin/python -W ignore track3/grip_side_fix.py recon_buoc3.npz recon_grip3.npz    # ngón cái đúng phía của vật (recon_buoc3 = bản sau bước tay chạm vật)
m3/.venv/bin/python -W ignore track3/float_check.py                                      # tìm vật lơ lửng mà không ai cầm
bash server/t3_fp_rereg.sh eval 8 19 30; bash server/t3_rebuild_ref.sh rr_eval_ep 8 19 30 # FoundationPose bắt lại vật bị mất, rồi dựng lại mẫu
echo 3 > outputs/.t3_max_train                                                           # trần số bài Track 3 train cùng lúc
nohup setsid bash server/t3_final_queue.sh > outputs/track3/eval_train_final.log 2>&1 < /dev/null &   # train so công thức mới / cũ, cùng seed
m3/.venv/bin/python -W ignore track3/score_common_ref.py results_best results_grip results_final       # chấm mọi bộ bằng CÙNG một mẫu (dùng số này để so)
cd m3 && .venv/bin/python ../server/t1_decompose.py; .venv/bin/python ../server/t1_floor_test.py       # Track 1: tách nguồn sai số; thử chân chạm sàn
```

## Train Track 3 trên lab_1 (RTX 4090) và mô hình sửa khoảng cách Track 1
```bash
bash server/lab1_unpack.sh                                                            # [lab_1] giải nén gói script + recon từ lab_3, đổi đường dẫn, sao lưu bản cũ
HOLD= EPS="38 16 28 14" nohup setsid nice -n 5 bash server/t3_final_queue.sh > outputs/track3/eval_train_final.log 2>&1 < /dev/null &   # [lab_1] train lần lượt từng bài
nohup setsid bash server/lab1_watch.sh > outputs/track3/lab1_watch.log 2>&1 < /dev/null &   # [lab_1] VRAM trống < 4 GB thì tự dừng bài của mình
bash server/lab1_pull.sh "t3f:results_final:38 t3f:results_final:16 t3f:results_final:28 t3f:results_final:14 t3h:results_side:35 t3h:results_side:37"   # [laptop] chép bài xong từ lab_1 về lab_3 (tiền tố:thư mục:bài); chỉ bài results_final mới bỏ khoá
nohup setsid nice -n 5 bash server/t3_old20.sh > outputs/track3/eval_train_t3o.log 2>&1 < /dev/null &   # [lab_1] train nốt 13 bài bằng công thức cũ → submission/results_old20 (đủ 20 bài một công thức)
bash server/lab1_pull.sh "$(for e in 6 15 36 3 5 32 8 19 30 1 10 20 25; do printf "t3o:results_old20:%s " $e; done)"   # [laptop] chép từng bài xong về lab_3
STRIDE=4 bash server/t1_body_views.sh 2000 2226   # [lab_3] Track 1: trích thân người 227 góc nhìn FORM-HOI (train + val) để học sửa khoảng cách
(cd ~/v2d/m3; PYTHONPATH=../tmp/skl .venv/bin/python -W ignore ../server/t1_depth_train.py cv)    # kiểm chéo trên tập train
(cd ~/v2d/m3; PYTHONPATH=../tmp/skl .venv/bin/python -W ignore ../server/t1_depth_train.py val)   # chấm val đúng một lần theo luật đã ghi
cd ~/v2d && m3/.venv/bin/python server/t1_split.py && m3/.venv/bin/python server/t1_form_get.py 60   # [lab_3] chốt chia tập → tải chọn lọc FORM-HOI
cd ~/v2d/m3 && seq 100 122 | xargs -P 5 -I{} .venv/bin/python -W ignore ../server/t1_depth_extract.py {}   # trích số liệu độ sâu từng clip
.venv/bin/python -W ignore ../server/t1_depth_fit.py c4d; PYTHONPATH=../tmp/skl .venv/bin/python -W ignore ../server/t1_depth_rel.py   # cận trên, cách đơn giản, đường cong học
.venv/bin/python ../server/t1_views_list.py; cd ~/v2d && bash server/t1_body_views.sh 2000 2226        # danh sách 239 góc nhìn; bước GPU chỉ chạy khi Track 3 xong
```
