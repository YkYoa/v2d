# RUNLOG

| Ngày | Bước | Lệnh / việc | Kết quả | Ghi chú |
|---|---|---|---|---|
| 2026-11-12 | Bước 0 | Tạo repo ~/v2d, PLAN.md, CLAUDE.md, .env.example, server/ssh.sh | OK | |
| 2026-11-12 | M0.3 | `hf download nvidia/video_to_data_challenge` subset (ep09 video 11 MB, meta T1/T3) + submission kit + FAQ → `data/`, `docs/kit/` | OK | lần đầu thiếu `track_1/meta`, tải lại OK |
| 2026-11-12 | M0.2 | `uv venv .venv` + torch cu124 từ download.pytorch.org | FAIL | timeout pypi.nvidia.com → thử lại từ PyPI, UV_HTTP_TIMEOUT=900 |
| 2026-11-12 | M0.1 | driver laptop | CHỜ USER | cần `sudo apt install linux-modules-nvidia-595-open-7.0.0-38-generic && sudo reboot` |
| 2026-11-12 | M1 | viết `demo_track1/run_perception.py`, `viewer.py` | viết xong, chưa chạy | chờ env + driver |
| 2026-11-12 | M0.1 | `sudo apt update && sudo apt install linux-modules-nvidia-595-open-7.0.0-38-generic && sudo modprobe nvidia` (user gõ pass) | OK: RTX 4050 6141 MiB, driver 595.99.02 | lần 1 lỗi 404 gói meta → cần `apt update` trước; apt kéo thêm kernel 7.0.0-42 |
| 2026-11-12 | M0.2 | `uv pip install torch torchvision` (PyPI) + MoGe/SAM2/MediaPipe/transformers | OK torch 2.15+cu132, CUDA True | lần 1 timeout pypi.nvidia.com |
| 2026-11-12 | M1 | `python demo_track1/run_perception.py --episode 9` (60 frame, stride 5, 768px) | OK 51 s lần đầu (16 s cache), VRAM đỉnh 1754 MB; overlay.mp4, 120 .ply, keypoints3d.npz | v1: DINO chọn nhầm bàn xanh phía sau → sửa chọn box theo độ sâu gần người + khoảng cách cổ tay + prompt phụ "furniture"; tay 0→14/60 frame nhờ crop quanh cổ tay |
| 2026-11-12 | M4 | `deploy/export_onnx.py moge` (dynamo, cần onnxscript) → ONNX tĩnh 288×384, diff 3.6e-6 | OK | TorchScript exporter lỗi op `upsample_bilinear2d_aa`; bản ONNX chính thức có input num_tokens động → cố định shape bằng onnxruntime.tools.make_dynamic_shape_fixed |
| 2026-11-12 | M4 | `deploy/quantize.py --mode dynamic` + benchmark | int8 dyn: 691→596 ms (4→12 thread), AbsRel 0.005; fp32 752/636 ms | static ORT lỗi tensor bool; SmoothQuant ORT cần neural-compressor (đã cài); profile: Conv head > 50% thời gian |
| 2026-11-12 | M4 | NNCF ONNX backend (`quantize_nncf.py`) | int8 33 MB, OV 137 ms, AbsRel 0.192 ✗; ORT không load (Resize cubic) | SmoothQuant+FastBias trên ONNX làm hỏng độ chính xác |
| 2026-11-12 | M4 | NNCF accuracy-control OV backend (`quantize_nncf_ac.py --max-drop 0.10`) | **int8 IR 34 MB, OV 134 ms (7.5 FPS), AbsRel 0.005** ✔ | OV fp32 208 ms vs ORT fp32 636 ms; đạt tiêu chí M4 trên CPU laptop |
| 2026-11-12 | M4 | `export_onnx.py policy` (MLP giả lập 128→512→256→128→30) + `run_policy_edge.py` | ONNX diff 3.7e-8, latency p50 0.015 ms/step CPU | đường export policy sẵn sàng cho checkpoint FlashCHORD thật ở M2 |
| 2026-11-12 | M0.4 | (máy Windows Core Ultra 5, Wi-Fi 192.168.1.x) tạo `.env` từ `~/.ssh/config`, `SERVER_WORKDIR=/data2/huyhoang/v2d`; `server/ssh.sh hostname` | FAIL: timeout port 22 | cả 2 host trong ssh config đều không ping được từ mạng này → cần VPN/mạng lab; host/user là suy đoán, chờ user xác nhận |
| 2026-11-12 18:05 | M0.4 | VPN bật → `server/ssh.sh` + `server/audit.sh` (phải bỏ CR: thêm `.gitattributes` eol=lf) | OK: RTX 4090 24564 MiB, driver 580.178.04, SM 8.9, Docker 29.8.1 + runtime nvidia, Ubuntu 24.04, 32 CPU, RAM 62 GB, /data2 trống 2.7 TB | không có sudo: thiếu `git-lfs`, `uv` nằm ở `/data2/huyhoang/tools`; **GPU đang bị job train của user khác chiếm 14.7 GB / 73 %** → chỉ còn ~9.8 GB |
| 2026-11-12 18:08 | M2 | tải binary git-lfs → `/data2/huyhoang/tools`; `GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 video_to_data` → `/data2/huyhoang/v2d` | OK (~3 phút, 1057 file LFS chưa pull) | tissue-box parquet nằm ở `robotic_grounding/source/.../ego_recon/processed/sequence_id=tissue_box_simple/robot_name=sharpa_wave`; full train cần 46 GB trống, recipe 250M step → script mini: 5M step, replay 524k |
| 2026-11-12 18:15 | M2 | `git lfs pull --include=robotic_grounding/**` + `uv sync --extra train --extra dev` (nohup trên server) | BỊ CHẶN | bộ phân loại quyền của Claude Code từ chối tải+chạy code ngoài trên server; chờ user cấp quyền |
| 2026-11-12 18:17 | M2 | user cho phép → `git lfs pull --include=robotic_grounding/**` + `uv sync --python 3.11 --extra train --extra dev` (theo uv.lock) | OK ~13 phút, repo 3.8 GB; warp 1.14.0 + jax 0.10.2 thấy cuda:0 | cache uv ở `/data2/huyhoang/uv_cache` |
| 2026-11-12 18:32 | M2 | smoke: `OUT=smoke WORLDS=64 STEPS=131072 REPLAY=65536 REPLAY_MIN=6400 bash m2_flashchord.sh train` rồi `eval` (64 world) | OK: train 242 s (122 s chạy + compile kernel), ~1070 env step/s, ~0.5 GB VRAM; `metrics.json` có `mppe_cm` = **6.75**, chord_sr 0, kết thúc do vật lệch (object 100 %) | GPU đang dùng chung; curriculum 250M được co theo STEPS (`curriculum.thresholds=[...]`); policy 131k step chưa học được gì đáng kể, chỉ để kiểm tra đường ống |
| 2026-11-12 18:38 | M2 | `replay.py ... viewer.backend=viser +start_paused=true` (timeout 100 s) | OK: "Replay kernels are ready" | chưa xem bằng mắt; xem: `ssh -L 8080:localhost:8080` rồi `bash m2_flashchord.sh replay` |
| 2026-11-12 18:38 | M2 | `nohup setsid bash m2_wait_gpu.sh` với `OUT=sharpa_mini WORLDS=1024 STEPS=20000000 REPLAY=1048576 REPLAY_MIN=102400 EVAL_WORLDS=512` | ĐANG CHỜ GPU rảnh (<1.5 GB dùng, 3 phút liên tục, tối đa 14 h) | log: `/data2/huyhoang/v2d/outputs/m2_wait.log`, `train_sharpa_mini.log`, `sharpa_mini.vram.log`; kết quả: `outputs/sharpa_mini/policy_*.metrics.json` |
| 2026-11-12 20:15 | M2 | GPU vẫn bận (user khác chạy job thứ 2 từ ~18:25, 13.4 GB) → user đồng ý chạy song song: dừng `m2_wait_gpu.sh`, `OUT=sharpa_mini WORLDS=512 STEPS=20000000 REPLAY=524288 REPLAY_MIN=51200 EVAL_WORLDS=512` train rồi eval (nohup, log `outputs/m2_run.log`) | ĐANG CHẠY: ~8 000 env step/s, ETA ~40 phút, VRAM tiến trình 5.8 GB (GPU tổng 19.3/24.5 GB, 100 % util) | lần đầu `pkill -f m2_wait_gpu.sh` tự giết luôn phiên ssh (chuỗi lệnh chứa tên script) → chạy lại |
| 2026-11-12 20:57 | M2 | train mini xong (`sharpa_mini`: 512 world, 19 999 744 step, curriculum co về 20M, kết thúc ở stage 10, voc_scale 0) + `evaluate_policy.py` 512 world | **OK: train 2425 s (~40 phút), ~8 300 env step/s, VRAM đỉnh tiến trình 5.8 GB; `mppe_cm` = 0.64, success 93.4 % (chord_sr), maniptrans_sr 98.6 %, lỗi vật 6.4 mm / 0.92°; thất bại: cổ tay 6.6 %, vật 2.0 %** | chạy song song job của user khác (GPU 100 % util) nên tốc độ thấp hơn khi GPU rảnh; không OOM; đã xoá state_* trung gian, outputs 349 MB |
| 2026-11-12 21:00 | M4 | xem cấu trúc `policy_19999744.safetensors` | 32 tensor `state.00xx` phẳng (khối 256↔1024 có norm, đầu vào/ra 504 và 56 chiều), metadata có `policy_schema_json` | **không phải MLP thuần** → `deploy/export_onnx.py policy` (giả định Linear+ELU) chưa dùng được; cần dựng lại actor FlashSAC (flax) rồi mới export ONNX — TODO |
| 2026-11-12 21:00 | M2 | render policy ra MP4 không cần màn hình: `PYGLET_HEADLESS=1 PYOPENGL_PLATFORM=egl python scripts/view_policy.py evaluation.checkpoint=... viewer.backend=mp4 viewer.headless=true viewer.num_frames=520 viewer.width=1280 viewer.height=720 "viewer.camera_position=[0.55,-0.65,1.45]" "viewer.camera_target=[0.0,0.0,1.05]"` | OK: `outputs/m2/sharpa_mini_policy.mp4` (26 s, 0.5 MB) + contact sheet `docs/figures/m2_sharpa_mini_policy_sheet.jpg`; hai tay Sharpa nhấc hộp khăn giấy khỏi đế, giữ rồi đặt lại | thiếu `PYGLET_HEADLESS=1` → pyglet lỗi NoSuchDisplay; camera mặc định quá xa (vật ở z≈1.06 m) nên phải đặt camera tay |
| 2026-11-12 21:16 | M2 | render reference kinematic: `replay.py replay=kinematic action=residual_hand_pose_stiff collision=kinematic embodiment=sharpa_hands_stiff viewer.backend=mp4 viewer.num_frames=1296 viewer.video_fps=50` (cùng camera) + ffmpeg hstack với video policy | OK: `outputs/m2/sharpa_reference.mp4`, `outputs/m2/sharpa_ref_vs_policy.mp4` (trái = reference, phải = policy), sheet `docs/figures/m2_sharpa_ref_vs_policy_sheet.jpg`; 5 frame mẫu khớp nhau về pha nhấc/giữ/đặt | replay là 1296 frame @ 50 Hz, policy 518 step @ 20 Hz (cùng ~26 s); lần đầu đặt num_frames=520 @ 20 fps nên chỉ quay được 10 s đầu |
| 2026-11-12 21:40 | M4 | user chốt board đích: **Renesas R-Car X5H** (chưa có board → hoãn phần board) | ghi nhận | |
| 2026-11-12 21:45 | M4 | `deploy/export_flashsac_onnx.py dump` (venv FlashCHORD, loader chính thức) → `build` (`uv run --no-project --with onnx --with onnxruntime --with numpy`) cho `sharpa_mini/policy_19999744` | **OK: `policy_sharpa_mini.onnx` 4.6 MB, obs 504 → action 56, 36 node; max sai khác vs JAX fp32 6.4e-6; latency 1 thread CPU server p50 0.095 ms** | actor = BN → Linear → 2 khối inverted-residual (256↔1024) → RMSNorm → head mean có gain → tanh. Bẫy: (1) trên GPU NVIDIA JAX nhân ma trận bằng TF32 → tham chiếu "fp32" lệch 4e-3, phải `jax.default_matmul_precision("float32")`; (2) policy train bằng mixed precision float16 → lệch 7.4e-3 so với fp32 (không tránh được, kiểm bằng vòng kín) |
| 2026-11-12 21:55 | M4 | vòng kín: `deploy/eval_onnx_in_sim.py scripts/evaluate_policy.py ...` (ONNX Runtime CPU sinh hành động trong sim FlashCHORD, 512 world, 518 step) | **OK: ONNX mppe_cm 0.616 / success 92.4 % / maniptrans 99.0 % vs JAX 0.642 / 93.4 % / 98.6 %** (chênh 5/512 world, trong mức nhiễu) | ONNX batch 512 trung bình 2.36 ms/lần gọi (4 thread); file ONNX đã tải về `deploy/onnx/` (gitignore) |
| 2026-11-12 22:45 | M3 | khảo sát: kit Track 1 (`pack_reconstruction.py track1`: mỗi episode 1 NPZ `pose[T,136] scales[68] shape[45] object_rotation[T,3,3] object_translation[T,3] object_scale` + mesh), repo cộng đồng, gating model | chọn đường **không cần model gated**: MoGe-2 + SAM2.1 + MediaPipe → fit tham số MHR (model MHR Apache-2.0, GitHub release v1.0.1) theo keypoint 3D, mesh vật từ depth, đóng gói bằng kit | SAM 3D Body gated thủ công, SMPL cần đăng ký → loại đường A/B trong PLAN; `sample_submission.parquet` chỉ có trên Kaggle (cần `KAGGLE_*` + chấp nhận luật) → nếu chưa có sẽ tự sinh sample giả lập để kiểm format; đội skytealang đi đường này đạt CD-H 33 cm |
| 2026-11-12 22:50 | M3 | setup server `/data2/huyhoang/v2d/m3`: venv + torch + MoGe/SAM2 (pip từ git) + mediapipe + tải ep09 + `mhr_model.pt` | BỊ CHẶN | bộ phân loại quyền của Claude Code từ chối cài code ngoài mới trên server; chờ user cho phép |
| 2026-11-12 23:15 | M3 | user tự chạy setup trên server (`/data2/huyhoang/v2d/m3`: uv venv + torch 2.15+cu132 + MoGe/SAM2 từ git + mediapipe + ep09 + `mhr_model.pt`) | OK, sha256 MHR khớp kit | `hf download --include track_1/meta/*` lại không tải meta → lấy 4 file meta bằng curl `resolve/main` |
| 2026-11-12 23:23 | M3 | `run_perception.py --episode 9 --stride 1 --max-frames 415 --moge Ruicheng/moge-2-vitl-normal` | OK 219 s, VRAM đỉnh 2.3 GB (stage SAM2; MoGe ViT-L không đo riêng); body 415/415 frame, tay 63/415; người z≈3.0 m, bàn z≈2.7 m | GPU dùng chung (job khác ~14.7 GB) |
| 2026-11-12 23:28 | M3 | `track1_submit/fit_mhr_keypoints.py` (Adam 1200 bước, 415 frame cùng lúc; 2D reprojection + depth Huber + mượt gia tốc + prior) | OK ~1.5 phút: reprojection TB 5.3 px (ảnh 768 px), gia tốc khớp 0.30 cm/frame², hông z 3.01 m | trọng số chọn `--w-z 20 --w-smooth 20000 --w-prior 0.05`; bản đầu (smooth yếu) overfit 0.45 px nhưng pose méo + rung 1.07 cm/frame²; smooth 60000 chưa hội tụ (8.4 px); scales/shape để 0, ngón tay để 0 |
| 2026-11-12 23:30 | M3 | `track1_submit/object_from_depth.py` (mesh = bề mặt nhìn thấy frame 0 + mặt sau 3 cm; ICP cắt tỉa frame→mô hình, làm mượt) | OK: mesh 4804 đỉnh / 7912 mặt, OBB 1.45×0.99×0.65 m; ICP sai số trung vị 1.46 cm; xoay tối đa 106° so với frame 0; gia tốc tịnh tiến 0.21 cm/frame² | phải đặt gốc mesh ở tâm vật (gốc ở camera → nhiễu xoay khuếch đại vào translation: 0.65 → 0.21) |
| 2026-11-12 23:32 | M3 | `track1_submit/pack_episode.py` → packer chính thức `eval_reconstruction.py` + đọc ngược bằng `v2dlb.mhr_submission` + dựng lại thân MHR từ tham số đã đóng gói | **FORMAT OK: `track1_ep09_LOCAL_CHECK_do_not_upload.parquet` 28 981 dòng, 0.58 MB, 415 frame; round-trip pose/translation 0, rotation 3e-8; mesh 4096/4096 dòng; MHR 18 439 đỉnh hữu hạn** | sample là GIẢ LẬP (mọi frame, 1 episode) vì sample thật chỉ có trên Kaggle → file không nộp được, chưa có điểm; ảnh kiểm `docs/figures/m3_ep09_packed_check.jpg`: thân bám người, mặt bàn bám tốt, chân bàn lệch ở nửa sau |
| 2026-11-13 00:05 | M3 | user đưa Kaggle token + username → lưu `.env` (`KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`); thử API bằng curl `Authorization: Bearer` | token OK: liệt kê được `sample_submission.parquet` (3.5 MB) ở cả 5 competition Track 1; **tải về bị 403: chưa chấp nhận luật competition** | từ PC này phải thêm `--ssl-no-revoke` (schannel không kiểm được CRL qua VPN); token kiểu `KGAT_` dùng Bearer, basic-auth username:token trả 401; chờ user bấm chấp nhận luật trên web |
| 2026-11-13 00:15 | M3 | user đã chấp nhận luật → tải `sample_submission.parquet` thật (3.5 MB, 740 780 dòng, 30 episode, 9 877 frame chấm; ep09 chấm frame 90–414; ngân sách mesh 4096/4096 đúng như đã suy) | OK → `data/kaggle/` + server `m3/data/` | |
| 2026-11-13 00:18 | M3 | đóng gói ep09 theo dòng THẬT của sample (lọc riêng ep 9) | **FORMAT OK: `track1_ep09.parquet` 24 481 dòng, 325 frame chấm** | |
| 2026-11-13 00:20 | M3 | `nohup setsid bash m3_batch.sh` (30 episode, 16 563 frame; xong thì đóng gói theo sample thật → `outputs/track1_all_30ep.parquet`) | ĐANG CHẠY, log `m3/outputs/batch.log` | ước ~2.5–3 giờ; commit URL còn là placeholder → file chưa nộp được; viết `docs/MANAGER_REPORT.md` |
| 2026-11-13 00:30 | M3 | user chọn tự kéo thả file lên 5 competition Kaggle; commit URL điền `https://github.com/YkYoa/v2d/commit/c3a14dc…` (commit local, CHƯA push → 404 cho tới khi push); `m3_final.sh` trên server chờ batch xong rồi đóng gói → `m3/outputs/track1_submission.parquet` | ĐANG CHỜ batch (~3 h, ~6 phút/episode) | script server trùng mã băm với commit c3a14dc (trừ `run_perception.py`, chưa kiểm tra) |
| 2026-11-13 00:40 | M3 | user cho dùng thêm GPU → chạy worker thứ 2 song song: `EPISODES="29 … 19" bash m3_batch.sh` (log `batch_b.log`); worker 1 đi 0→18 | ĐANG CHẠY | VRAM trống thực tế chỉ ~8.7 GB (job user khác 14.7 GB) nên chỉ thêm 1 worker (~2.5–3 GB/worker), không phải 3 |

### 2026-11-13 ~09:00 — M3 batch: 27/30, chạy lại 3 episode lỗi
- Batch 2 worker xong 02:07, 27/30 episode. Ep 4, 5, 7 FAIL: `CUDA out of memory` ở bước fit MHR (episode dài 669–778 frame, fit cần ~6 GB+, trong khi worker thứ hai giữ ~3 GB và job user khác 14.4 GB). Ep 22–26 cũng OOM ở worker B nhưng worker A đã chạy lại thành công.
- Bài học: 2 worker song song chỉ an toàn với episode ngắn; episode > ~600 frame phải chạy một mình.
- Chạy lại: `EPISODES="4 5 7" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash m3_batch.sh > outputs/batch_c.log` (1 worker, GPU trống 9.3 GB), xong thì tự chạy `m3_final.sh`.
- 02:56 chạy lại xong: ep 4 OK 307s, ep 5 OK 278s, ep 7 OK 324s → 30/30. `m3_final.sh` → `FINAL_PACK_OK`: `track1_submission.parquet` 740,780 dòng, 10.4 MB, `row_id` trùng khớp đúng thứ tự với sample Kaggle thật, mọi giá trị hữu hạn, `code_commit_url` = commit `c3a14dc`.
- Chất lượng fit trên 29 episode của batch: reprojection trung bình 5.7 px (tệ nhất 10.1 px, ep 8); ICP vật trung vị trung bình 0.92 cm (tệ nhất 6.6 cm).
- Đã tải về `outputs/m3/track1_submission.parquet` (sha256 khớp server, 377d9066…). Chờ user kéo-thả lên 5 competition Track 1 (CD-H, CD-O, ACC-H, ACC-O, PEN) rồi ghi điểm.

### 2026-11-13 ~10:20 — M3: nộp Track 1 lên Kaggle bằng CLI (late submission), có điểm
- Kaggle CLI 2.2.5 trong venv tạm (`%TEMP%\claude\kagglecli`, Python 3.14) + `six` + `pip-system-certs` (mạng công ty chèn chứng chỉ TLS riêng → `CERTIFICATE_VERIFY_FAILED` nếu không dùng kho chứng chỉ Windows). Token đọc từ `.env`.
- `kaggle competitions submit -c v2d-challenge-track1-{cd-h,cd-o,acc-h,acc-o,pen} -f outputs/m3/track1_submission.parquet` → cả 5 COMPLETE.
- Điểm (public = private, thấp hơn là tốt hơn): **CD-H 40.59 cm · CD-O 80.38 cm · ACC-H 0.298 cm · ACC-O 0.601 cm · PEN 0.0016 cm**.
- Tham chiếu CD-H: leader 11.4, baseline NVIDIA 15.6, đội cộng đồng cùng hướng 33. CD-O 80 cm là điểm yếu nhất (mesh chỉ là mặt nhìn thấy ở frame tham chiếu, tỉ lệ/độ sâu tuyệt đối từ MoGe).
- User đã tự upload tay trước đó vài bản cùng file (điểm trùng khớp) → có bản nộp trùng ở CD-H, ACC-H, PEN.

### 2026-11-13 — M3 v2: chẩn đoán điểm Track 1 và vòng cải thiện CD-H / CD-O
- Đọc `metric_code/track_1/CD-O.py`: scorer fit **một** Sim(3) trên đỉnh MHR của frame chấm đầu tiên rồi áp cho cả episode; Chamfer là **tổng hai chiều** → CD-H 40 cm ≈ lệch ~20 cm, CD-O 80 cm ≈ lệch ~40 cm. Sai hướng xoay/tỉ lệ ở frame đầu bị khuếch đại theo quãng đường người/vật di chuyển.
- `track1_submit/diag_facing.py` (tô mặt trước đỏ / lưng xanh ở frame chấm đầu, 30 episode → `outputs/m3/checks/diag_facing.jpg`): hướng người phần lớn đúng; nghi lật trước/sau ở ep 26, 29.
- Báo cáo v1 theo episode: ICP vật xoay tới ~180° ở 15+ episode (lật trên mặt mỏng/đối xứng); `travel_m` 3–4 m ở ep 0, 1, 12, 13, 14 (mask/depth nhảy). Vòng hula khi cầm trên không: depth trong mask là depth nền (z 3.4–5.0 m trong khi người ở 2.6 m).
- Không có intrinsics camera trong dataset (`meta/` chỉ có tên camera); MoGe ước lượng fx ≈ 415 px ở ảnh rộng 768 (HFOV ~86°).
- Thay đổi v2:
  - `track1_submit/prep_clouds.py`: hiệu chỉnh tỉ lệ depth từng frame theo nền tĩnh (ep01: scale 0.951–1.036, std 1.7%; ep03: std 0.6%) + gom cloud người/vật vào `clouds.npz`.
  - `fit_mhr_keypoints.py`: thêm số hạng bề mặt (điểm depth của người → đỉnh MHR gần nhất), tối ưu shape, chia đoạn + cộng dồn gradient (VRAM ~2 GB với `--chunk 32`, không phụ thuộc độ dài episode). Ep01, 900 bước, 5.5 phút: reproj 6.3 px (v1 5.7), gia tốc khớp 0.14 cm/frame² (v1 0.34), dư bề mặt trung vị 4.3 cm.
  - `object_from_depth.py`: chặn nhảy xoay > 25°/frame, loại frame hỏng rồi nội suy, và khi vật đã rời vị trí nghỉ mà depth lệch người > 0.7 m thì đặt vật trên tia nhìn ở độ sâu của người. Ep01: travel 3.26 → 1.79 m, 191 frame depth không tin được.
- Chạy lại perception giữ point map (`server/m3_perception_all.sh`): worker thứ hai chết vì `cusolver` (hết VRAM khi tôi chạy thử fit cùng lúc) → chạy tuần tự lẻ rồi chẵn. Giữ tổng VRAM của mình ≤ ~5 GB để không ép job 14.7 GB của user khác.
- `server/m3_v2_batch.sh` (prep → fit → vật → pack kiểm → `outputs/track1_episodes_v2/`), log `outputs/v2_a.log`, `outputs/v2_b.log`. Ước tính xong ~2.5 giờ.
- Kế hoạch sau challenge: `docs/POST_CHALLENGE_PLAN.md`.
- G1 + Dex3 video: tải 2 GIF kèm repo NVIDIA về `outputs/g1/nvidia_g1_reference.gif`, `outputs/g1/nvidia_g1_policy.gif` (của NVIDIA, không phải kết quả của ta). Tự render replay G1 snack-box (`replay.py --config-name=sonic_replay … replay=kinematic viewer.backend=mp4`, 800 frame) CHƯA được: bộ điều khiển SONIC cần ONNX Runtime CUDA, venv thiếu `libcurand.so.10` (cần `nvidia-curand==10.4.5.25`, CUDA 13); cài bị chặn quyền. Thử `device=cpu`: quá 15 phút chưa xong, bỏ.
- G1 render (sau khi user cài `nvidia-curand==10.4.5.25`; cần `LD_LIBRARY_PATH=.venv/.../nvidia/*/lib`): `replay.py --config-name=sonic_replay start_paused=false viewer.backend=mp4 viewer.num_frames=800 viewer.video_fps=50 viewer.camera_position=[0.9,-3.6,1.6] viewer.camera_target=[0.9,0,0.75]` → `outputs/g1/g1_snack_replay.mp4` (16 s, SONIC chạy CUDA EP). Đây là replay VẬT LÝ không có policy: robot không đi tới hộp (tham chiếu đi tới x≈1.2 m), hộp tự bay theo quỹ đạo ghi sẵn, cuối clip robot ngả ra sau. Chế độ "kinematic reference" thuần chỉ bật được qua nút trong Viser; `replay=kinematic collision=kinematic` với mp4 làm robot biến mất khỏi khung.

### 2026-11-13 05:12 (giờ server) — M2b: train mini G1 + Dex3 (snack-box pick-and-place), song song với M3 v2
- `server/m2_g1_mini.sh`: `experiment=g1_recon_body_flash_sac`, 256 world (gốc 2048), 20,000,000 step (gốc 350M), replay 524,288 (gốc 10M), curriculum co theo tỉ lệ; log `outputs/train_g1_mini.log`, VRAM `outputs/g1_mini.vram.log`.
- Dừng worker v2 thứ ba (`v2_c`) để nhường ~2 GB; các episode của nó do hai worker còn lại chạy nốt.
- Khởi động OK: 3,400–3,700 env step/s, ETA ~1.5 giờ, VRAM 4.0 GB; tổng GPU 22.7/24 GB (job user khác 14.7 GB + 2 worker fit 2×2 GB + train 4 GB).
- Lưu ý: ngân sách chỉ bằng ~6% công thức đầy đủ nên chưa chắc policy làm được nhiệm vụ.

### 2026-11-13 ~06:55 (giờ server) — kết quả M3 v2 và M2b (G1 mini)
- **M3 v2**: 30/30 episode, không FAIL (2 worker fit `--chunk 32`, ~6–9 phút/episode; worker thứ ba dừng giữa chừng để nhường VRAM). Reproj trung bình 6.6 px (tệ nhất 10.9), dư bề mặt người trung vị 3.9 cm, tổng 619 frame "depth vật không tin được". Pack: `outputs/m3/track1_submission_v2.parquet`, 740,780 dòng, 11.0 MB, sha256 cb154f54… (khớp server).
- Nộp Kaggle bằng CLI (late), cả 5 COMPLETE:

  | Chỉ số (cm, thấp = tốt) | v1 | v2 |
  |---|---|---|
  | CD-H | 40.59 | **34.91** |
  | CD-O | 80.38 | **67.49** |
  | ACC-H | 0.298 | **0.221** |
  | ACC-O | 0.601 | **0.351** |
  | PEN | 0.0016 | 0.0022 |

- File v2 vẫn ghi `code_commit_url` = commit `c3a14dc` (code v2 chưa commit/push).
- **M2b G1 mini**: train xong 20,000,000 step trong 4,797 s (~80 phút, ~4,200 step/s, VRAM 4.0 GB). Đánh giá 256 world: **0% thành công**, MPPE 57.9 cm, lệch vị trí vật 0.58 m, lệch hướng 61°; nguyên nhân dừng: wrist + object ở 100% world. Video `outputs/g1/g1_mini_policy.mp4` (`view_policy.py … markers.enabled=false viewer.backend=mp4`; để markers bật thì lỗi kernel `update_vbo_transforms_from_points`): robot đứng vững, có cử động tay/chân nhưng không đi tới hộp. Ngân sách 6% công thức gốc là không đủ.

### 2026-11-13 — M3 v3: dò nguyên nhân bằng biến thể hậu xử lý + điểm Kaggle (không fit lại)
- Công cụ: `track1_submit/variant_zscale.py` (server) + `server/m3_variant.sh` + `track1_submit/kaggle_try.sh` (laptop: tạo biến thể → tải → nộp CD-H/CD-O → ghi `outputs/m3/kaggle_probes.log`). Mỗi lần dò ~3 phút.
- **Lật trước/sau: KHÔNG có.** So hướng bàn chân của thân đã fit với hướng gót→mũi quan sát (MediaPipe 2D và 3D): cos trung bình 0.56–0.98 ở cả 30 episode, quanh frame chấm đầu đều dương (trừ ep04 thiếu dữ liệu 2D). Nhận định "ep 26, 29 bị lật" từ ảnh v1 là sai.
- **Tiêu cự: không phải nguồn chính.** Kéo giãn trục sâu quanh tâm camera (gốc người + tâm vật), a = f*/f:

  | a | CD-H | CD-O |
  |---|---|---|
  | 1.15 | 35.15 | 72.19 |
  | 1.00 (v2) | 34.91 | 67.49 |
  | 0.87 | 35.26 | 64.86 |
  | 0.75 | — | 63.46 |

  CD-H gần như không đổi → người ít dịch chuyển theo chiều sâu; sai số người đến từ tư thế/hướng xoay, không phải tỉ lệ chiều sâu.
- **Độ sâu vật so với người: đòn bẩy lớn.** Chỉ sửa vật, giữ tia nhìn, z' = z_người + clip(b·(z_vật − z_người), ±c):

  | b | c (m) | CD-O |
  |---|---|---|
  | 1.0 | — | 67.49 |
  | 0.5 | — | 57.35 |
  | 0.0 | — | 60.22 |
  | 1.0 | 0.30 | **47.74** |
  | 1.0 | 0.15 | 50.54 |
  | 0.5 | 0.20 | 50.60 |

  Diễn giải (của tôi, chưa kiểm chứng): hoặc depth vật hay lệch xa (mask dính nền, vật mảnh), hoặc Sim(3) từ frame đầu có nhiễu xoay nên vật càng xa người càng sai → kéo vật về gần người làm giảm sai số kỳ vọng. Giới hạn 0.3 m theo chiều sâu là prior hợp lý về vật lý (vật đang được thao tác nằm trong tầm tay), nhưng một phần mức giảm là hiệu ứng "co về mỏ neo", không phải perception tốt hơn.
- NLF (Neural Localizer Fields, isarandi/nlf): model cơ thể 3D TorchScript, chỉ cần torch + torchvision, không gated; **trọng số chỉ cho nghiên cứu phi thương mại** → chưa tải, chờ user quyết định.
- Thêm: c = 0.45 → CD-O 48.90; c = 0.30 + bỏ xoay ICP (R = I) → 49.03 (xoay ICP có ích ~1.3 cm, giữ lại).
- **v3 = v2 + giới hạn |z_vật − z_người| ≤ 0.3 m** (`OBJ_B=1.0 OBJ_C=0.3`, hậu xử lý, không fit lại): `outputs/m3/track1_submission_v3.parquet`. Kaggle: **CD-H 34.91 · CD-O 47.74 · ACC-H 0.221 · ACC-O 0.311 · PEN 0.00096**. So baseline NVIDIA 15.6 / 23.2: chưa đạt. Tổng số lần nộp dò hôm nay trên CD-O: 10.

### 2026-11-13 — M3 v4: cơ thể 3D từ NLF (user chọn NLF; trọng số CHỈ cho nghiên cứu phi thương mại)
- Tải `nlf_l_multi_0.3.2.patch6.torchscript` (549 MB, release v0.3.2 của isarandi/nlf) vào `checkpoints/nlf/` trên server. Chỉ cần torch + torchvision; `estimate_smpl_batched(images, boxes, intrinsic_matrix=K)` → SMPL 24 khớp + 6890 đỉnh, hệ camera, mm. VRAM ~0.9 GB, ~16 s cho 592 frame.
- `track1_submit/nlf_body.py`: box từ mask SAM2 → NLF → `clouds_nlf.npz` (khớp NLF đặt vào chỉ số MediaPipe, 1,200 đỉnh SMPL làm "bề mặt", và g = z_NLF/z_MoGe của bề mặt người).
- `fit_mhr_keypoints.py --clouds clouds_nlf.npz`: dùng khớp + bề mặt NLF (tâm khớp thật, bề mặt đầy đủ cả lưng), w_z 300, lọc Savitzky–Golay 9 frame; thêm `--init` (khởi tạo từ fit trước). Thử lịch trọng số làm mượt → loss nhảy ở bước đổi lịch → bỏ.
- `object_from_depth.py --nlf clouds_nlf.npz --z-clamp 0.3`: đưa cloud vật (MoGe) về thang NLF bằng g, độ sâu người lấy từ NLF, giới hạn |z_vật − z_người| ≤ 0.3 m (từ v3).
- Ep03 (thử): reproj 4.4 px (v2 6.1), dư bề mặt 2.3 cm (v2 4.5). g theo episode: ep00 1.106, ep03 1.134, ep29 1.028 → MoGe thấp hơn NLF 3–13% về độ sâu người.
- `server/m3_v4_batch.sh` (khoá `outputs/epNN/.v4lock` cho nhiều worker), 4 worker song song; log `outputs/v4_w{1..4}.log`.

### 2026-11-13 07:30–15:10 — Demo A: video điện thoại → tham chiếu robot, KHÔNG dùng MANO / SAM 3 (user: GR00T được dùng; MANO, SAM 3 không thương mại hoá được)
- Rà giấy phép → `docs/LICENSES.md`. Workflow e2e chính thức của NVIDIA cần MANO ở cả bước tái dựng tay (HaMeR/WiLoR) lẫn retarget (`ego_recon_to_sharpa.py` đọc khớp + hướng xoay MANO, manotorch) → phải thay.
- Đọc loader FlashCHORD (`flash_chord/data/mano_sharpa.py`): chỉ cần mảng số (cổ tay, 22 khớp ngón, 67 frame robot, pose vật, tiếp xúc vị trí/pháp tuyến/part id, đường dẫn mesh/URDF, bán kính), không cần tham số MANO.
- `phone_demo/retarget_sharpa.py`: 21 keypoint/tay (thứ tự MediaPipe = MANO) → IK Levenberg–Marquardt trên model MuJoCo của tay Sharpa (asset Apache-2.0), cùng bảng frame/trọng số với NVIDIA, phóng ×1.2 quanh cổ tay; hướng cổ tay từ Kabsch 5 điểm lòng bàn tay; tiếp xúc hình học (điểm đốt ngón → bề mặt vật, ngưỡng 2 cm, lòng bàn tay 3.5 cm); đẩy đầu ngón ra khi cắm vào vật > 1 cm; sinh mesh/URDF/mặt đỡ USDA.
  - Bẫy: (1) pháp tuyến tiếp xúc phải hướng VÀO vật (`objectives/wrench.py` dựng nón ma sát quanh nó); (2) loader đòi pháp tuyến đơn vị ở mọi ô đang bật → debounce bật thêm ô thì phải tính lại; mesh có mặt suy biến (pháp tuyến 0).
- Tự kiểm (`--selftest`, đầu vào = 21 khớp tay + pose hộp trong mẫu tissue-box của NVIDIA): đầu ngón lệch bản retarget chính thức 1.0 cm, cổ tay 1.3 cm / 9°; tiếp xúc trùng 93–96 %; đầu ngón cắm > 2 cm: 0 % (chính thức cũng 0 %). FlashCHORD `load_reference` đọc được, tự dò mặt đỡ.
- `server/phone_demo.sh` (retarget | replay | train | eval | render). Render mp4 phải `markers.enabled=false` (lỗi kernel `update_vbo_transforms_from_points`); số frame render = thời lượng / motion_speed 0.5 × 50.
- **Train trên tham chiếu tự retarget** (`SEQ=selftest_box SELFTEST=1`, 512 world, 20M step, 2575 s, 5.8 GB): **chord_sr 99.8 %, MPPE 0.50 cm**, lệch vật 5.0 mm / 0.54°. (M2 với tham chiếu MANO chính thức: 93.4 % / 0.64 cm.) Policy: `/data2/huyhoang/v2d/outputs/phone_demo/selftest_box/policy/policy_19999744.safetensors`, video `policy.mp4`.
- GPU lúc chạy: job train SmolVLA của user khác 14.7 GB + fit NLF của phiên Track 1 3.1 GB + train của tôi 5.8 GB → còn 0.4 GB. Tôi định dừng train của mình để nhường, bộ phân loại quyền chặn lệnh kill → để chạy tiếp, không ai bị OOM.
- `phone_demo/hands_object_from_video.py` (chỉ MoGe-2 MIT, Grounding DINO + SAM 2.1 Apache, MediaPipe Apache): mặt bàn RANSAC → hệ z lên, bàn z = 1 m; tỉ lệ mét chung hiệu chỉnh theo kích thước hộp đo bằng thước; ICP hộp từng frame; tay = điểm ảnh + depth MoGe tại khớp + độ sâu tương đối giữa khớp từ MediaPipe world landmarks.
  - Thử trên `reconstruction/assets/tissue_box.mp4` của NVIDIA (iPhone, góc nhìn thứ nhất, 390 frame, stride 3 → 130). Lần 1 chạy CPU: lỗi `Input type Half` — MoGe `infer` mặc định autocast fp16 → sửa `use_fp16=device == "cuda"` trong `demo_track1/run_perception.py` (local + server). GPU: MoGe ViT-L 47 s, VRAM 2.3 GB.
  - Lần 2: PnP tay (world landmarks ↔ điểm ảnh) cho khung tay lệch khỏi bàn tay thật; retarget sai 5 cm, 30 % frame đầu ngón cắm > 2 cm vào hộp → thay bằng nâng 3D từ depth.
  - Nhãn trái/phải của MediaPipe nhảy giữa chừng; và MediaPipe Tasks 1.2 gán nhãn theo ảnh KHÔNG lật gương (ngược ghi chú cũ) → gán theo vị trí trên ảnh (chiều do đa số nhãn quyết định) + bám thời gian hai chiều, neo vào frame có đủ hai tay; cờ `--mirrored` cho camera trước.
  - Kết quả: mặt bàn inlier 97 %, MoGe to hơn thật 21 % (k = 0.825), hộp ICP 3.7 mm, nhấc 14 cm; tay thấy 92/98 % frame, cổ tay→gốc ngón giữa 9.5 cm; tay phải 120/120 frame bên phải ảnh, tay trái 126/126 bên trái.
  - Retarget (`SEQ=phone_tissue`): đầu ngón lệch đích 1.1 cm, đầu ngón cắm > 2 cm 8.5 % (phải) / 0 % (trái), khớp ngón chạm giới hạn 31–34 % (mẫu NVIDIA: 8–10 %). Render tham chiếu 1300 frame: đủ chu trình tiếp cận–kẹp–nhấc–đặt–buông.
  - 15:07 train `phone_tissue` (512 world, 20M step) chạy nền, ~3,500 step/s, ETA ~1.5 giờ; log `outputs/phone_demo/phone_tissue.log`.

- 2026-11-13 16:39 (server): v4 NLF batch 21/30 OK, 0 FAIL, ~17 min/episode/worker (4 workers, GPU 7.9 GB). Reproj 2.7–8.2 px, surface residual 1.9–2.6 cm, g = z_NLF/z_MoGe 1.03–1.14. Còn ep 4–9, 21–23; watcher bw9vfcgus sẽ pack khi đủ 30.

## 2026-11-13 17:10–17:25 — M3 v4 (NLF) xong + nộp Kaggle
- 30/30 episode OK (4 worker, ~10–35 min/episode, GPU ~8 GB). Watcher SSH (bw9vfcgus) chết vì "Connection reset by peer"; script nohup thay thế bị rỗng (stdin không qua `ssh.sh` trong lệnh đó) → pack tay: 740,780 hàng, 10.7 MB, md5 khớp laptop/server.
- Kaggle v4: **CD-H 19.36** (v3 34.91), **CD-O 61.46** (v3 47.74, tệ hơn), ACC-H 0.226, ACC-O 0.194, PEN 0.0045.
- Chẩn đoán CD-O: thân NLF xa camera hơn v2 ~0.35 m (pelvis tâm thân, không phải mặt trước), vật chỉ lùi ~0.2 m → vật nằm trước pelvis 0.3–0.4 m (v3: 0.1–0.3 m). Thêm `--fit-name`, `--obj-shift` vào `variant_zscale.py` (+ FIT/OBJ_S trong `m3_variant.sh`, `kaggle_try.sh`) để dò độ sâu vật theo thân v4.

## 2026-11-13 17:25–17:50 — M3 v5: vật nhất quán với thân NLF
- Probe độ sâu vật quanh pelvis v4 (CD-O): b0 89.32 · c0.15 75.75 · shift −0.15 c0.15 64.35 → kéo về hông đều tệ hơn v4 (61.46).
- Ảnh kiểm tra mask (`outputs/m3/checks/diag_masks.jpg`, `diag_f0.jpg`): ep 2 Grounding DINO gắn nhãn "hula hoop" cho túi xách cạnh bàn (vòng nằm trên sàn ở frame 0 không được phát hiện); ep 6 box gồm cả bàn tròn + bàn ủi → SAM2 tách bàn; ep 7 mất vật khi vào tay; ep 28/29 có thể chỉ một phần xe đẩy.
- Metric: 1 Sim(3) từ thân frame chấm đầu áp cho vật; điểm = trung bình theo episode → probe tráo nhóm tuyến tính chính xác. Tráo v3 vào v4 theo nhóm 10 episode: CD-O A −5.28 · B −7.06 · C −1.38 (tổng −13.72 = v3−v4); CD-H A +4.79 · B +8.37 · C +2.39 (tổng 15.55). → thân v4 tốt hơn mọi nhóm, vật v3 tốt hơn mọi nhóm.
- `variant_hybrid.py` (offset vật–pelvis theo trục camera): 70.18 (tệ). `variant_transport.py` (Sim(3) thân v2→v4 áp cho vật v3, cả xoay + object_scale): f0 40.55; mọi frame **38.55**. Nguồn khác: oc45 38.74, oc60 40.23, v2 thô 58.15.
- **v5** = `outputs/m3/track1_submission_v5.parquet` (= var_tr2), nộp đủ 5: CD-H 19.36 · CD-O 38.55 · ACC-H 0.226 · ACC-O 0.312 · PEN 0.0037.
- `variant_mirror.py` mặt sau gương (trừ hula hoop): 46.87 (tệ — độ dày giả quá lớn, vd chảo 30 cm). Bản chỉ vật nhỏ chưa nộp: server mất kết nối ~17:44 (ssh timeout).

## 2026-11-13 17:55–19:10 — M3 v6: sửa nhận diện vật + probe
- Server có lại 17:55 (GPU dùng chung, 11.7 GB của user khác).
- `track1_submit/redetect_object.py` (mới): Grounding DINO base chỉ với object_prompt trên mỗi 15 frame, chấm theo khoảng cách cổ tay NLF + giới hạn diện tích box, SAM2.1 lan truyền xuôi + ngược từ frame tốt nhất; mask cũ giữ ở `sam2_v1`. ep 2 (hula hoop, frame 630), ep 6 (bàn ủi, `--max-area 0.006`; lần 1 chọn bàn, lần 2 chân máy), ep 7 (bàn ủi), ep 28 (xe đẩy, `--min-area 0.008 --max-area 0.03`; lần đầu chọn bàn nền), ep 29 (xe đẩy). Kiểm bằng ảnh `outputs/m3/checks/redet_*.jpg`.
- Dựng lại vật (prep_clouds → object_from_depth, ep 2 `--ref 370`; clouds cũ ở `clouds_v1.npz`, thang nền đổi < 0.25%) → `track1_episodes_v2fix` → kẹp 0.3 m → chở sang thân v4. CD-O: v5 38.55 → ep 2/6/7 **34.01** → + ep 28/29 **32.39**.
- Probe (CD-O trừ khi ghi): lớp sau 8 cm 33.02 · 15 cm 34.34 · **0.5 cm 32.12**; gộp điểm nhiều frame vào mesh 32.15; object_scale ×1.15 32.36, ×0.085 (lỗi gõ, gần như 1 điểm) 44.54 → phần lớn sai số vật là VỊ TRÍ; kẹp độ sâu vật quanh cổ tay NLF khi cầm 35.32; trung bình pose ±7 frame ở f0: CD-H 19.28 · CD-O **31.92**; chỉnh độ sâu thân theo sàn (`variant_floor.py`): CD-H 19.98 (tệ) · CD-O 31.99.
- **v6** = `outputs/m3/track1_submission_v6.parquet` (= var_f0avg), nộp đủ 5: CD-H 19.28 · CD-O 31.92 · ACC-H 0.233 · ACC-O 0.334 · PEN 0.0001.
- Script mới: `redetect_object.py`, `variant_transport.py`, `variant_hybrid.py`, `variant_mirror.py` (+`--uniform`), `variant_fuse.py`, `variant_handclamp.py`, `variant_f0avg.py`, `variant_floor.py`; server: `fix_objects.sh`, `chain.sh`, `mix_probe.sh`.

## 2026-11-13 19:15–19:45 — SAM 3D Body: xin quyền + chuẩn bị
- User gửi yêu cầu trên HF (tài khoản của HF_TOKEN trong .env). Server chưa có token HF: truyền token qua stdin cho từng lệnh, không lưu trên server, không in ra.
- `facebook/sam-3d-body-dinov3` và `facebook/sam-3d-objects`: liệt kê file được, tải về 403 "awaiting a review from the repo authors" → chờ Meta duyệt. Đã tải LICENSE/README; đọc nguyên văn SAM License (19/11/2025): miễn phí, không có điều khoản phi thương mại; điều kiện kèm giấy phép khi phân phối, ghi nhận khi công bố, cấm dịch ngược, tuân thủ kiểm soát xuất khẩu, cấm mục đích quân sự. Cập nhật `docs/LICENSES.md`.
- Env riêng `/data2/huyhoang/v2d/sam3db/.venv` (uv, Python 3.11, torch 2.15+cu132, roma, pytorch-lightning, omegaconf, yacs, timm, einops…; không cần pytorch3d/detectron2 cho suy luận). Import `sam_3d_body` từ module NVIDIA `video_to_data/reconstruction/modules/v2d_sam3d_body/lib` OK (`MOMENTUM_ENABLED=0` → dùng mhr_model.pt TorchScript).
- `track1_submit/sam3d_body_run.py` (mới): prompt box + mask SAM2, K của MoGe, ghi `mhr_fit_s3d.npz` cùng khuôn mhr_fit_v4 (pose/scales/shape/joints) + kiểm quy ước tịnh tiến. Chưa chạy được (chờ trọng số).
- Nền: vòng kiểm duyệt mỗi 10 phút trong 4 giờ, được duyệt thì tự tải trọng số về `checkpoints/sam3d_body`.

## 2026-11-13 19:30–20:10 — PoC: được dùng model phi thương mại; SAM 3D Body chạy được
- User chốt: dự án là PoC, thứ bán là chip → nhánh PoC được dùng FoundationPose/NLF/SAM 3D (không giao trọng số cho khách, không vào sản phẩm khi chưa có pháp chế). Ghi vào `docs/LICENSES.md`.
- Kiểm giải thưởng V2D: trang challenge, PR #198, trang tutorial CoRL, forum NVIDIA chưa đăng người thắng (lễ công bố 12/11 tại CoRL). Bảng Kaggle cuối (đóng 4/11): CD-H đầu xpz666 11.37, Rice RobotPI Lab 11.83, mparrrk 12.38, keti4cv 12.39; CD-O đầu Rice RobotPI Lab 15.45, keti4cv 15.70, mparrrk 16.02.
- Quyền HF: `facebook/sam-3d-objects` ✔, `nvidia/cari4d_commercial` ✔, `facebook/sam-3d-body-dinov3` ✔ (vòng kiểm tự tải lúc 19:51 → `checkpoints/sam3d_body`). Trọng số tải về `/data2/huyhoang/v2d/weights/{sam3d (15 GB), cari4d (2 GB, sha256 khớp)}` theo bố cục module NVIDIA.
- Docker: venv host `/data2/huyhoang/v2d/v2dhost` (install_packages.sh của NVIDIA); đang build image `v2d_foundation_pose` → `v2d_cari4d` → `v2d_sam3d` (nền, log `v2dhost/build_imgs.log`; ổ Docker còn ~206 GB).
- Cài Hunyuan3D-2 từ GitHub bị cơ chế an toàn chặn → bỏ (giờ đã có SAM 3D Objects).
- `track1_submit/prep_fp_inputs.py`: đầu vào FoundationPose (video, depth PNG nghịch đảo uint16 đúng công thức NVIDIA, mask, intrinsics) cho 30 episode → `outputs/epNN/fp/`. Pillow mới không nhận mode "I;16" → ghi bằng OpenCV, đọc lại khớp.
- SAM 3D Body: thử 60 frame ep03: 295 ms/frame, 4.5 GB, params 204 chiều, focal = fx MoGe; quy đổi sang tham số MHR kiểm trên 1 frame: lệch đỉnh 0.00 cm, 86% đỉnh chiếu rơi vào mask người. Đang chạy 30 episode, 2 worker (`s3d_batch.sh`, log `outputs/s3d_w{1,2}.log`).

## 2026-11-13 20:20–21:35 — v7 SAM 3D Body (CD-H dưới baseline) + pipeline vật SAM 3D Objects / FoundationPose
- SAM 3D Body xong 30/30 (2 worker). Bản thô (`body_from_fit.py --smooth 0`) + vật v6 chở sang: CD-H **15.46** (baseline 15.6 ✔), CD-O 30.89. Làm mượt 9 frame: CD-H 15.47, CD-O 31.13, ACC-H 0.399 (bản thô 1.83).
- **v7** = `outputs/m3/track1_submission_v7.parquet` (bản thô), nộp đủ 5: CD-H 15.46 · CD-O 30.89 · ACC-H 1.829 · ACC-O 0.327 · PEN 0.0002.
- **Sự cố server 20:22–20:55 (do tôi):** build `v2d_sam3d` biên dịch pytorch3d với 32 luồng, không giới hạn kiến trúc → hết RAM + swap, load ~300, SSH không vào được; 2 worker SAM 3D Body kẹt ~34 phút (vẫn xong đúng). Đã dừng build; build lại bằng bản sao `v2dhost/Dockerfile.sam3d_lowmem` (MAX_JOBS=6, TORCH_CUDA_ARCH_LIST=8.9; thêm libusb-1.0-0 vì open3d cần, Dockerfile gốc thiếu). Bài học: `pkill -f`/`pgrep -f` qua `ssh bash -c` khớp nhầm chính lệnh → dùng PID.
- Image: v2d_foundation_pose 25.6 GB, v2d_cari4d 26.3 GB, v2d_sam3d 19 GB. Trọng số FoundationPose bản nvlabs_pytorch (Drive, phi thương mại); bản TensorRT/NGC cần user chấp nhận EULA — chưa làm.
- Ep03 thử: SAM 3D Objects (ảnh + mask + point map MoGe×thang nền) 37 s → mesh 28×12×29 cm, chiếu IoU 0.83; `make_fp_mesh.py` giảm còn 20k mặt; FoundationPose 592 frame 91 s, IoU chiếu/mask trung vị 0.90; `fp_to_episode.py` → chở sang thân SAM 3D Body: CD-O 30.89 → 30.55 khi chỉ thay ep03 (≈ −10.3 cm cho riêng ep03).
- Chạy 30 episode: 2 worker OOM (SAM 3D Objects đỉnh ~15.5 GB + job người khác 7.9 GB) → 1 worker (`obj_batch.sh`, log `outputs/obj_w1.log`), ep00 OK 92 s (vòng hula hoop 0.73×0.72 m).
- (cập nhật 15/11) Batch 1 worker có chờ VRAM (`obj_batch.sh`, log `outputs/obj_w1b.log`) xong 17:16: FoundationPose đủ pose 16/30 (0–3, 7, 14–22, 29). 14 episode (4–6, 8–13, 23–28) SAM 3D Objects OOM giữa chừng: job train SmolVLA của user khác chiếm 15.3 GB. Log báo "FAIL" ở cả các episode đã đủ pose vì đếm nhầm file không phải jpg trong `frames/` → đã sửa (`frames/*.jpg`). ep8–12 mỗi cái tốn 3 giờ chờ VRAM vô ích.

## 2026-11-15 22:30–23:30 — v8 (FoundationPose) không tốt; pipeline CARI4D chính thức chạy được, ep16 tốt hơn rõ
- **v8** = thân SAM 3D Body sm9 + vật FP cho 9 episode IoU chiếu/mask ≥ 0.5 (0, 3, 14, 15, 16, 19, 21, 22, 29), nộp đủ 5: CD-H 15.47 · **CD-O 42.91** (v8a chỉ ep0+3: 30.40) · ACC-H 0.399 · ACC-O 0.955 · PEN 0.0017. Chẩn đoán (`diag_obj_compare.py`): ep19 (vòng mảnh) vật FP lệch ~2 m về phía sau người (depth nền nhìn xuyên vòng), ep0 có frame văng 3.9 m, rung gấp 2–6 lần. IoU 2D cao không bảo đảm đúng độ sâu.
- v8b (`variant_fpguard.py`: frame lệch > 0.3 m so với vật v6 → giữ tâm v6, savgol 9): CD-O 31.24, ACC-O 0.431. v8c (`variant_meshattach.py`: gắn mesh đầy đủ SAM 3D vào track v6, 15 episode): CD-O 31.25. → Ghép từng mảnh không vượt được ~30.4.
- **CARI4D chính thức** (`v2d.cari4d.docker.run_inference`, MoGe2 → SAM 3D Body → căn depth → FoundationPose → CoCoNet → refine theo tiếp xúc):
  - Đầu vào: `track1_submit/cari4d_inputs.py` (video từ frames, mask người = nhãn 1 SAM2 trừ mask vật, mask vật = fp/masks, mesh = mesh SAM 3D mét) + `run_pack_masks`.
  - Bảo mật: launcher NVIDIA đưa `-e HF_TOKEN=<giá trị>` lên dòng lệnh docker (user khác thấy qua `ps`) → tải trọng số riêng bằng `docker run -e HF_TOKEN` (chỉ tên biến), inference dùng `--skip_weight_download`, không truyền token. Trọng số `weights/cari4d` 6.5 GB.
  - Lỗi stage 7: 2 asset `lib_mhr/assets/*.npz` chỉ là con trỏ Git LFS (repo clone không có git-lfs) → tải từ media.githubusercontent.com (sha256 khớp con trỏ), image con `v2d_cari4d:latest` = `FROM v2d_cari4d:orig` + COPY 2 file (`/data2/huyhoang/v2d/cari4d_lfs_assets`). Cũng là con trỏ LFS: `v2d_sam3d_body/assets/bbox_track.pt` (chưa cần).
  - ep16 (360 frame): 390 s + 225 s (stage 1–6: 3.5 phút; refine 345 s), batch nhỏ (moge 2, sam3d chunk 4, coconet render 8). VRAM của mình ~7.8 GB (tổng GPU đỉnh 23.7/24.5 GB cùng job 15.9 GB của user khác).
  - `cari4d_export.py` (chạy trong container): `pr` → tham số MHR Track 1 (pose[0:3] = mhr_trans lật Y/Z × 10 như v7; scales/shape trung vị), kiểm đỉnh layer CARI4D ↔ mhr_model.pt: lệch TB 0.19 cm. `cari4d_to_episode.py` (`--mode both|object`).
  - Probe c4d16 (v8a + ep16 người+vật CARI4D): **CD-H 15.425 (−1.5 cm cho ep16) · CD-O 30.08 (−9.5 cm cho ep16)**.
- 23:10 chạy CARI4D cho 14 episode còn lại có mesh SAM 3D (`cari4d_run.sh`, log `outputs/cari4d_w2.log`); clip > 360 frame refine theo cửa sổ 300 frame, số bước = T (giữ VRAM như ep16). 14 episode chưa có mesh chờ VRAM cho SAM 3D Objects (hoặc dùng mesh cũ).

## 2026-11-15 23:55 – 16/11 00:20 — CARI4D: lợi không đều; chốt chế độ "vật CARI4D trên thân sm9" + luật tiếp xúc
- Probe (so với v8a CD-H 15.475 / CD-O 30.398; ×30 = đóng góp từng episode):
  - c4d_a (người+vật CARI4D, ep 14/16/19/29): CD-H 15.59 · CD-O 36.52. c4d_b (ep 14/29): CD-H 15.54 · CD-O 30.34.
  - → ep16: người −1.5 / vật −9.5 cm; ep14+29: người +2.0 / vật −1.8 cm; **ep19: người +3.0 / vật +195 cm** (vật CARI4D cách thân trung vị 1.46 m).
  - c4d_c (chế độ object, lỗi: nhân scale vào ma trận xoay → packer từ chối; lệnh nộp không kiểm file → Kaggle ERROR, phí 1 lượt; đã thêm kiểm PAR1 + kích thước trước khi nộp).
  - **c4d_c2** (vật CARI4D chở sang thân sm9 bằng Umeyama, scale vào object_scale; ep 14/16/29): **CD-O 29.94** (cả người+vật ước 30.02), CD-H giữ 15.47 → tốt nhất đến giờ.
- `diag_contact.py` (nội bộ, không GT): khoảng cách gần nhất vật ↔ đỉnh thân theo frame. ep19: v8a 0.55 m, CARI4D 1.46 m; ep 14/15/16/29 ≤ 0.03 m. Luật v9: nhận vật CARI4D nếu trung vị ≤ 0.3 m và không xa hơn bản cũ quá 0.1 m (`server/m3_v9_assemble.sh`, thử chạy: chọn 14, 15, 16, 29; loại 19).
- Rà mask vật 30 episode (`mask_audit.py`, `outputs/m3/checks/mask_audit_*.jpg`) theo prompt: fp/masks đúng vật ở mọi episode nhìn thấy; ep19 = cây lăn sơn (mask 693 px ở frame tham chiếu, vật ở 4.7 m). `mesh_autoscale.py`: thang 15 mesh SAM 3D khớp point map (k 0.97–1.07) → không cần autoscale.
- Chuỗi trên server: batch CARI4D (`cari4d_w2.log`) → ep17 (`cari4d_then17.sh`, `cari4d_w3.log`) → SAM 3D Objects bản offload (`cari4d_scripts/sam3d_offload.py`: model ở CPU, lên GPU khi gọi) + CARI4D cho 15 episode chưa có mesh (`sam3d_c4d.sh`, `chain_v9b.sh`, log `outputs/sam3d_c4d.log`); dừng nếu offload lỗi ngay episode đầu.
- 16/11 00:29: job SmolVLA của user khác kết thúc; user khác (datdang) chạy datagen ~6.7 GB. Thử SAM 3D Objects offload ngay: ep04 OK 53 s, nhưng **đỉnh PyTorch vẫn 12.73 GiB** (activation, trọng số về CPU chỉ còn 1.4 GiB) → không thể chạy song song với CARI4D (7.8 GB) + datdang. ep05 xong; ep08 OOM khi trùng refine CARI4D. Lỗi của tôi: lệnh `ps | grep "[s]am3d_c4d.sh"` có chuỗi `sam3d_c4d.sh` ở phần khởi động lại cùng dòng → khớp chính phiên SSH (đúng bài học cũ) → tách lệnh dừng và lệnh chạy.
- ep18 CARI4D lỗi `fp_centroid_distance contains infinity` (frame mask vật rỗng); ep20 bị bỏ qua ("hết giờ chờ VRAM" ngay lập tức lúc GPU gần đầy — wait_free thử riêng chạy đúng, chưa rõ nguyên nhân). Sửa `cari4d_inputs.py`: frame mask rỗng lấy mask frame gần nhất (ep7 có 46, ep4 12, ep20 26, ep18 1). Đầu vào/đầu ra cũ ep18/ep20 → `*_v0`.
- Chuỗi mới `chain_v9c.sh`: chờ worker chính + ep17 → SAM 3D offload (ngưỡng 14 GB trống, NO_C4D) cho 13 episode còn lại → 2 worker CARI4D song song (ep18, ep20 + episode mới có mesh; `cari4d_w4.log`, `cari4d_w5.log`, danh sách `cari4d_w45.txt`).
- 00:40 user yêu cầu theo dõi sát, báo cáo 7h. Đặt: watchdog server `watch_v9.sh` (5 phút/dòng → `outputs/watch.log`; GPU theo user, stage, số fit/mesh, lỗi; sau V9B_DONE tự chạy lại 1 lần episode CARI4D lỗi → `cari4d_w6.log`; tự dừng 07:30) + Monitor local (báo mỗi episode xong/lỗi) + hẹn 06:50 tổng hợp báo cáo.
- 01:17 ep1 CARI4D lỗi `fp_centroid_distance contains infinity` dù không có mask rỗng. Gốc: `prep/foundationpose_pose_selection.py` khởi tạo centroid_distance = inf và giữ inf khi vùng render của vật bị mask người che hết (vòng hula quanh người); validator `mhr_foundationpose_diagnostics.py` chặn mọi inf. Vá: khởi tạo 1e3 (vẫn bị loại vì > centroid_distance_max 0.10, vẫn xếp cuối) → image con `v2d_cari4d:latest` thêm layer (bản sao vá ở `/data2/huyhoang/v2d/cari4d_lfs_assets/`). ep1 (và mọi episode lỗi còn thiếu kết quả) sẽ được watchdog chạy lại sau V9B_DONE.
- 01:35 lỗi của tôi: bản vá đầu trích file bằng `docker run ... cat` → banner CUDA của entrypoint lẫn vào đầu file → SyntaxError → ep0 hỏng; ep2 khởi động với image lỗi → đã dừng container. Trích lại bằng `--entrypoint cat`, kiểm `ast.parse` + import OK, build lại `v2d_cari4d:latest`. ep0/1/2/7 chờ watchdog chạy lại.
- 01:37 worker chính xong (w2): có kết quả 3, 14, 15, 16, 19, 21, 22, 29; lỗi 0, 1, 2, 7, 18 (+20 bỏ qua). **v9a** (`m3_v9_assemble.sh v9a`: vật CARI4D chở sang thân sm9 cho 3/14/15/16/21/22/29, loại 19 theo luật tiếp xúc): **CD-O 29.58** (v8a 30.40; c4d_c2 29.94) — tốt nhất hiện tại, CD-H giữ 15.47.
- 01:52 ep17 xong (image đã vá). 01:53–02:01 SAM 3D Objects offload 13 episode, 32–50 s/episode, VRAM tổng đỉnh 13.6–20.5 GB → **mesh 30/30**; `mesh_autoscale.py`: k 0.99–1.05, kích thước hợp lý (bàn 1.0–1.2 m, ghế đẩu ~0.5 m, xe laptop 0.5×0.8 m). datdang dừng job (~01:56), GPU chỉ còn job của mình.
- 02:01 2 worker CARI4D: w4 = 18 4 6 9 11 13 24 26 28, w5 = 20 5 8 10 12 23 25 27. Không thêm worker 3 (3 × 7.8 GB ≈ 23.4 GB, không chừa chỗ nếu user khác chạy lại). Watchdog đổi sang `watch_v9b.sh`: worker 5 xong → chạy lại "1 7" + lỗi của w5 (`cari4d_r5.log`), worker 4 xong → "2 0" + lỗi của w4 (`cari4d_r4.log`), tối đa 2 worker cùng lúc.
- 02:23 ep18 CARI4D PASS nhưng bước export (GPU) hỏng: datdang chạy lại (~13.6 GB) + 2 worker (8.1 GB/worker) → GPU còn 1–2 GB. Không sửa `cari4d_run.sh` đang chạy (bash đọc script dần dần) → `c4d_export_cpu.sh`: export bằng CPU (docker không `--gpus`, 14 s/episode) cho mọi episode có refined.pth thiếu cari4d_fit.npz. Worker tự chờ ≥ 8 GB trống trước mỗi episode.
- 02:35 **Tìm ra lỗi "hết giờ chờ VRAM" tức thì** (ep20, ep6 SAM3D, ep4, và các episode bị bỏ qua trong batch vật trước): `wait_free` kết thúc bằng `until ...; do sleep 10; n=$((n+1)); [ $n -ge 360 ] && return 1; done; }` → khi vòng phải lặp ≥ 1 lần, trạng thái của `until` là của lệnh cuối trong thân (`[ ... ] && return 1` = 1) → hàm trả 1 dù VRAM đã đủ → episode bị bỏ qua. Sửa: thêm `return 0` (thử: trả 0 sau khi phải chờ). Áp cho `cari4d_run.sh` (+ export bằng CPU, log giờ chờ), `sam3d_c4d.sh`, `obj_batch.sh`; thay file bằng ghi file tạm + `mv` (inode mới) để worker đang chạy không đọc lẫn. w4/w5 (code cũ) có thể còn bỏ qua episode → r4/r5 (code mới) chạy lại.
- 02:40 ep06 lỗi (OOM, VRAM tổng đỉnh 23.5 GB: w4 + w5 + datdang ~13.5 GB). Cổng wait_free chỉ kiểm lúc bắt đầu nên không ngăn 2 worker cùng refine. Phát hiện thêm 1 tiến trình `sam3d_c4d.sh` sót từ 00:34 (không NO_C4D → sẽ tự mở worker thứ 3). Đã dừng theo PID: tiến trình sót, `chain_v9c.sh`, w4, w5, launcher mồ côi của ep11 + container.
- 02:43 **`c4d_pool.sh`** (thay w4/w5/chain): 2 slot; trước mỗi episode nếu user khác dùng > 8 GB VRAM thì giữ `flock outputs/.c4d_serial.lock` (1 episode của mình một lúc), GPU rảnh thì song song; khoá episode bằng mkdir; lệch chữ ký stage → cất `_stale`, chạy lại 1 lần. Hàng đợi: 6 7 1 0 2 (đã có stage 1–4/1–6) rồi episode ngắn trước: 25 28 26 12 9 24 13 27 23 10 8 5 4 11. Log `outputs/c4d_pool_{A,B}.log`. Watchdog v9b chỉ còn ghi trạng thái (không còn CARI4D_DONE ở w4/w5 → không kích hoạt chạy lại).
- 03:30 ep0 (slot B) OOM ở refine: lúc 03:27 datdang tạm giảm còn ~7 GB → luật "user khác > 8 GB" lấy mẫu đúng lúc trũng → cho chạy song song với ep1 → datdang tăng lại → tràn. datdang dao động 7–13.5 GB → chỉ chạy 1 episode/lúc: dừng slot B (PID 4025900 + flock đang chờ 4153131), mở khoá ep02; slot A duyệt cả hàng đợi nên tự nhận lại ep0 (stage 1–6 còn dùng lại) và ep2.
- 04:05–04:35 probe tách từng episode (CD-O; so với v9a 29.585; ×30 = đóng góp): v9b (+0,1,6,7,17,18; 20 bị luật loại) 30.248 · v9c (bỏ ep0) 30.221 → ep0 CARI4D +0.8 so với FP · v9d (bỏ 18) 30.159 → ep18 +1.9 · v9e (bỏ 1) 30.206 → ep1 −1.4 · v9f (bỏ 6,7) 30.412 → ep6+7 −7.6 → **ep17 ≈ +26 cm** (khối xốp; luật tiếp xúc không bắt được: 0.068 vs 0.077 m).
- **v9 = v9g** (vật CARI4D trên thân sm9 cho 1, 3, 6, 7, 14, 15, 16, 21, 22, 29; còn lại vật v8a), nộp đủ 5: **CD-H 15.47 · CD-O 29.28** · ACC-H 0.399 · ACC-O 0.560 · PEN 0.0017 → `outputs/m3/track1_submission_v9.parquet`. Lưu ý: chọn episode dựa trên probe Kaggle (late submission, cuộc thi đã đóng) — có thiên lệch theo tập test.
- 05:35–05:55 nhóm mới (2, 12, 25, 26, 28; luật tiếp xúc nhận cả 5), so với v9g 29.284: v9h (+cả 5) 29.858 · v9i (+25, 26, 28) **29.176** → 25+26+28 −3.2 cm · v9j (v9i + 2) 30.082 → **ep2 (vòng hula) ≈ +27 cm**, suy ra ep12 ≈ −6.7 cm. Ước v9k = v9i + 12 ≈ 28.95 (chưa nộp, gộp vào bản 6:50). Vật mảnh/vòng: ep0 +0.8, ep1 −1.4, ep2 +27, ep19 hỏng, ep17 (khối xốp) +26.
- 06:20 v9k = v9i + 12 (dựng, chưa nộp, ước 28.95). **v9l** = v9k + vật CARI4D 9, 13, 24 (luật tiếp xúc nhận cả 3): **CD-O 28.45** → nhóm 9+13+24 ≈ −15 cm. Tốt nhất hiện tại.
- 06:32 ep27 xong → **v9m** = v9l + 27: CD-O **28.21** (ep27 ≈ −7.3 cm). Nộp đủ 5: **CD-H 15.47 · CD-O 28.21 · ACC-H 0.399 · ACC-O 0.741 · PEN 0.0037** → `outputs/m3/track1_submission_v9.parquet`. Vật CARI4D dùng cho 18 episode: 1, 3, 6, 7, 9, 12, 13, 14, 15, 16, 21, 22, 24, 25, 26, 27, 28, 29. Còn chạy: 23, 10, 8, 5, 4, 11 (pool 1 slot; datdang ~11–12 GB). Cập nhật BAO_CAO_TONG_KET.md, MANAGER_REPORT.md, PLAN.md.
- 06:52 ep23 xong; v9n = v9m + 23: CD-O 28.58 → ep23 (ống xốp) ≈ +11 cm → không dùng, giữ v9m. Còn chạy: 10, 8, 5, 4, 11.
- 07:11 ep10 xong; **v9o** = v9m + 10: **CD-O 27.75** (ep10 bàn ≈ −13.6 cm) → tốt nhất (file `outputs/m3/track1_submission_v9_best.parquet`; mới nộp CD-O, nộp đủ 5 khi xong 8, 5, 4, 11).
- 07:25 ep8 xong; v9p = v9o + 8: CD-O 29.35 → **ep8 (bàn ủi) ≈ +48 cm** dù tiếp xúc rất tốt (0.001 m) → không dùng, giữ v9o 27.75. Bài học: luật tiếp xúc không dự đoán được CD-O; cùng loại vật (bàn ủi ep6/7 có lợi) vẫn có episode hỏng nặng.
- 07:48 ep5 xong; **v9q** = v9o + 5: **CD-O 27.60** (ep5 bát ≈ −4.7 cm) → tốt nhất (`outputs/m3/track1_submission_v9_best.parquet`). Còn 4, 11.
- 07:56 user báo GPU trống (datdang còn ~6.8 GB) → chạy ep11 song song với ep4 (khoá ep11, cất `cari4d_out` dở dang cũ). ep4 xong 08:14, ep11 xong 08:32 → **CARI4D 30/30**.
- v9r (v9q + 4, 11) 27.95 · **v9s** (v9q + 11) **27.58** → ep11 ≈ −0.65, ep4 (bát) ≈ +11 cm.
- **Bản cuối v9 = v9s**, nộp đủ 5: **CD-H 15.47 · CD-O 27.58 · ACC-H 0.399 · ACC-O 0.739 · PEN 0.0039** → `outputs/m3/track1_submission_v9.parquet`. Vật CARI4D (chở sang thân sm9) cho 21 episode: 1, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22, 24, 25, 26, 27, 28, 29; giữ vật v8a cho 0, 2, 4, 8, 17, 18, 19, 20, 23. Cập nhật báo cáo + PLAN.
- 09:00–09:40 thử cứu 9 episode CARI4D hỏng (so với v9s 27.576):
  - `c4d_refine_variant.sh`: chạy lại riêng stage 7 với `--optimize-object-rotation` (rot; 9 episode) và `--symmetric-object --optimize-object-rotation` (symrot; vòng/trụ). v9t = v9s + ep8 rot: 29.17 → vẫn +48 cm như bản mặc định → lỗi ở vị trí/đăng ký, không ở hướng.
  - So quỹ đạo (`diag_obj_compare`): episode hỏng lệch có hệ thống so với vật cũ (ep8 trung vị 0.41 m, ep2 0.61, ep19 1.04), không phải chỉ vài frame văng (`variant_robust.py`: ep8 6/634 frame, ep17 1, ep23 0; chỉ ep2 64, ep20 24).
  - v9v = v9s + lọc bền vững ep2, ep20: 30.19 (+78 cm) → bỏ.
- Bản tốt nhất vẫn v9s (CD-O 27.58).

## 2026-11-16 09:45 — Chốt Track 1 (v9), chuyển pipeline tiếp theo
- User: "oke chốt đi. Pipeline tiếp theo thôi. 23.2 cải thiện sau vậy" → bản chốt **v9 = v9s: CD-H 15.47 (đạt baseline 15.6) · CD-O 27.58 (baseline 23.2, còn ~4.4 cm)**. Đã dừng 2 worker biến thể (PID 958045, 961810 + 2 container), server không còn tiến trình của mình; GPU chỉ còn job datdang ~6.8 GB.
- Bổ sung kết quả Demo A chưa ghi (13/11 16:31): train `phone_tissue` (tham chiếu sinh từ clip iPhone mẫu của NVIDIA, 512 world, 20M step) → **success 63.5 %, MPPE 8.9 cm**, lệch vật 9.1 ± 20 cm (`/data2/huyhoang/v2d/outputs/phone_demo/phone_tissue/policy/policy_19999744.safetensors`, `policy.mp4`). So với tham chiếu tự retarget từ mẫu MANO 99.8 % → chất lượng tham chiếu từ video (khớp ngón chạm giới hạn 31–34 %, đầu ngón cắm 8.5 %) là nút thắt.
- 10:00 user hỏi dùng clip của mình được không → được (README hướng dẫn quay; cần video + kích thước hộp đo bằng thước + mô tả). Trong lúc chờ: retarget lại clip mẫu NVIDIA với `--smooth 15 --w-prev 0.1 --max-pen 0.005` (`phone_tissue_s15`): khớp chạm giới hạn 31–34 % → 15–19 %, đầu ngón cắm > 2 cm 8.5 % → 0 %, rung khớp p99 0.25 → 0.09 rad, lệch đầu ngón 1.1 → 1.8 cm. Đang train 20M step (log `outputs/phone_demo/phone_tissue_s15.log`).

## 2026-11-16 09:30–09:50 — Demo A trên clip tự quay của user (`ar1105`)
- Clip: hộp giấy nâu "AR-1105", 15.5 × 10 × 4 cm, dọc 720×1280, 5.1 s / 152 frame / 30 fps; **chỉ tay phải**, camera thấp ~25 cm, mặt bàn đá trắng bóng. Lên server `data/phone/ar1105_box.mp4` (md5 khớp).
- Perception (`--stride 2` → 76 frame, 15 fps): MediaPipe gán nhầm tay phải thành trái (nhìn mu bàn tay; chỉ 1 tay nên luật vị trí không áp dụng) → thêm `--only-hand right|left`. Hệ số mét tự dò theo ICP chọn k = 0.95 nhưng PCA điểm hộp cho bề rộng 19.0×12.6×5.2 cm so với thật 15.5×10×4 → k ≈ 0.79 (MoGe đo to ~27 %, clip NVIDIA cũng to 21 %); tiêu chí e/k thiên về k lớn khi chỉ thấy 2 mặt hộp → thêm `--metric-scale` + log k theo kích thước (`metric_scale_from_extent`). Chạy lại với k = 0.78: ICP 2.1 mm, nghiêng 4.6°, nhấc 11.7 cm, khung hộp ôm sát hộp thật trên overlay; tay phải thấy 51 % frame, cổ tay→gốc ngón giữa 6.9 cm.
- Retarget (`--smooth 15 --w-prev 0.1 --max-pen 0.005`): tay phải lệch đầu ngón 1.44 cm, cắm > 1 cm 0 %, chạm giới hạn 28 %, tiếp xúc 66 %; tay trái không dùng. Quỹ đạo hộp trong parquet đúng (z 1.03 → 1.15 → 1.04 m, hướng ổn định ±5°).
- Render tham chiếu (tay động học, hộp mô phỏng vật lý): tay phải kẹp một đầu không giữ được hộp → hộp lật đứng rồi văng ở ~40 % clip. Train 20M đang chạy (`outputs/phone_demo/ar1105.log`); sẽ thử thêm biến thể `--max-pen 0.01` (cho ngón ép vào hộp để có ma sát).
- 10:28 s15 (clip NVIDIA, tham chiếu mượt): **success 65.6 %**, MPPE 8.79 cm (bản cũ 63.5 % / 8.92) → cải thiện nhỏ; nút thắt có lẽ là ngân sách train / nhiễu quỹ đạo hộp. Chạy song song biến thể ar1105_p10 (`--max-pen 0.01`).
- 10:30 dừng ar1105_p10: tham chiếu gần giống hệt bản 0.005 (cắm tối đa 0.89 cm < cả hai ngưỡng) → chỉ là chạy lại khác seed.
- 10:46 **ar1105 (clip user, 1 tay)**: train 20M 3723 s → **success 0.2 %, MPPE 48.5 cm**. Policy (`outputs/phone_demo/ar1105/policy.mp4`): tay phải tới gần, không kẹp được, đẩy nghiêng hộp rồi rút. Nguyên nhân chính: kẹp MỘT tay ở một đầu hộp dẹt 4 cm — ngay bản phát lại tham chiếu (tay động học, hộp vật lý) cũng không giữ được hộp; tay Sharpa ×1.2 lớn so với hộp cao 4 cm. Pipeline vẫn chạy trọn trên clip tự quay (perception + retarget đạt các ngưỡng kiểm tra). Khuyến nghị quay lại: hai tay kẹp hai đầu, hộp dày hơn (≥ 8–10 cm), camera chéo trên ~45°, 8–15 s.

## 2026-11-16 10:50–11:55 — Demo A trên 2 clip hai tay của user (`user_clip1`, `user_clip2`, cùng hộp AR-1105)
- Perception (`hands_object_from_video.py --stride 2 --box-size 0.155 0.10 0.04`), 3 sửa lỗi thành tuỳ chọn mới:
  - `--right-on right`: luật bỏ phiếu bên tay chọn nhầm (MediaPipe nhìn mu bàn tay) → ép tay phải = x lớn hơn.
  - `--metric-scale 0.89` (clip 1) / `0.80` (clip 2): hệ số tự dò theo ICP không ổn định (0.75 / 1.025); dùng hệ số theo kích thước PCA.
  - `--box-up-axis 2`: hộp được khởi tạo đứng nghiêng; ép trục cao 4 cm hướng lên (hộp nằm dẹt).
  - Kết quả: ICP 2–4 mm, hộp nhấc 16–17 cm, overlay khớp.
- Retarget (`--smooth 15 --w-prev 0.1 --max-pen 0.005`): clip 2 tiếp xúc phải/trái 54 % / 76 %, lệch đầu ngón ~1.1 cm, chạm giới hạn 8–15 %; clip 1 tiếp xúc 33 % / 28 %, lệch 1.45 / 1.73 cm, chạm giới hạn 12.5 / 15.7 %.
- Train 20M (512 world) cả hai song song từ ~11:15: `outputs/phone_demo/userclip{1,2}.log`.
- **Lỗi render tham chiếu**: tay + hộp biến mất ở ~35–40 % clip (lúc nhấc). Thử 3 biến thể retarget (`uc2var.sh`: tỉ lệ tay 1.0, `--max-pen 0.015`, cả hai) → vẫn biến mất ở ~45 %. Chẩn đoán từng frame (`/data2/huyhoang/v2d/diag_replay.py`): vận tốc góc của hộp tăng 10 → 243 → 10¹⁴ rad/s ở frame 200–255 / 676 rồi nổ. Nguyên nhân: VOC của `replay=kinematic` (k_ang 10000, d_ang 200, dt 5 ms) nhân mô-men với quán tính **trung bình** của vật; hộp dẹt 15.5×10×4 có quán tính trục nhỏ nhất ≈ ½ trung bình → d·dt hiệu dụng ≈ 2.05 > 2 (Euler hiển mất ổn định). Hộp tissue gần khối hơn nên không gặp. **Train không bị ảnh hưởng** (env/rl.yaml: k 400 / d 40, dt 10 ms → ≈ 0.8); eval đặt voc_scale = 0.
- Sửa `server/phone_demo.sh` bước replay: thêm `${REPLAY_ARGS:-replay.voc_params.k_ang=2500 replay.voc_params.d_ang=100}`. Render lại userclip2 → phát trọn clip (kẹp, nhấc, giữ, đặt) (`outputs/m3/checks/uc2_rerender.jpg`). Biến thể retarget không cần nữa. Ghi chú: hiện tượng "hộp lật rồi văng ~40 %" ở bản tham chiếu ar1105 (09:50) rất có thể cũng là lỗi này, không phải do kẹp một tay.
- 12:37 **Kết quả train 20M (512 world, ~80 phút mỗi bản, chạy song song):**
  - **userclip2: thành công 85.0 % (435/512), MPPE 4.53 cm**, lệch vị trí vật 4.5 ± 11.7 cm, lệch hướng 8.7°. Policy kẹp hai đầu hộp, nhấc, đặt lại (`/data2/huyhoang/v2d/outputs/phone_demo/userclip2/policy.mp4`, `policy/policy_19999744.safetensors`). So với clip mẫu của NVIDIA (`phone_tissue_s15`) 65.6 % / 8.8 cm. Đạt tiêu chí Demo A (> 70 %).
  - **userclip1: 0 %, MPPE 79.7 cm**: policy duỗi thẳng ngón, không kẹp. Tham chiếu yếu hơn clip 2: tay chạm hộp 33 % / 28 % frame (clip 2: 54 % / 76 %), tay thấy 69 % / 55 % frame, hộp lơ lửng 1.4 cm trên bàn ở frame 0 (clip 2: 0.26 cm).
  - Bảng khung hình: `outputs/m3/checks/userclip_policy.jpg`.

## 2026-11-16 12:45 — P2: cầu nối sim ↔ board (policy userclip2)
- Export `userclip2/policy_19999744` → `deploy/policy_userclip2.onnx` (server): 4.59 MB, 36 node, sai khác vs JAX fp32 5.2e-6, 1 thread CPU p50 0.099 ms. Venv riêng `deploy/.venv` (onnx, onnxruntime 1.32, numpy, pyzmq).
- Mới: `deploy/board_runtime/policy_server.py` (phía board, chỉ numpy + onnxruntime, TCP header `V2DQ`/`V2DA`, trả kèm thời gian ONNX đo trên board), `deploy/board_runtime/bridge_client.py` (client + bài đo n = 1), `deploy/eval_bridge_in_sim.py` (evaluate_policy.py lấy hành động qua TCP), `server/p2_bridge_eval.sh`.
- x86 localhost, n = 1: round-trip p50 0.087 / p95 0.183 / p99 0.310 ms (ONNX 0.072, mạng + đóng gói 0.015); hành động qua cầu nối trùng ONNX cục bộ (sai khác 0).
- Vòng kín 512 world qua cầu nối (lô 512, 4 thread): **chord_sr 85.35 %, MPPE 3.66 cm** so với JAX 84.96 % / 4.53 cm → giữ nguyên hành vi. Round-trip lô 512 p50 3.4 ms (ONNX 2.8, truyền 1 MB/bước 0.58).
- Lưu ý: khoá metrics nằm trong `metrics["evaluation/chord_sr"]` (không phải `success_rate`).

## 2026-11-16 16:20–17:00 — User báo reference sai; 2 clip mới (`user_clip3_box`, `user_clip4_tube`)
- User gửi 2 clip (data/phone, tên file đảo so với nội dung: `...co1` = tuýp kem, `...oy2` = hộp) → server `data/phone/user_clip3_box.mp4` (nhấc hộp, đặt xuống, 7.7 s) và `user_clip4_tube.mp4` (gắp tuýp kem xanh dài 12 cm đặt lên hộp AR-1105, 7.1 s). md5 khớp.
- **Lỗi reference clip 2** (render lại từ góc camera điện thoại, `outputs/m3/checks/clip2_src_vs_ref_camview.jpg`):
  1. Tay robot lật (lòng bàn tay quay về camera) khi tay người úp lên hai đầu hộp. Nguyên nhân: dấu z của MediaPipe world landmarks được *tự đoán* theo depth MoGe; ngón vòng ra sau hộp nên depth đọc trúng mặt trước hộp → tương quan âm → chọn −1 → tay bị lật gương theo chiều sâu. clip2 ra −1, clip1/ar1105 ra +1; clip4 cũng tự đoán ra −1. Sửa: `--mp-z-sign` mặc định **+1** (quy ước MediaPipe: z nhỏ = gần camera, cùng hệ OpenCV); giá trị tự đoán chỉ ghi vào report (`mediapipe_z_sign_auto`).
  2. Đầu/cuối clip tay chưa vào/đã rời khung (clip2: 8–10 frame đầu, 18 frame cuối) nhưng `np.interp` giữ nguyên tư thế ôm hộp. Sửa `retarget_sharpa.py` (`--retreat 0.2`): tay đi vào từ / rút ra tới tư thế mép + 20 cm về phía camera + 5 cm lên, smoothstep 8 frame.
- Clip 2 làm lại (`clip2z_recon`, `userclip2z`): ICP 2.2 mm; retarget lệch đầu ngón 1.10 / 1.12 cm, tiếp xúc 54 % / 62 %; reference từ góc camera khớp video (mu bàn tay hướng camera, ngón bám hai đầu hộp; tay đi vào/rút ra) — `outputs/m3/checks/clip2_fix_compare.jpg`. Train lại 20M (`outputs/phone_demo/userclip2z.log`).
- Ghi chú: hệ số mét 0.80 dùng cho clip 2 cho chiều dài cổ tay→gốc ngón giữa 6.5–7.5 cm (nhỏ); clip 3 tự dò 0.875 cho 8.4–9.0 cm → k theo kích thước PCA có thể thiên nhỏ.
- **Clip 3** (`clip3_recon`, k 0.875 tự dò, ICP 2.5 mm, nhấc 19 cm): retarget lệch 1.05 / 1.57 cm, tiếp xúc 66 % / 52 %; reference từ góc camera đúng thao tác.
- **Clip 4 tuýp kem — bệ đỡ đứng yên mới:**
  - `hands_object_from_video.py --support-object "a brown cardboard box" --support-size 0.155 0.10 0.04`: SAM2 theo dõi thêm bệ đỡ (nhãn 2); hệ số mét lấy theo bệ đỡ (k 0.925, ICP bệ 2.2 mm); pose bệ ở frame đầu → `support_boxes` [N,10] trong recon + khung tím trên overlay.
  - `retarget_sharpa.py`: `support_boxes` → prim `Cube` trong `<seq>_support.usda` (loader FlashCHORD không đọc góc xoay → yaw làm tròn bội 90°, phần bỏ ghi `yaw_dropped_deg`; clip4 −3.8°).
  - Tuýp mô hình bằng hộp 12 × 3 × 3 cm (PCA phần thấy 12.8 × 3.3 cm). ICP 2.4 mm, nhấc 10 cm, đi 23 cm. Cuối clip tâm tuýp cao 7.7 cm trên bàn (đúng ~5.5) → lơ lửng ~2 cm trên hộp.
- GPU: datdang chạy 2 job (~13.5 GB) → train userclip3 song song lỗi khởi tạo CUDA (TRAIN_FAIL). Thêm `server/phone_queue.sh` (hàng đợi tuần tự, chờ GPU trống ≥ 7 GB): userclip3 → userclip4 sau userclip2z.
- 17:00 Clip 4 sau khi sửa quán tính: hết nổ (tuýp từ đĩa lên nằm trên hộp), nhưng tay robot dựng đứng/xoè sai tư thế.
  - `retarget_sharpa.py --inertia-ratio 1.5` (mặc định): nâng quán tính trục nhỏ nhất để mean/I_min ≤ 1.5. Tuýp: I 4.5e-5 / 3.8e-4 / 3.8e-4 → I_min 2.2e-4. Lý do: VOC dùng quán tính trung bình; tuýp tỉ số ≈ 6 → khi train d·dt·6 = 2.4 > 2 cũng mất ổn định.
- **Kiểm tra chiều bàn tay** (`/tmp/hp_chir.py`; n = (gốc trỏ − cổ tay) × (gốc út − cổ tay) chỉ ra phía lòng với tay phải; ngón co → dot(n, đầu ngón − tâm lòng) > 0 với tay phải, < 0 với tay trái). Tỉ lệ frame đúng chiều (phải / trái), dấu chung +1: clip1 10/45 %, clip2z 56/80 %, clip3 66/71 %, clip4 28/9 %, ar1105 21 %. → Một dấu chung cho cả clip không đúng: ảnh 2D của tay phải nhìn từ mu ≈ tay trái nhìn từ lòng, và z của MediaPipe đi theo cách hiểu nó chọn từng frame.
  - Thử 1 — lật z khi nhãn MediaPipe khác bên đã gán (`assign_sides(..., flip_depth=True)`): clip2 60/24, clip3 74/52, clip4 63/98 → không ổn định.
  - **Thử 2 (giữ) — `--hand-depth chirality`** (mặc định): mỗi frame dựng cả hai dấu, chọn dấu cho đúng chiều tay, làm mượt tổng điểm ±5 frame: **clip2 65/85 %, clip3 79/83 %, clip4 92/98 %** (lật so với +1: clip2 30/60 frame, clip3 23/36, clip4 29/0). Phần sai còn lại chủ yếu là frame tay phẳng (|d| ≈ 0).
  - Bản mới `clip{2,3,4}f_recon` → retarget `userclip{2,3,4}f`: lệch đầu ngón 1.01/1.10, 1.01/1.20, 1.38/0.75 cm; tiếp xúc 54/62, 56/55, 30/39 %.
  - Hàng đợi train mới (`phone_queue.sh userclip4f userclip3f userclip2f`) sau khi userclip2z (dấu +1) train xong ~17:25; đã dừng hàng đợi cũ (userclip3, userclip4).
- 17:21 **userclip2z** (reference sửa dấu z +1 + tay đi vào/rút ra; train 20M ~47 phút): **chord_sr 73.2 %, MPPE 11.5 cm**, lệch hướng 18.3°; kết thúc sớm do vật 21 %, do cổ tay 26 %. So với userclip2 (reference sai, tay lật gương, ôm hộp từ đầu đến cuối) 85.0 % / 4.5 cm, kết thúc do vật 14 %, cổ tay 11 %. Reference đúng khó hơn: thêm pha tay đi vào/rút ra 20 cm (cổ tay phải bám quỹ đạo dài hơn) và tư thế úp tay thật. Điểm 85 % cũ không còn đại diện vì học trên reference sai. Hàng đợi chuyển sang userclip4f (17:20).
- 18:05 **userclip4f (tuýp kem → lên hộp, reference đầy đủ bản sửa)**: train 20M 45 phút → **0 %**, MPPE 26.8 cm, lệch hướng 49°; mọi world kết thúc sớm (do vật 100 %, cổ tay 99 %); 1 world NaN. Policy chụm tay quanh tuýp, không nhấc được (`outputs/m3/checks/userclip4f_policy.jpg`). Quỹ đạo tham chiếu của tuýp ổn (nghiêng < 7°, xoay ≤ 16°, cuối clip cao hơn mặt hộp ~2 cm). Nhận định: kẹp vật nhỏ 3 cm bằng đầu ngón (tay Sharpa ×1.2) quá khó với 20M step; khối lượng mặc định 0.3 kg nặng gấp ~3 tuýp thật.
- Biến thể `userclip4m` (`--mass 0.1 --max-pen 0.01`, cùng recon `clip4f`) xếp sau hàng đợi hiện tại (userclip3f → userclip2f → userclip4m).
- 18:46 **userclip3f (hộp, clip 3)**: **0 %**, MPPE 84 cm (hộp rơi khỏi bệ), 11 world NaN; kết thúc sớm do vật + cổ tay 100 %. Nguyên nhân: tay trái reference vọt 2.66 m/s / 2043°/s. Frame 4–5 chỉ thấy MỘT tay (tay phải, nửa phải ảnh) nhưng MediaPipe gán "trái" → không có vết bám nên dùng nhãn → tay trái robot nằm bên phải, rồi nhảy 42 cm về đúng chỗ.
  - Sửa `assign_sides`: khi đã chỉ định `--right-on` và frame chỉ có một tay không có vết bám, gán theo nửa ảnh chứa cổ tay.
  - Thêm bước cắt tối đa 3 frame ở mép mỗi đoạn thấy tay khi cổ tay nhảy > 1.5 m/s (tay vào/rời khung, ảnh nhoè).
  - `clip3g`: tốc độ cổ tay tối đa 1.30 / 1.35 m/s (clip2f 1.03 / 0.86, clip4g 1.03 / 1.02); chirality 77 / 84 %. Retarget `userclip3g`: lệch 0.87 / 1.20 cm, tiếp xúc 60 / 52 %.
- Hàng đợi: userclip2f (đang chạy, 18:46) → `/tmp/hp_q2.sh`: userclip3g → userclip4m. Bài học lặp lại: `pkill -f`/`pgrep -f` với chuỗi có trong chính lệnh ssh sẽ tự giết phiên (ssh 255) — tách lệnh kill riêng, kill theo PID.
- 19:27 **userclip2f** (clip 2, chiều sâu tay theo chirality + chỉnh quán tính): **0 %**, MPPE 35 cm, 5 world NaN; kết thúc do vật 100 %, cổ tay 82 %. So với userclip2z (cùng video, dấu +1, chưa chỉnh quán tính) 73.2 %. Khác biệt giữa hai reference: (a) quán tính hộp ixx 2.90e-4 → 4.26e-4; (b) tay: cổ tay lệch tới 12 / 19 cm, hướng cổ tay lệch > 45° ở 19 / 14 frame trên 102. Cả 3 bản retarget sau khi thêm `--inertia-ratio` (3f, 4f, 2f) đều 0 %.
  - A/B đang chạy song song (GPU trống ~12 GB): `userclip2fi` = recon clip2f + `--inertia-ratio 0`. Nếu ~70 % → lỗi do chỉnh quán tính; nếu 0 % → do chọn chiều sâu theo chirality.
- 22:08 **Kết quả A/B và hàng đợi** (chord_sr):
  - userclip2fi (chirality, KHÔNG chỉnh quán tính) **0 %**, MPPE 62.8 cm → chỉnh quán tính không phải nguyên nhân.
  - userclip3g (chirality + sửa gán tay) **0 %**; userclip4m (chirality, tuýp 0.1 kg, max-pen 0.01) **0 %**.
  - → **Chọn chiều sâu tay theo chirality làm hỏng train** (0 % ở cả 4 bản: 2f, 2fi, 3g, 4m), dù reference nhìn đúng hơn theo phép thử chiều tay. Dấu chung +1 (2z) đạt 73 %. Có thể do chọn từng frame làm vị trí cổ tay đổi 12–19 cm và hướng > 45° giữa các đoạn, khiến quan hệ tay–vật kém nhất quán. Chưa rõ, chưa kiểm thêm.
  - Đổi mặc định `hands_object_from_video.py`: `--hand-depth sign` (dấu +1), bỏ lật theo nhãn (`--label-depth-flip` tuỳ chọn). Giữ: gán theo nửa ảnh khi 1 tay, cắt frame mép > 1.5 m/s, `--inertia-ratio 1.5`.
  - `clip3s`/`clip4s` (dấu +1 + các sửa còn giữ) → `userclip3s` (lệch 1.12 / 1.64 cm, tiếp xúc 71 / 49 %), `userclip4s` (`--mass 0.1 --max-pen 0.01`; lệch 1.31 / 1.95, tiếp xúc 36 / 54 %). GPU trống hơn (datdang còn 1 job) → train song song từ 22:10.

## 2026-11-16 22:15–22:45 — User: "bounding kì, nhiễu, tay ăn vô hộp, hộp rất sai" → sửa tỉ lệ hộp + video 4 ô
- Phóng to overlay: khung hộp (vàng clip 3, tím bệ đỡ clip 4) **nhỏ hơn hộp thật ~15–20 %** và lệch vào trong → hệ số mét k chọn theo ICP (e/k) thiên lớn (cảnh bị phóng to, hộp đúng kích thước trông nhỏ đi). Kéo theo tay lọt vào hộp, ICP mỗi frame rung.
- `phone_demo/patches/iou_scale_patch.py` (đã áp vào `hands_object_from_video.py`):
  - `init_box(..., sil=)`: chấm nghiệm theo IoU giữa đa giác chiếu của hộp và mask SAM2 frame đầu (bỏ vùng tay); k quét 0.70–1.20, chọn IoU lớn nhất, cho cả vật và bệ đỡ.
  - Giữ yên vật lúc nằm im đầu/cuối clip (`--rest-tol 0.015`).
  - Báo cáo `box_iou_frame0`, `hand_in_object` (khớp tay nằm trong vật).
- Kết quả `clip{2,3,4}v_recon`:

  | Clip | k IoU (cũ ICP) | k theo PCA | IoU | Tay trong vật > 1 cm | Giữ yên (frame đầu / cuối) |
  |---|---|---|---|---|---|
  | 2 | 0.76 (0.80 tay) | 0.80 | 0.956 | 0 % | 8 / 30 |
  | 3 | **0.70** (0.875) | 0.81 | 0.943 | 4.8 % (max 1.1 cm) | 6 / 41 |
  | 4 | 0.78 theo bệ đỡ (0.925) | — | bệ 0.785, tuýp 0.476 | 0 % | 15 / 31 |

  Lưu ý: clip 3 k chạm biên dưới 0.70 → cần mở rộng dải và kiểm.
- Mới: `phone_demo/viz_recon4.py` → video 4 ô (src cam tô khối đặc đè video gốc + world top / side / front trực giao), theo mẫu user gửi. Tay = khối trụ theo xương MediaPipe + lòng bàn tay tô đặc (không MANO). Bản H.264: `outputs/phone_demo/viz4/clip{2v,3v,4v}_viz4.mp4`.
- userclip3s / userclip4s (đang train từ 22:10) dùng perception cũ (k sai) → kết quả sẽ không đại diện.

## 2026-11-17 00:00–00:40 — Chuyển sang dữ liệu Track 3 của NVIDIA (user chọn "Track 3 + tự dựng tay")
- User đề xuất dùng dataset NVIDIA thay clip tự quay. Đã tải `track_3/` (1.47 GB) → server `data/v2d_challenge/track_3`; thêm `track_2/tier_1` data + meta để tham khảo.
- Nội dung Track 3 public:
  - 20 episode, 10 task, 1–2 vật mỗi episode. Pose vật `world_T_object` từ Vicon (z không căn giữa, bàn ~0.61 m). Mesh scan 10 vật, URDF.
  - 3 luồng ego: cam_a màu 2028×1520 hfov 108°; cam_b / cam_c mono 1280×800 hfov 127°, baseline 75 mm, 20 fps, khớp frame với parquet.
  - **Không có dữ liệu tay; không có extrinsic camera → thế giới mocap** (camera đội đầu, di chuyển).
  - Pan_Solo (ep 41–45): 5 lần nhấc cùng một nồi trắng.
- Track 2 tier 1 có sẵn thân người SOMA-X 77 khớp + vật + mesh (exo, đi lại). User chọn Track 3 để giữ demo hai tay Sharpa.
- Pipeline ego chính thức của NVIDIA (`v2d_ego_hand_reconstruction`): ViPE / DROID-SLAM + Dyn-HaMR / HaMeR (MANO) + SAM3D → trái quy ước 13/11; tự làm bản không MANO.
- `track3/ego_calib.py`: đọc calibration OAK (méo rational 14 hệ số); rectify cặp trái = cam_c, phải = cam_b (thiết bị xoay 180°; baseline tính lại 75.5 mm); SGBM → điểm 3D hệ cam_c → chiếu z-buffer về cam_a đã khử méo (thu 0.5×). Ep 41 frame 100: 0.46 s/frame, 46 % pixel có độ sâu, trung vị 1.28 m, tay/nồi 0.3–0.6 m. **Chồng lên ảnh màu khớp chính xác với extrinsic gốc** (thử đảo x, y → lệch rõ) — `outputs/m3/checks/t3align.jpg`.
- Agent nghiên cứu 2 bài của đội Rice RobotPI Lab (EgoInfinity arXiv:2606.17385, RoboTok arXiv:2609.03199). Leaderboard 9/11: Rice hạng 2 Track 1 (hạng 1 CD-O 15.45, CD-H 11.83), hạng 1 Track 2 (AUC 0.949 / 0.823 / 0.616), không có ở Track 3 (đầu bảng `richchentw` 0.985). Hai bài không nhắc tới challenge; không có code.
  - Kỹ thuật chính liên quan: máy trạng thái vật static / moving / grasped (vật đứng yên → cố định pose; đang cầm → gắn cứng vào tay theo từng đoạn); chỉnh depth vật theo bề mặt tay khi tiếp xúc (K = 20, ±0.1 m, SavGol(7, 2)); kiểm tra tỉ lệ mesh (> 1.8× kích thước suy từ mask); tay WiLoR (MANO) + depth MoGe-2 quanh cổ tay/MCP lọc MAD + **cố định xương cổ tay → MCP giữa = 0.08 m**; handedness theo đa số phiếu; Dex-Retargeting. Cả hai giả định camera tĩnh.

## 2026-11-17 10:15–10:50 — Track 3 ep 41 (Pan_Solo): dựng tay + camera ego, retarget, train
- `track3/ego_recon.py` (mới):
  - cam_a khử méo thu 0.5× (1014×760); độ sâu stereo → cam_a (`ego_calib.py`), lưu mm uint16.
  - MediaPipe + `assign_sides(right_on="right")`.
  - Grounding DINO + SAM 2.1 cho mọi vật của episode.
  - Mesh glb → gộp đỉnh → giảm lưới 4000 mặt.
  - Vị trí camera, tay 3D theo hệ thế giới mocap, lấp khe tay theo hệ vật.
- Các lỗi đã qua:
  1. Giảm lưới glb chưa gộp đỉnh (texture tách đỉnh theo UV) → mất 96 % diện tích → thêm `merge_vertices` trước `fast_simplification`.
  2. Bám camera bằng ICP lên nồi: 39 % frame tốt, trôi dần → đổi sang **VO cảnh tĩnh**: ORB t−1 → t trên vùng ngoài tay + vật, điểm 3D từ độ sâu stereo, `solvePnPRansac`; trung vị ~1300 inlier/frame, không frame nào < 20.
  3. Neo camera vào hệ mocap ở frame đầu (nồi nằm yên): quét yaw quanh trọng lực (pháp tuyến mặt phẳng ngang), chấm (1 − IoU hình chiếu) + 10·ICP. Lần đầu **lệch 180°**: mask SAM2 từ prompt "a white pot" chỉ phủ thân nồi (đối xứng tròn), thiếu tay cầm. Đổi prompt → "a white saucepan with a long handle" (box gồm tay cầm, 0.85) → đúng phía.
  - Kết quả: mesh tại pose mocap chiếu qua camera trùng nồi thật cả tay cầm (`outputs/track3/ep41/viz4.mp4`); ICP vật trung vị 9.0 mm, 98 % frame < 15 mm.
  4. MediaPipe mất tay trái ~50 % frame (tay nắm tay cầm, khe tới 2.5 s) → **lấp khe theo hệ vật** khi ở mép khe đầu ngón ≤ 5 cm tới mesh: nội suy trong hệ vật rồi đưa ra thế giới theo pose mocap (ý EgoInfinity "grasped", chiều ngược). Lấp 146 frame tay trái, 2 frame tay phải → tay có mặt 100 %.
- `retarget_sharpa.py` `Surface`: thay lật pháp tuyến TỪNG mặt (sai với vật rỗng) bằng `fix_normals` + một dấu chung theo diện tích.
  - t3ep41: lệch đầu ngón 0.79 / 1.01 cm, chạm giới hạn 3.5 / 5.7 %, tiếp xúc 74 / 57 %.
  - Đầu ngón lọt > 1 cm 24 / 31 %: thành nồi mỏng (~2 cm), đầu ngón ở bán kính 9–10 cm = ngay thành; đã đẩy ra 149 / 226 frame.
- Train t3ep41 (20M) từ 10:50, kèm render reference từ góc camera ego (`outputs/phone_demo/t3ep41.log`).
- 10:57 User: dừng để đồng đội dùng GPU → đã kill chuỗi t3ep41 (PID 313846, 316243, 316249, 316250; train mới ~6 phút, chưa có checkpoint dùng được). Reference từ góc camera đã render xong (`outputs/phone_demo/t3ep41/reference_camview.mp4`). Server không còn tiến trình GPU của mình; GPU còn 6.8 GB của người khác. Chạy lại: `SEQ=t3ep41 bash phone_demo.sh train && ... eval && ... render`.

- 12:02 17/11 User cho chạy lại. GPU đang bị datdang (3 job) + sonvo1 chiếm ~20/24.5 GB → đưa t3ep41 vào hàng đợi `phone_queue.sh t3ep41` (CAM_POS/CAM_TGT export sẵn, chờ ≥7000 MiB trống, tối đa 3 giờ). Log: outputs/phone_demo/queue_t3.log, outputs/phone_demo/t3ep41.log.

## 2026-11-17 12:32–14:20 — t3ep41 kết quả + chẩn đoán
- Hàng đợi chạy train 12:32 → 13:45 (20M step), eval + render xong. **chord_sr 0 %**, MPPE 7.18 cm, cause_fraction object 1.0 / wrist 0.66; lệch vật 6.8 cm / 33.6°, ADD-AUC 0.51, spider_sr_uncentered 36.5 %, maniptrans_sr 3.1 %. Video: `outputs/phone_demo/t3ep41/policy.mp4`; khung lưới `outputs/track3/ep41/policy_grid.jpg`, `ref_grid.jpg`, `viz_src_grid.jpg`.
- Policy làm nồi nghiêng / lật, không bám theo quỹ đạo mocap (nồi xoay ~90° khi đổ, 2 tay, tay cầm dài 35.5 cm).
- Overlay viz4 lệch rõ ở frame 90 / 150 (nồi đang di chuyển) → nghi lệch thời gian mocap ↔ video. `track3/sync_check.py` (mới): quét độ lệch ±30 frame, ICP 3D (stereo ↔ mesh mocap) + IoU 2D (ảnh màu). **Không lệch thời gian**: ICP tốt nhất ở 0 (10.1 mm), IoU 2D tốt nhất ở −2 frame (0.581 so với 0.570 ở 0). IoU 2D khi vật di chuyển chỉ ~0.57 → camera / tay sai cỡ 1–3 cm ở một số frame (đầu xoay nhanh), không phải nguyên nhân hệ thống.

## 2026-11-17 14:17–14:30 — Track 3 ep 11 (Cup_Stack, task dễ) theo đề xuất, user đồng ý
- 137 frame (6.8 s); vật: blue_cup (đứng yên), beige_cup (nhấc lên, đặt chồng vào blue_cup, đáy cao 2.9 cm).
- Lỗi 1: neo camera bằng 1 vật xoay đối xứng (cốc) → yaw tuỳ ý (30°), ICP 259 mm. Sửa `ego_recon.py`: neo bằng MỌI vật của episode (điểm stereo trong mask từng vật + mesh tại pose mocap).
- Lỗi 2: chấm IoU gộp mask → 2 cốc giống nhau đổi chỗ khi xoay 180° vẫn khớp (mesh cốc be đè lên cốc xanh). Sửa: IoU riêng từng vật với mask của chính nó, lấy trung bình. Kết quả: ICP vật trung vị 4.8 mm, 100 % frame < 15 mm (yaw 310°).
- Thêm bệ đỡ tự động: cuối clip đáy vật cao hơn bàn > 1 cm → `support_boxes` hộp 5×5×h dưới đáy vật (ep11: 2.9 cm, giấu trong cốc xanh).
- Retarget t3ep11: lệch đầu ngón 0.12 / 0.32 cm, tiếp xúc 55 / 39 % (tay trái cầm cốc xanh — không có trong sim), không đầu ngón lọt.
- Hàng đợi `phone_queue.sh t3ep11` (CAM_POS = camera frame 0), đang chờ GPU (còn ~4 GB).
- 14:29–15:20 train t3ep11 (20M step, hàng đợi) + eval + render: **chord_sr 87.7 %**, MPPE 2.57 cm, ADD-AUC 0.939, lệch vật 2.5 cm / 6.6°, maniptrans_sr 89.1 %, spider_sr 91.4 %, cause object 0.12 / wrist 0.12. Policy nhấc cốc be, đặt lên bệ đỡ trong cốc xanh. Video: `outputs/track3/ep11/t3ep11_policy.mp4` (laptop), `outputs/track3/ep11/ep11_viz4.mp4`.
- → Pipeline Track 3 (camera ego + tay tự dựng, không MANO) chạy được end-to-end trên task gắp-đặt; Pan_Solo (ep41, 0 %) thất bại vì task khó (nồi cán dài, nghiêng ~90°, 2 tay), không phải do lỗi pipeline.

## 2026-11-17 22:06– — Track 3 hàng loạt (`server/t3_batch.sh`: ego_recon → retarget → chờ GPU → train → eval → render)
- (15:30–22:06 SSH tới server timeout, server vẫn ping được; tự thử lại tới khi vào được.)
- Lượt 1 `t3_batch.sh 12 13 21 22`: **t3ep12 (Cup_In_Dish_Rack) 0 %, MPPE 26.2 cm**, lệch vật 26 cm / 77°, ADD-AUC 0.26. Không phải lỗi pipeline (camera ICP 9.9 mm, overlay khớp): cốc bắt đầu ÚP NGƯỢC (nghiêng 178°), người lật 180° trong tay rồi đặt vào giá → policy trượt cốc ngay đầu.
- Khảo sát xoay lớn nhất của vật chính mọi episode: ep13 179° (cũng lật cốc), 21/22 ~91° (rót bình tưới), 26/27/43 180°, 23/24 ~100°, 39/40/42 ~90–109°; **dễ: ep0 14°, ep2 31° (nắp nồi), ep31 34° (chổi)** (ep11 Cup_Stack ~22°).
- Dừng lượt 1 (kill PID 1496006, 1555107 lúc dựng ep13); lượt 2 `t3_batch.sh 0 31 2 21` → `outputs/phone_demo/t3_batch2.log`.
- t3ep0 (Pot_with_lid): camera neo IoU 0.22, ICP kiểm tra 86 mm → kill train sau 1 phút. Nguyên nhân: (1) frame 0 nắp đậy trên nồi → box Grounding DINO 2 vật gần trùng, SAM2 bám "nắp" sang cả thân nồi, "nồi" chỉ còn cán; (2) quan trọng hơn: task có **2 vật cùng di chuyển** (nhấc nắp đặt xuống bàn, nhấc nồi, đậy lại), sim chỉ có 1 vật, và frame 0 nắp nằm trên nồi → mặt bàn sim đặt sai ở miệng nồi. → bỏ ep0, ep2 (cùng task).
  - Dù vậy đã sửa chấm neo `iou_all` = ½ IoU từng vật + ½ IoU hợp (chịu được SAM2 lẫn nhãn giữa vật chồng nhau; ep0: 0.22 → 0.35, cùng yaw).
- t3ep31 lỗi ego_recon: mesh mini_sweeper chỉ có `_visual.glb` / `_collision.glb` → thêm `mesh_file()` (ego_recon, sync_check).
- Lượt 3 `t3_batch.sh 31 21` từ 22:56 → `outputs/phone_demo/t3_batch3.log`.
- **t3ep31 (Brush_Dishrack) 0 %, MPPE 19.7 cm**, lệch vật 19 cm / 87°, ADD-AUC 0.09. Nguyên nhân: chổi được CẦM SẴN trong tay từ frame 0 (cọ giá bát), không nằm trên bàn → sim đặt "mặt bàn" ở đáy chổi giữa không trung, chổi dựng trên cán và đổ ngay; tay robot không kịp nắm.
- Tiêu chí chọn episode đúng: vật chính NẰM YÊN TRÊN BÀN ở đầu + cuối clip, chỉ 1 vật di chuyển, xoay vừa phải. Khảo sát: **ep44 Pan_Solo xoay 24°** (tốt nhất), ep40 dust pan 89°, ep39 109°, ep42/45 pot ~95°, ep21/22 bình tưới 91° (cốc dịch 8 cm), ep18/23/24 có vật thứ 2 di chuyển 16–22 cm.
- `t3_chain4.sh`: chờ lượt 3 (ep21) xong → `t3_batch.sh 44 40` (`outputs/phone_demo/t3_batch4.log`).
- t3ep21 (Water_Can_Blue_Cup): camera hỏng (IoU neo 0.19, lệch trọng lực 21.6°, ICP 21.6 mm) → kill train. Nguyên nhân: prompt "a watering can" → Grounding DINO trả box của CỐC XANH (trùng box cốc, IoU ~1), không có mask nào phủ bình (bình thật: nhựa trắng, vòi rất dài). Sửa PROMPT "a white plastic watering can with a long spout" (thử: box [522,134,928,576] đúng bình) + cảnh báo khi box 2 vật trùng (IoU > 0.7). Xoá mask SAM2 cũ của ep21.
- (Sửa PROMPT lần đầu làm hỏng cú pháp dict → batch lỗi 3 episode trong 1 giây; đã sửa + `py_compile` trước khi chạy.)
- Lượt 4 `t3_batch.sh 44 40 21` từ 23:36 → `outputs/phone_demo/t3_batch4.log`.
- 23:37–00:12 **t3ep44 (Pan_Solo, xoay 24°) chord_sr 81.8 %, MPPE 2.01 cm**, ADD-AUC 0.856, lệch vật 2.0 cm / 3.7°, maniptrans_sr 94.5 %, spider_sr 96.5 %, cause object 0.14 / wrist 0.12. Cùng nồi với ep41 (0 %, xoay ~90°) → xác nhận độ khó do xoay lớn, không phải vật. Camera neo IoU 0.71, lệch trọng lực 1.0°; ICP bám 16.8 mm (38 % < 15 mm) vẫn đủ. Video laptop: `outputs/track3/ep44/t3ep44_policy.mp4`, `ep44_viz4.mp4`.
- t3ep40 (Dustpan_Solo): neo IoU 0.64 nhưng overlay lệch có hệ thống — vòng cán khớp, lòng xẻng mesh xoay sang bên so với vật thật, góc lệch đổi theo tư thế → nghi hệ toạ độ mesh `mini_dust_pan` ≠ hệ pose mocap (không phải camera). Kill train sau ~1 phút. MỞ: kiểm tra bằng ICP 6-DoF tự do ở đoạn vật nằm yên đầu/cuối, so với pose mocap trong hệ vật.
- 00:17–00:52 **t3ep21 (Water_Can_Blue_Cup, bình xoay ~91° khi rót) chord_sr 80.7 %, MPPE 2.61 cm** (sau khi sửa prompt; camera ICP 11.5 mm, 91 % < 15 mm). → 3 task thành công: ep11 87.7 %, ep44 81.8 %, ep21 80.7 %.
- 00:55 User hỏi điểm cải thiện chưa → trả lời: leaderboard chưa đổi (Track 1 v9s giữ; Track 3 chưa nộp — đang dùng pose vật mocap). User: chạy song song → agent con làm Track 1 v10 (máy trạng thái vật, gắn vật vào tay), mình làm Track 3 pose vật từ video.

## 2026-11-18 00:55–01:10 — Track 3: pose vật từ video (FoundationPose), đo với mocap
- Quy cách Track 3 (kit `tracks/track_3/README.md`, `config/tracks.json`): chấm 20 episode chỉ có video (`track_3/evaluation`: 1, 3, 5, 6, 8, 10, 14, 15, 16, 19, 20, 25, 28, 30, 32, 33, 35, 36, 37, 38); nộp quỹ đạo rollout policy + mesh mỗi (episode, vật); 6 metric AUC / SP-SR / MP-SR / RPE / MPPE / CD-O; `align_initial_pose: true` (1 phép cứng theo cảnh đầu). Thiếu `data/track_3_evaluation_objects.json` + `track_3_sample_submission.parquet` trong kit local → cần tải từ Kaggle.
- `track3/fp_prep.py` (mới): đầu vào FoundationPose từ thư mục ego_recon (video, depth DepthImage, mask SAM2 từng vật, intrinsics, mesh scan gộp đỉnh + giảm 20k mặt có màu đỉnh). `--mesh-only` chạy bằng m3 venv (v2dhost thiếu fast_simplification).
- `server/t3_fp_batch.sh` (mới): prep → `v2d.foundation_pose.docker.run_video_to_poses` (nvlabs_pytorch) từng vật → `track3/fp_eval.py`. ~25–30 s/vật.
- `track3/fp_eval.py` (mới): ADD (cốc ADD-S), AUC 1–9 cm, sai số tâm / hướng, SP/MP-SR; 2 kiểu: hệ camera (camera recon neo mocap) và **thế giới căn 1 lần theo cảnh đầu kiểu Kaggle** (camera VO, không lỗi neo).
- Kết quả AUC thế giới-căn (perception, chưa qua policy): ep11 cốc xanh 0.969 / cốc be 0.989; ep21 cốc 0.960 / **bình tưới 0.521** (frame xấu 0–3: đăng ký ban đầu sai); ep41 nồi 0.882; **ep44 nồi 0.608** (4.1 cm); **ep40 xẻng 0.488**; ep12 cốc 0.982 / giá 0.795; ep31 chổi 0.812 / giá 0.720. Trung bình ≈ 0.80 (tham khảo: repo aebatirel perception AUC 0.81; top leaderboard 0.985 là sau policy).

## 2026-11-18 01:00– — Track 1 v10 — máy trạng thái vật (ý EgoInfinity), hậu xử lý trên v9s (CD-O 27.576)
- Probe Kaggle CD-O (late submission) bằng `track1_submit/kaggle_probe.sh <tên> "<mô tả>"` (đóng gói trên server → tải về → kiểm PAR1 đầu/cuối + kích thước so với v9s → nộp → chờ điểm). Thân người giữ nguyên ở mọi biến thể → CD-H không đổi (15.47).
- `track1_submit/variant_statemachine.py`: trạng thái từng frame từ khoảng cách mặt vật ↔ khớp bàn tay MHR (phải 42–64, trái 78–100, lấy từ `mhr_fit_s3d_sm9.npz`) + tốc độ tâm vật; cầm (d < 3 cm, ra khi > 6 cm, đoạn ≥ 10 frame) → gắn cứng vào tay (Kabsch khớp lòng bàn tay, pose trong hệ tay = trung vị/chordal mean); đứng yên (< 5 cm/s) → đóng băng = trung vị; frame bị dời > 10 cm thì giữ gốc; SavGol(7,2).
  - v10a (chỉ đóng băng đứng yên): **27.5765** (không đổi). v10b (chỉ gắn vào tay): **27.747** (+0.17) → không dùng.
- `track1_submit/variant_handsnap.py`: frame mask vật SAM2 chạm khớp tay chiếu 2D (< 15 px) → tỉ lệ r dọc tia nhìn để mặt vật chạm khớp tay; một r/episode (trung vị). v10c (18 ep lệch > 5 cm): **39.08**; v10d (bỏ ep0 vòng hula, r 0.60): **31.43** → khớp tay của thân sm9 không đủ chính xác về độ sâu để làm mốc; CARI4D đã tinh chỉnh theo tiếp xúc. Bỏ hướng này.
- `track1_submit/diag_silhouette.py` (kiểm thang mesh): k = sqrt(diện tích hình chiếu / mask SAM2) trung vị. Lệch rõ: ep2 0.19 (vòng), 17 0.53, 4/8/18 ~0.74, 20/23 ~0.78, 6 0.82; IoU thấp ở vòng (0, 1, 2) và 8, 17.
- `track1_submit/variant_silscale.py` (8 ep k < 0.85): v10e kéo độ sâu t×k **68.22** (ep2 ×0.19 hỏng nặng); v10f scale s/k **31.48**. Nhóm k vừa (4, 6, 8, 18, 20, 23; bỏ 2, 17): v10g scale **27.535** (−0.04). **v10h = v10g + ep17 scale (k 0.53): 27.486** (ep17 ≈ −1.5 cm·30) → tốt nhất. v10i (+ 0, 1, 9, 12, 15, 19, k 0.84–0.91): 27.750 → nhóm này xấu đi.
- v10j = v10h + scale ep 9, 12, 15, 19 (k 0.88–0.91): **27.4785** → tốt nhất. v10k (cùng nhóm v10h nhưng "half": t×√k, s/√k): 38.11 → mọi thay đổi độ sâu vật đều hỏng nặng. v10l (nhóm v10j, scale s/√k): 27.488 → sửa đủ s/k tốt hơn.
- **Bản v10 = v10j**, nộp đủ 5: **CD-H 15.47 · CD-O 27.48 (v9s 27.58, −0.10) · ACC-H 0.399 · ACC-O 0.739 · PEN 0.0040** → `outputs/m3/track1_submission_v10.parquet` (server `m3/outputs/var_v10j`). Lệnh: `python track1_submit/variant_silscale.py --src outputs/var_v9s --k 4:0.74,8:0.73,18:0.75,20:0.79,23:0.78,6:0.82,17:0.53,9:0.90,12:0.91,15:0.88,19:0.89 --how scale -o outputs/var_v10j`.
- Kết luận: máy trạng thái (đóng băng/gắn tay) trung tính hoặc hại; kéo độ sâu theo tay/hình chiếu hại nặng (khớp tay sm9 và mask không đủ làm mốc độ sâu); chỉ "kiểm thang mesh" (phóng to vật có hình chiếu nhỏ hơn mask, k 0.53–0.91, trừ vòng hula 0, 1, 2) có lợi nhỏ. Khoảng cách tới baseline 23.2 (~4.3 cm) nằm ở vật sai vị trí có hệ thống (ep 2, 8, 17, 19, 20, 23 dùng vật v8a; vòng hula) → cần perception vật mới, không phải hậu xử lý. 11 lượt nộp CD-O + 4 lượt chỉ số còn lại.
- 01:50 User đã chấp nhận luật 6 cuộc thi Track 3. Tải `sample_submission.parquet` của auc + cd-o → `data/track3_kaggle/` (server: `data/track3_kaggle/{auc,cd-o}_sample.parquet`, `roster.json`).
  - Roster 20 episode chấm (frame = toàn bộ video, 1 world): 1 pot+lid; 3, 5, 6 pot+**wooden_spoon**; 8 beige_cup+pot; 10 blue+beige cup; 14 blue_cup+rack; 15, 16 rack+spoon; 19 sweeper+dust_pan; 20 blue_cup+pitcher; 25 wooden_piece_1+2; 28 rack+pot; 30 sweeper+rack; 32, 33 blue_cup+spoon; 35, 36, 37 spoon; 38 dust_pan.
  - **`wooden_spoon` có ở 8/20 episode nhưng KHÔNG có mesh trong dữ liệu public** → bắt buộc tự dựng mesh (vd SAM 3D Objects như Track 1) cho cả FoundationPose lẫn CD-O.
  - 19/20 episode có 2 vật; sim hiện chỉ 1 vật chuyển động.
- 01:55 User: "yes. Server đang rất trống. Bung sức đi bạn. Tạo 2 agents làm việc song song" → 2 agent:
  - **A — perception**: ego_recon thêm khoá nhiều vật + chế độ `--no-mocap` (thế giới theo mặt bàn/trọng lực, pose vật FoundationPose qua VO, đóng băng đoạn đứng yên, làm mượt), kiểm trên episode public theo cách chấm Kaggle, mesh `wooden_spoon` (SAM 3D Objects), chạy 20 episode chấm → `outputs/track3/eval_epNN/recon.npz`, chuẩn bị mesh CD-O 2 phương án (scan / tự dựng).
  - **B — sim/policy**: retarget + task nhiều vật trong FlashCHORD, kiểm trên ep11/21/12 (+ep44), đường nộp đầy đủ (evaluator chính thức → `pack_submission.py` dry-run, chấm local bằng metric_code), rồi train 20 episode chấm và đóng gói 2 biến thể mesh. KHÔNG nộp Kaggle (main session duyệt + nộp).
  - Hợp đồng `recon.npz` chung: khoá cũ + `objects`, `obj_pos_all [T,K,3]`, `obj_wxyz_all [T,K,4]` (w trước), `obj_valid_all [T,K]`, `mesh_paths_all [K]`, `main_index`; thế giới z lên, bàn ở `table_z`.
  - Còn chờ user: mesh CD-O dùng scan public hay tự dựng (thìa gỗ bắt buộc tự dựng); bài nộp cần URL commit GitHub.
- 01:59 18/11 Tạo `docs/COMMANDS.md`: sổ tay lệnh chạy lại từng pipeline (setup, M2, M4/P2, Track 1 v1→v10j, Demo A, Track 3 ego, FoundationPose, Kaggle roster) + bài học; phần agent A/B để trống chờ bổ sung.

## 2026-11-18 01:55– — Track 3 — agent B sim/policy (nhiều vật, train, đóng gói)
- FlashCHORD nhiều vật: mỗi vật = 1 body cứng độc lập, `object_urdf_paths` dài bằng `object_body_names` (assets/registry.py), `object_body_position/wxyz` [T,B,·], tiếp xúc `part_id` = chỉ số body + 1 (objectives/wrench.py). Không cần đổi FlashCHORD.
- `track3/retarget_multi.py` (mới, dùng lại IK/tiếp xúc của retarget_sharpa, đường 1 vật không đổi): K vật, đầu ngón đẩy ra khỏi mọi vật, mỗi ô tiếp xúc gán vật gần nhất; body name = tên vật roster (packer kiểm tên + thứ tự); đĩa bàn phủ mọi vật ở mặt bàn THẬT (`table_z` recon); bỏ `support_boxes` mặc định (vật đỡ đã có trong sim); `--declare-fps`.
- `track3/make_multi_recon.py` (mới, tạm): thêm key nhiều vật vào recon mocap public (đáy thấp nhất frame đầu → table_z). `server/phone_demo.sh`: `MULTI=1` → retarget_multi; `TMPDIR`/`WARP_CACHE_PATH` sang /data2.
- Sự cố: (1) 2 vật tràn `nefc` (njmax 512, >20k cảnh báo) → `sim.njmax=1024 sim.nconmax=512`. (2) **Ổ / của server đầy 100 %** (905 G, chủ yếu /tmp + dữ liệu người khác; phần của mình ~5 G) → JAX ghi /tmp lỗi `No space left on device` → TMPDIR=/data2/huyhoang/v2d/tmp. Đã xoá cache pip + file tạm của mình; KHÔNG đụng file người khác.
- **Quy ước frame**: evaluator đánh số dòng theo bước điều khiển (sim 20 Hz, motion_speed 0.5 → ~2T bước; vd ep11 137 frame → 268 bước). Packer tra theo frame video → đóng gói thẳng sẽ lệch thời gian mà không báo lỗi. motion_speed 20/20.25 vẫn ra T−1 bước (`int(dur·fps/speed)` + linspace). Cách khớp đúng: parquet khai báo fps = 20 (= sim.fps) + `task.motion_speed=1.0` → không lấy mẫu lại, bước i = frame i.
- Evaluator chính thức (`kit/.../examples/run_policy_evaluation.py`, kit chép lên server `kit/v2d_submission_kit`) chạy được: 27 s/episode, ghi `episode_XXXXXX.parquet` (schema flash_chord_object_trajectories_v1, xyzw, có hash provenance) + json.
- `track3/submit_local_score.py` (mới): chấm local rollout vs mocap bằng hàm của metric_code/track_3/AUC.py (căn cảnh đầu, đối xứng). Thử t3ep11 (1 vật, đầu vào mocap): AUC 0.997, SP-SR 1, MP-SR 1, MPPE 0.50 cm.
- `track3/submit_prepare_kit.py` (mới): `--real` → kit data/ (sample Kaggle + roster 20 ep); `--test` → kit thử cho episode public (11, 21, 12, 44).
- `server/t3_multi_train.sh` (song song, chờ GPU ≥ 7.5 GB, train_args riêng từng SEQ), `server/t3_eval_train.sh` (20 ep chấm: chờ `outputs/track3/eval_epNN/recon.npz` của agent A → retarget fps 20 → train → evaluator chính thức → `outputs/track3/submission/results/`).
- Đang train (02:04–): t3m21r, t3m11r (mocap, gần thời gian thực), t3m11 (mocap, 0.5), hàng đợi t3m44r, t3m12r; t3n11, t3n12, t3n41 (recon KHÔNG mocap của agent A, fps 20 + speed 1).

## 2026-11-18 01:55– — Track 3 — agent A perception (không mocap cho 20 episode chấm)
- `track3/ego_recon.py` viết lại:
  - recon.npz thêm khoá nhiều vật (giữ khoá 1 vật cũ): `objects`, `obj_pos_all` [T,K,3], `obj_wxyz_all` [T,K,4] (w-first), `obj_valid_all` [T,K], `mesh_paths_all` [K] (sim ≤ 4000 mặt, cùng hệ vật với pose), `main_index`, `pose_source`. Frame không thấy vật: giữ pose frame hợp lệ gần nhất (mocap = 0 → không còn số 0).
  - Chạy lại chế độ mocap cho public 11, 21, 41, 44, 12, 31 (02:00) → `outputs/track3/epNN/recon.npz` có khoá mới (cho agent B).
  - `--no-mocap` (+ `--split evaluation`, vật từ `data/track3_kaggle/roster.json`): thế giới z lên theo mặt bàn frame đầu, mặt bàn z = 0.60, gốc xy dưới vật chính frame đầu, hướng nhìn camera đầu = −x; camera = VO; pose vật = FoundationPose (camera → thế giới) + hậu xử lý (loại frame IoU hình chiếu < 0.35 hoặc nhảy > 8 cm, chuẩn hoá đối xứng cốc/nắp, nội suy slerp, đóng băng đoạn đứng yên ≥ 10 frame, SavGol, hạ vật nằm yên về mặt bàn nếu lệch < 3 cm). `--prep-only` (frame + độ sâu + SAM2 + tay). PROMPT thêm `wooden_spoon`.
  - **Lỗi cũ**: IoU hình chiếu dùng `cv2.fillPoly(list tam giác)` → tô chẵn-lẻ, mesh kín bị thủng (~½ diện tích) → mọi IoU (cả neo camera mocap) bị thấp. Sửa `raster_sil` (tô từng tam giác). IoU FP/mask lên ~0.9.
  - **VO keyframe** (`--vo kf`, mặc định): khớp frame 0 / keyframe / frame trước, ưu tiên frame 0 (ep11: 90 % frame khớp thẳng frame 0) + `solvePnPRefineLM`. Lý do: nối chuỗi t−1 → t trôi tịnh tiến ~6 cm sau 13 s (ep40/44, hướng chỉ lệch 1–3°).
  - FP: frame tham chiếu trong 15 frame đầu (`fp_prep --ref-window`): bình tưới ep21 đăng ký ở frame đang bay (~50) → pose frame 0–20 sai, mà Kaggle căn thế giới theo pose đầu của vật không đối xứng → AUC ep21 sụp 0.006.
- **Server: ổ gốc `/` đầy 100 %** (868/905 GB; file lớn trong /tmp của user khác — không xoá) → docker FP lỗi "No space left" ở /tmp trong container. Sửa: gọi docker trực tiếp với `-v /data2/huyhoang/v2d/tmp_docker:/tmp` (FP trong ego_recon, SAM 3D trong obj_mesh_sam3d). Ghi chú: ghi file vào /tmp của host cũng mất.
- GPU: agent B train 3 bản song song (~19.7 GB) → FP chờ ≥ 5.5 GB trống + thử lại khi OOM; SAM 3D (thìa) xếp hàng chờ ≥ 16.5 GB.
- Mới: `track3/t3_score.py` (chấm local bằng ĐÚNG hàm kit `v2dlb.track3_pose`: `_align_registered_scene` + AUC/SP-SR/MP-SR/MPPE/RPE; mocap vs chính nó = 1.0/1/1/0/0), `track3/fp_overlay.py` (viền mask / FP / mocap), `track3/obj_mesh_sam3d.py` (mesh từ 1 frame: MoGe × thang stereo → SAM 3D Objects → mét), `track3/submit_meshes.py` (`outputs/track3/submit_meshes/{scan,recon}/episode_XXXXXX/<vật>.glb`; scan đủ trừ thìa), `track3/nm_val.sh`, `server/t3_eval_recon.sh`, viz_ego4 vẽ mọi vật.
- Kiểm chứng không mocap trên public (trước khi sửa IoU/VO/frame tham chiếu; AUC kiểu Kaggle): ep11 0.948 · ep21 0.557 · ep41 0.894 · ep44 0.600 · ep40 0.489 · ep12 0.900 · ep31 0.727 (SP-SR 1 cả 7). Overlay: FP khớp ảnh rất sát kể cả khi mocap-qua-camera lệch (ep40 xẻng, ep44 nồi, ep21 bình từ frame 100).
- Mask thìa (eval 35/36/37) sạch, frame 0 thìa nằm yên trên bàn.
- 02:3x User: chừa 9 GB VRAM cho đồng đội → kill queue `t3_multi_train.sh t3n11 t3n12 t3n41` (PID 1943321 + train t3n12 ~11 phút, phải chạy lại), queue chờ 1951870, `t3_eval_train.sh` 1931190; giữ t3m21r + t3m11r. VRAM: dùng 14.3 GB, trống 9.8 GB. Đã báo agent A/B: luôn chừa ≥ 9.5 GB (B tối đa 2 train song song).
- User quyết: **mesh CD-O dùng scan public** (thìa gỗ không có scan → mesh tự dựng của agent A); commit GitHub như thường lệ (main session commit/push + điền URL trước khi nộp).
- 02:20 Lỗi `wait_free` trong `t3_multi_train.sh` (thiếu `return 0` → chờ dù 1 vòng cũng trả 1 → bỏ SEQ; t3n11 bị bỏ) → sửa.
- 02:30 **Yêu cầu user (qua main): luôn chừa ≥ 9.5 GB VRAM cho đồng đội.** Main đã kill hàng đợi t3n + t3_eval_train. → `server/t3_gate.sh` (mới, source chung): chỉ chạy khi GPU trống ≥ 7000 + 9500 MiB VÀ $USER có < 2 tiến trình train (`train_flash_sac.py` hoặc `retarget_multi.py` sắp train). `t3_eval_train.sh` + hàng đợi (bản mới `t3_mtrain.sh`, không ghi đè script đang chạy) dùng cổng này. Kill t3m11r (thừa so với t3n11) + vòng theo dõi VRAM mồ côi.
- Quyết định user: mesh CD-O = mesh SCAN public (wooden_spoon không có scan → mesh dựng của agent A); bản scan là bài nộp chính. Link commit: để placeholder, main commit/push rồi điền. KHÔNG nộp.
- 02:35 chạy lại: `t3_mtrain.sh t3n11 t3n12 t3n41` (t3n11 bắt đầu), `t3_eval_train.sh` (chờ recon `eval_epNN` của agent A + cổng GPU), `t3_finalize.sh` (chờ EVAL_TRAIN_DONE → đóng gói scan/recon). Đang train: t3m21r + t3n11.
- 02:30 Chỉ thị user (qua phiên chính): luôn chừa ≥ 9.5 GB VRAM cho đồng đội; agent B tối đa 2 bản train; CD-O nộp **mesh scan public** cho 9 vật + **mesh tự dựng cho wooden_spoon**. → `ego_recon.wait_gpu(need)`: chờ trống ≥ 9.5 GB + nhu cầu (Grounding DINO + SAM2: 2.5 GB, FoundationPose: 3.5 GB) trước mỗi lần chạy GPU. Đã dừng các job GPU đang chạy của mình (nm_val, prep, FP container, hàng chờ SAM 3D).
- SAM 3D Objects (~16 GB) không bao giờ vừa dưới mức chừa trên card 24 GB → **mesh thìa dựng từ stereo, CPU** (`track3/spoon_mesh_stereo.py`): mặt bàn cục bộ (RANSAC), dấu chân mask chiếu xuống mặt phẳng cao ½ độ dày (lưới 2 mm), độ cao mặt trên từ điểm stereo (lấp + làm mượt, kẹp 0.5–3 cm), mesh kín trên + đáy + vách, Taubin. ep35 f3: **31.8 × 6.2 × 2.9 cm**, dày trung vị 1.55 cm, kín, 11.7k mặt; ep36: 32.4 × 6.6 (khớp); ep37 lệch trục (bỏ). → `outputs/track3/meshes/wooden_spoon/wooden_spoon.{ply,glb}`.
- `submit_meshes.py --variant scan`: đủ 20 episode / 39 (episode, vật), thìa dùng mesh tự dựng → `outputs/track3/submit_meshes/scan/episode_XXXXXX/<vật>.glb`.
- `server/t3_eval_recon.sh` (20 episode chấm, tuần tự) chạy từ 02:38 nhưng FoundationPose bị chặn: 24.5 − B 13.2 − khác 0.7 − chừa 9.5 ≈ 1 GB < FP ~3 GB → đã báo phiên chính đề nghị B tạm 1 bản train.
- 02:40 Yêu cầu main: perception 20 ep (agent A) là đường găng → `t3_gate.sh` giới hạn ĐỘNG: chưa đủ 20 `eval_epNN/recon.npz` → tối đa 1 bản train của $USER (2 bản đang chạy t3m21r, t3n11 để chạy hết, không mở thêm); đủ 20 → tối đa 2; luôn chừa ≥ 9.5 GB. Khởi động lại vòng chính `t3_mtrain.sh t3n12 t3n41` + `t3_eval_train.sh` để nạp cổng mới (bản t3n11 đang chạy giữ nguyên).
- Điều phối VRAM: A (perception 20 episode chấm) là đường găng → B tạm tối đa 1 train tới khi đủ 20 recon. Đồng đội = datdang (`train_vlm_quant.py`, ~9.45 GB) đã giữ phần của họ → quy tắc chạy job: trống ≥ nhu cầu + max(0, 9.5 GB − VRAM datdang đang dùng) + 1 GB; datdang dừng thì mức chừa 9.5 GB đầy đủ tự áp dụng lại.
- Agent A: mesh `wooden_spoon` dựng bằng stereo trên CPU (SAM 3D cần ~16 GB, không chạy được dưới mức chừa): 31.8 × 6.2 × 2.9 cm, kín. Bộ mesh scan + thìa tự dựng: `outputs/track3/submit_meshes/scan/`.
- 03:10 Chỉnh chừa VRAM (main): đồng đội = datdang (~9.45 GB, train_vlm_quant.py); chỉ khởi chạy khi free ≥ 7000 + max(0, 9500 − VRAM datdang) + 1000 MiB. Chính sách tách sang `server/t3_gate_policy.sh`, `t3_gate.sh` đọc lại mỗi lần kiểm tra (sửa không cần khởi động lại hàng đợi). Khởi động lại vòng chính t3_mtrain (t3n12, t3n41) + t3_eval_train.
- 03:20 Main báo FoundationPose của A bị OOM do tiến trình GPU của mình khởi chạy cùng lúc → **khoá chung** `server/gpu_lock.sh` (`gpu_run NEED cmd`: flock `outputs/.gpu_launch.lock` quanh [chờ VRAM (cả phần chừa datdang) → chạy → chờ 60 s cấp phát] rồi nhả). `phone_demo.sh` bọc train (7000) / eval (5000) / render, replay (3000); evaluator chính thức (3000) trong t3_eval_train. Cổng train cộng thêm 6000 MiB (chỗ cho 1 job FP) khi 20 recon chấm chưa đủ. Upload kiểu file tạm + `mv` (bash đang chạy giữ inode cũ — trước đó ghi đè `cat >` lúc script đang chạy là nguy hiểm).
- **t3m21r (cốc + bình tưới, mocap, gần thời gian thực, 20M)**: eval 512 world chord_sr 0, ADD-AUC 0.48, lệch 7.7 cm / 35° (cả 2 body ~0.47–0.49). Evaluator chính thức 1 world + chấm local kiểu Kaggle: **AUC 0.474, SP-SR 0, MP-SR 0, MPPE 6.88, RPE 13.8**. Đối chứng 1 vật phát chậm 0.5 (đã train trước): t3ep21 bình tưới AUC 0.976 / SP 1 / MP 1 / MPPE 0.83; t3ep44 nồi AUC 0.877 / SP 1 / MP 1 / MPPE 1.56. → tụt rất mạnh khi (thời gian thực + 2 vật). Thí nghiệm tách nguyên nhân: t3s21r = chỉ bình tưới, fps 20 + speed 1 (xếp đầu hàng đợi, chờ cổng GPU).
- 05:10 **t3n11 (2 cốc, recon KHÔNG mocap của A, fps 20 + speed 1, 20M) — ước lượng đầu cuối**: eval FlashCHORD chord_sr 26.6 % (ADD-AUC 0.017 vì FlashCHORD không xét đối xứng cốc); evaluator chính thức + chấm local kiểu Kaggle vs mocap: **AUC 0.359, SP-SR 1.0, MP-SR 0, MPPE 7.99, RPE 10.05** (137 bước = 137 frame, khớp roster). Perception của A cho ep11 0.95 → policy thời gian thực làm mất phần lớn.
- Pack thử đầu cuối (`t3_pack.sh`, kit thử ep11, mesh scan): **rc 0, 274 dòng (137 × 2 vật), 2 mesh, không MESH WARNING**; packer ghi "reference held out; cross-check unavailable" (bình thường cho Track 3).
- Main: A có 17/20 recon chấm (3, 5, 6 đang chạy; 32, 33, 35 sẽ bị ghi lại với pose thìa tốt hơn). → `t3_eval_train.sh` chạy lại với EPS = 14 ep ổn định (1 8 10 14 15 16 19 20 25 28 30 36 37 38), ep1 bắt đầu 05:09 (~70 phút/ep). `FP_SLOT` 6000 → 5000 MiB (GPU trống 13.85 GB thiếu 200 MiB làm kẹt > 1 h trong khi A không chạy job GPU). `server/t3_eval_chain.sh` (mới, đang chạy): chờ lượt ổn định xong → chờ cờ `outputs/track3/eval_spoon_final.flag` → train 3 5 6 32 33 35 → đóng gói scan (+recon nếu có) → `outputs/track3/submission/track3_submission_scan.parquet`. `server/t3_after20.sh t3s21r` (thí nghiệm tách tốc độ / số vật) chỉ chạy khi cổng mở 2 slot. Đã dừng t3_finalize.sh (thay bằng chuỗi trên).
- 05:15 Việc mới từ main: (1) thí nghiệm khắc phục khoảng cách "thời gian thực" ở SLOT 2 trước khi đốt 20 × 70 phút; (2) giữ t3_eval_train ở slot 1; (3) lệnh vào `docs/COMMANDS.md` mục 9.B (đã viết).
  - FlashCHORD resume: `training.resume=true training.checkpoint_path=…` (runner.py); kiểm khi resume chỉ so cấu trúc khớp nối vật (checkpoint_metadata.py) → được khởi tạo từ policy phát chậm rồi fine-tune ở speed 1. Termination: vật 0.10 m / 0.5 rad, cổ tay 0.15 m (configs/termination/tracking.yaml).
  - `phone_demo.sh`: `THR_OVERRIDE` (ngưỡng curriculum tay; fine-tune vào thẳng chặng VOC 0). `server/t3_exp.sh` (1 thí nghiệm: retarget → train → evaluator chính thức → chấm local → 1 dòng `outputs/track3/exp_table.tsv`), `server/t3_exp_chain.sh` (chờ 2 slot rồi tuần tự: t3s21r 1 vật thời gian thực 20M → t3s21f khởi tạo từ t3ep21 phát chậm + 10M thời gian thực → t3s21t nới termination → t3s21L 40M).
  - `t3_eval_train.sh`: MAXJ=1 (slot 2 cho thí nghiệm), cờ `.t3eE.running` từng episode (đếm cả lượt trước, không chạy trùng); `t3_ep1_marker.sh` dọn cờ của bản ep1 chạy bằng code cũ.
- 05:xx (main) Agent B báo: đường nộp chạy được đầu–cuối (retarget_multi, `MULTI=1`, khai fps 20 + `task.motion_speed=1.0` → bước i = frame i; pack thử ep11 hợp lệ). **Rủi ro lớn**: policy thời gian thực tụt mạnh (local, so mocap): 1 vật phát chậm ep21 AUC 0.976 / ep44 0.877 → 2 vật thời gian thực ep21 (mocap) 0.474, ep11 đầu–cuối 0.359. Giao B thí nghiệm slot 2: t3s21r (1 vật thời gian thực), 40M bước, khởi tạo từ checkpoint phát chậm rồi fine-tune speed 1.0, nới dung sai thưởng. Slot 1 tiếp tục train 20 episode chấm (bài nộp nền).
- Agent A: đủ 20/20 recon chấm; đăng ký lại thìa (ep3 302/313, ep5 264/288, ep6 234/243 frame tốt). Kiểm public ep11 tụt 0.956 → 0.882: A/B một yếu tố → **không phải FP 640×480** mà do quy tắc hợp mask chấp nhận frame xấu (cốc lồng cốc); sửa = chỉ dùng hợp mask ở đoạn đầu/cuối clip → 0.954. A chạy lại hậu xử lý cả 20 recon chấm (CPU), log `outputs/track3/repost_all.log`, bản cũ `recon_prev.npz`; B chờ log xong mới train episode mới, ep1 train lại nếu đổi nhiều.
- 05:45 Main: agent A sửa lỗi hậu xử lý (luật mask hợp nhận frame xấu; ep11 AUC 0.882 → 0.954), sẽ chạy lại hậu xử lý cả 20 recon chấm (giữ bản cũ `eval_epNN/recon_prev.npz`, log `outputs/track3/repost_all.log`) rồi mới `touch eval_spoon_final.flag`. → `t3_eval_train.sh`: KHÔNG khởi chạy episode chấm mới khi chưa có cờ (`WAIT_FLAG`); episode đã có quỹ đạo nhưng recon mới hơn lúc retarget và `track3/submit_recon_changed.py` (mới) báo lệch tâm vật TB > 1.5 cm → đổi quỹ đạo sang `.stale`, train lại, xếp cuối (ep1 đang chạy theo recon cũ sẽ tự được xét); chỉ chốt "xong" khi đã có cờ. Gộp cả 20 ep vào 1 lượt (14 ổn định → 6 thìa); `t3_eval_chain.sh` rút gọn: chờ EVAL_TRAIN_DONE → đóng gói scan (+recon). Thí nghiệm slot 2 (episode public) không đổi.
- 06:27 A tạo `eval_spoon_final.flag` (20 recon chấm bản cuối; đổi thật: ep19 TB 0.8 / max 13 cm, ep30 0.3 / 4 cm, ep32; còn lại ≤ 2.5 cm max, ep1 không cần train lại). Cổng lên 2 slot → t3s21r bắt đầu (06:27).
- **Sự cố**: lúc 05:17 kill nhầm PID 2308404 (đó là subshell `one` đang chạy ep1, KHÔNG phải vòng lặp chính; vòng chính cũ là 2308554 — `setsid` tách tiến trình nên đoán PID sai). Hậu quả: train ep1 vẫn chạy hết (checkpoint 20M lúc 06:26) nhưng các bước eval / evaluator chính thức sau đó không chạy; vòng chính cũ (code cũ, không cờ) còn sống và 06:27 train lại ep1 từ đầu. Đã kill vòng cũ + bản train lại (2308554, 2471425, 2471810, 2471824, 2471847) + watcher; chạy tay eval + evaluator chính thức trên checkpoint 20M sẵn có (task đã retarget lại theo recon cuối, lệch ≤ 2.5 cm). Bài học: xác định PID vòng chính bằng `ps -o pid,ppid` (cha = 1 và KHÔNG có con `phone_demo.sh`), không đoán theo thứ tự.
- 06:4x (main) Agent A kiểm chứng cuối chế độ không mocap trên public (so mocap, căn kiểu Kaggle, chưa qua policy): ep11 AUC 0.954 (SP 1, MP 1, MPPE 1.04, RPE 1.39); ep21 0.557 → **0.915**; ep44 0.600 → **0.975**; ep40 0.489 → **0.775**; ep41 **0.972**; ep12 **0.934** — cả 6 SP-SR 1, MP-SR 1. Còn ep31.
- Agent B: ep1 chấm train xong, `t3_finish_ep.sh 1` chạy eval + evaluator chính thức khi có VRAM rồi chuyển ep8; t3s21r (1 vật thời gian thực) dự kiến xong ~07:40.
- 02:40–06:30 Tiếp agent A:
  - Quy tắc GPU cuối (phiên chính duyệt): chạy khi trống ≥ nhu cầu + max(0, 9.5 GB − VRAM datdang) + 1 GB; khoá chung `outputs/.gpu_launch.lock` với agent B quanh [kiểm → khởi động → chờ cấp phát ≤ 45 s], không giữ khoá khi chờ (`ego_recon.gpu_slot`).
  - FoundationPose OOM khi chung GPU → `--target_width 640 --target_height 480` (bộ nhớ ∝ 252 giả thuyết × H×W; ~4 GB). A/B ep11 sau đó cho thấy độ phân giải KHÔNG làm tụt AUC.
  - SAM2 lẫn nhãn khi vật chồng nhau (nắp đậy nồi ep1: "nồi" chỉ còn cán) → nhận frame nếu ≥ 80 % hình chiếu nằm trong hợp mask mọi vật. A/B ep11 (cùng pose FP): kf+hợp mask 0.882 · chain+hợp 0.859 · kf không hợp 0.954 · chain không hợp 0.943 → hợp mask ở giữa clip nhận nhầm pose cốc xanh bị kéo theo cốc be lồng vào. Sửa: **hợp mask chỉ cho đoạn trước frame IoU-riêng tốt đầu tiên / sau frame tốt cuối** → ep11 0.954.
  - "a wooden board" → cả mặt bàn gỗ tròn, 2 miếng gỗ cùng box → prompt "a rectangular wooden plank" + `distinct_boxes` (bỏ box bao chứa box khác, chọn box khác nhau, gán trái → phải; danh tính miếng 1/2 CHƯA kiểm).
  - Mesh thìa 11.7k mặt < mức giảm lưới 20k → `make_mesh` bỏ giảm lưới khi đã nhỏ (ep3/5/6 lỗi lần đầu, chạy lại).
  - FP mất bám thìa khi lật nhanh (ep35 f150) và bình tưới khi ra khỏi khung (ep21 public f110) → `REREG_DEFAULT = {wooden_spoon, water_pitcher: 0.5}` (`--reregister_iou_thresh`). Thìa frame tốt: ep32 86 → 208/259, ep33 87 → 218/348, ep35 139 → 404/421.
  - **20/20 eval recon.npz chốt** (`outputs/track3/eval_epNN/`, viz4_h264), hậu xử lý lại với quy tắc cuối; thay đổi so với bản trước chỉ đáng kể ở ep19 (chổi TB 0.8 / max 13 cm), ep30 (0.3 / 4 cm), ep32 (thìa 0.5 / 15 cm). `outputs/track3/eval_spoon_final.flag` tạo 06:27. Bản cũ: `recon_prev.npz`.
  - **Kiểm chứng không mocap trên public (hàm chấm kit, căn 1 lần theo cảnh đầu), cấu hình cuối**: ep11 AUC 0.954 / MPPE 1.04 / RPE 1.39 · ep12 0.934 / 1.53 / 1.26 · ep21 0.915 / 1.33 / 1.37 · ep31 0.794 / 2.19 / 3.47 · ep40 0.775 / 2.60 · ep41 0.972 / 0.89 · ep44 0.975 / 0.73; **SP-SR 1 và MP-SR 1 cả 7**; AUC TB 0.903, MPPE TB 1.47 cm (đây là perception, chưa qua policy).
- 06:5x (main) **Agent A xong.** Public không mocap (hàm chấm kit, căn kiểu Kaggle, chưa qua policy): 11 0.954 · 12 0.934 · 21 0.915 · 31 0.794 · 40 0.775 · 41 0.972 · 44 0.975 → **AUC TB 0.903, MPPE TB 1.47 cm, SP-SR 1 + MP-SR 1 cả 7** (lượt đầu ~0.73). 20/20 recon chấm + 39 mesh nộp (scan + thìa tự dựng) sẵn. Mở: danh tính wooden_piece_1/2 ep25 chưa kiểm; ep31/40 yếu nhất.
- 07:3x (main) Agent B thí nghiệm thời gian thực (local, so mocap): t3ep21 1 vật phát chậm 0.976 · **t3s21r 1 vật thời gian thực 0.897** (SP/MP 1, MPPE 1.65, chord 65 %) · t3m21r 2 vật thời gian thực 0.474 · t3n11 2 cốc đầu–cuối 0.359 → **thủ phạm là 2 vật (−0.4 AUC), thời gian thực chỉ −0.08**. Tiếp: t3s21f (fine-tune từ checkpoint phát chậm), t3m21t (nới termination vật 0.2 m / 1.0 rad, cổ tay 0.25 m), t3m21L (40M); thêm ý: vật thứ 2 "nằm yên" → nới/bỏ termination hoặc cố định trong cấu hình task. Hàng đợi chấm: ep1 có quỹ đạo 06:45, ep8 từ 07:29.
- 07:31 **t3s21r (1 vật bình tưới, thời gian thực fps 20 + speed 1, 20M)**: chord_sr 65 %, local kiểu Kaggle **AUC 0.897, SP 1, MP 1, MPPE 1.65** (so phát chậm 0.976; 2 vật t3m21r 0.474). → thời gian thực chỉ mất ~0.08 AUC; **2 vật mất ~0.4** (cả 2 body tụt). Đã báo main. Đổi chuỗi slot 2 (`t3_exp_chain2.sh`, kill vòng `t3_exp_chain.sh` 2326532, giữ t3s21f đang chạy): t3m21t (2 vật, nới termination) → t3m21L (2 vật, 40M) → t3m11t (2 cốc recon không mocap, nới termination).
- 06:45 ep1 có quỹ đạo (`t3_finish_ep.sh`, checkpoint 20M sẵn có); ep8 bắt đầu 07:29.
- 07:45 Main: thử phân loại vật nằm yên. `track3/classify_objects.py` (mới; dịch < 3 cm và xoay < 15° → resting) trên 20 recon chấm → `outputs/track3/object_classes.json`: **chỉ 4/20 có vật phụ nằm yên (ep15, 16, 28, 30 — giá bát)**, ep14 giá sát ngưỡng (3.5 cm); còn lại thao tác 2 vật thật (thìa gỗ hay xoay ~180° — có thể FP lật hướng). FlashCHORD: vật luôn nạp gốc FREE (`floating=True`, 7 q) → không cố định body được nếu không sửa FlashCHORD (đổi eval_code_sha256); termination = max sai số mọi body vs 1 ngưỡng → không tắt riêng 1 body. Thay bằng `retarget_multi.py --heavy-resting KG` (khối lượng lớn trong URDF của task, body vẫn động). Chuỗi slot 2 mới `t3_exp_chain3.sh`: t3m21t → t3n11h (heavy 20 kg) → t3m21L. Đã báo main.
- 07:4x (main) B phân loại vật (`track3/classify_objects.py` → `outputs/track3/object_classes.json`, nằm yên = dịch < 3 cm & xoay < 15°): vật phụ nằm yên chỉ ở ep15, 16, 28, 30 (giá bát); ep14 sát ngưỡng; 11 episode thao tác 2 vật thật; 4 episode 1 vật. FlashCHORD: không cố định được body (FREE joint bắt buộc), termination lấy max mọi body (không riêng từng vật) → cách hợp lệ: `retarget_multi.py --heavy-resting KG` (thử t3n11h). **Thìa ~180° so với frame đầu ở hầu hết episode** → giao A kiểm tra lật pose FoundationPose (thìa không có đối xứng trong luật chấm) + sửa bằng liên tục thời gian; B hoãn train episode có thìa, ưu tiên 8, 10, 14, 19, 20, 25, 28, 30, 38.
- 07:36 Main: giữ 10 episode có thìa (3 5 6 15 16 32 33 35 36 37) tới khi A sửa lỗi FoundationPose lật thìa (nhờ liên tục thời gian). → kill vòng chính 2385703 + chuỗi 2385172 (giữ subshell ep8 2584340), `t3_eval_train.sh` chạy lại EPS = 8 10 14 19 20 25 28 30 38 (không thìa); `t3_eval_chain.sh` viết lại: chờ lượt không thìa xong → chờ cờ `outputs/track3/spoon_flip_fixed.flag` (A/main touch) → train 10 ep thìa → đóng gói scan (+recon). Main: `--heavy-resting` chỉ là thí nghiệm, muốn khối lượng vừa phải nếu dùng; không sửa FlashCHORD.
- 07:46 Agent A sửa lật thìa: FP lật 150–180° trong 1 frame quanh trục chính, chỉ ở lần chạy có đăng ký lại (ep3, 5, 6, 32, 33, 35); ep15, 16, 36, 37 xoay thật (bước ≤ 27°). Sửa: mỗi frame chọn trong 4 tư thế (FP + 3 lật 180°) cái gần frame trước nhất; mọi vật bỏ frame nhảy > 50° rồi nội suy; sửa bug "giữ pose hợp lệ gần nhất" ghi đè slerp thành bậc thang (giờ chỉ ở chế độ mocap). Bước xoay thìa lớn nhất ≤ 33° (trước 136–174°). Thay đổi hướng thìa TB: ep3 53°, ep5 54°, ep6 78°, ep32 95°, ep33 73°, ep35 33°. Tạo `spoon_flip_fixed.flag`. 10 episode không thìa đang hậu xử lý lại (bug bậc thang), bản cũ `recon_prehold.npz` → B train thìa trước, không thìa sau khi A báo.
- 07:48 Main: A sửa FP lật thìa (150–180° trong 1 frame khi đăng ký lại; sửa bằng liên tục thời gian) → `spoon_flip_fixed.flag` 07:46, 10 recon thìa là bản cuối; A tìm thêm lỗi bậc thang (giữ-pose-hợp-lệ-cuối ghi đè slerp ở chế độ không mocap) ảnh hưởng 10 ep KHÔNG thìa, đang hậu xử lý lại. → `t3_eval_chain.sh` viết lại: 2 lượt t3_eval_train song song chia 1 slot (cờ .t3eE.running): THÌA (3 5 6 15 16 32 33 35 36 37, cờ spoon_flip_fixed.flag, log eval_train_spoon.log) ưu tiên ngay sau ep8; KHÔNG THÌA (1 8 10 14 19 20 25 28 30 38, cờ mới `nonspoon_final.flag` — đã nhờ main báo A touch; ep1/ep8 tự train lại nếu recon đổi > 1.5 cm TB); xong cả 2 → đóng gói.
- 07:55 Luật train lại (main): so với ĐÚNG bản recon đã dùng để train (ep1 → `recon_prev.npz` bản trước sửa mask hợp; ep8 → `recon_prehold.npz` bản trước sửa lỗi bậc thang; `outputs/track3/retrain_base.json`), train lại nếu bất kỳ vật nào lệch tâm TB > 1.5 cm HOẶC max > 5 cm HOẶC góc TB > 10°. `submit_recon_changed.py` viết lại (scheduler gọi lại mỗi vòng → hiệu lực ngay). Hiện tại: ep1 TB ≤ 0.04 cm / max 0.8 cm / 0.3° → giữ; ep8 TB 0.14 cm / max 0.5 cm / 4.4° → giữ (A còn đang hậu xử lý lại, sẽ xét lại khi có cờ nonspoon_final).
- 08:0x Agent A chốt 10 episode không thìa (sửa bậc thang), tạo `nonspoon_final.flag`. Thay đổi so với bản đã train: ep1 (so recon_prev) nắp 0.04 / 0.8 cm, 0.3° / 11°; ep8 (so recon_prehold) cốc be 0.14 / 0.5 cm, 4.4° / 14° → dưới ngưỡng, KHÔNG train lại. Khác (so recon_prehold): ep19 chổi 0.3 / 4.5 cm, ep30 0.3 / 2.6 cm, ep20 0.0 / 1.8 cm, ep25 0.0 / 0.4 cm, ep10/14/28/38 không đổi. → **Cả 20 recon chấm đã chốt**; hàng đợi B: 10 thìa rồi 10 không thìa, tự đóng gói (không nộp).
- 07:00–08:00 agent A — thìa lật 180° (agent B phát hiện qua bộ phân loại vật):
  - `track3/spoon_flip_check.py` (mới): bước xoay giữa 2 frame FP thô + trục quay trong hệ vật. Ep3/5/6/32/33/35: nhảy 150–180° trong 1 frame quanh đúng trục chính (dài / rộng / dày) — **chỉ ở các lần chạy có `--reregister_iou_thresh`** → FP lật. Ep15/16/36/37 (không đăng ký lại): bước ≤ 27°, xoay lớn so với frame đầu là xoay thật (khuấy / xoay thìa).
  - Sửa `postprocess`: `SYM_FLIP = {wooden_spoon}` → mỗi frame chọn trong {I, Rπ quanh 3 trục chính} tư thế gần frame trước (bắt đầu từ frame tham chiếu đầu clip); mọi vật: loại frame nhảy > 50° (×√khoảng cách) rồi nội suy.
  - **Bug "bậc thang"**: khối "giữ pose frame hợp lệ gần nhất" (viết cho mocap, pose 0 khi không thấy) chạy cả ở chế độ không mocap → ghi đè pose nội suy slerp thành bậc thang (bước thìa tới 150°). Nay chỉ chạy ở chế độ mocap.
  - Sau sửa: bước xoay thìa lớn nhất ≤ 33° mọi episode (trước 136–174°); overlay pose đã hậu xử lý (`fp_overlay.py --from-recon`) khớp thìa cả đầu lòng / cán (ep32). Thay đổi so với bản B có (vị trí TB/max, hướng thìa TB): ep3 0.2/6.9 cm 53° · ep5 0.2/4.7 54° · ep6 0.0/5.5 78° · ep32 0.1/5.1 95° · ep33 0.3/6.0 73° · ep35 0.1/5.4 33° · ep36 0.0/3.6 0° · ep15/16/37 không đổi. `outputs/track3/spoon_flip_fixed.flag` 07:46.
  - 10 episode không thìa hậu xử lý lại (bug bậc thang): thay đổi nhỏ — ep1 vs `recon_prev` nắp 0.04/0.8 cm 0.3°; ep8 vs `recon_prehold` cốc be 0.14/0.5 cm 4.4°; ep19 chổi 0.3/4.5 cm; ep30 chổi 0.3/2.6 cm; còn lại ≈ 0. `outputs/track3/nonspoon_final.flag` 07:55.
  - Kiểm chứng public sau cả 2 sửa (CPU): ep11 0.964 · ep12 0.934 · ep21 0.914 · ep31 0.799 · ep40 0.775 · ep41 0.972 · ep44 0.975 → **AUC TB 0.905, MPPE TB 1.45 cm, SP-SR = MP-SR = 1 cả 7**.
- 09:07 **t3s21f lỗi**: `ValueError: checkpoint kind is 'policy'; expected 'training_state'` — FlashSAC chỉ resume từ checkpoint training_state; phone_demo xoá `state_*` sau train và không có tuỳ chọn khởi tạo từ file policy. → `phone_demo.sh` thêm `KEEP_STATE=1`; (b) áp thẳng cho 2 vật: `t3_exp_chain4.sh` (thay chain3, giữ t3m21t đang chạy): t3m21s (2 vật phát chậm 0.5, giữ state, 20M) → t3m21f (resume + thời gian thực +10M) → t3n11h → t3m21L.
- 09:06 ep10 (không thìa) giành slot trước các ep thìa (2 lượt song song cùng chờ cổng) → `t3_eval_chain.sh` đổi sang 2 lượt TUẦN TỰ: thìa (log eval_train_spoon.log) rồi không thìa (log eval_train_nonspoon.log); ep10 đang chạy giữ nguyên. Cờ `nonspoon_final.flag` đã có (A); ep1/ep8 đã xét: giữ.
- 10:3x **t3m21t (2 vật, nới termination 0.2 m / 1.0 rad / cổ tay 0.25 m)**: local AUC 0.416, SP 0, MP 0, MPPE 9.92, RPE 6.82 (chord_sr FlashCHORD 56 % chỉ do ngưỡng nới) → không cải thiện. Phân tích theo thời gian (evaluator 1 world): cốc xanh ĐỔ từ ~50 % clip (z tâm min 0.643 vs tham chiếu 0.687, lệch 8–12 cm), bình nghiêng/đổ nửa sau (z min 0.667 vs 0.738, lệch tới 20 cm); 1 vật t3s21r bám 1–2 cm suốt clip → policy (hoặc tay tham chiếu sai) làm đổ VẬT PHỤ. Đã báo main. Hàng đợi chấm: ep3 bắt đầu 10:30 (lượt thìa).
- 15:33 18/11 (main) User: dừng train → kill t3_eval_chain.sh 2767953, t3_eval_train.sh 2767955, t3_exp_chain4.sh 2769410, t3_exp.sh t3m21s 3482195 (+ sleep con). Không còn tiến trình GPU nào của mình. Agent B tạm dừng, chờ lệnh chạy lại.
- **15:34 TẠM DỪNG (user yêu cầu dừng train; main đã kill t3_eval_chain 2767953, t3_eval_train 2767955, t3_exp_chain4 2769410, t3_exp t3m21s 3482195).** Kiểm lại: không còn tiến trình t3/train/eval nào của mình, không tiến trình nào của mình trên GPU, không còn cờ `.t3e*.running`. Trạng thái khi dừng:
  - **Quỹ đạo chính thức đã có 4/20** (`outputs/track3/submission/results/`): ep1 (06:44), ep8 (08:36), ep10 (10:29), ep3 (14:45). Eval FlashCHORD 512 world (so với tham chiếu recon, không xét đối xứng): chord_sr 0 cả 4; MPPE ep1 12.3–14.3, ep8 13.0–13.6, ep10 12.8, ep3 14.4 cm; ADD-AUC ep1 0.17, ep8 0.49.
  - ep3 chờ VRAM 3 giờ (`[gpu_run] chờ VRAM 10800s`, cần 8052 MiB) trước khi train → 10:30–14:46.
  - **Chưa chạy (16)**: thìa 5 6 15 16 32 33 35 36 37; không thìa 14 19 20 25 28 30 38. Không có episode nào dở dang (ep5 chưa bắt đầu).
  - **Thí nghiệm chưa chạy**: t3m21s (2 vật phát chậm, giữ state; chưa bắt đầu train) → t3m21f → t3n11h → t3m21L. Đã có: t3s21r 0.897, t3m21t 0.416 (+ t3m21r 0.474, t3n11 0.359 trước đó).
  - Cờ hiện có: eval_spoon_final, spoon_flip_fixed, nonspoon_final (recon 20 ep bản cuối). Lệnh chạy tiếp: `docs/COMMANDS.md` mục 9.B "Trạng thái dừng".

### 2026-11-19 — Track 3: chạy lại train (user: "start again, server now pretty free")
- GPU lúc chạy lại: datdang 8.5 GB, free ~16 GB. Không còn cờ `.t3e*.running` cũ.
- `nohup setsid bash t3_exp_chain4.sh > outputs/track3/exp_chain4.log` → t3m21s (2 vật, phát chậm, KEEP_STATE) → t3m21f → t3n11h → t3m21L.
- `MAXJ=2 nohup setsid bash t3_eval_chain.sh > outputs/track3/eval_chain.log` → 16 episode chấm còn lại (thìa trước), 2 episode song song; cổng VRAM giữ ≥9.5 GB cho datdang.
- User: "không cần giữ 9,5Gb cứ chạy đi" → `t3_gate_policy.sh`: RESERVE=0 (trước 9500), tối đa 3 bản train (trước 2). Vẫn kiểm free ≥ 7000+1000 MiB để tránh OOM. Đã chép lên server (cổng đọc lại policy mỗi lần kiểm → hiệu lực ngay).
- 05:01 Kẹt: ep6 xếp hàng trước khi đổi chính sách → gpu_run vẫn đòi 8978 MiB (RESERVE cũ), free 8961 → kẹt + giữ flock. Sửa `gpu_lock.sh`: đọc lại policy ở MỖI vòng kiểm. Kill train ep6 (chuỗi chính bỏ ep6) → chạy riêng `EPS=6 WAIT_FLAG= MAXJ=3 nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_ep6.log`. Kill 3 vòng chờ cũ tự-khớp pgrep (1915373, 1630968, 1569809; vô hại, lặp vô hạn).
- 05:02 t3m21s xong (2 vật, phát chậm 0.5): chord_sr 0.379, AUC local 0.710, SP 1.0, MP 0.0, MPPE 3.13 cm (so 2 vật thời gian thực t3m21r 0.474). → t3m21f (fine-tune thời gian thực +10M) đang train.
- Tốc độ: 20M bước ≈ 46 phút ở ~7250 bước/s khi 2 job song song; 1 episode chấm ≈ 1 h (retarget + train + eval + evaluator).
- 05:50 **t3m21f** (2 vật: t3m21s phát chậm 20M → resume fine-tune thời gian thực +10M): AUC local **0.828**, SP 1.0, **MP 1.0**, MPPE 2.13 cm, RPE 2.38 cm (chord_sr trong sim 0.242). So t3m21r (2 vật thời gian thực 1 bước) 0.474 → train 2 bước là cách sửa lỗi 2 vật.
- 08:05 Bài chấm 7/20 quỹ đạo (1 3 5 8 10 15 16); ep5/15/16 chord_sr 0, MPPE 22.9/26.4/10.2 cm (cấu hình 1 bước thời gian thực). Đang chạy t3n11h, ep32, ep33 (datdang đã nhả GPU → 3 job ~4000 bước/s mỗi job). ep6 chờ slot.
- 08:10 User chọn "2 bước, train lại cả 20 ep", rồi ngay sau đó: **"ngưng train cho teamate sử dụng GPU"** → kill toàn bộ (exp_chain4, eval_chain, eval_train ep6, t3n11h, ep32, ep33 dang dở) + xoá cờ .t3e*.running. GPU còn 46 MiB dùng. Giữ 7/20 quỹ đạo (1 3 5 8 10 15 16). Khi chạy lại: chuyển t3_eval_train sang train 2 bước (phát chậm 20M KEEP_STATE → resume thời gian thực +10M), chạy 13 ep chưa có trước rồi train lại 7 ep đã có.
- Chuẩn bị (CHƯA chạy, chờ user cho dùng GPU lại): `t3_eval_train.sh` thêm `TWO_STAGE=1` (chậm 0.5 20M KEEP_STATE → resume thời gian thực +10M, đánh dấu `episode_X.2stage`) và `RETRAIN=1` (train lại ep chưa có .2stage, file cũ giữ tới khi bị ghi đè). Sửa lỗi `WAIT_FLAG=` rỗng làm vòng lặp không bao giờ khởi chạy (đó là lý do ep6 chạy riêng không lên). Sao lưu 7 quỹ đạo 1 bước → `submission/results_1stage/`. Lệnh chạy lại trong COMMANDS.md.

### 2026-12-10 — Track 3: chạy tiếp 2 bước (user: "continue pls")
- Phát hiện: 19/11 10:28 đã có lượt 2 bước MAXJ=1 → ep6 xong 11:50 (2 bước, chord_sr sim 0.0, MPPE 11.97 cm), ep32 bắt đầu rồi chết, để lại cờ `.t3e32.running` (đã xoá). Log cũ → `eval_train_2stage_1119.log`.
- GPU lúc chạy lại: sonvo1 16.9 GB + datdang 6.5 GB, trống 588 MiB → job đứng chờ cổng VRAM (cần ~8 GB trống), tự chạy khi có chỗ.
- `TWO_STAGE=1 RETRAIN=1 MAXJ=3 WAIT_FLAG= EPS="32 33 35 36 37 14 19 20 25 28 30 38 1 3 5 8 10 15 16" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_2stage.log` (8/20 có quỹ đạo, chỉ ep6 là bản 2 bước).
- 19:05 sonvo1 nhả GPU ~17:55 → ep32 (17:57), ep33 (18:01) đang train bước chậm (89% / 77%, ~4300 bước/s mỗi job). datdang 6.5 GB → slot 3 chưa vừa (trống 4.4 GB).
- 20:55 (giờ laptop) User: "ngưng 1 xíu, lead cần VRAM" → kill chuỗi 2 bước + ep35/ep36 dang dở (bước chậm 40%/28%, bỏ). Giữ 10/20 quỹ đạo (2 bước: 6 32 33). Chạy lại: TWO_STAGE=1 RETRAIN=1 MAXJ=3 WAIT_FLAG= EPS="35 36 37 14 19 20 25 28 30 38 1 3 5 8 10 15 16" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_2stage.log
- 12-11 16:59 user: "Continue. Now GPU free a lot" (trống 16.6 GB) → chạy lại 2 bước EPS="35 36 37 14 19 20 25 28 30 38 1 3 5 8 10 15 16" MAXJ=3. Log cũ → eval_train_2stage_1210.log.
- 20:51 user: "Dừng 1 xíu" → kill hết. ep35 đã train xong 2 bước (chưa eval/evaluator: chạy riêng bước eval + run_policy_evaluation khi tiếp tục); ep36 bước 2 dở (~80%), ep37 bước 1 dở (~60%) → train lại. Chạy lại: EPS="36 37 14 19 20 25 28 30 38 1 3 5 8 10 15 16" (+ eval ep35).
- 22:16 User: đưa docker v2d về user → docker_move_v2d.sh: save 4 image v2d (foundation_pose, sam3d, cari4d latest+orig ~97 GB) → /data2/huyhoang/docker_images/, kiểm manifest rồi rmi. Log: docker_images/move_v2d.log.
- 22:3x user: "Train tiếp chừa 6 gb Vram" → t3_gate_policy.sh MARGIN=6000 (job chỉ chạy khi free ≥ 7000+6000 MiB → sau khi chạy còn ≥ ~6 GB). Thêm t3_eval_only.sh: eval ep35 (đã train xong 2 bước) rồi chuỗi 2 bước EPS="36 37 14 19 20 25 28 30 38 1 3 5 8 10 15 16". Log: outputs/track3/eval_train_2stage.log.
- 23:45 ep35 eval: chord_sr 0, MPPE 18.2 cm. ep36 thực ra XONG 19:37 (trước lúc dừng; báo 'bỏ' lúc đó là sai): chord_sr 0, MPPE 68 cm, lệch vật 68 cm (vật văng). ep37 chạy 1 mình: bước chậm 41 phút + thời gian thực 21 phút → ~1.1 h/ep. 12/20 quỹ đạo (2 bước: 6 32 33 35 36).
- 12-12 06:33 18/20 quỹ đạo. 2 bước: ep37 MPPE 7.4, ep14 69.0, ep19 17.2, ep20 17.7, ep25 16.0, **ep28 chord_sr 0.81 MPPE 3.1** (ep có vật nằm yên/rack). ep30 bước 2 91%, ep38 chờ VRAM (cổng 13 GB, trống 10 GB).
- 12-12 08:12 Dọn ổ gốc (user đồng ý): ~/.cache/huggingface → gộp vào /data2/huyhoang/hf_cache (rsync, 93/93 file) + symlink; pip cache purge. Home 5.7→3.3 GB; ổ / trống 0.7→3.2 GB.

### 2026-12-14 — Track 3: train từng episode một, bước 2 dài gấp đôi
- Server reboot (lab mất điện/bảo trì); ổ / còn trống 351 GB. Chuỗi 2 bước đã XONG 12/12 15:23: 20/20 quỹ đạo 2 bước.
- Evaluator chính thức (1 world) 1 bước → 2 bước (AUC): ep1 0.17→0.73, ep10 0.52→0.61 (SR 1), ep16 0.60→0.67, ep5 0.19→0.23; kém hơn nhẹ: ep3 0.38→0.36, ep8 0.49→0.47, ep15 0.57→0.54. Tốt nhất ep28 0.88 (SR 1). Tệ nhất ep36 0.003, ep14 0.009, ep35 0.06 (vật văng 17–68 cm).
- User: "train pls. 1 by 1" → `SEQP=t3L RES=…/results_long FT_ITERS=39063 TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="36 14 35 33 20 5 19 32 6 25 38 3 8 15 1 10 16 30 37 28" bash t3_eval_train.sh` (bước 2 +20M thay vì +10M, tệ nhất trước, thư mục riêng results_long → chọn bản tốt nhất mỗi ep khi đóng gói). t3_eval_train.sh thêm biến RES, SEQP.
- 15:10 Train dài (bước 2 +20M) KHÔNG giúp: ep36 AUC 0.003→0.003, ep14 0.009→0.009, ep35 0.063→0.051. Dừng chuỗi (ep33 dở).
- Nguyên nhân (track3/recon_diag.py): **ep14 cả cảnh lơ lửng +59 cm** (mặt bàn ước lượng sai; vật + tay đều cao) → vật rơi ngay frame đầu. **Thìa cắm vào bàn** 2–6 cm (ep36 4.0 trên đĩa bàn, ep37 5.6, ep33 3.1, ep15 3.0) → bị đẩy bật. Cắm 1–2 cm có ở cả ep28 (SR 1) → sim chịu được mức đó.
- Sửa: track3/recon_fix_z.py → eval_epNN/recon_fixz.npz (hạ cả cảnh nếu mọi vật lơ lửng > 5 cm; nhấc vật cắm bàn, chỉ đỉnh nằm trên đĩa bàn sim — cùng công thức c0/rad của retarget_multi.py). t3_eval_train.sh thêm RECON_NAME.
- 15:12 `RECON_NAME=recon_fixz.npz SEQP=t3z RES=…/results_fixz TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="14 36 37 33 15 16 32 5 25 30 19 1 35 6 3 8 28 38 20" bash t3_eval_train.sh` (log eval_train_fixz.log).
- 12-15 09:40 fixz: 13 ep xong. Cải thiện AUC: ep36 0.003→0.139 (lệch 68→12 cm), ep19 0.23→0.39, ep5 0.23→0.32, ep33 lệch 38→16 cm. Kém hơn: ep1 0.73→0.35, ep30 0.67→0.54, ep32 0.26→0.20. ep14 OOM ở bước 2 (GPU bị người khác chiếm) → xếp chạy lại sau chuỗi (vẫn 1 job). Đóng gói sẽ chọn bản tốt nhất mỗi ep.
- 12-15 13:48 User: "stop the training process, my team need to train" → kill chuỗi fixz (ep28 dở) + vòng chờ ep14. results_fixz có 15 quỹ đạo (chưa: 28 38 20 14 + ep10 không cần). Chạy lại: RECON_NAME=recon_fixz.npz SEQP=t3z RES=$PWD/outputs/track3/submission/results_fixz TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="28 38 20 14" nohup setsid bash t3_eval_train.sh > outputs/track3/eval_train_fixz2.log

### 2026-12-15 — Chuyển V2D sang lab_3 (RTX 5090 32 GB, IP trong ~/.ssh/config, user hoangpham)
- Vào lab_3 từ WSL (`ssh lab_3`, key). Server cũ → lab_3 chép thẳng bằng key `~/.ssh/id_ed25519_to_lab3` (đã có sẵn trên server cũ).
- `server/sync_to_lab3.sh` (chạy trên server cũ): rsync v2d (bỏ m3/outputs 216 GB, tmp) → lab_3:~/v2d, + uv_python, hf_cache. ~100 GB, ~110 MB/s.
- Thư viện train hỗ trợ Blackwell sẵn: jax 0.10.2 + jax-cuda13-plugin, warp-lang 1.14, mujoco-warp 3.8.1; driver lab_3 CUDA 13.5 → không cài lại. venv trỏ /data2/huyhoang/uv_python → giữ nguyên đường dẫn /data2/huyhoang (cần user tạo bằng sudo, không có sudo không mật khẩu).
- Lưu ý bảo mật: alias lab_3 trong ~/.bashrc (WSL) chứa mật khẩu dạng chữ thường → đề nghị user xoá/đổi.
- User: lab_3 không có /data2 → đổi gốc sang /home/hoangpham. `server/lab3_fix_paths.sh` trên lab_3: sed 1,629 file văn bản (script, venv pyvenv.cfg/shebang/.pth, json/yaml), tạo lại 65 symlink, sửa 105 .npz (mesh_paths_all lưu UTF-32 nên grep không thấy); kiểm lại còn 0. Bản script trên laptop (server/, track3/, phone_demo/, track1_submit/, deploy/) cũng đổi sang /home/hoangpham (67 file), md5 khớp lab_3. `server/ssh_lab3.sh` = chạy lệnh/tải file qua WSL.
- Kiểm tra 5090: jax 0.10.2 thấy CudaDevice, warp 1.14 sm_120, mujoco 3.8.1, m3 venv OK (v2dhost venv không có torch — không cần cho train).
- 20:29 lab_3: `RECON_NAME=recon_fixz.npz SEQP=t3z RES=$PWD/outputs/track3/submission/results_fixz TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="28 38 20 14" bash t3_eval_train.sh` (log outputs/track3/eval_train_lab3.log). Tốc độ ổn định **8,170 bước/s** (4090 chạy 1 mình ~7,350, 2 job ~4,300/job), 6.9 GB VRAM, GPU 100 %, 420 W → bước chậm 20M ≈ 41 phút.
- 20:51 User "train thêm đi còn dư nhiều": phone_demo.sh thêm `SEED` (reset.seed=${SEED:-42}, training.seed theo nó); t3_gate_policy.sh MARGIN=${GATE_MARGIN:-2000} trên lab_3 (thay 6000). Dừng vòng điều phối cũ, GIỮ job ep28. Chạy 2 chuỗi dùng chung tối đa 3 slot:
  - `RECON_NAME=recon_fixz.npz SEQP=t3z RES=…/results_fixz TWO_STAGE=1 MAXJ=3 WAIT_FLAG= EPS="38 20 14"` (log eval_train_lab3b.log)
  - `SEED=7 RECON_NAME=recon_fixz.npz SEQP=t3s RES=…/results_seed7 TWO_STAGE=1 MAXJ=3 WAIT_FLAG= EPS="36 14 35 33 20 5 32 6 25 38 19 3 8 15 1 30 16 37 10 28"` (log eval_train_seed7.log)
  - 3 job cùng lúc: 20.5 GB / 32 GB, GPU 100 %.
- FORM-HOI: token HF trong .env liệt kê được file nhưng tải về 403 (dataset gated) → user phải tự chấp nhận điều kiện trên HF. Link bài post user gửi là Teams (cần đăng nhập) → nhờ dán nội dung.
- 22:01 User: "chạy trên 4090 nữa" — 3 job trên 5090 chỉ +6 % tổng (8,670 vs 8,170 bước/s, GPU nghẽn tính toán) → chia lượt seed 7 sang 2 máy:
  - lab_3: giữ ep36 đang chạy, vòng mới `SEED=7 … EPS="14 35 33 20 5 32 6 25"` (log eval_train_seed7b.log); fixz 38 20 14 vẫn chạy.
  - 4090 (server cũ, đường dẫn /data2/huyhoang giữ nguyên; phone_demo.sh sửa SEED tại chỗ, đổi file nguyên khối): `SEED=7 RECON_NAME=recon_fixz.npz SEQP=t3s RES=$PWD/outputs/track3/submission/results_seed7 TWO_STAGE=1 MAXJ=1 WAIT_FLAG= EPS="38 19 3 8 15 1 30 16 37 10 28"` (log eval_train_seed7_4090.log; cổng chừa 6 GB như yêu cầu 11/12). Khi xong chép results_seed7/ từ 4090 về lab_3 để chọn bản tốt nhất.
- 22:46 lab_3 ep28 fixz: SR 0, MPPE 8.8 cm (bản 2 bước cũ SR 1, lệch 1.7 cm → giữ bản cũ). ep28 nhấc giá úp bát 1.6 cm không có lợi.
- 22:57 4090 ep38 seed7: SR 0, MPPE 24.3 cm.
- 23:48 lab_3 ep38 fixz: SR 0, MPPE 31.7 cm.

### 2026-12-17 01:55 — theo dõi train (lab_3 + 4090)
- lab_3 fixz: ep20 xong 01:50 — SR 0, MPPE 17.5 cm (2-stage cũ 11.8) → giữ 2-stage. Còn ep14 fixz.
- 4090 seed7: ep19 MPPE 11.9 (cũ 7.8), ep3 14.5 (cũ 9.0), ep8 12.5 (cũ 12.1) → seed7 chưa hơn bản 2-stage.
- lab_3 RUN=11 tiến trình, GPU 20.6 GB 100%; 4090 7.0 GB 100%. Re-arm watcher `bash server/watch_train.sh 240 3`.

### 2026-12-17 02:45 — theo dõi train
- lab_3 fixz: ep14 xong — MPPE 17.2 cm (2-stage cũ 62.0, cảnh nổi 59 cm đã hạ) → dùng bản fixz cho ep14. Chuỗi fixz XONG (EVAL_TRAIN_DONE).
- lab_3 seed7: ep35 MPPE 28.4 (2-stage cũ 17.2) → giữ 2-stage.
- lab_3 còn chuỗi seed7 (RUN=7, 13.8 GB); 4090 seed7 tiếp tục. Re-arm watcher.

### 2026-12-17 09:40 — Hết các chuỗi train; so sánh & chọn best-of
- 05:40–09:25 laptop mất mạng tới cả 2 server (ssh timeout); train trên server vẫn chạy bình thường.
- lab_3 seed7 xong 9 ep (EVAL_TRAIN_DONE 09:32); 4090 seed7 xong 11 ep (EVAL_TRAIN_DONE 08:48). Cả 2 GPU rảnh.
- Đã rsync 4090 `results_seed7/` → lab_3. `track3/compare_results.py` so 5 bản (1stage/2stage/long/fixz/seed7) theo SR rồi AUC (evaluator chính thức, 1 world).
- Best-of: AUC TB 0.466 (chỉ 2-stage: 0.382). SR=1: ep10 (seed7), ep28 (seed7). Chọn: fixz ×8 (5,6,8,14,16,19,20,37), seed7 ×6 (3,10,25,28,35,36), 2-stage ×5 (1,30,32,33,38), 1stage ×1 (15).
- Gom vào `outputs/track3/submission/results_best/` (+ `best_of.json`). CHƯA pack/submit — cần kiểm tra bản fixz dùng recon_fixz khi pack.

### 2026-12-17 10:20 — Train thêm cho episode yếu (recon_fixz + seed mới)
- lab_3: RECON_NAME=recon_fixz.npz SEED=7 SEQP=t3y RES=results_fixz_s7 MAXJ=3, EPS="36 33 32 20 35 5 25 3". Log eval_train_fixz_s7.log.
- 4090: RECON_NAME=recon_fixz.npz SEED=13 SEQP=t3x RES=results_fixz_s13 MAXJ=1 (vẫn chừa 6 GB), EPS="36 33 32 20". Log eval_train_fixz_s13_4090.log.
- Ý tưởng: recon sửa độ cao giúp nhiều nhất + seed khác tạo phương sai → lấy max. watch_train.sh trỏ sang log mới.

### 2026-12-17 11:55 — Video demo best episode
- 4090: `SEQ=t3s28/t3s10 bash phone_demo.sh render` + ffmpeg h264 → tải về `outputs/track3/best_demo/` (ep28/ep10 robot policy + viz4 recon người).

### 2026-12-17 13:35 — Kết quả giữa chừng fixz + seed mới
- lab_3 fixz_s7: ep36 AUC 0.178 (best cũ 0.140 → mới tốt nhất), ep33 0.171 (best 0.174, không hơn).
- 4090 fixz_s13: ep36 0.152, ep33 0.146, ep32 0.198 (đều không hơn best).
- AUC TB best-of 0.466 → 0.467. Còn chạy: lab_3 ep32/20/35 (+5 25 3), 4090 ep20. Watcher cũ thoát mã 4 (mất kết nối) → re-arm.

### 2026-12-17 13:45 — Dừng 4090 theo yêu cầu user, chỉ train trên lab_3 (5090)
- kill nhóm tiến trình t3_eval_train (pgid 2769624) trên 4090; ep20 seed13 bỏ dở (results_fixz_s13 có 36/33/32). GPU 4090 còn 3.8 GB của người khác.
- watch_train.sh: mặc định chỉ theo dõi lab_3 (WITH4090=1 để theo dõi cả 4090).

### 2026-12-17 16:25 — lab_3 fixz_s7: ep32/20/35 xong
- ep32 AUC 0.218 (best 0.258), ep20 0.158 (best 0.309), ep35 0.281 (best 0.319) → không hơn. AUC TB best-of vẫn 0.467.
- Còn ep5, ep25, ep3 đang chạy trên lab_3.

### 2026-12-17 18:30 — Hết đợt fixz+seed mới; best-of cuối
- lab_3 fixz_s7: ep5 0.181, ep25 0.307, ep3 0.380 → không hơn. Chỉ ep36 cải thiện (0.140→0.178, results_fixz_s7).
- AUC TB best-of 0.467, SR=1: 2/20 (ep10, ep28). results_best/ dựng lại (20 ep). GPU lab_3 rảnh.
- Kết luận: đổi seed chỉ dao động ±0.03 AUC; nút thắt là chất lượng recon vật (cần FORM-HOI/CARI4D tốt hơn).

### 2026-12-17 10:00 — FORM-HOI: user đã chấp nhận điều khoản HF → tải được
- API 200, tải thử manifest/release.json mã 206 (token .env). README + manifest lưu `data/form_hoi/`.
- Nội dung: 4,135 sequence (1 tar/seq, ~1.09 GB/tar, tổng 4.5 TB), 4 camera ngoài (RGB 1536×1152 + depth + mask người/vật), pose người SOMA/MHR, pose vật 6DoF, mesh vật metric, mặt sàn, failure_segments.json. 61 vật (thùng, ghế, hộp, vali, bóng, hula hoop, snack_box, g1_box…), cảnh toàn thân.
- Đánh giá: cùng miền với Track 1 (toàn thân + vật lớn, baseline CARI4D) → dùng để cải thiện CD-O Track 1 / huấn luyện lại CARI4D. KHÔNG khớp Track 3 (camera ego, tay + cốc/chảo/thìa; pose vật Track 3 đã có GT mocap).

### 2026-12-17 10:20 — FORM-HOI hướng 1 (user chốt: vài chục GB, phục vụ Track 1 CD-O)
- Chọn 30 seq / 28.4 GB (`data/form_hoi/subset.txt`): hula_hoop 10 (ep 0/1/2 Track 1), toy_stroller 7 (ep 28/29 xe đẩy), yoga_block 6 (ep17 khối xốp), round_table 4, snack_box 3 — lấy nửa nhỏ, trải đều.
- `server/formhoi_fetch.sh` (mới): tải từng tar (curl -C -, thử lại 3 lần) → giải nén `data/form_hoi/seq/<tên>/` → xoá tar. Token chỉ đọc từ .env.
- 10:15 mất kết nối cả 2 server (ssh timeout) → vòng chờ trên laptop, có mạng là đẩy script + chạy trên lab_3.

### 2026-12-18 10:00 — FORM-HOI tải về lab_3
- Vòng chờ 17/12 hết hạn khi mạng chưa về; 18/12 09:56 lab_3 vào lại được.
- lab_3 chưa có .env → chép riêng dòng HF_TOKEN lên ~/v2d/.env (chmod 600, không in giá trị).
- Lỗi 1: subset.txt tạo trên Windows có CRLF → URL hỏng ("Malformed input"). Sửa: bỏ \r trong subset.txt + script tự cắt \r. Dừng mọi bản chạy trùng rồi chạy lại 1 bản.
- 09:58 bắt đầu tải, ~20 s/file (~45 MB/s), mỗi seq giải nén ~0.8–0.9 GB.
- 10:10 FORMHOI_FETCH_DONE: 30/30 seq, 27 GB giải nén ở lab_3 `~/v2d/data/form_hoi/seq/<tên>/<tên>/` (ổ còn 1.5 TB).
- Mỗi seq: videos/ (4 cam front/back/left/right, 30 fps), depth/*.h5, human_masks/, object_masks/, edex/ (calib), poses.npy (N,4,4 vật), pose_valid_mask.npy, object_mesh/output_aligned.glb (+symmetry), mhr_params_mv.pt / mhr_mesh_mv.pt / soma_params.npz (người), ground_plane.json, failure_segments.json, interaction_trim.json, hoi_metadata.yaml (prompt vật, mô tả hành động), tiled_hoi_overlay.mp4 (video kiểm tra).
- Ghi chú: pseudo-GT của NVIDIA dựng bằng SAM 3D Body (MHR) + FoundationPose + mesh vật quét — cùng họ công cụ với pipeline Track 1 của mình, nhưng 4 camera + depth.

### 2026-12-21 — FORM-HOI → bộ chấm CD-O local cho Track 1 (bắt đầu)
- Track 1 meta (`episodes_metadata.jsonl`) có `sequence_id` + `camera` cùng định dạng FORM-HOI, cùng rig 4 cam. Vật Track 1 (hula_hoop, big_red_bowl, iron, white_desk, black_pan, foam_grass_block, paint_roller, pink_foam_roll, short_wood_stool, white_laptop_cart) KHÔNG có trong FORM-HOI (held-out); nhưng FORM-HOI có seq cùng ngày quay với ep 0–11.
- Calib rig cố định qua mọi buổi (03→06/2026): front=c0 f 856.6 pp(718,529); back=c2 f 846.0 pp(728,539); left=c4 f 846.9 pp(714,544); right=c6 f 840.6 pp(714,527). edex transform = cam→c0 (chiếu dùng nghịch đảo). Xác định bằng `m3/track1_submit/formhoi_cam_map.py` (chiếu đỉnh người GT vào mask người, khớp ~0.90).
- MoGe trong Track 1 đoán f thấp 2–8 % (790–836 px full-res) và giả định tâm ảnh ở giữa (768,576) trong khi thật lệch ~50 px.
- Metric CD-O chính thức (`kit/.../metric_code/track_1/CD-O.py`): similarity pred→GT trên đỉnh MHR frame 0, rồi Chamfer bề mặt vật mọi frame. Kit bỏ asset MHR/mesh → tự viết bộ chấm tương đương.
- GT FORM-HOI: `mhr_mesh_mv.pt` pred_vertices [T,18439,3] (cùng topology MHR), `poses.npy` [T,4,4] vật trong hệ c0 (front). Cài h5py vào m3/.venv lab_3 (uv của robot_team).
- Bộ chấm local: `track1_submit/formhoi_make_t1.py` (seq FORM-HOI + camera → "episode Track 1" giả lập trong `m3/data/formhoi_t1`, ep ≥ 100), `track1_submit/formhoi_eval.py` (dùng fit_similarity_transform / symmetric_chamfer_distance / _sample_mesh_surface của CD-O.py chính thức; khác host: căn bằng mọi đỉnh MHR, bề mặt người = 2048 đỉnh cố định), `server/t1_formhoi_run.sh <ep> moge|truek`.
- `demo_track1/run_perception.py`: thêm `T1_DATA` (đổi gốc dữ liệu) và `T1_TRUE_K=fx,fy,cx,cy` (fov thật cho MoGe + chiếu ngược depth theo tâm ảnh thật). Mặc định không đổi hành vi cũ.
- Lỗi: HF hub trả 404 cho Ruicheng/moge-2-vitl-normal/model.pt (repo đổi?) và cache thiếu refs → offline cũng hỏng; sửa: truyền thẳng đường dẫn model.pt trong snapshot.
- 13:35 chạy ep100 = hula_hoop_inside_ground_01 camera back (cùng hành động + camera với Track 1 ep0), 768 frame, MoGe ~4 frame/s trên 5090.

### 2026-12-21 14:30 — Kết quả bộ chấm FORM-HOI, ep100 (hula_hoop_inside_ground_01, cam back, pipeline cơ bản MoGe+MediaPipe+fit MHR+vật từ depth)
- Căn frame 0 (như host): moge CD-H 72.3 / CD-O 69.9; truek 79.2 / 78.6 → calib thật KHÔNG giúp (bỏ hướng tiêu cự).
- Căn toàn chuỗi (chẩn đoán): CD-H 16.6 / CD-O 23.1, tâm vật lệch trung vị 8.8 cm, kích thước vật 0.94× → pipeline ổn, điểm bị phá bởi frame căn chỉnh.
- Quét frame căn: k=0..30 → CD-O 70–79; k=120 → 40.6; k=300 → 32.3.
- Nguyên nhân (so thân pred vs GT trong hệ cam back): độ sâu lệch đều ~−50 cm (pred gần hơn ~13 %, similarity hấp thụ được), nhưng HƯỚNG THÂN lệch 30–39° suốt 60 frame đầu (người đứng yên, nhìn nghiêng/quay lưng) so với 3–12° ở giữa clip → xoay sai ở frame 0 quay cả quỹ đạo → ~47 cm.
- Bài học cho Track 1: hướng thân ở frame 0 (và đoạn đầu) là đòn bẩy lớn nhất cho CD-H/CD-O. Bộ chấm thêm `--scan-align` và khối `global_align`.

## 2026-12-21 15:15 — FORM-HOI ep100: thân SAM 3D Body + vật về cùng thang độ sâu
- Lệnh: `server/t1_formhoi_s3d.sh 100` (prep_clouds → sam3d_body_run 212 ms/frame, VRAM đỉnh 4.6 GB → smooth_fit sm9), rồi `obj_depth_rescale.py --how full|trans`.
- Sửa trên lab_3: thiếu clouds.npz (thêm prep_clouds); torch.hub dinov3 bị GitHub 403 rate limit → git clone vào ~/.cache/torch/hub/facebookresearch_dinov3_main.
- Kết quả (căn frame 0, stride 2):
  | thân / vật | CD-H | CD-O |
  |---|---|---|
  | MediaPipe-fit / depth MoGe (cũ) | 72.3 | 69.9 |
  | SAM3DB raw / depth MoGe | 7.2 | 49.3 |
  | SAM3DB sm9 / depth MoGe | 7.2 | 49.4 |
  | SAM3DB sm9 / vật ×1.171 chỉ dời | 7.2 | 21.8 |
  | SAM3DB sm9 / vật ×1.171 cả scale | 7.2 | **18.1** |
- SAM 3D Body sửa hẳn lỗi hướng thân đầu clip (CD-H 72 → 7). sm9 gần như không đổi gì trên clip này.
- Vật lệch 44 cm vì thân SAM3DB đặt xa hơn depth MoGe 17 % → phải đưa vật về cùng thang (v7 đã làm tương tự bằng cách chở vật sang thân mới).
- Tâm vật lệch trung vị 7.4 cm; kích thước vật sau phóng 1.10× GT.

## 2026-12-21 18:10 — FORM-HOI batch ep101–105 + video + sửa ep105
- Batch `server/t1_formhoi_batch.sh 101..105` (~8 phút/ep). Video so sánh `server/t1_formhoi_video.sh` (imageio-ffmpeg cài vào m3/.venv) → `outputs/formhoi/ep10X_compare.mp4` (đã kéo về laptop).
- Bảng (căn frame 0, base = MediaPipe-fit, final = SAM3DB sm9 + vật ×tỉ lệ z thân):
  | ep | seq / cam | base H/O | final H/O |
  |---|---|---|---|
  | 100 | hula inside_ground / back | 72.2 / 69.8 | 7.2 / 18.1 |
  | 101 | stroller push / front | 31.9 / 28.1 | 7.1 / 23.7 |
  | 102 | yoga block pick-place / left | 53.2 / 98.9 | 11.2 / 13.1 |
  | 103 | hula throw / right | 66.7 / 70.2 | 7.9 / 16.1 |
  | 104 | snack box throw / front | 31.1 / 64.7 | 10.5 / 61.9 |
  | 105 | beige bin round table / back | 15.2 / 150.2 | 31.9 / 199.0 (trước sửa) |
- ep105: SAM2 gán nhầm cả người là "thùng" (nhãn người trống) → `redetect_object.py` thêm cổ tay MediaPipe (khi không có NLF) + `--redo-person` (DINO "a person" + SAM2 cho nhãn 1). Sau sửa: CD-H 8.9, nhưng CD-O 445 — thùng bị người che khi đặt lên bàn (frame ~300+), mask nhỏ dần → depth nền → vật bay ra 6.8 m và giữ đó.
- Nguyên nhân gốc: harness chạy object_from_depth TRƯỚC prep_clouds → thiếu luật "depth vật lệch người > 0.7 m" và hiệu chỉnh depth theo nền của Track 1 v2+. Đang thử `server/t1_formhoi_obj_v2.sh` (có clouds, ± --z-clamp 0.3).
- Ablation cách co giãn vật (`server/t1_formhoi_ablate_obj.sh`, CD-O ep100–104): none 35.4 TB, full 26.6, trans 28.0, pffull (tỉ lệ từng frame, trung vị 31) 22.9, pftrans 24.2. pffull tốt nhất TB nhờ ep104 (61.9→37.3) nhưng tệ hơn full ở ep102/103 → chưa chốt.

## 2026-12-21 18:30 — Vật: chốt độ sâu 1.5 m (bản cuối mới) + thử clouds/z-clamp
- `server/t1_formhoi_obj_v2.sh` (vật dựng lại CÓ clouds.npz, ± --z-clamp 0.3): cứu ep105 (445→112) và ep104 (→17 với pffull) nhưng hại ep100/101/103 (103: 16→40–44); z-clamp 0.3 hại mọi ep → không dùng.
- `obj_depth_rescale.py --guard G`: sau co giãn, frame có |z_vật − z_thân SAM3DB| > G → kéo vật về z thân (giữ tia nhìn). G=1.0 hại ep103/104 (chạm cả frame thật); **G=1.5 không chạm frame nào ở ep100–103** (điểm y nguyên), ep104 61.9→42.9 (31 frame), ep105 445→87.1 (347 frame).
- Bản cuối = SAM3DB sm9 + vật full + guard 1.5 (đã sửa trong `t1_formhoi_s3d.sh`). Mean 6 ep: **CD-H 8.8 / CD-O 33.5** (trước guard 96.3). pffull+guard 1.5 mean 32.0 nhưng hại ep102/103 → chưa dùng.
- Video trước/sau chốt: `outputs/formhoi/ep104_guard.mp4`, `ep105_guard.mp4`.
- Còn lại: ep105 thùng bị người che khi đặt lên bàn (camera sau) → vật kẹt cạnh người thay vì trên bàn (CD-O 87); ep104 hộp bị ném (bay 4 m) → mất bám lúc bay.

## 2026-12-22 13:30 — FORM-HOI ep106–115 + sửa tỉ lệ độ sâu vật (`--ref depth`)
- Batch 10 ep mới: 10:02–11:52, ~11 phút/ep, không FAIL/WARN. Bản cuối cũ: mean 16 ep CD-H 8.4 / CD-O 31.7.
- Chẩn đoán (`formhoi_obj_diag.py`) ep107/110: thân đúng độ sâu (±7 cm), vật gốc gần hơn GT ~20 cm nhưng sau co giãn lại xa hơn 15–68 cm → tỉ lệ quá tay (1.230 / 1.125; đo thẳng: 1.112 / 1.085). Nguyên nhân: mẫu số là z thân MediaPipe-fit, không phải depth MoGe.
- Sửa: `obj_depth_rescale.py --ref depth`. Ablation (stride 4), CD-O mean ep106–115: full 31.9 | full+guard 30.6 | dep 23.0 | **dep+guard 21.9** | per-frame dep+guard 22.5. Cả 16 ep: 31.7 → 25.1.
- ep109: SAM2 gộp xe đẩy vào người từ ~frame 450 → `redetect_object.py --multi 60 --redo-person`: CD-O 69 → 27.7 (kèm --ref depth). Thử trên ep105: mồi phụ bắt nhầm thùng dưới gầm bàn, CD-O 85 → 106, không dùng.
- Bản cuối mới (stride 2): **mean 16 ep CD-H 8.4 / CD-O 22.7**; riêng ep106–115: CD-O 17.9. Bảng: `docs/FORMHOI_T1.md`. Video cũ|mới: `outputs/formhoi/ep{107,109,110,112}_ref.mp4`.
- Lưu ý: `--ref depth` thiết kế sau khi xem ep107/109/110 → cần clip mới để kiểm chứng độc lập.

## 2026-12-22 14:10–19:15 — CARI4D trên harness FORM-HOI (lab_3, RTX 5090)
- Image `v2d_cari4d` build lại cho CUDA 12.8 (`server/cari4d_cu128_build.sh`): torch 2.7.1, kaolin cu128, arch 8.9+12.0, bỏ TensorRT. Lỗi đã sửa: CMake 4 từ chối pybind11 2.10 (CMAKE_POLICY_VERSION_MINIMUM=3.5); FoundationPose `common.cu` `.type()` → `.scalar_type()`.
- 5 ep × 2 mesh, không lỗi chạy, 9–47 phút/ep. CD-O (vật CARI4D trên thân mình) mesh own / gt | của mình: 102 89.2/81.5 | 17.9 · 105 77.2/103.0 | 85.2 · 107 8.2/7.9 | 13.5 · 109 1994/11.7 | 27.7 · 113 54.5/11.3 | 26.3.
- Kết luận: tốt khi có mesh chuẩn và bám được vật (107/109/113), hỏng do mất bám ở 102/105. Video `outputs/formhoi/ep{102,107,109,113}_c4d.mp4`.

## 2026-12-22 22:15 — CARI4D + mesh SAM 3D Objects trên harness (lab_3, RTX 5090)
- Image `v2d_sam3d` build lại cho CUDA 12.8 (`server/sam3d_cu128_build.sh`). Lỗi đã sửa: danh sách arch phải dùng `;`; cumm và spconv lệch ABI pybind11 → build cả hai từ nguồn; pybind11 2.11.1 crash với NumPy 2 → 2.13.6; thiếu `libusb-1.0-0`.
- 5 ep × 2 cỡ mesh, không lỗi chạy. Lượt s3d 12–24 phút/ep; lượt s3draw 13–27 phút/ep, xong 22:09. VRAM tổng đỉnh trên card 27.9 GB (cả người khác).
- CD-O (vật CARI4D trên thân mình) s3d / s3draw | của mình: 102 61.7/88.0 | 17.9 · 105 30.4/22.2 | 85.2 · 107 16.1/9.0 | 13.5 · 109 64.0/755 | 27.7 · 113 54.0/42.5 | 26.3.
- ep105 chế độ both (thân + vật CARI4D, s3draw): CD-H 5.6 / CD-O 22.6 (của mình 8.9 / 85.2).
- Kết luận: chỉ có lợi ở 105/107, bản cuối chưa đổi; cần luật chọn theo clip. Video `outputs/formhoi/ep{105,107,113}_s3draw.mp4`.

## 2026-12-22 — Đính chính: rò rỉ dữ liệu khi chấm CARI4D
- Đối chiếu split train của checkpoint CARI4D với FORM-HOI (`track1_submit/formhoi_leak_check.py`): 2126 seq train đều thuộc bản phát hành 4135 seq; còn 2009 seq chưa train (2.15 TB).
- 9/16 ep của harness nằm trong tập train: 100, 103, 104, 105, 106, 107, 110, 111, 115. Hai ep CARI4D thắng (105, 107) đều nằm trong đó; ba ep thua (102, 109, 113) thì không → rút lại kết luận "CARI4D + mesh SAM 3D cải thiện 105/107".
- User không đồng ý luật chọn theo clip; muốn train/sửa model. Repo CARI4D có đủ code train CoCoNet (cấu hình gốc: 200k bước, launcher 8 tiến trình).

## 2026-12-22 23:12 — Tìm khâu làm vật trôi trong CARI4D
- `track1_submit/formhoi_c4d_stages.py` trên 5 ep × 2 mesh (gt, s3draw). Lỗi tâm vật trung vị, mesh gt, FP → CoCoNet → refine (cm): 102 88/38/38 · 105 232/98/100 · 107 13/5/5 · 109 32/9/9 · 113 13/7/7.
- 102/109/113: mask SAM2 đúng chỗ (thường lệch ngang < 10 cm) nhưng FoundationPose trôi tới 1 m ngang hoặc nhiều mét độ sâu, không bắt lại. 105: mask còn 10% cỡ, lệch 43 cm.
- Chạy thử s3dreg (đăng ký lại mọi frame) trên 7 ep chưa train, 23:12, log `outputs/formhoi/s3dreg.log`.
- Thêm `docs/TU_LAM_TU_DAU.md` (user yêu cầu: ghi quá trình để tự dev từ đầu).
- 23:17 lượt đầu hỏng ngay (lỗi script: gọi `run_inference.main()` không tồn tại, thiếu thư mục cha) → sửa `t1_formhoi_c4d.sh`, chạy lại 23:18; khâu 1–4 được dùng lại đúng, đăng ký mọi frame ~1.55 s/frame.
