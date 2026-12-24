# FORM-HOI → bộ chấm Track 1 local (ghi chú gọn cho phiên sau)

**Mục đích:** leaderboard Track 1 không có GT. FORM-HOI (`nvidia/form-hoi` trên HF, gated) quay **cùng rig 4 camera** với Track 1 và có GT thân MHR + pose vật → dùng làm bộ chấm CD-H/CD-O local để thử cải tiến Track 1 mà không cần Kaggle.
Lệnh đầy đủ: `docs/COMMANDS.md` mục "Track 1 — chấm CD-H/CD-O local trên FORM-HOI". Nhật ký chi tiết: `docs/RUNLOG.md` (21/12).

## Ở đâu (lab_3, RTX 5090, `server/ssh_lab3.sh`)
| Gì | Đường dẫn |
|---|---|
| 30 seq FORM-HOI (27 GB) | `~/v2d/data/form_hoi/seq/<name>/<name>/` (danh sách: `data/form_hoi/subset.txt`) |
| Episode giả lập 100–115 | `~/v2d/m3/data/formhoi_t1/` (meta + video symlink + `gt/episode_XXXXXX.json`) |
| Kết quả mỗi episode | `~/v2d/m3/outputs/formhoi/ep<N>_moge/formhoi_eval_{base,final}.json` |
| Bảng tổng hợp | `~/v2d/m3/outputs/formhoi/summary.md` (`track1_submit/formhoi_summary.py`) |

## Dữ liệu 1 seq FORM-HOI (những gì bộ chấm dùng)
- `videos/{front,back,left,right}_stereo_camera_left.mp4` — 30 fps, 1536×1152. Track 1 dùng đúng các camera này.
- `edex` (JSON): calib rig, cố định từ tháng 3–6. front=c0, back=c2, left=c4, right=c6; transform là cam→c0 (chiếu thì dùng nghịch đảo).
- `mhr_mesh_mv.pt` → `pred_vertices [T,18439,3]` (cùng topology MHR với Track 1), hệ c0.
- `poses.npy [T,4,4]` pose vật hệ c0; `object_mesh/output_aligned.glb` mesh vật.
- Vật của Track 1 bị giữ riêng (không có trong FORM-HOI), nhưng cùng phòng/rig/ngày quay.

## Pipeline harness (3 script, chạy tuần tự)
1. `track1_submit/formhoi_make_t1.py` — seq + camera → episode giả lập. **Ghi đè meta: phải truyền lại TẤT CẢ episode mỗi lần.**
2. `server/t1_formhoi_run.sh <ep> moge` — baseline: MoGe + SAM2 + MediaPipe → `fit_mhr_keypoints` → `object_from_depth` → chấm → `formhoi_eval_base.json`.
3. `server/t1_formhoi_s3d.sh <ep>` — bản cuối: `prep_clouds` → SAM 3D Body → `smooth_fit.py` sm9 → `obj_depth_rescale.py --how full --ref depth --guard 1.5` → chấm → `formhoi_eval_final.json`.
- **Video so sánh** (user muốn xem video MỖI LẦN có cải thiện): `server/t1_formhoi_video.sh <ep…>` → `outputs/formhoi/ep<N>_compare.mp4` (`track1_submit/formhoi_video.py`, mỗi biến thể 1 khung, thêm `--var nhãn:fit:track` để so biến thể mới). Kéo về laptop: `bash server/ssh_lab3.sh 'cat ~/v2d/m3/outputs/formhoi/epN_compare.mp4' > outputs/formhoi/epN_compare.mp4`.
- Gộp nhiều ep: `server/t1_formhoi_batch.sh 101 102 …` (~10–15 phút/ep trên 5090).
- Bộ chấm `track1_submit/formhoi_eval.py` gọi đúng hàm trong `kit/.../metric_code/track_1/CD-O.py` (căn similarity theo thân frame 0 rồi Chamfer). Có thêm `--scan-align k,…` (căn ở frame khác) và khối `global_align` (căn cả chuỗi) để chẩn đoán.

## Bài học từ ep100 (hula hoop, camera back)
| Thân / vật | CD-H | CD-O |
|---|---|---|
| MediaPipe-fit / depth MoGe | 72.3 | 69.9 |
| SAM 3D Body sm9 / depth MoGe | 7.2 | 49.4 |
| SAM 3D Body sm9 / vật ×tỉ lệ z thân (full) | **7.2** | **18.1** |
1. **Căn frame 0 khuếch đại lỗi hướng thân ở frame đầu.** MediaPipe-fit lệch 30–39° khi người đứng yên đầu clip → CD ~70. SAM 3D Body sửa được (CD-H 7).
2. **Thân và vật phải cùng thang độ sâu.** SAM 3D Body đặt người xa hơn depth MoGe ~17 %; MoGe gần hơn thật ~13 %. Nhân translation + scale vật với z_thân_mới/z_thân_cũ → tâm vật lệch ~7 cm.
3. **Calib thật (T1_TRUE_K) không giúp** — đã thử, bỏ.
4. sm9 gần như không đổi điểm (SAM 3D Body đã ổn định từng frame).
→ Khớp với cách bản nộp Track 1 v7–v10 làm (SAM 3D Body + chở vật sang thân mới). Harness xác nhận hướng đó; muốn cải tiến tiếp thì thử trên harness trước.

## Kết quả 16 episode (bản cuối, 22/12) — chi tiết `outputs/formhoi/summary.md` trên lab_3
| ep | seq / cam | base CD-H/O | final cũ (21/12) | final mới |
|---|---|---|---|---|
| 100 | hula inside_ground / back | 72.2 / 69.8 | 7.2 / 18.1 | 7.2 / 12.8 |
| 101 | stroller push / front | 31.9 / 28.1 | 7.1 / 23.7 | 7.1 / 14.2 |
| 102 | yoga block pick-place / left | 53.2 / 98.9 | 11.2 / 13.1 | 11.2 / 17.9 |
| 103 | hula throw / right | 66.7 / 70.2 | 7.9 / 16.1 | 7.9 / 27.6 |
| 104 | snack box throw / front | 31.1 / 64.7 | 10.5 / 42.9 | 10.5 / 25.9 |
| 105 | beige bin round table / back | 15.2 / 400 | 8.9 / 87.1 | 8.9 / 85.2 |
| 106 | coffee mug / front | 35.7 / 21.2 | 7.2 / 16.9 | 7.2 / 13.7 |
| 107 | skateboard / left | 38.2 / 48.0 | 6.8 / 52.8 | 6.8 / 13.5 |
| 108 | keyboard box / right | 23.3 / 68.2 | 5.1 / 32.6 | 5.1 / 30.2 |
| 109 | stroller pick-up / back | 91.0 / 105.6 | 7.7 / 69.2 | 7.7 / 27.7 (mask mồi nhiều frame) |
| 110 | hula jump / front | 22.6 / 14.2 | 8.9 / 28.1 | 8.9 / 13.0 |
| 111 | hula desk crawl / left | 84.5 / 72.9 | 9.0 / 27.3 | 9.0 / 18.1 |
| 112 | yoga push-up / right | 34.6 / 35.2 | 10.0 / 16.5 | 10.0 / 6.2 |
| 113 | snack box desk→ground / back | 38.8 / 49.0 | 7.5 / 21.1 | 7.5 / 26.3 |
| 114 | stroller pull / left | 52.0 / 47.9 | 11.4 / 28.5 | 11.4 / 18.6 |
| 115 | snack box / right | 21.6 / 19.3 | 8.2 / 13.8 | 8.2 / 11.9 |
| **mean** | | | **8.4 / 31.7** | **8.4 / 22.7** |
- **Tỉ lệ độ sâu vật phải đo thẳng với depth mà vật dùng** (`obj_depth_rescale.py --ref depth`): trung vị (mặt trước thân SAM3DB / depth MoGe) tại cùng pixel người. Cách cũ (z thân mới / z thân MediaPipe-fit) bị độ lệch của thân cũ → vật quá xa 20–45 cm. Không dùng GT. Kém hơn cách cũ ở ep102/103/113.
- **Chốt `--guard 1.5`** chọn trên ep100–105; trên ep106–115 chỉ chạm ep108 (45.4→31.9 với cách cũ), không hại ep nào.
- `--ref depth` nghĩ ra SAU khi xem lỗi ep107/109/110 → chưa có tập kiểm chứng độc lập; muốn chắc cần thêm clip mới (ep116+).
- ep105 cần `redetect_object.py … --redo-person` (SAM2 gán người thành vật); ep109 cần thêm `--multi 60` (vật khuất rồi hiện lại bị gộp vào mask người). Lệnh ở COMMANDS.md. **`--multi` hại ep105**: mồi phụ bắt nhầm thùng khác dưới gầm bàn → luôn xem ảnh mask sau khi chạy.
- Đã thử, KHÔNG dùng: calib thật; `--z-clamp 0.3`; dựng vật có clouds.npz (hại ep103); tỉ lệ từng frame `--per-frame 31` (với --ref depth: 22.5 vs 21.9 trên ep106–115).
- Chẩn đoán lỗi vật theo thời gian (độ sâu/ngang): `track1_submit/formhoi_obj_diag.py`.
- File bản cuối cũ: `*_v1` (`object_track_s3d_full_v1.npz`, `formhoi_eval_final_v1.json`; ep109 thêm `object_v1.glb`, `object_track_v1.npz`, `sam2_v1`).
- Còn yếu: ep105 (thùng bị người che khi đặt xuống), 108, 103/113.

## CARI4D trên harness (22/12, lab_3) — CD-O, thân luôn là SAM3DB sm9 của mình (chế độ `obj`)
| ep | của mình | mesh 2.5D của mình (`own`) | mesh GT (`gt`, không nộp được) | SAM 3D × tỉ lệ depth (`s3d`) | SAM 3D cỡ gốc (`s3draw`) |
|---|---|---|---|---|---|
| 102 yoga block | **17.9** | 89.2 | 81.5 | 61.7 | 88.0 |
| 105 thùng bị che | 85.2 | 77.2 | 103.0 | 30.4 | **22.2** |
| 107 ván trượt | 13.5 | 8.2 | **7.9** | 16.1 | 9.0 |
| 109 xe đẩy | 27.7 | 1994 (bay) | **11.7** | 64.0 | 755 (bay) |
| 113 hộp snack | 26.3 | 54.5 | **11.3** | 54.0 | 42.5 |
- ⚠ **RÒ RỈ DỮ LIỆU: checkpoint CARI4D đã train trên 2126/4135 seq FORM-HOI, gồm ep100, 103–107, 110, 111, 115.** Trong 5 ep của bảng: 105 và 107 CÓ trong tập train, 102/109/113 thì KHÔNG. `s3draw` chỉ thắng đúng ở 105/107 → KHÔNG được coi là cải thiện. Trên 3 ep chưa thấy, CARI4D + mesh nộp được thua cả 3. Kiểm: `track1_submit/formhoi_leak_check.py`.
- Đánh giá CARI4D từ nay chỉ trên ep không trong tập train (101, 102, 108, 109, 112, 113, 114 hoặc seq mới).
- Thân: CD-H của CARI4D kém hơn ở 107/109/113, tốt hơn ở 105 (5.5–5.8 vs 8.9) và 102 với mesh của mình (9.4 vs 11.2).
- Mesh quyết định: mesh 2.5D của mình hỏng ở 109/113, mesh GT thì tốt. 102/105 hỏng cả với mesh GT: vật lệch NGANG ~1 m từ giữa clip (`formhoi_obj_diag.py`) → mất bám, không phải do mesh.
- **Mesh SAM 3D Objects (nộp được): `s3draw` thắng của mình ở 105 và 107, thua ở 102/109/113 → KHÔNG thay hết, phải chọn theo clip.** Chọn đúng nhất bằng GT (cận trên, chưa làm được khi nộp): mean 5 ep 34.1 → 20.6.
- Cạnh dài mesh cm (GT / SAM 3D gốc / × tỉ lệ): 102 22.9/23.3/26.7 · 105 42.2/44.6/51.9 · 107 78.5/79.0/87.9 · 109 53.6/57.0/65.8 · 113 40.5/44.7/50.3 → cỡ gốc sát GT hơn, đừng nhân tỉ lệ. Rút ra khi so với GT trên 5 clip này → cần clip mới để kiểm chứng.
- Cỡ gốc KHÔNG chữa hết mất bám: 113 trôi ngang ~80 cm sau khi đặt xuống, 102 ~1 m cuối clip, 109 bay. Giả thuyết "mesh to quá gây trôi" chỉ đúng một phần.
- Chưa rõ vì sao 105 tốt với mesh SAM 3D mà hỏng với mesh GT; mỗi cấu hình mới chạy 1 lần nên chưa biết độ dao động giữa các lần chạy.
- **User bác luật chọn theo clip (22/12)**: muốn sửa/train model thay vì chọn kết quả.
- **Khâu hỏng (đo bằng `formhoi_c4d_stages.py`): FoundationPose mất bám rồi không bắt lại** (đăng ký 1 lần rồi track; `fp_reliable` luôn 100%) ở 102/109/113, trong khi mask SAM2 vẫn đúng chỗ. CoCoNet chỉ kéo lại một phần, refine gần như không đổi. Ngoại lệ ep105: hỏng từ mask (thùng bị che, mask lệch ~43 cm).
- **Đã thử `s3dreg`, xong 7/7 (23/12)**: vật TB 12.0 cm, `s3draw` 140.9, của mình 20.2; thắng của mình 5/7, thua ep102 và ep112. Riêng 4 clip không dùng để nghĩ ra cách sửa (101, 108, 112, 114): 10.7 / 25.3 / 17.3. Cách làm: FoundationPose đăng ký lại mọi frame (`--register-every-frame`, PHẢI kèm `--no-first-usable-frame-gt-rotation-oracle` vì mặc định bật oracle GT). So với `s3draw` trên 7 ep chưa train: 101, 102, 108, 109, 112, 113, 114. Log: lab_3 `outputs/formhoi/s3dreg.log`. Chỉ fine-tune CoCoNet nếu vẫn hỏng sau khi sửa khâu này.
- Chạy: `server/cari4d_cu128_build.sh` (image cho 5090) → (`server/sam3d_cu128_build.sh` → `server/t1_formhoi_sam3d_mesh.sh <ep…>` ~1 phút/ep nếu dùng s3d/s3draw) → `server/t1_formhoi_c4d.sh <own|gt|s3d|s3draw> <ep…>` (9–47 phút/ep; chờ VRAM trống `NEED_MB`, mặc định 20000). VRAM tổng trên card có lúc 31.5/32.6 GB khi người khác cùng chạy.

## Bẫy đã gặp
- HF MoGe: offline không có refs → truyền thẳng đường dẫn `snapshots/*/model.pt`; đặt `HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1`.
- SAM 3D Body: `torch.hub` tải dinov3 từ GitHub bị 403 → đã `git clone` sẵn vào `~/.cache/torch/hub/facebookresearch_dinov3_main`.
- SAM 3D Body cần `clouds.npz` → chạy `prep_clouds.py` trước. Harness chạy object_from_depth TRƯỚC prep_clouds (khác Track 1 v2+) — cố ý giữ vì dựng lại có clouds kém hơn trên harness.
- `formhoi_eval.py` luôn ghi đè `<run>/formhoi_eval.json` → kết quả chính lưu ở `formhoi_eval_{base,final}.json`.
- m3/.venv không có pip/uv → cài gói bằng `/home/hoangpham/robot_team/docker_build/isaaclab/uv`.
- `subset.txt` có CRLF → strip `\r`. File gửi từ Windows lên: `sed -i "s/\r$//"`.
- `.env` lab_3 chỉ có `HF_TOKEN` (chmod 600). Không in giá trị.

## Quy trình tốt nhất hiện tại (23/12)
- Bản chọn vật đã chốt là bản 4 (`OUT=sam2_v4`, có thêm chuyển động): 23/23 đoạn có GT và 30/30 đoạn thi đúng vật. Điểm CD-O bên dưới dùng `sam2_sel` (bản 1) hoặc mask cũ.
- `t1_formhoi_select.sh` (mask, `sam2_sel`) → `t1_formhoi_selrun.sh` (thân, vật, mesh SAM 3D, CARI4D `s3draw` rồi `s3dreg`) → `outputs/formhoi_sel`.
- 14 clip CARI4D chưa học: CD-O 12.1 cm (của mình 19.4), thắng 11/14, thua ep102, 112, 121. Chỉ ep116/119/122 chạy bằng `sam2_sel`; các clip khác dùng mask cũ, ep109 là mask sửa tay.
- Chưa kiểm trên clip chưa từng thấy. `t1_repro_best.sh` vẫn là quy trình cũ (22.7 cm).
- 30 đoạn thi (24/12, v12): quy trình trên + `clean_mask.py` (vòng rỗng) → `t1_mesh_multi.sh` + `t1_mesh_pool.sh` + `t1_mesh_swap.sh` (chỉ thay mesh hỏng nặng, so giữa 3 đoạn cùng vật) → `fix_jumps.py` → `fix_rot.py` → `t1_real_pack.sh`. 14 clip có GT với `fix_jumps` + `fix_rot`: CD-O 12.05 cm.
