# RUNLOG — nhật ký gọn, đọc để tự làm lại

Mỗi mục: làm gì → kết quả → bài học. Lệnh chạy: `COMMANDS.md` (mục ⭐ đầu file = chỉ các lệnh cho kết quả tốt nhất). Bản đầy đủ tới 22/12/2026 (từng lệnh, giờ, VRAM, lỗi): `RUNLOG_FULL.md`.

## 1. Đang ở đâu (25/12/2026)

| Phần | Kết quả tốt nhất | Tình trạng |
|---|---|---|
| Track 1: video → người + vật 3D | Kaggle v13 (25/12): thân 15.63 cm, vật **20.66 cm** (NVIDIA 15.6 / 23.2) | vật đã qua baseline; nộp muộn, không xếp hạng |
| Track 1 chấm tại chỗ (FORM-HOI, 16 clip) | thân 8.4 cm, vật 22.7 cm; không so được với Kaggle | dùng để thử ý tưởng |
| Track 1, chọn vật mới + CARI4D tìm lại mọi frame (14 clip CARI4D chưa học) | vật 12.1 cm, cách của mình 19.4, thắng 11/14 | cần kiểm trên clip chưa từng thấy |
| Track 3: robot tay Sharpa, 20 bài chấm | Kaggle (25/12): AUC **0.430**, SP-SR 0.30, MP-SR 0.05, MPPE 12.8 cm | đã nộp lần đầu; dưới trung vị bảng (AUC 0.541) |
| Demo A: video điện thoại → robot | 73.2 % trên clip tự quay | xong bản thử |
| Track 2: robot G1 | 0 % (chỉ train khoảng 6 % ngân sách) | dừng |
| Chạy trên CPU / board | policy 0.1 ms/bước, độ sâu 7.5 hình/giây | chờ board R-Car X5H |

## 2. Track 1 hoạt động thế nào

**Cách chấm:** kết quả được dời/xoay/co giãn **một lần** theo thân người ở frame 0, rồi đo khoảng cách bề mặt. Vì vậy thân phải đúng hướng ngay frame 0, và vật phải cùng thang độ sâu với thân.

| # | Khâu | Công cụ | Tự kiểm |
|---|---|---|---|
| 1 | Độ sâu từ ảnh | MoGe-2 | tường, sàn có phẳng không |
| 2 | Tách người, vật | Grounding DINO + SAM2 | mở ảnh mask ra xem |
| 3 | Thân người, làm mượt 9 frame | SAM 3D Body → MHR | chiếu lên video |
| 4 | Vật: mesh + quỹ đạo | `object_from_depth.py` | chiếu lên video, nhìn thêm từ trên xuống |
| 5 | Đưa vật về thang của thân | `obj_depth_rescale.py` | CD-O |

Khâu 5: tại pixel có người, `ratio = median(z mặt trước thân / z MoGe)`, rồi nhân cả vị trí lẫn kích thước vật với `ratio`.

**CARI4D của NVIDIA:** khâu 1–3 tương tự → FoundationPose đặt mesh vật vào ảnh → mạng CoCoNet sửa người và vật cùng lúc → tinh chỉnh cho tay chạm vật. Cần mesh kín; ta tự dựng bằng SAM 3D Objects.

## 3. Các mốc và bài học

| Ngày | Làm gì | Kết quả | Bài học |
|---|---|---|---|
| 12/11 | FlashCHORD, ví dụ hộp khăn giấy | 93.4 %, 40 phút, 5.8 GB VRAM | Chạy bản nhỏ trước |
| 13/11 | Track 1 bản 1 → 3 | thân 40.6 → 34.9, vật 80.4 → 47.7 | Hiệu chỉnh độ sâu theo nền tĩnh |
| 13/11 | Bản 4 → 5: thân NLF, chở vật theo thân | thân 19.4, vật 61.5 → 38.6 | Đổi thân thì phải đổi vật theo |
| 13/11 | Bản 6: dò lại vật ở 5 clip | vật 31.9 | Nhiều lỗi "3D" thật ra là mask sai |
| 13/11 | Bản 7: SAM 3D Body | thân 15.5, dưới baseline | Thay model đúng chỗ lợi hơn chỉnh tay |
| 16–18/11 | Bản 9, 10: vật CARI4D | vật 27.6 → 27.5 | ⚠ Chọn clip bằng cách dò điểm Kaggle, phải nói rõ khi báo cáo |
| 16/11 | Demo A | 85 % → sửa → 73.2 % | Bản 85 % có tay lật gương; ảnh 2D trông khớp vẫn sai 3D |
| 17/11 | Track 3 ep11, ep44 | 87.7 %, 81.8 % | Bài khó (lật, nghiêng, cầm sẵn) đều 0 % |
| 12–17/12 | Track 3 đủ 20 bài | AUC 0.467 | Đổi seed chỉ ±0.03, train dài không giúp (25/12: nghẽn ở khâu robot bám theo, không phải dữ liệu vật) |
| 15/12 | Chuyển sang lab_3 (RTX 5090) | khoảng 8,170 bước/s | — |
| 21/12 | Bộ chấm tại chỗ từ FORM-HOI, ep100 | vật 49 → 18 cm sau khi đưa về thang của thân | Có bộ chấm riêng rồi mới cải tiến |
| 22/12 | Đo tỉ lệ thẳng với độ sâu, 16 clip | vật 31.7 → 22.7 cm | Đừng đo qua trung gian đã sai. Chưa kiểm trên clip mới |
| 22/12 | CARI4D + mesh SAM 3D, 5 clip | thắng 2, thua 3 → **rút lại** | 2 clip thắng nằm trong tập train của CARI4D |
| 22/12 | Đo lỗi sau từng khâu CARI4D | FoundationPose mất vật, không tìm lại | Tìm khâu hỏng trước khi train |
| 23/12 | FoundationPose tìm lại vật mọi frame, 7 clip | vật 20.2 (của mình) → 12.0 cm, thắng 5/7 | Sửa đúng khâu hỏng thì không cần train |
| 23/12 | Khâu chọn vật mới (dò nhiều frame, phải có lúc sát người) | đúng vật 20/23 → 23/23 clip; 3 clip hỏng từ hơn 4 m còn 6–12 cm (kèm CARI4D tìm lại) | Mask sai thì mọi khâu sau đều hỏng: kiểm mask trước |

## 4. Quy tắc làm thí nghiệm

1. Đọc code chấm điểm trước khi viết model.
2. Chốt danh sách clip và cách chấm trước khi chạy; báo đủ cả clip thua.
3. Kiểm clip có nằm trong tập train không (`formhoi_leak_check.py`).
4. Mỗi lần chỉ đổi một thứ. Clip dùng để nghĩ ra ý tưởng không dùng để chứng minh ý tưởng.
5. Không chọn kết quả theo từng clip rồi gọi là model tốt hơn.
6. Khi điểm xấu, đo lỗi sau từng khâu (`formhoi_c4d_stages.py`): khâu đầu tiên nhảy vọt là nghi phạm.
7. Chỉ train khi khâu hỏng đúng là mạng cần học, và để riêng một số **vật** để kiểm tra.

## 5. Tự làm lại từ đầu

1. Viết bộ chấm; đưa chính đáp án vào, điểm phải gần 0.
2. Một clip, chỉ làm thân: SAM 3D Body → chiếu lên video → chấm.
3. Thêm vật: mask → độ sâu → quỹ đạo → chấm.
4. Tự viết khâu 5, so trước và sau.
5. Chạy hơn 10 clip, xem video 3 clip tệ nhất, đo lỗi từng khâu rồi mới sửa.

Nên tự viết: bộ chấm, khâu 5, script đo từng khâu. Dùng sẵn: MoGe, SAM2, SAM 3D Body, FoundationPose.

## 6. Nhật ký mới (thêm xuống cuối, mỗi mục tối đa 5 dòng)

### 22/12 23:18 — Cho FoundationPose tìm lại vật ở mọi frame
- Vì sao: ở ep102, 109, 113 mask vẫn đúng chỗ nhưng FoundationPose trôi đi mà vẫn báo tin cậy 100 %. Ep105 thì hỏng cả từ mask.
- Thử: 7 clip CARI4D chưa học (101, 102, 108, 109, 112, 113, 114), cùng mesh, chỉ đổi cách bám. Đã tắt "GT oracle" (mặc định bật và dùng đáp án).
- Kết quả đủ 7 clip (23/12 02:46), vật TB: CARI4D cũ 140.9 (ep109 kéo lên) → tìm lại **12.0** cm; cách của mình 20.2. Thắng của mình 5/7, thua ep102 (20.7 / 17.9) và ep112 (8.4 / 6.2). Log lab_3: `m3/outputs/formhoi/s3dreg.log`, `s3dreg_par.log`.
- Bài học: 102, 109, 113 đã dùng để nghĩ ra cách sửa; 4 clip còn lại (101, 108, 112, 114) mới là kiểm chứng: 25.3 → **10.7**, của mình 17.3. Mới 4 clip, cần thêm clip mới.

### 22/12 23:44 — Script một lệnh chạy lại kết quả tốt nhất
- `server/t1_repro_best.sh`; kiểm bằng cách chạy ep113 từ video gốc vào thư mục riêng: thân 7.53 / vật 26.34 cm, trùng điểm cũ. Mất 12 phút khi GPU đang chia sẻ.
- Chưa kiểm lại đủ 16 clip, kể cả nhánh sửa mask của ep105/109.

### 23/12 07:23 — Kiểm chứng cách tìm lại vật trên 7 clip mới
- Vì sao: 3 trong 7 clip trước đã dùng để nghĩ ra cách sửa, cần clip chưa từng chạy.
- Chốt trước khi chạy: ep116–122 (CARI4D chưa train), camera xoay vòng front/back/left/right theo tên seq, không sửa mask bằng tay, báo đủ cả 7. Giới hạn: chỉ có 3 loại vật (gạch yoga, vòng, xe đẩy), đều đã gặp ở các clip trước.
- Kết quả, vật TB cả 7: của mình 209.2, CARI4D cũ 201.3, tìm lại **184.5** cm; số lớn vì 3 clip (116, 119, 122) có mask bắt nhầm đồ ở nền. Riêng 4 clip mask đúng (tách ra SAU khi thấy lỗi): 16.9 / 40.0 / **14.1**, thắng của mình 3/4.
- Lệnh: `server/t1_formhoi_fresh7.sh`; log lab_3 `m3/outputs/formhoi/fresh7.log`.

### 23/12 12:24 — Khâu chọn vật mới (`select_object.py`)
- Vì sao: cách cũ chỉ dò frame đầu, dùng cả từ chung "object", và độ sâu người đo trên cả khung nên lẫn nền. Ep122 xe đẩy thật thua hộp đỏ; ep119 xe đẩy bị che ở frame đầu.
- Cách mới: dò 24 frame → SAM2 bám tối đa 5 ứng viên → chọn vật khớp mô tả, trừ điểm nếu không lúc nào ở sát người → mồi lại khi bị mất. Không dùng GT.
- Kết quả mask (`formhoi_mask_check.py`): 23/23 clip đúng vật. Lệch tâm: ep116 240 → 3, ep119 264 → 6, ep122 146 → 1 cm; ep105 tự đúng (8 cm, sửa tay 7). 19 clip còn lại lệch không đổi quá 2 cm.
- Lưu ý: ep102, ep112 thắng sát nút (chênh 0.16–0.19 điểm). Cả 23 clip đã được nhìn thấy nên cần kiểm trên clip mới. Mỗi clip 2–5 phút, 2.1 GB VRAM. Chạy lại vật cho 3 clip hỏng: `outputs/formhoi_sel`.

### 23/12 14:32 — Điểm vật với mask mới (7 clip 116–122)
- Chạy lại 3 clip hỏng mask, CD-O của mình / CARI4D cũ / tìm lại: ep116 12.9 / 93.5 / **6.0**, ep119 20.9 / 31.9 / **9.9**, ep122 28.8 / **11.6** / 12.2 (trước đó 385–511 cm).
- TB 7 clip (4 clip kia dùng điểm mask cũ, mask gần như trùng): 18.6 / 42.4 / **12.1** cm, thắng của mình 6/7, thua ep121. Gộp 14 clip CARI4D chưa học: của mình 19.4, tìm lại **12.1**, thắng 11/14.
- Vấp: chạy quá nhiều việc cùng lúc làm hết VRAM; ep116 bị hai lượt ghi chung thư mục; dừng một nhánh xargs làm script chính thoát và xoá file tạm. Bài học: mỗi clip chỉ một tiến trình.
- Còn thiếu: kiểm trên clip chưa từng thấy (khâu chọn vật được viết sau khi xem 3 clip hỏng). Kết quả: `outputs/formhoi_sel`.

### 23/12 19:03 — Chạy quy trình mới trên 30 đoạn thi thật (dừng, xem mục 22:27)
- Vì sao: điểm Kaggle hiện có (vật 27.48) là của quy trình cũ, có chọn clip bằng cách dò điểm. Lần này một cách cho mọi đoạn, chốt trước: thân SAM 3D Body sm9 + vật `s3dreg` (kiểu obj); CARI4D hỏng thì dùng vật từ độ sâu.
- Không đoạn thi nào nằm trong tập train CARI4D; 8/10 loại vật là loại CARI4D chưa học.
- Lệnh: `server/t1_real_run.sh`; log lab_3 `m3/outputs/t1real.log`. Chưa đóng gói, chưa nộp.

### 23/12 22:27 — Chọn vật bản 4, chạy lại 30 đoạn thi (xong 24/12 08:41)
- Vì sao: bản 1 bắt sai 2 đoạn thi (ep6 lấy cái bàn thay bàn ủi, ep9 lấy bàn ở nền). Thêm ứng viên từ chuyển động (ảnh trừ nền trung vị, camera đứng yên), phạt mask chồng lên người, điểm âm trên người.
- Kết quả bản 4: 23/23 đoạn có GT đúng vật (lệch ngang 1–12 cm, ep111 đúng 84 → 98% frame); 30/30 đoạn thi đúng vật khi xem 5 frame mỗi đoạn. Còn thiếu: ep27 mất mặt bàn nửa sau, ep18–20 thiếu cán con lăn.
- Bài học: bản 2 sửa đoạn thi nhưng làm hỏng ep112 (4 → 37 cm), nên mỗi lần sửa phải chạy lại cả bộ có GT. Bản này được chỉnh sau khi đã xem các đoạn đó nên chưa phải bằng chứng độc lập.
- Lệnh: `t1_real_run.sh` (mask `sam2_v4`, kết quả cũ dời vào `old_*`), `t1_real_retry.sh` chạy bù. Khớp thân 4 đoạn song song tốn 30.2/32 GB. Chưa đóng gói, chưa nộp.

### 24/12 06:45 — Sửa giật quỹ đạo vật (`fix_jumps.py`)
- Vì sao: trên đoạn thi, CARI4D nhảy vật hơn nửa mét giữa hai frame ở vật nhỏ/mảnh (ep2 vòng 161 cm, ep7–8 bàn ủi, ep18–20 con lăn).
- Cách: bỏ frame có tâm vật lệch tâm mask > 15 cm hoặc lệch trung vị trượt 31 frame > 12 cm, rồi nội suy từ frame tốt hai bên. Không dùng GT; ngưỡng đặt trước khi chấm, không chỉnh lại.
- Kết quả 14 đoạn có GT: CD-O 12.30 → **12.12**, không đoạn nào kém đi (ep109 15.3 → 13.5, ep117 14.6 → 14.1). Đoạn thi: ep2 161 → 10 cm, ep19 77 → 9 cm; ep11 bị bỏ 121 frame, cần xem video.
- Vấp: chấm thử bằng GPU lúc CARI4D đang chạy làm ep22, ep23 hết VRAM (chạy bù tự làm lại). Bài học: có việc dài đang chạy thì chấm thử bằng CPU.

### 24/12 08:50 — Đóng gói v11 cho 30 đoạn thi, so với v10 (CHƯA nộp)
- Làm gì: thân sm9 + vật CARI4D tìm lại mọi frame + `fix_jumps`, một cách cho mọi đoạn. CARI4D 30/30 xong, 9 giờ 15 phút. File `track1_submission_v11.parquet` qua được packer của BTC.
- Không có GT nên chỉ đo tâm vật lệch tâm mask (TB trung vị 30 đoạn): v10 7.5 → v11 **2.9 cm**; tốt hơn 18, bằng 6, kém 6 (ep11, 24, 25, 27, 28, 29). Số này không đo độ sâu/hướng, và v11 dùng chính mask đó nên có lợi thế.
- Tốt rõ: ep19 (58 → 1 cm, v10 bám nhầm vật khác), ep17, ep6, ep1. Kém: ep11 và ep27 sai hướng, ep25 lệch hướng. ep2: mask lấp kín lòng vòng nên mesh thành đĩa đặc.
- Tiếp: mask vòng rỗng cho mesh ep0/2; giữ hướng ổn định cho vật lớn. Lệnh: `server/t1_real_pack.sh`, video `outputs/t1real/video`.

### 24/12 09:00 — Sửa hula hoop đặc và hướng vật lớn (đang chạy)
- Hula hoop: `clean_mask.py` bỏ phần mask giống nền trống, giữ viền ngoài; frame dựng mesh là vòng sạch không chạm người. Chỉ đổi 3/44 đoạn (ep0–2), đang chạy lại CARI4D.
- Hướng: `fix_rot.py` chọn chuỗi hướng bằng Viterbi (khớp mask + độ sâu + mượt). 14 đoạn có GT: sai số dáng + hướng 5.12 → **4.77 cm**, CD-O 12.12 → **12.05** (ep109 kém đi 0.7 cm).
- Bài học: ep11, ep25 không cứu được bằng hướng vì mesh méo (dựng từ 1 frame xấu). `mesh_judge.py` chấm mesh không cần GT: phân biệt được giữa các vật, nhưng KHÔNG đủ tinh để chọn giữa các mesh gần đúng của cùng vật (xem mục 12:22).
- Tiếp: `t1_mesh_multi.sh` dựng tối đa 3 mesh nữa/đoạn, kiểm trên bộ có GT rồi mới dùng cho đoạn thi.

### 24/12 12:22 — Chọn mesh: hai luật hỏng, một luật dùng được (đang chạy CARI4D)
- Hula hoop xong: ep0–2 là vòng rỗng, lệch tâm mask 5/20/14 (v10) → **2/4/7 cm**. Còn sót: ep1 quanh frame 159 lệch 32 cm.
- Thử trên đoạn có GT, đều KHÔNG đạt nên bỏ: chọn mesh khớp nhất từng đoạn (sai số dáng 1.45 → 1.49 cm); một mesh chung cho 3 đoạn cùng vật (1.80 → 2.37 và 0.92 → 1.09 cm).
- Dùng: `mesh_pool.py` chỉ thay mesh hỏng nặng (điểm chấm chéo cả nhóm > 1.2 × trung vị). GT: 0/11 mesh chính bị thay nhầm, 2 mesh phụ bị gắn cờ đều tệ thật. Ngưỡng 1.2 đặt SAU khi xem điểm, bộ GT không có mesh chính nào hỏng nặng, nên mới chứng minh được là không gây hại.
- Đoạn thi bị thay: ep5, 7, 8, 11, 18, 25 → chạy lại CARI4D rồi đóng gói v12. ep27 không bị gắn cờ: lỗi ở mask (mất mặt bàn nửa sau), không phải mesh.

### 24/12 14:30 — Đóng gói v12 (CHƯA nộp)
- Làm gì: v11 + mặt nạ vòng rỗng (ep0–2) + thay mesh hỏng nặng (ep5, 7, 8, 11, 18, 25) + `fix_rot` cho cả 30 đoạn. File `track1_submission_v12.parquet` qua được packer của BTC.
- Lệch tâm vật so với mask (TB trung vị, không GT, không đo độ sâu/hướng): v10 7.5 → v11 2.9 → v12 **2.5 cm**. So v10: tốt hơn 18, bằng 6, kém 6 (ep5, 21, 24, 27, 28, 29; mỗi đoạn kém 1–2 cm).
- Độ phủ mask (IoU) v11 → v12: ep11 0.45 → **0.76**, ep25 0.36 → **0.64**, ep8 0.65 → 0.75, ep18 0.69 → 0.74, ep7 0.79 → 0.79, ep5 0.77 → 0.74 (bát 33 → 28 cm, khớp cỡ ở ep3, ep4; chưa rõ tốt hay xấu).
- Còn sót: ep27 (mask mất mặt bàn nửa sau), ep1 quanh frame 159. Bài học: mesh hỏng thì chỉnh hướng không cứu được; các đoạn cùng vật là cách kiểm mesh tốt nhất khi không có GT.

### 24/12 18:18 — Nộp v12 lên Kaggle (user duyệt), commit 85be2c0 nhánh `track1-v12`
- Điểm (v10j → v12): CD-O 27.48 → **20.77 cm** (NVIDIA 23.2) · CD-H 15.47 → 15.63 (NVIDIA 15.6) · ACC-H 0.399 → 0.385 · ACC-O 0.739 → 0.728 · PEN 0.0040 → 0.0038.
- v12 dùng một quy trình cho mọi đoạn, không dò điểm Kaggle từng đoạn như v9/v10; chỉ nộp một lần mỗi chỉ số. Đóng gói lại chỉ đổi link commit, toạ độ giống hệt bản đã duyệt.
- CD-H kém 0.16 cm, chưa rõ vì sao (thân được chạy lại với mask mới). Đầu bảng CD-O 15.45 nên còn khoảng 5 cm.
- Bài học: sửa tận gốc (đúng vật, mesh tốt, CARI4D tìm lại mọi frame) hơn hẳn chọn kết quả theo điểm. Kaggle CLI để trong thư mục tạm bị dọn, phải cài lại.

### 24/12 21:46 — v13: sửa ep27, ep1 (CHƯA nộp)
- ep27: SAM2 small bỏ rơi mặt bàn từ frame 261. `merge_mask.py` giữ small làm gốc, chỉ lấy SAM2 large từ lúc small đột ngột rơi mảng. 23 đoạn có GT: không đổi đoạn nào. Lệch tâm p90 13 → **5 cm**, nửa sau đúng hướng.
- ep1: `fix_jumps` xoá nhầm cú nhấc vòng nhanh; nay không thay frame bằng vị trí khớp mask kém hơn trên 10 cm. Frame 159 lệch 32 → 12 cm, nhưng vòng còn sai độ nghiêng. 14 đoạn GT giữ 12.12 cm.
- v13 chỉ khác v12 ở ep1, 11, 27; TB trung vị 2.53 → 2.43 cm. CD-H tăng 0.16 ở v12 là dao động do căn theo frame đầu; làm mượt thân mạnh hơn không giúp (9.08 → 9.05 cm, 11/23 đoạn tốt lên).
- Bài học: model to hơn không phải lúc nào cũng tốt hơn (large tràn nền ở ep122, mất vật ở ep105). Mesh SAM 3D cần ~19 GB VRAM, đừng chạy cùng lúc với mask.

### 25/12 01:20 — nộp v13 (Track 1) và nộp Track 3 lần đầu (commit 69decd7)
- Track 1 v13 so với v12: CD-O 20.77 → **20.66**, CD-H 15.63, ACC-O 0.728 → 0.725, PEN 0.0038 → 0.0039. Chỉ đổi 3 đoạn nên nhích nhẹ, đúng dự đoán.
- Track 3, bản tốt nhất mỗi bài theo điểm tự chấm: AUC **0.430** (tự chấm 0.467), SP-SR 0.30 (0.35), MP-SR 0.05 (0.05), MPPE 12.8 cm (15.5), RPE 11.8 cm (13.7). CD-O 0.095 cm (đầu bảng 0.207) KHÔNG phải thành tích dựng vật: 10/11 loại vật dùng mesh quét public của NVIDIA (chốt 18/11), chỉ thìa gỗ tự dựng; phải nói rõ khi báo cáo.
- Điểm thật gần điểm tự chấm → phần lớn sai số là robot không bám được quỹ đạo tham chiếu, không phải tham chiếu dựng sai (khâu dựng đạt AUC 0.903 trên 7 bài có đáp án, nhưng không bài nào có thìa). Nặng nhất là thìa gỗ: 10 bài, lệch hướng 24–106°, chỉ ep37 rõ ràng dưới 40°.
- Bẫy: bảng CD-O của Track 3 cần file riêng 294,912 dòng; nộp file chung bị lỗi số dòng (không có điểm). Tách bằng `track3/make_cdo_file.py`.
