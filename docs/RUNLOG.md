# RUNLOG — nhật ký gọn, đọc để tự làm lại

Mỗi mục: làm gì → kết quả → bài học. Lệnh chạy: `COMMANDS.md` (mục ⭐ đầu file = chỉ các lệnh cho kết quả tốt nhất). Bản đầy đủ tới 22/12/2026 (từng lệnh, giờ, VRAM, lỗi): `RUNLOG_FULL.md`.

## 1. Đang ở đâu (25/12/2026)

| Phần | Kết quả tốt nhất | Tình trạng |
|---|---|---|
| Track 1: video → người + vật 3D | Kaggle v14 (25/12): thân 15,79 cm, vật 20,72 cm (NVIDIA 15,6 / 23,2), giật vật 0,091, PEN 0,00037 | vật đã qua baseline; nộp muộn, không xếp hạng |
| Track 1 v14: giảm giật vật + tay lún vào vật (đã nộp) | 14 clip GT: ACC-O 0,653 → 0,074, PEN 0,0019 → 0,0002; CD-H 9,64 → 9,73 | ACC-O, PEN gần nhưng chưa tới giữa bảng |
| Track 1 chấm tại chỗ (FORM-HOI, 16 clip) | thân 8.4 cm, vật 22.7 cm; không so được với Kaggle | dùng để thử ý tưởng |
| Track 1, chọn vật mới + CARI4D tìm lại mọi frame (14 clip CARI4D chưa học) | vật 12.1 cm, cách của mình 19.4, thắng 11/14 | cần kiểm trên clip chưa từng thấy |
| Track 3: robot tay Sharpa, 20 bài chấm | Kaggle (25/12): AUC **0.430**, SP-SR 0.30, MP-SR 0.05, MPPE 12.8 cm | đã nộp lần đầu; dưới trung vị bảng (AUC 0.481, tải lại 25/12, 50 đội) |
| Demo A: video điện thoại → robot | 73.2 % trên clip tự quay | xong bản thử |
| Track 2: robot G1 | 0 % (chỉ train khoảng 6 % ngân sách) | dừng |
| **G1 + Sharpa (mục tiêu cuối)**, bài úp nồi ep28 | 89–91 % lượt đạt (vật lệch < 10 cm); nồi 0,3 kg, phát chậm 2 lần | p2 (train với khối lượng, ma sát ngẫu nhiên): trung bình 6 điều kiện 37 → 54 %; nồi 1 kg vẫn chỉ 32 % |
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
| 25/12 | Policy đầu tiên cho G1 + Sharpa (ep28, 20M bước, 2 giờ 29 phút) | 89–91 % lượt đạt | Chấm thêm với vật nặng và trơn hơn: đạt ở đúng một điều kiện chưa phải là dùng được |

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

### 25/12 — Track 3: robot thường không nhấc được vật
- `track3/lift_check.py` so độ cao vật thật với mẫu. Trong 31 vật mà mẫu có nhấc quá 3 cm: 6 vật được nhấc cùng mẫu ≥ 80% thời gian, 7 vật được một phần, **18 vật gần như không** (< 10%). Thìa gỗ: 7/10 bài không nhấc theo mẫu.
- Bẫy: ep37 được tính SP-SR = 1 (tự chấm) dù thìa không rời bàn; ngưỡng trung bình 10 cm không bắt buộc phải nhấc. Đừng dùng SP-SR để nói robot làm được việc.
- Hướng tiếp: xem tay lúc nắm vật ở ep37, 6; phân biệt mẫu tay không chạm vật với policy không học được cú nhấc.

### 25/12 01:40 — Track 3: vì sao robot không nhấc được, và cách sửa (đang train thử)
- Nguyên nhân: độ sâu tay lấy trung vị trên 21 khớp, nhưng khớp bị che lại đọc trúng mu bàn tay → tay dựng gần camera hơn thật. Cả 31 vật đều cần đẩy tay ra xa (trung vị ~3 cm). Sau đó phóng tay ×1.2 lại đẩy ngón cái ra xa vật thêm.
- Sửa: `hand_contact_fix.py` (phân vị 80 vì che khuất chỉ làm gần hơn; lúc vật được nhấc thì trượt tay dọc tia nhìn cho chạm vật) + `retarget_multi.py --tip-snap 0.03`. Cách p80 chọn trên bài public có mocap: tay lệch trung bình 4.2 → 2.7 cm.
- Kết quả trên động tác mẫu 20 bài (`grip_check.py`): ngón cái cách vật 4.0 → 1.1 cm; tỉ lệ thời gian kẹp hai phía 9 → **54 %**. Chổi ở ep19, 30 chưa sửa được.
- Đang train ep37, 33, 6, 28 (chốt trước, cùng seed và số bước với `results_fixz`) → `results_grip`. Chỉ tính là cải thiện nếu `lift_check.py` cho thấy robot nhấc được.
- Bài học: hình chiếu khớp video không có nghĩa là đúng 3D; phải nhìn ngang và đo khoảng cách tay–vật trước khi train.

### 25/12 06:05 — Track 3: sửa tay giúp bài nhấc một vật, chưa giúp bài nhấc hai vật
- Cùng seed, số bước; chỉ đổi động tác mẫu. AUC tự chấm: ep37 0.678 → **0.887**, ep28 0.718 → **0.916**, ep6 0.455 → 0.419, ep33 0.159 → 0.118. Thời gian vật đi theo mẫu (< 5 cm): thìa ep37 0 → **97 %**, nồi ep28 49 → **99 %**, thìa ep6 0 → 28 % (nhấc rồi rơi), ep33 vẫn 0 %.
- Loại trừ: hai vật trong mẫu chỉ xuyên nhau ≤ 1.7 cm (`obj_pen_check.py`); ep6/33 hỏng ngay ở chặng phát chậm → robot chưa học được cú nắm, không phải do tốc độ.
- Đang chạy: 6 bài một vật (16 35 36 15 14 38) → `results_grip`; sau đó tự chạy ep6, 33 với chặng chậm dài gấp 3 → `results_grip_long`.
- Bẫy đo: "nhấc > 3 cm" bị lừa khi thìa rơi vắt trên miệng nồi (ep6 96 %) → dùng cột THEO% của `lift_check.py`. Bẫy video: viewer tự chạy lại khi vật lệch → `robot_compare.py` vá cấu hình giống evaluator.

### 25/12 11:30 — Track 3: 4 bài một vật đầu tiên, kết quả không đều
- AUC tự chấm, cùng seed (bản cũ → mới): ep15 0.520 → **0.751**, ep16 0.688 → 0.676, ep35 0.269 → 0.175, ep36 0.139 → 0.169 (bản cũ tốt nhất 0.178). Tính cả ep37, 28, 6, 33: 3 bài tốt hẳn, 5 bài không. Đoán "bài một vật sẽ tốt lên" là **sai**.
- Dấu hiệu mới (`inhand_check.py`): trong mẫu, thìa xoay quanh trục dài ngay trong lòng tay. ep37 (thành công) p90 23°; ep3, 5, 6, 32, 33, 35, 36 (yếu) 84–166°. Mới là tương quan (ep15 76° vẫn tốt lên), chưa biết người xoay thật hay pose vật dựng sai.
- Tiếp: chiếu thìa lên video gốc ep33, 35 để phân biệt; ep14, 38 đang train nốt, rồi ep6, 33 bản tập dài.

### 25/12 11:36 — Track 3: thìa dựng bị lật 180° quanh cán (lỗi khâu tìm vật), đã sửa, đang train lại
- Chiếu thìa lên video (`spoon_side_view.py`): 9/10 bài thìa có đoạn sai mặt (trừ ep16). Lỗi do FoundationPose không phân biệt hai mặt thìa dẹt; bản vá tháng 11 "chọn liên tục theo thời gian" khiến mẫu tự xoay thìa 180° trong tay. Đây có thể là lý do bài thìa yếu cả trên Kaggle.
- Sửa `spoon_side_fix.py`: tìm góc lăn sao cho 2 cục đánh dấu đế đen trùng chỗ tối trên ảnh + Viterbi, một luật chung. Chọn tham số trên 6 bài: 67/67 frame đọc mắt; kiểm trên 4 bài khác: 74/80, cả 6 lỗi ở ep32 (chưa sửa được, để ngoài). Đo riêng bằng tay: thìa xoay trong tay ep33 62 → 20°, ep35 70 → 17°.
- Thứ tự đúng: lật mặt → `recon_fix_z.py` → `hand_contact_fix.py` → `recon_grip2.npz`. Đã bỏ thí nghiệm "tập dài gấp 3" của ep6/33 vì nó dùng mẫu sai.
- Đang train 33 35 37 3 6 5 36 15 → `results_side`. Bài học: IoU viền không thấy được lỗi lật vật dẹt; phải tô hai mặt khác màu rồi nhìn.

### 25/12 — Mục tiêu cuối: 1 video → G1 + tay Sharpa; kiểm tầm với
- User chốt: video → G1 + Sharpa trong Isaac → board Renesas → robot thật. Lộ trình G0–G5 ở đầu `PLAN.md`.
- `track3/g1_reach.py` (IK 7 khớp mỗi tay, G1 đứng yên, chọn chỗ đứng cho từng bài): một góc gắn tay −90° cho mọi bài → với tới 84 % frame, 88 % khi đang cầm (sai < 2 cm và < 15°). Kém nhất lúc cầm: ep20 47 %, ep36 68 %, ep1 và ep28 71 %.
- Bài học: policy hiện tại điều khiển cổ tay bay tự do, không chép thẳng sang G1 được; phải train lại với cánh tay. NVIDIA có sẵn mẫu Vega + Sharpa để làm theo.

### 25/12 12:10 — Ghép G1 + tay Sharpa (bước G1), đổi lộ trình sang sinh dữ liệu cho VLA
- User chốt: pipeline phục vụ thu dữ liệu cho VLA, dùng GR00T + SONIC. Robot ghép 58 khớp (14 tay + 44 ngón) giống hệt khuôn GR00T `vega_sharpa_joint` có sẵn của NVIDIA nên dùng lại được. Cách gắn tay −90° mình dò ra trùng cách NVIDIA gắn Sharpa lên Vega.
- `g1/make_urdf.py` + `make_ref.py` + `check_ref.py`: một chiều cao bàn 0,85 m, đứng thẳng cho mọi bài → 20 bài với tới 88 % frame, 87 % khi cầm. ep28/ep37 sau khi né bàn: 91 % / 95 % khi cầm, lệch giữa 0,2 cm, tay nhanh nhất ~10 rad/s (giới hạn 22–37).
- Lỗi tìm ra: tay lúc nghỉ trong mẫu nằm **dưới mặt bàn 7–11 cm** (tay bay không bị phạt nên trước giờ không thấy) → nâng tay ở frame không cầm. Cổ tay G1 riêng việc đỡ bàn tay đã tốn 2,2 / 5 N·m → nâng bằng một tay tối đa khoảng 1,3 kg.

### 25/12 12:40 — Track 3: chấm mọi bản bằng CÙNG một mẫu (`score_common_ref.py`) — đính chính số cũ
- Vì sao: AUC trước đây tính theo mẫu riêng của từng bản, nên bản bám theo thìa lật vẫn điểm cao. Chấm chung: bộ đã nộp 0,425 (Kaggle 0,430) → tin được.
- **Đính chính** các mục 25/12 phía trên: ep37 0,675 → 0,712 (không phải 0,678 → 0,887), ep15 0,565 → 0,682, ep28 0,877 → 0,873 (không tăng). Trung bình 10 bài đã train lại: 0,423 → 0,430, gần như đi ngang.
- Bài học: đổi mẫu thì phải chấm bằng một mẫu chung, nếu không là tự khen mình.

### 25/12 12:40 — Track 3: ngón cái và các ngón khác bị đặt ngược phía của vật
- MediaPipe đoán sai chiều sâu ngón (nặng ở ep19, 25, 30, 38). `grip_side_fix.py` dùng mask che khuất để biết ngón nào trước vật: tín hiệu độc lập đúng 78 → 88 %; clip công khai ep40 tay trái 60 → 81 %, tay phải chỉ 17 → 20 %.
- Khâu chuyển sang tay robot xoá mất phần sửa → thêm `--snap-human --snap-depth=-0.004`; trên 12 bài không dùng để chọn, đúng thứ tự ngón 33 → 40 %. Sửa kèm: thìa ep32 đúng phía 15/35 → 31/35 (tham số chọn sau khi xem ep32), chổi ep19/30 ngón cái 6,8/6,5 → 0,4 cm.
- Đang train so sánh 7 bài cùng seed (38 16 28 14 33 35 37). Luật viết trước: trung bình 7 bài cao hơn thì cả 20 bài dùng công thức mới, ngược lại cả 20 dùng công thức cũ.

### 25/12 12:40 — Track 1: tách nguồn sai số trên 14 clip FORM-HOI (`t1_decompose.py`)
- Thay chiều sâu vật bằng đáp án: vật 12,1 → 6,6 cm; thay chiều sâu người: thân 9,6 → 5,3 cm (mức tốt nhất có thể đạt). Ép chân chạm sàn chỉ được 0,2–0,5 cm, không dùng.
- Bài học: sai số chính là chiều sâu tuyệt đối, không phải mesh hay hướng xoay. User duyệt 25/12: train mô hình sửa chiều sâu từ FORM-HOI sau khi Track 3 train xong; chia tập và thử cách đơn giản (1 hệ số chung) trước.

### 25/12 13:00 — Track 3: chia bài sang lab_1 (RTX 4090)
- lab_3 chạy 4 bài cùng lúc nên mỗi bài chỉ ~2.300 bước/giây; lab_1 chạy 1 bài được ~9.400. Chuyển 38 16 28 14 (công thức mới) sang lab_1, lab_3 giữ 33 35 37.
- Kiểm trước khi tin: mã nguồn trùng md5, chuyển động mẫu ep38 trên hai máy trùng 21/21 cột. Luôn chừa ≥ 4 GB, `lab1_watch.sh` tự dừng bài của mình.
- Bài học: ghi máy train từng bài (tệp `.may`); chênh < 0,03 AUC coi là chưa kết luận.

### 25/12 13:25 — Track 1: sai khoảng cách có học được không (FORM-HOI, CPU)
- Chốt chia tập trước khi đo: 12 clip kiểm tra, 10 clip chỉnh, không trùng người và loại vật. Đề căn ở frame 0 nên phải học độ lệch so với frame đầu.
- Biết trước hằng số đúng của từng clip gần như không giúp; biết phần **trôi chậm trong clip** thì CD-H 9,64 → 7,12, CD-O 12,06 → 8,49 (cận trên).
- Mô hình nhỏ thử trên người chưa thấy: CD-H 9,35 → 9,25, CD-O 12,06 → 11,86, có clip kém đi 3,5 cm → ít dữ liệu quá. Phần giải thích được tăng 0,17 (4 clip) → 0,30 (19 clip), còn tăng.
- Đã tải chọn lọc 6,3 GB để có 239 góc nhìn; train GPU khi Track 3 xong. FORM-HOI là CC BY 4.0: được train, phải ghi nguồn và khai là dữ liệu ngoài khi nộp.

### 25/12 14:00 — Nhường ≥ 10 GB VRAM trên lab_3 cho team
- Dừng 2 bài Track 3 của mình (ep35, ep37, recipe cũ, ~75–80 % bước 1); giữ ep33 (gần xong bước 1) và G1 ep28. Trống 0,8 → 14,9 GB.
- `t3_gate_policy.sh`: `MARGIN` 2000 → 10500, trần 2 bài → bài mới chỉ chạy khi trống ≥ 17,5 GB, nên luôn còn ≥ 10 GB cho team. Bài chờ chuyển sang lab_1.
- ep35/37 train lại từ đầu trên lab_1 (luật so sánh cần đủ 7 bài); trạng thái cũ còn ở `outputs/track3/stopped_1400/`. Bài học: job đang chờ GPU tự chạy khi có chỗ trống (FoundationPose lấn còn 8 GB trong 1–2 phút) → đổi mức chừa cho cả job đang chờ.
- Công thức mới, bài đầu ep38: AUC 0,201 (cũ 0,246; đã nộp 0,316), nhấc 12,0 cm so với 3,6 cm; vẫn không bám đường mẫu. Một bài, chưa kết luận.

### 25/12 15:00 — G1 + Sharpa: policy đầu tiên làm được bài úp nồi (ep28)
- Làm: `g1_train.sh`, 512 robot, 20M bước, 6,2 GB. Kết quả 256 lượt, không trợ lực: 89,5 % theo bộ chấm NVIDIA (< 10 cm), AUC 0,910. Theo mức chặt < 5 cm **mọi lúc** chỉ 54 % → chưa đánh dấu xong G2.
- Nồi 0,3 kg là số giả định nên chấm lại (`g1/robust_eval.py`). Ma sát 1,0: nồi 0,3 / 0,6 / 1,0 kg → 91 / 79 / 10 %. Ma sát 0,6: 30 / 10 / 0,4 %.
- Sửa: `g1/run_dr.py` cho mỗi robot một khối lượng (0,2–1,0 kg) và ma sát (0,5–1,2), không sửa mã NVIDIA; đã kiểm bộ mô phỏng dùng đúng số từng robot. Policy hiện tại trong dải này: 48 %.
- Chưa train tiếp (p2): lab_3 đang nhường team. Luật chọn chốt trước: nhận p2 nếu trung bình 6 điều kiện trên cao hơn p1 (36,8 %) và điều kiện gốc vẫn ≥ 80 %. Bài học: train tiếp phải giữ đúng 512 robot (thử 64 thì lỗi).

### 25/12 19:15 — Track 3: công thức mới không hơn; G1 train tiếp (p2)
- So 7 bài, chung một mẫu, AUC cũ / mới: ep14 0,567/0,555, ep16 0,675/0,685, ep28 0,873/0,578, ep33 0,149/0,142, ep35 0,135/0,247, ep37 0,611/0,627, ep38 0,246/0,201.
- Trung bình 0,465 (cũ) và 0,434 (mới), chênh 0,032 > 0,03 → theo luật đã chốt, giữ công thức cũ. Bản đã nộp 0,452 trên cùng 7 bài, nên công thức cũ cũng chưa hơn rõ.
- Chênh lệch gần như do một mình ep28. Bỏ ep28 thì công thức mới nhỉnh hơn (0,410 / 0,397) → chỉ kết luận được "không có bằng chứng công thức mới tốt hơn". Bài học: 7 bài, mỗi bài một seed thì chỉ thấy được khác biệt lớn.
- lab_3 trống → chạy `ep28_p2` (train tiếp 20M bước, khối lượng + ma sát ngẫu nhiên), log `outputs/g1/ep28_p2.log`.

### 25/12 19:30 — Track 3: train nốt 13 bài; Track 1: trích dữ liệu sửa khoảng cách
- Track 3 (lab_1, vào `results_old20`): 13 bài công thức cũ (recon_buoc3 + `--tip-snap 0.03`), gồm cả ep6, 15, 36 vì bản có sẵn học theo thìa lật 180°.
- Bắt lại vật bằng FoundationPose: AUC clip công khai 0,775 so với 0,781 → không dùng.
- Track 1 (lab_3): trích thân 227 góc nhìn FORM-HOI (train + val), 1/4 số frame, tự nhường khi trống < 10,3 GB. Thử 25 góc nhìn: CD-H người chưa thấy 10,02 → 9,73, cận trên 8,31.
- Luật ghi trước: chỉ nhận mô hình nếu CD-H trên val thấp hơn không sửa và thấp hơn 3 cách đơn giản; test chỉ mở một lần.
- Bài học: job nhiều lệnh GPU nhỏ chậm khoảng 8 lần khi chạy chung với một bài train nặng.

### 25/12 20:00 — Track 1 v14: giảm giật vật và tay lún vào vật (hậu xử lý CPU trên v13)
- Vì ACC-O 0,725 (trung vị 0,074), PEN 0,0039 (0,0001). Làm: (1) làm mượt theo nhiễu tự đo từng đoạn, vật nằm yên giữ gần như đứng yên; (2) tách tay khỏi vật bằng độ dịch nhỏ, trơn cho vật + tay + khớp ngón.
- 14 clip GT: ACC-O 0,653 → 0,074, ACC-H 0,479 → 0,217, PEN 0,0019 → 0,00018, CD-O 12,05 → 11,91, CD-H 9,64 → 9,73. Ước tính Kaggle: PEN ≈ 0,0002, ACC-O ≈ 0,08–0,10.
- Chưa đạt: 7 clip kiểm tra CD-H +0,25 cm (giới hạn tự đặt 0,1), nhóm này đã chấm 4 lần nên không còn sạch; ep25 (ghế đẩu) còn PEN 0,005; chuyển động nhanh mất 3–5 % tốc độ.
- Sàn dữ liệu thật: gia tốc vật 0,073, PEN 0,0001 → quanh mức này là hết chỗ giảm.
- Bài học: mesh là vỏ rỗng nên phải coi vật là đặc khi đẩy; nhìn cả gia tốc lớn nhất, trung bình che mất cú nhảy 1 frame.

### 25/12 20:15 — G1 + Sharpa ep28 p2: chịu vật nặng và trơn tốt hơn
- Train tiếp 20M bước (52 phút), mỗi robot một khối lượng 0,2–1,0 kg và ma sát 0,5–1,2. % lượt đạt p1 → p2 (bộ chấm NVIDIA, 256 lượt):
- Ma sát 1,0: nồi 0,3 / 0,6 / 1,0 kg = 91→90, 79→82, 10→32. Ma sát 0,6: 30→58, 10→50, 0,4→9. Trung bình 36,8 → 53,7 %, điều kiện gốc 90 % → nhận p2 theo luật chốt trước.
- Giá phải trả: kém chính xác hơn, sai lệch nồi 1,6 → 2,5 cm; số lượt giữ < 5 cm mọi lúc 54 % → 0 %. G2 chưa xong theo tiêu chí đó.
- Video cùng điều kiện: `g1/compare_video.py`. Đang chạy ep37 (thìa) cùng cách, 2 bước: `g1_two_stage.sh`, khối lượng 0,05–0,4 kg vì thìa nhẹ.

### 25/12 20:30 — Nộp Track 1 v14 (user duyệt), nhánh `track1-v14-g1-sharpa`
- v13 → v14: ACC-O 0,725 → **0,091**, PEN 0,0039 → **0,00037**, ACC-H 0,385 → **0,203**, CD-H 15,63 → 15,79 (kém 0,16), CD-O 20,66 → 20,72 (kém 0,07).
- Hạng nếu được tính: ACC-O 54 → 41/59, PEN 52 → 39/59, ACC-H 49 → 46/59, CD-H 51 → 52/60, CD-O 22/59. Trung vị ACC-O 0,074, PEN 0,00008 → chưa tới giữa bảng.
- PEN dự đoán 0,0002, thật 0,00037: hệ số 0,75 suy từ bản chưa sửa không còn đúng khi phần xuyên còn lại rất nhỏ.

### 25/12 22:15 — G1 ep37 (thìa) đạt 0 %: lỗi mẫu, không phải lỗi train
- p1 và p2 đều 0/256 lượt. `g1/fail_when.py` cho thấy thìa tự lật 115° trong 0,6 giây đầu, chưa tay nào chạm. Bản dựng đặt thìa dựng nghiêng 74° ở frame 0–25, trong video thìa nằm phẳng.
- Sửa bằng một luật chung (`track3/rest_pose_fix.py`): vật chưa ai cầm mà thả ra tự đổ → thay bằng thế nằm vững khớp mặt nạ video nhất. 20 bài: 16 bài vững, 4 bài tự đổ. Sửa ep37 (IoU 0,546 → 0,706) và ep16 (0,526 → 0,556); ep19, 30 không nhận vì chổi đứng thật (IoU mới thấp hơn).
- Mẫu G1 ep37 mới còn dùng tay đã sửa phía ngón cái (`recon_grip3`); mẫu cũ dùng tay mà robot tay bay cũng không nhấc được. Đổi 2 thứ cùng lúc nên sẽ không tách được phần nào giúp nhiều hơn.
- Bài học: xem vật có đứng yên khi không ai chạm TRƯỚC khi train (mất ~2 giờ GPU). `g1_two_stage.sh` giờ chạy `g1/settle_check.py` và dừng nếu vật tự đổ.
- Đang train lại từ 22:09, cùng seed, số bước và điều kiện. Track 3 ep37, 16 đã nộp vẫn học theo thế thìa cũ, chưa train lại.

### 26/12 00:05 — G1 ep37 train lại trên mẫu đã sửa: nhấc được thìa
- Bộ chấm NVIDIA, 256 lượt, thìa 0,3 kg: mẫu cũ 0 % → mẫu mới p1 0 %, p2 **41 %**. p1 chỉ gạt thìa đi, p2 nhấc theo mẫu (cao 28 cm) rồi đặt xuống.
- p2 theo khối lượng 0,05 / 0,1 / 0,2 / 0,3 / 0,4 kg: ma sát 1,0 = 59 / 62 / 52 / 45 / 22 %, ma sát 0,6 = 50 / 42 / 23 / 12 / 3 %; trung bình 10 điều kiện 37,0 %. Chỉ tính vị trí thìa < 10 cm: 53,4 %.
- Chưa đạt G2: hầu như không lượt nào < 5 cm mọi lúc; trơn thì hay tuột. Khối lượng thìa thật chưa cân.
- Đang chạy p3 (thêm 20M bước, cùng điều kiện). Luật chốt trước: nhận p3 chỉ khi trung bình 10 điều kiện > 37,0 %.
- Bài học: p1 0 % không có nghĩa là hỏng; ep37 chỉ nhấc được ở bước 2, khi hết trợ lực ảo và có khối lượng nhẹ hơn.

### 26/12 01:05 — G1 ep37: train thêm (p3) không giúp; lỗi còn lại nằm ở đường tay trong mẫu
- p3 (thêm 20M bước) trung bình 10 điều kiện 35,8 % so với p2 37,0 % → giữ p2 theo luật. Nhiễu chấm lại cùng điều kiện khoảng ±4 điểm.
- `g1/fail_phase.py`, thìa 0,1 kg: nhấc được 99 %, giữ tới cuối 96 %; hỏng nhiều nhất là SAU khi đặt (22 %), quanh bước 202–217 thìa bị kéo ~5 cm lúc tay rời đi.
- Thử mở ngón trước khi rút tay: 62 → 30 % rồi 38 % → bỏ. Gốc rễ hơn: cổ tay trong mẫu nhảy 11 → 3 → 14 cm trong 0,4 giây sau khi đặt (nhiễu độ sâu), video thì tay đặt yên.
- Lọc cổ tay lúc không cầm (`CALM=1`, `make_ref.py`): policy cũ hỏng sau khi đặt 22 → 11 % nhưng nắm hụt nhiều hơn vì chưa học đường tay mới → đang train c3 từ p2, đúng 20M bước như p3.
- Luật chốt trước: nhận c3 nếu trung bình 10 điều kiện > 40 %. Các số thử nhanh dùng chính bài này nên phải kiểm lại trên bài khác trước khi áp cho mọi bài.

### 26/12 02:00 — G1 ep37: lọc cổ tay (c3) không nhận, thử bản hẹp hơn (c4)
- c3 trung bình 10 điều kiện 29,2 % (p2 37,0, p3 35,8), dưới mốc 40 % → không nhận. Hỏng sau khi đặt 22 → 7 %, nhưng hỏng lúc nhấc + giữ 14 → 31 %.
- Vì bộ lọc làm nhoè cả đoạn tay tiến tới nắm. c4: giữ nguyên 1 giây trước mỗi lần cầm, còn lại lọc như cũ; train từ p2, 20M bước, cùng mốc nhận > 40 %.
- Đây là lần thử thứ 4 trên cùng một bài (mở ngón ×2, c3, c4) → nếu c4 đạt vẫn phải kiểm trên bài khác mới coi là thật.

### 26/12 02:05 — Hẹn dừng mọi bài train lúc 06:00 (user yêu cầu)
- `server/stop_at.sh 06:00` chạy trên cả lab_3 và lab_1, laptop tắt vẫn dừng. Track 3 (13 bài) dự kiến 08:00 nên sẽ dở dang, phần còn lại chạy tiếp khi user cho phép.

### 26/12 03:00 — G1 ep37: c4 không nhận, dừng hướng lọc cổ tay, giữ p2; chuyển sang ep6
- c4 trung bình 10 điều kiện 26,7 % (p2 37,0, p3 35,8, c3 29,2). c4 giữ nguyên đoạn tiến tới nắm mà vẫn nắm kém → lời giải thích "lọc làm nhoè đoạn nắm" ở mục 02:00 là **sai**.
- Điểm chung: cả p3, c3, c4 (đều train tiếp từ p2) kém đi khi thìa nặng ≥ 0,2–0,3 kg → nghi chính việc train kéo dài, chưa kiểm. Hướng thử sau: nhiều seed p1 → p2, hoặc giảm tốc độ học ở bước sau.
- Chọn bài kế theo luật: G1 với tới nhiều nhất lúc cầm và qua `settle_check.py`. ep6 90 %, ep16 86 %, ep5 83 %, ep3 78 %, ep38 76 %; 8 bài dưới 65 % → chỗ đứng cố định không hợp mọi bài.
- Đang chạy ep6 (nồi + thìa), 2 bước như ep37, khối lượng 0,05–0,4 kg.

### 26/12 04:55 — G1 ep6 (nồi + thìa): chấm 0 %, nhưng robot có nhấc được cả hai vật
- 2 bước như ep37, 512 thế giới, khối lượng 0,05–0,4 kg. Bộ chấm NVIDIA đòi cả hai vật đúng suốt lượt: 0/256. Tách riêng (0,1 và 0,3 kg, ma sát 1,0): nhấc > 10 cm nồi 75–81 %, thìa 96–97 %; còn đúng chỗ tới cuối đoạn nhấc 85–90 % và 71–75 %.
- Hỏng ở 2 chỗ: lúc nhấc + giữ 42–52 % (quanh bước 155), và sau khi đặt 44–55 % (quanh bước 432–441: hai tay rút ra kéo theo vật, giống ep37).
- Đoán "mẫu nồi vọt 7 cm là nhiễu" là **sai**: video cho thấy người thật sự nhấc và lắc nồi. Phải xem video trước khi gọi là nhiễu.
- `g1/grip_slip.py` (mới): cổ tay trôi bao nhiêu so với vật ĐANG nắm. Nồi, chổi ~1 cm; thìa, cốc phần lớn 3–9 cm và xoay 20–60°. Nhưng tương quan với điểm Track 3 yếu (23 cặp, Spearman −0,23, p = 0,29) → là lỗi dựng tay có thật, chưa chứng minh là nguyên nhân điểm thấp.
- 04:50 chạy lại bước 2 của ep37 với seed khác (`p2s1`) để đo may rủi giữa hai lần train; không dùng để chọn bản đẹp hơn.

### 26/12 05:45 — G1 ep37: chỉ đổi seed, điểm 37,0 → 50,2 %; các so sánh p3/c3/c4 trước đó chưa đủ căn cứ
- Lặp lại đúng bước 2 (từ cùng p1, cùng điều kiện, 20M bước, seed 43 thay 42, `p2s1`): trung bình 10 điều kiện **50,2 %** (p2 37,0); chỉ tính vị trí < 10 cm 62,0 % (p2 53,4). Ma sát 1,0: 87 / 88 / 85 / 62 / 25 % theo 0,05–0,4 kg; ma sát 0,6: 60 / 48 / 27 / 17 / 2 %.
- Thìa 0,1 kg, ma sát 1,0: hỏng sau khi đặt 22 → 7 %, hỏng lúc giữ 14 → 5 %, dù mẫu không đổi. Vậy đường tay nhiễu trong mẫu không bắt buộc gây lỗi này.
- Hai lần train giống hệt chênh 13 điểm, lớn hơn mọi chênh lệch đã dùng để loại p3 (−1), c3 (−8), c4 (−10). Kết luận "p3, c3, c4 kém hơn" và nghi vấn "train kéo dài làm hỏng" phải **rút lại thành chưa biết**.
- Con số trung thực cho cách train này là trung bình hai seed: 43,6 %. Đây là may rủi, không phải cải tiến phương pháp.
- Bài học: từ giờ so sánh hai cách train phải có ≥ 3 seed mỗi bên. Track 3 cũng chỉ 1 seed mỗi bài → chênh từng bài (ví dụ ep1 0,73 → 0,29) chưa kết luận được.

### 26/12 06:01 — Đã dừng mọi bài GPU đúng 06:00 trên cả hai máy
- lab_3 trống 32 GB, lab_1 trống 17 GB (phần còn lại là của người khác). Cờ `outputs/.stop_gpu` đang bật; chỉ chạy lại khi user cho phép.
- Track 3 ep10 bị cắt dở, ep20 và ep25 chưa chạy → `results_old20` dừng ở 17/20 bài.

### 27/12 11:25 — Track 1: mô hình sửa khoảng cách đạt cả tập test; chạy lại GPU trên lab_3
- 12 clip test, 4 người chưa thấy lúc train, mở một lần bằng mô hình đã đóng băng: CD-H 9,96 → **9,09** (giảm 0,87, sai số chuẩn 0,41), tốt hơn ở 9/12 clip; cận trên 7,62; ba cách đơn giản đều kém hơn không sửa (10,2–10,7). Kém đi nhiều nhất: 2229 step_ladder +2,3.
- lab_3 chạy song song: Track 3 ep10, 20, 25 rồi ep1 seed 43 (`tmp/t3_rest.sh`); G1 lọc cổ tay với không lọc, 3 seed mỗi bên (`server/g1_seeds.sh`), cùng từ p1. lab_1 chỉ trống 8,6 GB nên không dùng.
- Luật chốt trước: nhận bản lọc cổ tay (ep37d) nếu trung bình 3 seed cao hơn bản không lọc quá 2 lần sai số chuẩn của hiệu; còn lại giữ bản không lọc.
