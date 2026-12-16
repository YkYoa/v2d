# Báo cáo tổng kết — dự án V2D (NVIDIA Video-to-Data Challenge)

Cập nhật: 16/11/2026. Người thực hiện: Hoang Pham.

## Mục đích

Tìm hiểu và tự chạy lại công nghệ "video → dữ liệu cho robot" của NVIDIA: từ một video thường quay người thao tác với đồ vật, tạo ra dữ liệu và kỹ năng cho robot trong mô phỏng, không cần thiết bị motion-capture hay điều khiển robot bằng tay. Sau đó thu nhỏ các model để chạy trên board không dùng GPU NVIDIA, đích là Renesas R-Car X5H.

Bảng xếp hạng của challenge đã đóng ngày 4/11/2026, nên đây là dự án học và đánh giá năng lực, không phải bài dự thi. Kaggle vẫn chấm bài nộp muộn, nên ta có điểm thật để so.

## Kết quả chính

1. **Robot học được thao tác từ chuyển động của người.** Hai bàn tay robot trong mô phỏng nhặt và đặt hộp khăn giấy theo chuyển động người ghi sẵn, thành công 93.4%.
2. **Policy đó chạy được trên CPU thường.** File 4.6 MB, 0.1 ms mỗi bước điều khiển, kết quả trong mô phỏng gần như giữ nguyên (92.4%).
3. **Tái dựng 3D người và vật từ một video, có điểm chính thức.** Chạy đủ 30 video của challenge và được Kaggle chấm. Sai số thân người đã thấp hơn baseline của NVIDIA (15.5 so với 15.6 cm); sai số vật còn cách baseline khoảng 4.4 cm (27.6 so với 23.2 cm).
4. **Model đo độ sâu thu nhỏ cho CPU.** 34 MB, 7.5 khung hình/giây trên CPU laptop, sai khác 0.5% so với bản gốc.

Phần cứng đã dùng: một server RTX 4090 (24 GB). Cấu hình NVIDIA khuyến nghị là GPU 48 GB; ta thu nhỏ quy mô để chạy vừa.

## Chi tiết theo hạng mục

### Track 1 — Tái dựng 3D từ video góc nhìn thứ ba

- **Cách làm.** Bản 1–3 chỉ dùng model tải tự do: đo độ sâu (MoGe-2), tách người và vật (SAM 2.1), điểm khớp cơ thể (MediaPipe), rồi khớp mô hình cơ thể MHR của Meta và dựng lưới + quỹ đạo vật từ độ sâu. Bản 4–6 thêm model ước lượng cơ thể 3D NLF (trọng số chỉ cho nghiên cứu phi thương mại). Từ bản 7 dùng các model phải xin quyền (đã được Meta và NVIDIA duyệt 13/11): SAM 3D Body cho thân người, SAM 3D Objects để dựng lưới vật đầy đủ từ một ảnh, và pipeline CARI4D chính thức của NVIDIA (chính là baseline của challenge) để bám vật theo thời gian.
- **Điểm Kaggle (cm, thấp hơn là tốt hơn).**

  | Chỉ số | Bản 1 | Bản 2 | Bản 3 | Bản 4 | Bản 5 | Bản 6 | Bản 7 | Bản 9 | Baseline NVIDIA | Đầu bảng |
  |---|---|---|---|---|---|---|---|---|---|---|
  | Sai số thân người (CD-H) | 40.6 | 34.9 | 34.9 | 19.4 | 19.4 | 19.3 | 15.5 | **15.5** | 15.6 | 11.4 |
  | Sai số vật (CD-O) | 80.4 | 67.5 | 47.7 | 61.5 | 38.6 | 31.9 | 30.9 | **27.6** | 23.2 | 16.3 |
  | Độ mượt chuyển động người (ACC-H) | 0.30 | 0.22 | 0.22 | 0.23 | 0.23 | 0.23 | 1.83 | 0.40 | — | — |
  | Độ mượt chuyển động vật (ACC-O) | 0.60 | 0.35 | 0.31 | 0.19 | 0.31 | 0.33 | 0.33 | 0.74 | — | — |

- **Bản 2 cải thiện nhờ:** hiệu chỉnh tỉ lệ độ sâu theo nền tĩnh, khớp thân người theo bề mặt độ sâu, lọc các khung hình mà vị trí vật bị sai.
- **Bản 3 thêm một ràng buộc:** vật đang được thao tác phải nằm trong tầm tay, nên độ sâu của vật không được lệch độ sâu của người quá 0.3 m. Một phần mức giảm của CD-O đến từ việc kéo vật về gần người, không hẳn là nhìn chính xác hơn.
- **Bản 4 dùng NLF cho thân người:** sai số thân giảm gần một nửa (34.9 → 19.4 cm). Sai số vật lại tăng, vì vật vẫn dựng từ độ sâu MoGe nên không còn khớp với thân mới.
- **Bản 5 sửa chỗ đó:** giữ thân bản 4, lấy vật bản 3 rồi dời sang theo đúng phép biến đổi giữa thân bản 2 và thân bản 4. Điểm chấm căn mọi thứ theo thân ở frame đầu, nên vật phải nhất quán với thân. Kết quả: thân 19.4, vật 38.6 cm, tốt nhất đến nay.
- **Bản 6 sửa nhận diện vật:** 5 episode bị chọn nhầm hoặc chỉ lấy một phần vật (túi xách thay vì vòng hula hoop, bàn tròn thay vì bàn ủi, chỉ mặt trên của xe đẩy). Cách sửa: dò vật trên nhiều frame, ưu tiên vật gần cổ tay, giới hạn kích thước theo loại vật. Cộng thêm hai chỉnh nhỏ (lớp sau mesh mỏng hơn, làm mượt tư thế ở frame căn chỉnh): vật 38.6 → 31.9 cm.
- **Bản 7 thay thân người bằng SAM 3D Body:** sai số thân 19.3 → **15.5 cm, thấp hơn baseline NVIDIA (15.6)**. Bản làm mượt 9 khung hình (dùng từ đây) giữ 15.5 cm và giảm độ giật chuyển động người từ 1.83 xuống 0.40.
- **Bản 8 thử dựng lưới vật đầy đủ (SAM 3D Objects) và bám vật bằng FoundationPose:** tốt ở vật lớn, rõ (bát, khối xốp), nhưng hỏng nặng ở vật mảnh (vòng hula hoop, cây lăn sơn): độ sâu lấy nhầm nền phía sau nên vật lệch tới 2 m. Gộp toàn bộ làm vật tệ đi (42.9 cm); chỉ giữ 2 episode tốt thì được 30.4 cm.
- **Bản 9 chạy pipeline CARI4D chính thức của NVIDIA** (đủ 8 bước: độ sâu, người, căn tỉ lệ, bám vật, mạng CoCoNet, tinh chỉnh theo tiếp xúc tay–vật) trên GPU dùng chung, rồi chỉ lấy phần vật đặt lên thân bản 7. Cải thiện không đều: có episode bớt gần 10 cm, có episode tệ đi 26 cm hoặc hỏng hẳn (vật mảnh). Cả 30 episode đã chạy CARI4D (sáng 16/11). Bản nộp dùng vật CARI4D cho 21 episode có lợi: vật **27.6 cm**, tốt nhất đến nay. Loại 9 episode: bàn ủi ep8 (+48 cm), vòng hula ep2 (+27 cm), khối xốp ep17 (+26 cm), ống xốp ep23 (+11 cm), bát ep4 (+11 cm), cây lăn sơn ep19 (hỏng), ep0/18/20 (trung tính hoặc hơi tệ). Việc chọn episode dựa trên điểm Kaggle từng nhóm nên có thiên lệch theo tập kiểm tra.
- **Đánh giá.** Thân người đã đạt baseline. Vật còn cách baseline khoảng 4.4 cm. Baseline của NVIDIA nhiều khả năng dùng lưới vật có sẵn (README của CARI4D ghi bản phát hành giả định mesh được cung cấp), còn ta phải tự dựng lưới từ một ảnh. Lỗi còn lại tập trung ở vật mảnh và vật bị tay che.
- **Giấy phép.** NLF (bản 4–6) và FoundationPose: chỉ nghiên cứu phi thương mại. SAM 3D Body/Objects: giấy phép SAM của Meta (miễn phí, có điều kiện). CARI4D: trọng số bản thương mại của NVIDIA. Theo quyết định 13/11, nhánh này là PoC chứng minh chip chạy được; không giao trọng số cho khách, không đưa vào sản phẩm khi chưa qua pháp chế.

### Track 3 — Robot hai bàn tay (Sharpa) học từ chuyển động người

- Train bằng FlashCHORD của NVIDIA trên ví dụ hộp khăn giấy kèm repo: 20 triệu bước, 40 phút, 5.8 GB VRAM. Công thức đầy đủ của NVIDIA là 250 triệu bước.
- Kết quả: thành công 93.4% trên 512 lần chạy, sai số vị trí vật 0.64 cm.
- Lưu ý: đây là ví dụ kèm repo, chấm bằng bộ đánh giá của repo, không phải 20 episode kiểm tra của challenge. Nửa "video → chuyển động" của Track 3 chưa làm.

### Track 2 — Robot hình người (Unitree G1 + tay Dex3)

- Mới chạy thử một lần ở quy mô nhỏ trên ví dụ nhặt/đặt hộp snack: 20 triệu bước trong 80 phút, bằng khoảng 6% công thức của NVIDIA (350 triệu bước).
- Kết quả: hệ thống chạy thông từ đầu đến cuối, nhưng policy không làm được nhiệm vụ (thành công 0%). Robot đứng vững, có cử động, không đi tới hộp.
- Muốn làm thật cần train đủ ngân sách, ước tính khoảng một ngày chạy liên tục trên 4090.

### Triển khai lên phần cứng không phải NVIDIA

| Model | Kết quả trên CPU | So với bản gốc |
|---|---|---|
| Policy robot (từ Track 3) | 4.6 MB, 0.1 ms/bước trên 1 luồng CPU | Thành công 92.4% so với 93.4% |
| Model độ sâu (MoGe-2 nhỏ, lượng tử hoá 8-bit) | 34 MB, 7.5 khung hình/giây trên CPU laptop | Sai khác độ sâu 0.5%, nhỏ hơn 3.6 lần |

Board đích R-Car X5H chưa có, nên chưa chạy gì trên board.

## Dùng được vào việc gì

1. **Demo policy robot chạy trên R-Car X5H** (gần nhất). Board chạy policy, điều khiển robot trong mô phỏng trên PC. Phần PC đã xong, chỉ chờ board.
2. **Demo "quay video → robot làm theo trong mô phỏng".** Dùng workflow chính thức của NVIDIA cho video góc nhìn thứ nhất, cộng phần train ta đã chạy được. Cần thêm công dựng môi trường và GPU trống.
3. **Theo dõi người và vật 3D từ một camera** cho giám sát thao tác hoặc an toàn người–robot. Chỉ làm nếu có nhu cầu.

Chi tiết từng hướng: `docs/POST_CHALLENGE_PLAN.md`.

## Hạn chế và rủi ro

- Độ chính xác tái dựng 3D chưa đủ để dùng trực tiếp làm dữ liệu cho robot.
- Mọi kết quả robot đều trong mô phỏng. Đưa lên robot thật cần phần cứng đúng loại và thêm bước huấn luyện model nhìn bằng camera (GR00T) mà ta chưa làm.
- Server dùng chung nên quy mô train bị giới hạn. Ngày 13/11 một lần build Docker của ta (biên dịch 32 luồng) làm server quá tải khoảng 30 phút; đã sửa cách build. Đêm 15–16/11 phải chạy nối tiếp từng episode để không lấn bộ nhớ GPU của người khác.
- Chưa rà giấy phép của dữ liệu challenge và các model cho mục đích ngoài nghiên cứu nội bộ.
- Toolchain của R-Car X5H chưa được kiểm chứng.

## Việc tiếp theo đề xuất

1. Khi có board: chạy policy và model độ sâu trên R-Car X5H, đo tốc độ và công suất.
2. Track 1: xử lý riêng 9 episode CARI4D hỏng (vật mảnh, vật bị tay che) để kéo sai số vật về gần baseline 23.2 cm. Nếu cần dùng thương mại, rà lại giấy phép FoundationPose/NLF.
3. Quyết định có đầu tư train đầy đủ cho robot hình người G1 hay không.

## Tài liệu và video kèm theo

- Nhật ký chi tiết: `docs/RUNLOG.md`. Bản tiếng Anh của báo cáo này: `docs/MANAGER_REPORT.md`.
- Video hai tay robot (trái: chuyển động người, phải: policy của ta): `outputs/m2/sharpa_ref_vs_policy.mp4`.
- Video G1 thử nghiệm: `outputs/g1/g1_mini_policy.mp4`.
- Ảnh kiểm tra tái dựng 3D: `docs/figures/m3_ep09_packed_check.jpg`.
