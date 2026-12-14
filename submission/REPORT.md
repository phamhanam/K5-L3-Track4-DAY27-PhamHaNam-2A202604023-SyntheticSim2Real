# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604023
- **Họ và tên:** Phạm Hà Nam
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ tăng giả tạo (thổi phồng) vì các khung liên tiếp trong cùng một `scene_id` có tương quan không gian–thời gian rất cao; mô hình ghi nhớ bối cảnh và đối tượng bị rò rỉ giữa train và val thay vì tổng quát hóa sang cảnh mới. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Nhiễu nhãn (nhãn ảo, thiếu nhãn hoặc lệch bounding box) làm hỏng tín hiệu huấn luyện khiến chất lượng đêm mưa kém (Precision giảm mạnh, Recall đêm mưa khó tăng hoặc tụt), đồng thời làm suy giảm nhẹ hiệu năng trên nhóm ban ngày. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại chỉ nhân bản thông tin cũ chứ không bổ sung đa dạng dữ liệu; kích thước mẫu hiệu dụng (Kish ESS) vẫn xấp xỉ 24, làm tăng phương sai trọng số và khiến mô hình dễ học vẹt trên 24 khung này. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật (Targeted Domain Randomization) cho kết quả tốt hơn vì thu hẹp khoảng cách phân phối Sim-to-Real đúng hướng; nhiễu quá rộng (rớt 78 %, ±340 %) phá hủy đặc trưng nhận diện của đối tượng. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Recall (và F1) trên lát cắt `day_clear` ở tập kiểm định thật sẽ sụt giảm mạnh (vi phạm ngưỡng guardrail không hồi quy), cảnh báo mô hình đang quên phân phối dữ liệu thật ban ngày. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0.9722 (97.22 %, 360 mẫu), đêm mưa `night_rain` = 0.6833 (68.33 %, 120 mẫu), `macro_recall` = 0.8986 (89.86 %).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 1.0000 (100.00 %), độ thổi phồng `optimism_gap` = +0.3167 (+31.67 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Trên tập kiểm định sạch, `overall recall` đạt 91.50 % vì nhóm đa số `day_clear` (360/612 mẫu, recall 97.22 %) và `day_occluded` (97.22 %) kéo trung bình có trọng số lên cao, che khuất mức recall thấp 68.33 % ở `night_rain`. Khi chia sai theo khung hình, 100 % khung kiểm định (432/432 khung thuộc 216 cảnh) bị rò rỉ từ tập huấn luyện, giúp mô hình học thuộc khung liền kề và đẩy điểm `night_rain` lên 100.0 % giả tạo (`optimism_gap = +0.3167`).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 mẫu (100 %) | Nguồn AI sinh có lẫn nhiều lỗi nhãn, gần trùng và rò rỉ tập kiểm định. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 184 mẫu (61 thiếu vật, 61 lệch hộp IoU, 62 vật ma); còn 456 mẫu (71.25 %) | Precision mẫu sạch trên tập kiểm tay = 1.000 (44/44 mẫu giữ lại sạch 100 %; `dirty_rejection_recall = 1.000`, `residual_noise_rate = 0.0`). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 118 mẫu (22 rò rỉ val, 96 gần trùng); còn 338 mẫu (chọn 140 mẫu khi rút gọn theo ngân sách bất định) | Chặn hoàn toàn rò rỉ sang tập kiểm định thật và loại bỏ cụm mẫu lặp (mode collapse) giúp dữ liệu tinh gọn, độc lập. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `ESS = 215.27` | So với số lượt danh nghĩa = `852.0` (giảm ~3.96× so với `fresh_equal_count_ess = 852.0`), cho thấy lặp lại mẫu cũ gây tăng phương sai trọng số chứ không tạo thêm thông tin mới. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0.21317 (21.32 %), khoảng cách chuẩn L2 `mean_l2_gap` = 8.020093.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): Từ 420 mẫu simulator gốc, làm sạch được 407 mẫu (loại 9 mẫu `nonfinite`, 4 mẫu `outlier`). Kết quả kiểm định thật: `real_only` đạt đêm mưa 68.33 % / ban ngày 97.22 %; `raw_sim` khiến đêm mưa giảm còn 66.67 % và kéo ban ngày sập xuống 52.22 % (F1 = 0.6373) do lệch miền nặng; `wide_dr` nâng đêm mưa lên 83.33 % (ban ngày 95.56 %) nhưng nhiễu quá rộng làm nhòe đặc trưng; `targeted_dr` (khớp mean/std kênh hoạt động + dropout 21.32 % của log thật) đưa Recall đêm mưa lên **95.00 %** (+26.67 điểm % so với `real_only`) trong khi vẫn giữ ban ngày ở 93.33 % (`macro_recall = 93.89 %`).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0.2 (20 %); các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, ngưỡng sàn `0.93493`): `[0.45, 0.65, 0.85]` (`day_clear_f1` lần lượt tụt xuống `0.9171`, `0.8771`, `0.8306`; trong `candidate_v2.json` ở ngưỡng 0.60, `day_clear` đạt `precision = 0.9489`, `recall = 0.9278`, `f1 = 0.9382`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0.60 (FPR ban ngày = 0.050 / 5.0 %, F1 đêm mưa đạt 0.9744 với Precision = 1.000 và Recall = 0.950), sai số hiệu chuẩn `ECE` = 0.035136 (3.51 %, dưới ngưỡng 6.0 %).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0.6833 (68.33 %), F1 ban ngày = 0.9749 (97.49 %).
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0.6000 (60.00 %), F1 ban ngày = 0.8059 (80.59 %).
  - `det-v2` đã lọc + Targeted DR tại `α* = 0.20`: đêm mưa = 0.9500 (95.00 %; F1 sau hiệu chuẩn ngưỡng 0.60 là 0.9744), F1 ban ngày = 0.9418 (94.18 % tại ngưỡng 0.50; 0.9382 tại ngưỡng 0.60).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì `corrupted_synth_test_recall` tăng liên tục từ 61.49 % (`α = 0`) lên 96.89 % (`α = 0.85`), đánh lừa chọn `α = 0.85` do tập kiểm tra này chứa ảnh tổng hợp cùng phân phối với dữ liệu trộn vào. Nếu tin theo thước đo đó, mô hình ở `α = 0.85` sẽ quên phân phối thật ban ngày (`day_clear_f1` rơi xuống 83.06 %, vi phạm nghiêm trọng ngưỡng an toàn trên dữ liệu thật).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`starter/audit.py` — `optimism_gap`): tính ngược `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`, làm đảo dấu độ thổi phồng (`-0.3167` thay vì `+0.3167`), khiến kiểm toán hiểu nhầm mức độ rò rỉ cảnh.
  - `B2` (`starter/label_trust.py` — `box_area`): không chặn âm `np.maximum(0.0, ...)` cho chiều rộng và chiều cao hộp, khiến hộp rỗng/đảo toạ độ (như `[30, 50, 10, 20]`) cho diện tích dương (`+600`) hoặc âm, làm sai `box_iou` và để lọt mẫu lỗi qua cổng lọc nhãn.
  - `B3` (`starter/sim_adapt.py` — `channel_mean_std`): tính trung bình và độ lệch chuẩn toàn cục trên cả ma trận rồi nhân bản ra tất cả các kênh thay vì tính theo `axis=0`, làm mất thống kê riêng từng kênh, sai `mean_l2_gap` và làm hỏng bước chuẩn hoá trong `apply_targeted_dr`.
  - `B4` (`starter/mixing.py` — `expected_calibration_error`): lấy trung bình cộng đều qua các khoảng không rỗng thay vì nhân trọng số `n_b / N`, khiến các khoảng ít mẫu làm nhiễu nặng chỉ số ECE (ví dụ ra `0.55` thay vì `0.23`), đánh giá sai độ tin cậy xác suất mô hình.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): Cả 5 dự đoán đều khớp đúng hướng với số đo thực nghiệm trên gói dữ liệu `2A202604023`: (1) chia theo khung đẩy `night_rain` recall từ 68.33 % lên ảo 100.0 % (`optimism_gap = +0.3167`) do 100 % khung val trùng cảnh với train; (2) trộn bừa `α = 0.30` chưa lọc kéo `night_rain` recall tụt còn 60.00 % (kém cả `v1`) và `day_clear_f1` sập từ 97.49 % xuống 80.59 %; (3) oversample ×15 có 852 lượt danh nghĩa nhưng `ESS` chỉ còn 215.27 (và recall đêm mưa 91.67 % vẫn kém `det-v2` 95.00 %); (4) `targeted_dr` (95.00 %) vượt xa `wide_dr` (83.33 %) và `raw_sim` (66.67 %); (5) ở `α = 85 %`, `day_clear_recall` tụt còn 84.44 % và `day_clear_f1` tụt còn 83.06 %, cảnh báo rõ hiện tượng quên nhóm cũ. (Chi tiết nhỏ: thực tế ở `α = 0.20`, `day_clear_f1` giảm nhẹ 3.31 điểm % vẫn nằm trong ngưỡng cho phép 4.0 %, trong khi `night_rain` F1 sau hiệu chuẩn ngưỡng 0.60 vọt lên 97.44 %.)
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Thực hiện kiểm thử vòng kín (closed-loop) theo chuỗi khung hình liên tiếp trên robot giao hàng với trọng số `candidate_v2.json` (`threshold = 0.60`), đánh giá tính ổn định theo thời gian (temporal consistency), kiểm soát tỷ lệ báo động giả ban ngày (`FPR <= 5 %`) và độ tin cậy xác suất (`ECE <= 0.06`) khi chuyển sang các điều kiện thời tiết/cảnh mới trước khi vượt cổng phát hành.
