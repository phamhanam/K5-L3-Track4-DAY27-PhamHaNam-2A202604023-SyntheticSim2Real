# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Gemini.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Giải thích cơ sở toán học của IoU, Kish ESS, Targeted Domain Randomization và ECE; hỗ trợ phát hiện 4 lỗi cài sẵn (`B1`–`B4`), gợi ý vector hoá bằng NumPy cho các hàm trong `starter/` và thiết kế chiến lược phòng thủ cho `build_v2_recipe`.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): Tôi đã tự chạy đầy đủ bộ kiểm tra tự động và đối chiếu số liệu thực tế trên gói dữ liệu `2A202604023` qua `python run.py check CP0`..`CP5`, `python run.py all` và `python evaluate.py` (đạt 70.0/70.0 điểm công khai và 100 % trên cả P1/P2 ở `open_challenge_release`). Tôi cũng tự kiểm tra lại từng công thức với kết quả trong `results/cp1_audit.json`..`cp5_mixing.json` và `candidate_v2.json` (ví dụ xác minh `optimism_gap = 1.000 - 0.683333 = +0.316667`, `ESS = 215.27`, và kiểm tra `build_v2_recipe` không làm tụt `day_clear_f1` quá ngưỡng 0.025 và giữ `ECE = 0.0351 < 0.06` trước khi điền báo cáo).