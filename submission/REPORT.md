# LAB 21 · Báo cáo (1 trang)

Nhóm: Trần Quốc Tuấn Khanh (cá nhân) · Máy: laptop GPU NVIDIA RTX A1000 4 GB (Windows 11), llama.cpp b12977 bản CPU cho bước 4 · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-TranQuocTuanKhanh-2A202603625-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: CHƯA UPLOAD (adapter ở `adapters/n21-lora`, GGUF ở `out/n21-*.gguf` trên máy; sẽ thêm link HF/Drive) · Công cụ AI đã dùng: Claude Code (Claude Opus 5.5): cài môi trường, chạy các bước, sửa lỗi bộ nhớ, soạn nháp nhận xét và báo cáo

## 1 · Mask audit
Chỉ quyết định cuối của mỗi dòng mang loss: một khối `<tool_call>…</tool_call><|im_end|>`, 37/1194 token (3.1%) ở row mẫu và 3.08% trên toàn bộ 1040 dòng train. System prompt, câu người dùng, tool call ở các lượt trước và mọi `<tool_response>` đều bị loại, vì tool result là lời của database. Train lên nó là dạy model tự bịa observation. Mode `everything` sẽ đặt loss lên cả 1194 token và pha loãng tín hiệu của quyết định.

## 2 · Train
Config: r=16, α=32, all-linear (dropout 0.05), lr 2e-4 cosine, warmup 10, 1 epoch, effective batch 8 (batch 1 × accum 8), max_length 1536, seed 21 · rows: 1040 (1058 trajectory → 782 qua verdict → 727 sau khử trùng → 1040 quyết định; tách theo `task_id`, script assert không có task dev nào trong train) · 10,092,544 tham số train (1.67%) · thời gian: 25.3 phút.
Loss giảm từ 0.68 (step 5) xuống khoảng 0.002–0.003 ở cuối, nghĩa là model chép rất tốt 37 token quyết định trên dữ liệu train. Con số đó không nói gì về việc tool call có làm đúng state database trên task chưa thấy, nên chỉ kết luận ở bước 3.
Hai thay đổi để chạy được trên GPU 4 GB, cả hai đều không đổi phép toán. (1) Đặt `USE_HUB_KERNELS=NO`: transformers 5.26 tự nạp kernel liger từ Hub, kernel này cần `triton`, mà Windows không có. (2) Thêm cờ `--slim-logits`: chỉ chiếu các vị trí có label lên vocab 152k thay vì toàn bộ chuỗi. Đã đo loss khớp loss gốc của HF (chênh 6e-7), và bộ nhớ đỉnh trên dòng dài nhất giảm từ 3.95 GB xuống 1.94 GB.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

60 task dev tool + 60 task dev SQL, cùng task IDs, temperature 0.7, tất cả run có nhãn `live`.

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.27 | 13739 |
| adapted | zero | 1.00 | 3396 |
| regression: contract còn lại | base → adapted | 0.18 → 0.42 | |

(base zero: pass^k 0.08, 14416 token/solved; base few thắng nên là baseline.)

Kết luận: trên contract A (tool-call), adapter zero-shot thắng prompt mạnh nhất của base (few-shot) rất xa: pass^k 0.27 → 1.00, và tốn ít hơn khoảng 4 lần token cho mỗi lượt giải được (prompt ngắn hơn một nửa vì không cần ví dụ, và gần như không có lượt hỏng). Không thấy regression trên SQL. Con số SQL tăng từ 0.18 lên 0.42, nhưng phần lớn là do format chứ không phải do SQL đúng hơn. Base few-shot có 54/180 lượt bị chấm hỏng vì trả SQL trần không bọc trong khối ```` ```sql ````, còn adapter 0/180. Nếu chỉ tính các câu đúng format thì độ đúng gần như ngang nhau: base 51/126 = 0.40, adapted 79/180 = 0.44. Đổi lại: adapter chỉ được đo trên đúng 6 family task đã train (xem §5).

## 4 · Export
Dev slice: 30 task tool đầu tiên, k = 3, prompt zero, `llama-server --jinja` (CPU), có gửi `enable_thinking=false`.

| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 1.00 |
| n21-f16.gguf | 1198.2 | 1.00 |
| n21-Q8_0.gguf | 639.4 | 1.00 |
| n21-Q4_K_M.gguf | 396.7 | 0.93 |

f16 và Q8_0 giữ nguyên điểm. Q4_K_M mất 2/90 lượt (lỗi "số xe bị đổi trạng thái = 0, cần 1"), nên pass^k còn 0.93 (pass^1 0.98). Chat template có nằm trong GGUF (4168 ký tự), và hai file f16/Q8_0 cho điểm y hệt bản HF, nên template trong file khớp với template lúc train.

## 5 · Điều chúng tôi chưa chắc
- Dev là held-out theo `task_id` (0/120 câu user trùng train), nhưng cùng 6 family template với train (reassign_notify, lookup, cancel, ticket, reassign, notify). pass^k 1.00 là điểm trên cùng phân phối, chưa phải bằng chứng tổng quát hoá sang yêu cầu kiểu khác.
- Chỉ một seed train, một lần đánh giá, k = 3. 60 task dev nghĩa là mỗi task chiếm khoảng 1.7 điểm phần trăm.
- Regression SQL bị format chi phối. Phép đo hiện tại không tách được "adapter làm SQL tốt hơn" khỏi "adapter bọc code đúng chỗ hơn". Hai số 0.40/0.44 ở trên là tôi tính thêm từ `trials`, không phải số chính thức của `compare.json`.
- Bước 4 chỉ chạy 30/60 task và chạy trên CPU. Khác biệt 0.93 của Q4_K_M chỉ dựa trên 2 lượt hỏng, có thể là nhiễu do sampling.
- Đã sửa `labkit/train.py` (cờ `--slim-logits`, mặc định tắt) và chạy với `USE_HUB_KERNELS=NO`. Hai thay đổi này giữ nguyên loss nhưng khiến môi trường khác Colab T4 mà lab được thiết kế.
