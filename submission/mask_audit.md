# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở mode `decision`, chỉ 37/1194 token (3.1%) mang loss: đúng một khối `<tool_call>…</tool_call><|im_end|>` của quyết định cuối (gán xe XL-89). Toàn bộ phần còn lại bị loại khỏi loss: system prompt với luật và schema tool, câu của người dùng, các tool call ở lượt trước (ví dụ `find_vehicles`), các `<tool_response>`, và cả khối `<think>\n\n</think>` rỗng mà template chèn vào generation prompt. Tool result không được tính loss vì đó là dữ liệu do database trả về chứ không phải lời của model. Nếu train lên nó, model sẽ học cách tự bịa observation như số xe hay tải trọng, thay vì gọi tool rồi đọc kết quả thật. Ở mode `everything`, cả 1194 token đều mang loss, nên phần lớn gradient đi vào việc chép lại system prompt dài và dữ liệu tool, còn tín hiệu của quyết định (37 token) bị pha loãng khoảng 30 lần. Dòng kiểm tra cuối cho thấy nếu render cả trajectory thành một chuỗi thì chỉ 1/4 lượt có prompt lúc inference là prefix của text train, vì template Qwen3 chỉ chèn khối `<think>` rỗng vào lượt assistant cuối, trong khi lúc inference quyết định nào cũng được sinh sau generation prompt có khối đó. Đó là lý do mỗi quyết định được tách thành một dòng riêng.
