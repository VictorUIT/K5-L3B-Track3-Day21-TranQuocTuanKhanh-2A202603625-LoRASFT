# Bonus · các adapter thêm trên cùng dev task IDs (60 tool + 60 sql, k = 3, live)

Base few-shot (baseline bước 3): tool pass^k 0.27 · sql pass^k 0.18.

| adapter | r | α | lr | target | params | loss cuối | tool pass^1 | tool pass^k | tok/solved | sql pass^k |
|---|---|---|---|---|---|---|---|---|---|---|
| n21-lora (bước 3) | 16 | 32 | 0.0002 | all-linear | 10,092,544 | 0.0033 | 1.00 | 1.00 | 3396 | 0.42 |
| qv-r70 | 70 | 32 | 0.0002 | q_proj,v_proj | 10,035,200 | 0.0058 | 0.92 | 0.87 | 3637 | 0.13 |
| sweep-lr5e-4 | 16 | 32 | 0.0005 | all-linear | 10,092,544 | 0.003 | 0.97 | 0.95 | 3474 | 0.28 |
| sweep-lr5e-5 | 16 | 32 | 5e-05 | all-linear | 10,092,544 | 0.0047 | 0.96 | 0.93 | 3511 | 0.07 |
| sweep-r4 | 4 | 32 | 0.0002 | all-linear | 2,523,136 | 0.0046 | 0.98 | 0.97 | 3453 | 0.40 |
| sweep-r64 | 64 | 32 | 0.0002 | all-linear | 40,370,176 | 0.0051 | 0.99 | 0.97 | 3419 | 0.42 |
