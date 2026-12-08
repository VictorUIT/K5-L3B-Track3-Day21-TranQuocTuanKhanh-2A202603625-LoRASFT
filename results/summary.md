# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.12 | 0.08 | 1.00 | 947 | 14416 | live |
| base-tool-few | tool | few | 0.29 | 0.27 | 1.00 | 1917 | 13739 | live |
| base-sql-few | sql | few | 0.28 | 0.18 | 0.70 | 471 | 1781 | live |
| adapted-tool-zero | tool | zero | 1.00 | 1.00 | 1.00 | 1056 | 3396 | live |
| adapted-sql-few | sql | few | 0.44 | 0.42 | 1.00 | 471 | 1165 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.2667,
  "adapted": 1.0
 },
 "tokens_per_solved": {
  "base_best": 13739,
  "adapted": 3396
 },
 "regression": {
  "contract": "sql",
  "base": 0.1833,
  "adapted": 0.4167,
  "delta": 0.2334
 }
}
```
