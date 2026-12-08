#!/usr/bin/env python3
"""Bonus · evaluate extra adapters on the SAME dev task IDs as step 3, without touching the step-3 results.

    python steps/5_bonus_eval.py --adapter adapters/sweep-r4 --name r4
    python steps/5_bonus_eval.py --table          # rebuild results/bonus/summary.md from what is there

Per adapter: tool · zero (the trained contract, same as "adapted" in step 3) and sql · few (regression).
Writes results/bonus/<name>-tool-zero.json, results/bonus/<name>-sql-few.json and results/bonus/summary.md.
The step-3 reference rows (base few, adapted r16 lr2e-4) are read from results/*.json, not re-run.
"""
import argparse
import json

from _common import ROOT, banner

from labkit import data, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--adapter")
ap.add_argument("--name")
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--table", action="store_true", help="only rebuild the summary table")
a = ap.parse_args()

OUT = ROOT / "results" / "bonus"
OUT.mkdir(parents=True, exist_ok=True)

if not a.table:
    from labkit.generate import HFBackend
    dev = [t for t in data.load_tasks() if t["split"] == "dev"]
    be = HFBackend(adapter=str(ROOT / a.adapter))
    for c, mode in (("tool", "zero"), ("sql", "few")):
        banner(f"{a.name} · {c} · {mode}")
        r = evaluate.run(be, [t for t in dev if t["contract"] == c], c, mode=mode, k=a.k,
                         temperature=a.temperature, batch_size=a.batch, label="live")
        r.update(name=f"{a.name}-{c}-{mode}", adapter=a.adapter, adapter_origin="student", evaluation="live")
        meta = ROOT / a.adapter / "train_meta.json"
        if meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            r["train"] = {k: m["config"][k] for k in ("r", "alpha", "lr", "target_modules", "contracts")} | {
                "trainable_params": m["trainable_params"], "wall_s": m["wall_s"],
                "final_loss": m["loss_log"][-1]["loss"] if m["loss_log"] else None}
        (OUT / f"{r['name']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")

# summary table: one row per adapter, step-3 reference first
rows = []
ref = json.loads((ROOT / "results" / "adapted-tool-zero.json").read_text(encoding="utf-8"))
ref_sql = json.loads((ROOT / "results" / "adapted-sql-few.json").read_text(encoding="utf-8"))
m0 = json.loads((ROOT / "adapters" / "n21-lora" / "train_meta.json").read_text(encoding="utf-8")) \
    if (ROOT / "adapters" / "n21-lora" / "train_meta.json").exists() else None
rows.append(("n21-lora (bước 3)", m0["config"] if m0 else {"r": 16, "alpha": 32, "lr": 2e-4, "target_modules": "all-linear"},
             m0["trainable_params"] if m0 else 10092544, m0["loss_log"][-1]["loss"] if m0 else None, ref, ref_sql))
for p in sorted(OUT.glob("*-tool-zero.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    s = OUT / p.name.replace("-tool-zero", "-sql-few")
    rs = json.loads(s.read_text(encoding="utf-8")) if s.exists() else None
    t = r.get("train", {})
    rows.append((r["name"].removesuffix("-tool-zero"), t, t.get("trainable_params"), t.get("final_loss"), r, rs))

lines = ["| adapter | r | α | lr | target | params | loss cuối | tool pass^1 | tool pass^k | tok/solved | sql pass^k |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for name, cfg, n, loss, r, rs in rows:
    tgt = cfg.get("target_modules", "?")
    tgt = tgt if isinstance(tgt, str) else ",".join(tgt)
    sql = f"{rs['pass_k']:.2f}" if rs else "—"
    lines.append(f"| {name} | {cfg.get('r')} | {cfg.get('alpha')} | {cfg.get('lr')} | {tgt} | "
                 f"{n:,} | {loss} | {r['pass1']:.2f} | {r['pass_k']:.2f} | {r['tokens_per_solved'] or '—'} | {sql} |")
cmp_ = json.loads((ROOT / "results" / "compare.json").read_text(encoding="utf-8"))
md = ("# Bonus · các adapter thêm trên cùng dev task IDs (60 tool + 60 sql, k = 3, live)\n\n"
      f"Base {cmp_['best_base_prompt']}-shot (baseline bước 3): tool pass^k {cmp_['pass_k']['base_best']:.2f} · "
      f"sql pass^k {cmp_['regression']['base']:.2f}.\n\n" + "\n".join(lines) + "\n")
(OUT / "summary.md").write_text(md, encoding="utf-8")
print(md)
