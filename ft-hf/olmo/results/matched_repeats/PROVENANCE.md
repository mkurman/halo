# Matched H100 reruns

Modal app `ap-kR8OMn7KkDizklfVnXsk6s`, volume `neuroblast-v41-sft`, campaign `halo_matched_20261208`. `calls.json` maps tags to function calls. Fresh containers served `grpo1/best` and `rlvr1/best` with identical settings within each seed pair. The summary files record the full server arguments. Each run repeated the same cases; repetitions are not new test items.

The per-run directories contain the original JSON reports and losslessly compressed server logs. Full BFCL generation and scoring files are in each corresponding Modal path `/runs/<tag>/benchmarks/bfcl_work/`. IFEval prompt keys and instruction IDs, RULER targets, NIAH targets and prompt token counts, and GPQA, MATH-500 and MMLU-Pro case identifiers and gold values match across all six runs. BFCL category sets and total counts match. `aggregate.json` gives the three-run means and sample standard deviations; the historical single runs are not pooled with them.

From the repository root, recompute the aggregate with:

```bash
python ft-hf/olmo/eval/aggregate_matched_repeats.py --run-dir ft-hf/olmo/results/matched_repeats --campaign halo_matched_20261208 --out /tmp/olmicro-repeat-aggregate.json
```
