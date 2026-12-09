# Historical BFCL v3 / IFEval evidence (`grpo1` -> `rlvr1/best`)

These six files are byte-for-byte copies of the per-benchmark JSON written by
`ft-hf/olmo/modal/modal_olmicro_benchmarks.py` (`run_full_benchmark_suite`). They were
recovered from the Modal volume `neuroblast-v41-sft`, where the runner writes under
`/vol/runs/<tag>/benchmarks/`:

- `grpo1_ifeval.json`, `grpo1_bfcl_v3.json`, `grpo1_ruler_1m.json`:
  `/vol/runs/olmicro_27b_1m_halo_grpo1/benchmarks/{ifeval,bfcl_v3,ruler_1m}.json`
- `rlvr1_ifeval.json`, `rlvr1_bfcl_v3.json`, `rlvr1_ruler_1m.json`:
  `/vol/runs/olmicro_27b_1m_halo_rlvr1/benchmarks/{ifeval,bfcl_v3,ruler_1m}.json`

`grpo1` is the intermediate `olmicro_27b_1m_halo_grpo1/best` checkpoint; `rlvr1` is the final
`olmicro_27b_1m_halo_rlvr1/best` checkpoint (published on branch `1m_halo_rlvr1`). Neither is
the original `allenai/olmicro-2.7b-base`, so these are intermediate-to-final comparisons, not
matched original-base measurements.

## Serving-setting caveat

The two checkpoints were not served with identical settings.

- `grpo1`: the surviving `vllm_server.log` records `reasoning_parser=qwen3`,
  `max_model_len=65536`, `kv_cache_dtype=fp8`.
- `rlvr1/best`: `reasoning_parser=olmicro_think`, `max_model_len=1048576`,
  `kv_cache_dtype=fp8`.

The runner opens `benchmarks/vllm_server.log` with mode `"w"` on every suite invocation, so a
later serve overwrites the previous log. The surviving `grpo1` log therefore describes the last
`grpo1` serve, not necessarily the invocation that produced every JSON above. Treat all six
files as historical, non-matched measurements under the recorded settings.

## Recorded scores

- IFEval (google/IFEval, 541 prompts): `grpo1` prompt strict `42.88`, instruction strict
  `53.48` -> final `44.92` / `55.40`.
- BFCL v3 CSV: `grpo1` Non-Live AST `48.94`, Live AST `39.97`, Irrelevance `36.30`,
  Multi-Turn Stateful `2.75` -> final `62.00`, `58.62`, `54.27`, `4.50`.
- BFCL v3 wrapper three-group macro: `grpo1` `32.01` -> final `42.94`.
- RULER-4Task-1M (`64k -> 960k`, 48 cases): `grpo1` `56.25` (`27/48`) -> final `97.92`
  (`47/48`).

The committed `benchmarks_grpo1_summary.json` is an aggregate snapshot and omits
them; the per-benchmark files in this directory are the evidence for the restored `grpo1`
values. The files were copied without edits.
