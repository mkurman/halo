# `ft-hf/olmo` — Olmicro-2.7B-Zorai-1M Post-Trained with White Circle Halo

White Circle Halo `ft-hf` post-training of [`allenai/olmicro-2.7b-base`](https://huggingface.co/allenai/olmicro-2.7b-base), with a configured context window of 1,048,576 tokens.

All post-training runs executed strictly inside **White Circle Halo** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) using `DistributedSFTTrainer`, `ParallelismConfig`, `halo.models.segment_markers`, and custom varlen packing on 1× NVIDIA B200 (Modal).

- **Competition Track:** `ft-hf` (HuggingFace Post-Training Track)
- **Partner Tracks:** `modal`, `openrouter`, `white-circle`
- **Base Model:** `allenai/olmicro-2.7b-base`
- **Fine-Tuned Checkpoint:** [mkurman/olmicro-2.7b-zorai-1m](https://huggingface.co/mkurman/olmicro-2.7b-zorai-1m) (`@main` `04db5b5ba3` · `@1m_halo_rlvr1` `008412aab6`)
- **Live Interactive Writeup (Public HF Space):** [huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo](https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo) (source: [space/index.html](space/index.html) · Markdown: [WRITEUP.md](WRITEUP.md))
- **HuggingFace Model Card (Apache 2.0):** [MODEL_CARD.md](MODEL_CARD.md)
- **Competition Manifest & 1-Page Summary:** [competition/submission.yaml](../../competition/submission.yaml) · [competition/SUBMISSION.md](../../competition/SUBMISSION.md)

---

## Headline Achievements (From Base Model to Final `rlvr1/best`)

**Context extension: 65,536 → 1,048,576 configured tokens (16×).**

Three fresh paired H100 runs of `grpo1/best` and `rlvr1/best` used identical vLLM 0.33.0 serving settings (BF16, FP8 KV, `olmicro_think`, 1,048,576-token limit) with paired server seeds 2026–2028. The original 64k base is not the 1M comparator. See the [six run summaries, individual scores, and aggregate](results/matched_repeats/aggregate.json).

| Benchmark | `grpo1` | `rlvr1/best` | Δ points |
|---|---:|---:|---:|
| RULER-4Task-1M | 77.08% | 98.61% | +21.53 |
| 1M NIAH | 100.00% | 100.00% | +0.00 |
| BFCL v3 CSV Non-Live AST | 49.99% | 61.36% | +11.37 |
| BFCL v3 CSV Live | 41.55% | 58.80% | +17.25 |
| BFCL v3 CSV Irrelevance Detection | 35.18% | 54.80% | +19.62 |
| BFCL v3 CSV Multi-Turn | 2.84% | 4.34% | +1.50 |
| BFCL v3 wrapper macro | 32.65% | 42.41% | +9.76 |
| BFCL v3 CSV Overall | 13.52% | 18.79% | +5.27 |
| IFEval prompt strict | 41.59% | 46.21% | +4.63 |
| IFEval instruction strict | 52.76% | 56.67% | +3.91 |
| IFEval prompt loose | 43.13% | 48.74% | +5.61 |
| IFEval instruction loose | 54.12% | 59.19% | +5.07 |
| GPQA Diamond | 22.05% | 26.26% | +4.21 |
| MATH-500 | 44.80% | 51.20% | +6.40 |
| MMLU-Pro | 32.50% | 32.93% | +0.43 |

The 48-case RULER grid was repeated in fresh servers: `grpo1` scored **37/48 in all three**, and `rlvr1/best` scored **47/48, 47/48, 48/48**. NIAH was **15/15 in every run** for both models, through **999,700** prompt tokens. Runs repeat the same test cases; they do not represent 144 unique RULER questions.

The [original-base check](results/matched_retrieval_h100.json) was 27/27 → 27/27 within the base context limit. [Historical progression](results/base_vs_final_progression.json) retains the Mid-SFT2, HumanEval, and Zorai measurements, including regressions.

## Step-by-Step Pipeline & Directory Map

Every stage below links directly to its exact code, data builder, Halo trainer, Modal runner, and verified output JSON.

### Step 0 — Architecture & Smooth NoPE 1M Support (`model/` + `serving/`)
- [model/configuration_olmicro.py](model/configuration_olmicro.py): Extends `OlmicroConfig` with baked smooth NoPE attention temperature scaling (`attn_temperature_tuning=True`, `floor_scale=65536.0`, `attn_scale=0.15`, `max_position_embeddings=1048576`) so the scaling factor is 1 through the 64k floor and changes above it. The preflight checks a low-position sample and positions near 256k. Above the floor, it can sharpen attention entropy.
- [model/modeling_olmicro.py](model/modeling_olmicro.py): 24× Gated DeltaNet (`fla` `chunk_gated_delta_rule`) + 6× NoPE full-attention layers with varlen `cu_seqlens`, chunked MLP/GDN memory reduction, and exact `OlmicroDynamicCache.reorder_cache` for zero-padding batched GRPO rollouts.
- [serving/vllm_olmicro.py](serving/vllm_olmicro.py): Custom **vLLM 0.33.0** `OlmicroForCausalLM` integration supporting hybrid Mamba/GDN + NoPE attention, `FP8` KV cache, and `1,048,576` context with FP8 KV caching.
- [serving/vllm_olmicro_reasoning.py](serving/vllm_olmicro_reasoning.py): Custom `olmicro_think` reasoning parser plugin for vLLM overriding `adjust_request()` (`skip_special_tokens=False`, `spaces_between_special_tokens=False`) so special `<think>`/`</think>` tokens (`100278`/`100279`) are preserved on both streaming and non-streaming OpenAI API calls without breaking plain replies or `hermes` tool calls.
- [serving/verify_olmicro_hf_and_vllm.py](serving/verify_olmicro_hf_and_vllm.py): HF ↔ vLLM parity verifier.

### Step 1 — Progressive 1M Context Extension in Halo (`64k → 256k → 512k → 1M`)
- **Corpus Builder:** [data/build_olmicro_1m_v2_corpus.py](data/build_olmicro_1m_v2_corpus.py) — builds varlen-packed `32k/64k/128k/256k` NIAH + long-doc + tool-use replay curriculum.
- **Halo Trainer:** [trainers/train_olmicro_1m_halo.py](trainers/train_olmicro_1m_halo.py) — Halo `DistributedSFTTrainer` + `ParallelismConfig()` + chunked CE loss with exact per-chunk accuracy and fail-closed `NoPE <= 64k` parity check.
- **Base Helper:** [trainers/train_olmicro_sft.py](trainers/train_olmicro_sft.py) — registers `olmicro_varlen_bf16` Flash varlen attention.
- **Modal Runner:** [modal/modal_halo_olmicro_1m.py](modal/modal_halo_olmicro_1m.py)
- **Verified Results:** `15/15 (100.0%)` `65k → 1,000,000` NIAH; Zorai Gate 1 `0.6000` / Gate 2 `0.4133` ([zorai_suite_1m_halo_summary.json](results/zorai_suite_1m_halo_summary.json)).

### Step 2 — Halo Preference Optimization (RPO2)
- **Dataset Builder:** [data/build_rpo2_dataset.py](data/build_rpo2_dataset.py) — constructs preference pairs (Zorai Gate 1+2 + multi-turn requirement-change + long-context switch pairs).
- **Halo Trainer:** [trainers/train_olmicro_rpo_halo.py](trainers/train_olmicro_rpo_halo.py) + [trainers/dpo_local.py](trainers/dpo_local.py) — varlen-packed BF16 RPO2 (DPO/SimPO margin + chosen NLL anchor) inside Halo `DistributedSFTTrainer`.
- **Modal Runner:** [modal/modal_halo_rpo_grpo.py](modal/modal_halo_rpo_grpo.py) (`--mode rpo2`).

### Step 3 — Halo Online Multi-Turn Anti-Repetition GRPO (`grpo1`)
- **Deterministic Environment:** [environments/multiturn_grpo_env.py](environments/multiturn_grpo_env.py) — tamper-proof verifier scoring requirement switches, 4-gram Jaccard anti-repetition vs Turn 1, entity-switch search, strict format rewrites, post-tool synthesis, and long-context entity switching.
- **Halo Trainer:** [trainers/train_olmicro_grpo_halo.py](trainers/train_olmicro_grpo_halo.py) — single-prefill `OlmicroDynamicCache.reorder_cache` `G=8` rollouts + Dr. GRPO + PPO-clip + `k3` KL vs frozen ref + NIAH/RPO anchors.
- **Modal Runner:** [modal/modal_halo_rpo_grpo.py](modal/modal_halo_rpo_grpo.py) (`--mode grpo`).
- **Recorded `grpo1` results:** [RULER 27/48](results/benchmarks_grpo1_summary.json), [NIAH 15/15](results/eval_1m_niah_grpo1.json), and [BFCL/IFEval raw JSON](results/historical/) (earlier snapshot; superseded by the paired runs above).

### Step 4 — Halo Mid-SFT2 (STEM + Math + IF + Multi-Turn Stateful Tool-Use)
- **Dataset Builder:** [data/build_sft2_rlvr_data.py](data/build_sft2_rlvr_data.py) — builds `1,295 × 32k` varlen blocks (`39.75M` tokens: `Nemotron-v1` math/stem/tool + `Salesforce/APIGen-MT-5k` + `allenai/tulu-3-sft-personas-instruction-following` + synthetic tool-abstention) + `24 × 262k` NIAH replay anchors + `1,306` train / `80` eval RLVR prompts, screened for exact normalized prefixes from four datasets (zero recorded drops). Stats: [sft2_rlvr_data_stats.json](results/sft2_rlvr_data_stats.json).
- **Halo Trainer:** [trainers/train_olmicro_sft2_halo.py](trainers/train_olmicro_sft2_halo.py) — `75` opt steps (`grad_accum=8`, `lr=2e-5` cosine, `22.58M` attended tokens + Zorai RPO2 + `262k` NIAH replay; `loss 1.052 → 0.662`, `acc 79.8%`).
- **Mid-SFT2 results:** See the [benchmark summary](results/benchmarks_sft2_summary.json) for accuracy and empty responses.

### Step 5 — Halo Long2Short + Code Calibration → Online 5-Pillar Verifiable RLVR (`rlvr1/best`)
- **Long2Short + Code Data Builder:** [data/build_long2short_data.py](data/build_long2short_data.py) — `362 × 32k` blocks (`11.32M` concise tokens: concise-think `Nemotron-v1` stem/math `<= 4,500` chars + `tulu-3-sft-personas-math` + `tulu-3-sft-personas-code` + `tulu-3-IF` + `APIGen-MT-5k`, **`0` recorded prefix drops**). Stats: [long2short_data_stats.json](results/long2short_data_stats.json).
- **5-Pillar Verifiable Environment:** [environments/rlvr_4pillar_env.py](environments/rlvr_4pillar_env.py) — 100% programmatic verifiers across `math` (`math_verify`), `stem_mc` (strict `\boxed{A..D}`), all 24 `allenai/RLVR-IFeval` constraints, `tool_mt` (single/parallel AST + irrelevance abstention + clarification), and `zorai_mt`, plus smooth Long2Short conciseness reward shaping (`-0.90` unclosed `<think>`, `-0.50` 4-gram loop penalty).
- **Halo Trainer:** [trainers/train_olmicro_rlvr_halo.py](trainers/train_olmicro_rlvr_halo.py) — 2-phase single-container Halo B200 run: 25-step Long2Short + Code calibration (`loss=0.6653`, `acc=84.54%`) immediately followed by 45-step Online 5-Pillar Dr. GRPO (`G=8`, dynamic zero-variance retry, `beta_kl=0.03`, NIAH/Zorai anchors).
- **Modal Runner:** [modal/modal_halo_sft2_rlvr.py](modal/modal_halo_sft2_rlvr.py) (`--mode l2s-data`, `--mode l2s-rlvr`, `--mode eval-1m`).
- **Checkpoint-selection validation:** The summary records 7/15 at step 0 and 9/15 at step 45; prompt IDs were not recorded. The separate 10/30 result is not a matched baseline.

### Step 6 — Comprehensive Verification (`eval/` + `results/`)
- **1M NIAH (`65k → 1,000,000`):** [eval/eval_olmicro_1m_hf.py](eval/eval_olmicro_1m_hf.py) + [eval/eval_olmicro_1m_niah.py](eval/eval_olmicro_1m_niah.py) → **`15/15 (100.0%)`** ([eval_1m_niah_rlvr1.json](results/eval_1m_niah_rlvr1.json)).
- **Public + RULER-1M Suite:** [eval/run_public_benchmarks.py](eval/run_public_benchmarks.py) (IFEval, HumanEval, GPQA Diamond, MATH-500, MMLU-Pro 1k, RULER-4Task-1M at `64k/256k/524k/960k`).
- **BFCL v3 (17 categories, 4,441 cases):** [eval/run_bfcl_v3.py](eval/run_bfcl_v3.py) (`underscore_to_dot=True` exact OpenAI FC scoring).
- **Modal 1× H100 Orchestrator:** [modal/modal_olmicro_benchmarks.py](modal/modal_olmicro_benchmarks.py) → [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json).

---

The 1M corpus builder includes the two recovered local helper scripts; their exact historical revisions are not verifiable. The original prepared corpus is on Modal volume `neuroblast-v41-sft` at `/vol/data/corpus_olmicro_1m_v2` (set `MODAL_OLMO_VOLUME=neuroblast-v41-sft`), with the [original corpus manifest](results/original_1m_corpus_manifest.json). This does not establish a public, clean-checkout training reproduction. The [recovered historical training log](results/original_1m_train_log.jsonl) records completion of the 22-step 1,048,576-token stage and a maximum 153.2 GiB allocated. It predates the packing fix. Full-context serving on a 24 GB card remains unverified here.

## Matched original-base evaluation

The [H100 result](results/matched_retrieval_h100.json) records **27/27 → 27/27** on identical raw prompts and token IDs, using three seeds, nominal 4k/16k/60k lengths, and three insertion depths. The grid is saturated; it shows preservation within the base context limit. It does not replace the historical 1M RULER pair. In the public Halo Hopper image, run:

```bash
python -u ft-hf/olmo/eval/eval_matched_retrieval.py --out /tmp/olmicro-matched-retrieval.json
```

The [B200 regression](results/packed_gdn_b200_test.json) checks adjacent-document forward and backward isolation on the FLA path and the NoPE preflight. It is not a full training run.

## Quick Reproduction

Run the matched 1M and public suites on the two archived Modal checkpoints with a fresh campaign tag:

```bash
MODAL_OLMO_VOLUME=neuroblast-v41-sft MODAL_GPU=H100 modal run --detach \
  ft-hf/olmo/modal/modal_olmicro_benchmarks.py::matched_repeats \
  --campaign olmicro-repeat-2 --out-dir /tmp/olmicro-repeats
```

The full BFCL and other raw outputs are retained under `/vol/runs/<campaign>_<stage>_r<repeat>/benchmarks/`; selected raw score files, server logs, and summaries are in [matched_repeats](results/matched_repeats/).

> **No secrets are stored in this repository.** Export `HF_TOKEN` (for gated downloads or Hub uploads) and `OPENROUTER_API_KEY` (only if running LLM-judged Zorai Gate 1/2) in your environment before running.

### 1. Run Halo Training (inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1× B200 via Modal)
```bash
# Stage 4: Build Mid-SFT2 + 5-Pillar RLVR datasets (CPU, $0 GPU)
modal run ft-hf/olmo/modal/modal_halo_sft2_rlvr.py --mode data
modal run ft-hf/olmo/modal/modal_halo_sft2_rlvr.py --mode l2s-data

# Stage 4–5: Halo Mid-SFT2 -> Long2Short + Code Calibration -> Online 5-Pillar RLVR
MODAL_GPU=B200 modal run --detach ft-hf/olmo/modal/modal_halo_sft2_rlvr.py --mode sft2
MODAL_GPU=B200 modal run --detach ft-hf/olmo/modal/modal_halo_sft2_rlvr.py --mode l2s-rlvr --rlvr-steps 45 --rlvr-lr 2e-6

# Stage 6: Verify 15/15 1M NIAH + Full Public & BFCL v3 Scorecard on 1x H100
MODAL_GPU=H100 modal run ft-hf/olmo/modal/modal_halo_sft2_rlvr.py --mode eval-1m
MODAL_GPU=H100 modal run --detach ft-hf/olmo/modal/modal_olmicro_benchmarks.py \
  --model-path /vol/runs/olmicro_27b_1m_halo_rlvr1/best \
  --tag olmicro_27b_1m_halo_rlvr1 \
  --suites ifeval,humaneval,gpqa,math500,mmlu_pro,bfcl,ruler_1m --no-skip
```

### 2. Local Serving Recipe (Patched vLLM 0.33.0)
```bash
# Copy serving/vllm_olmicro.py into vllm/model_executor/models/ and register OlmicroForCausalLM
CHECKPOINT=mkurman/olmicro-2.7b-zorai-1m
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$CHECKPOINT" \
  --served-model-name olmicro \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --max-model-len 1048576 --gpu-memory-utilization 0.84 \
  --trust-remote-code --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser-plugin ft-hf/olmo/serving/vllm_olmicro_reasoning.py \
  --reasoning-parser olmicro_think
```

In a second terminal, score the running endpoint:

```bash
python -u ft-hf/olmo/eval/run_public_benchmarks.py --base-url http://127.0.0.1:8000/v1 --model olmicro --tasks ruler_1m --out-dir /tmp/olmicro-ruler
```

Use a distinct output directory for each checkpoint and repeat. The original 64k model is not a matched baseline for the full grid; report unsupported lengths separately.

---

## Halo Competition Compliance Checklist

- [x] **Track:** `ft-hf` (`allenai/olmicro-2.7b-base`) with final manifest & 1-page summary in [competition/submission.yaml](../../competition/submission.yaml) and [competition/SUBMISSION.md](../../competition/SUBMISSION.md).
- **Contamination screening:** The builders compare exact normalized prefixes from four datasets. Zero recorded drops does not establish no overlap.
- [x] **Zero Secrets & Small Footprint:** All secret paths removed (pure env vars), no weights or large dumps committed (`< 1 MB` total).
- [x] **Partner Disclosure:** Full "Platforms used" breakdown (`Modal`, `OpenRouter`, `White Circle Halo`) documented in [WRITEUP.md](WRITEUP.md) and live on [HF Space](https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo).
- [x] **Public Artifacts & Final Review Ready:** Public checkpoint [mkurman/olmicro-2.7b-zorai-1m](https://huggingface.co/mkurman/olmicro-2.7b-zorai-1m) (`@main` `04db5b5ba3`, Apache 2.0), public HF Space [mkurman/olmicro-2.7b-zorai-1m-halo](https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo), X post (`https://x.com/mkurman88/status/2129842026523078919`), and `final_review: true` all set on branch `work`.
