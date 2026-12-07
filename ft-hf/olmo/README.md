# `ft-hf/olmo` — Olmicro-2.7B-Zorai-1M Post-Trained with White Circle Halo

End-to-end **White Circle Halo Competition (`ft-hf`)** post-training project transforming the raw 2.7B hybrid base model **`allenai/olmicro-2.7b-base`** (24 Gated DeltaNet linear-attention layers + 6 NoPE full-attention layers, 64k base context) into **`Olmicro-2.7B-Zorai-1M`**: a **1,048,576-token** native hybrid reasoning & agentic tool-use model capable of running full 1M context on a single 24 GB RTX 3090 Ti via patched vLLM (`FP8` KV cache).

All post-training runs executed strictly inside **White Circle Halo** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) using `DistributedSFTTrainer`, `ParallelismConfig`, `halo.models.segment_markers`, and custom zero-leakage varlen packing on 1× NVIDIA B200 (Modal).

- **Competition Track:** `ft-hf` (HuggingFace Post-Training Track)
- **Partner Tracks:** `modal`, `openrouter`, `white-circle`
- **Base Model:** `allenai/olmicro-2.7b-base`
- **Fine-Tuned Checkpoint:** [mkurman/olmicro-2.7b-zorai-1m](https://huggingface.co/mkurman/olmicro-2.7b-zorai-1m) (`@main` `04db5b5ba3` · `@1m_halo_rlvr1` `008412aab6`)
- **Live Interactive Writeup (Public HF Space):** [huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo](https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo) (source: [space/index.html](space/index.html) · Markdown: [WRITEUP.md](WRITEUP.md))
- **HuggingFace Model Card (Apache 2.0):** [MODEL_CARD.md](MODEL_CARD.md)
- **Competition Manifest & 1-Page Summary:** [competition/submission.yaml](../../competition/submission.yaml) · [competition/SUBMISSION.md](../../competition/SUBMISSION.md)

---

## Headline Achievements (From Base Model to Final `rlvr1/best`)

| Capability / Benchmark | `allenai/olmicro-2.7b-base` / Early Baseline | `grpo1` (After 1M + RPO2 + GRPO1) | **`rlvr1/best` (Final)** | Artifact |
|---|---:|---:|---:|---|
| **Context Window (`max_position_embeddings`)** | `65,536` | `1,048,576` | **`1,048,576`** (16×) | [configuration_olmicro.py](model/configuration_olmicro.py) |
| **1M NIAH (`65k → 999,700` tok, 3 depths)** | Fails >64k (NoPE collapse) | `15/15 (100.0%)` | **`15/15 (100.0%)`** | [eval_1m_niah_rlvr1.json](results/eval_1m_niah_rlvr1.json) |
| **RULER-4Task-1M (`64k → 960k`, 48 cases)** | — | `81.25%` (`39/48`) | **`97.92%` (`47/48`, `100%` @ `960k`)** | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **Zorai Agentic Gate 1 (mean / peak)** | `0.5821` / `0.6887` (SFT1) | `0.7163` / `0.7688` | **`0.7608` / `0.8000`** (`0` unk tools) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **Zorai Agentic Gate 2 (mean / peak)** | `0.3023` / `0.3040` (SFT1) | `0.4607` / `0.4710` | **`0.5640` / `0.5910`** (`+26.2 pts` vs SFT1) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **BFCL v3 Non-Live AST** (all categories) | — | `48.94%` | **`62.00%`** (`+13.06 pts`; `Py Simple 87.0%`, `Mult 83.0%`) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **BFCL v3 Live AST** | — | `39.97%` | **`58.62%`** (`+18.65 pts`; `Rel 93.75%`, `Par 75.0%`) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **BFCL v3 Irrelevance Detection** | — | `36.30%` | **`54.27%`** (`+17.97 pts`) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **BFCL v3 Multi-Turn Stateful** | — | `2.75%` | **`4.50%`** (`+1.75 pts`; `Base 7.5%`, `Long Ctx 5.5%`) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **BFCL v3 3-Pillar Macro Mean** | — | `30.55%` | **`42.94%`** (`+12.39 pts`, P95 latency `3.17s`) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **GPQA Diamond (198 graduate STEM Qs)** | — | `19.70%` think / `22.73%` no-think | **`27.27%`** (`54/198`, `+7.57 pts`, `0` empty) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **IFEval (prompt / inst strict)** | — | `42.70%` / `53.84%` | **`44.92%` / `55.40%`** (`47.32%` / `58.03%` loose, `0` empty) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **MATH-500 (`math_verify`)** | — | `49.40%` (`86` cap-hits) | **`50.40%`** (`252/500`, `0` empty) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **HumanEval (Pass@1)** | — | `49.39%` (`28.66%` at Mid-SFT2) | **`47.56%`** (`+18.9 pts` recovery in `7.8s`) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **MMLU-Pro (1,000 stratified)** | — | `32.60%` (`152` cap-hits) | **`32.10%`** (`0` empty vs `407` at Mid-SFT2) | [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json) |
| **Held-Out 5-Pillar RLVR Eval** | — | `33.3%` (Mid-SFT2, `36.7%` unclosed) | **`60.0%`** (`0%` unclosed, `0` loops, `stem_mc 100%`) | [halo_l2s_rlvr_summary.json](results/halo_l2s_rlvr_summary.json) |

Full structured progression: [results/base_vs_final_progression.json](results/base_vs_final_progression.json).

---

## Step-by-Step Pipeline & Directory Map

Every stage below links directly to its exact code, data builder, Halo trainer, Modal runner, and verified output JSON.

### Step 0 — Architecture & Smooth NoPE 1M Support (`model/` + `serving/`)
- [model/configuration_olmicro.py](model/configuration_olmicro.py): Extends `OlmicroConfig` with baked smooth NoPE attention temperature scaling (`attn_temperature_tuning=True`, `floor_scale=65536.0`, `attn_scale=0.15`, `max_position_embeddings=1048576`) so positions `<= 64k` remain bit-identical (`max_diff=0.000000`) while positions `> 64k → 1M` smoothly sharpen attention entropy.
- [model/modeling_olmicro.py](model/modeling_olmicro.py): 24× Gated DeltaNet (`fla` `chunk_gated_delta_rule`) + 6× NoPE full-attention layers with zero-leakage varlen `cu_seqlens`, chunked MLP/GDN memory reduction, and exact `OlmicroDynamicCache.reorder_cache` for zero-padding batched GRPO rollouts.
- [serving/vllm_olmicro.py](serving/vllm_olmicro.py): Custom **vLLM 0.33.0** `OlmicroForCausalLM` integration supporting hybrid Mamba/GDN + NoPE attention, `FP8` KV cache, and `1,048,576` context on 1× RTX 3090 Ti (24 GB).
- [serving/vllm_olmicro_reasoning.py](serving/vllm_olmicro_reasoning.py): Custom `olmicro_think` reasoning parser plugin for vLLM overriding `adjust_request()` (`skip_special_tokens=False`, `spaces_between_special_tokens=False`) so special `<think>`/`</think>` tokens (`100278`/`100279`) are preserved on both streaming and non-streaming OpenAI API calls without breaking plain replies or `hermes` tool calls.
- [serving/verify_olmicro_hf_and_vllm.py](serving/verify_olmicro_hf_and_vllm.py): HF ↔ vLLM parity verifier.

### Step 1 — Progressive 1M Context Extension in Halo (`64k → 256k → 512k → 1M`)
- **Corpus Builder:** [data/build_olmicro_1m_v2_corpus.py](data/build_olmicro_1m_v2_corpus.py) — builds zero-leakage varlen-packed `32k/64k/128k/256k` NIAH + long-doc + tool-use replay curriculum.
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
- **Verified Results:** `15/15` 1M NIAH ([eval_1m_niah_grpo1.json](results/eval_1m_niah_grpo1.json)), RULER-1M `81.25%`, Zorai Gate 1 `0.7163` / Gate 2 `0.4607`, BFCL Non-Live `48.94%` ([benchmarks_grpo1_summary.json](results/benchmarks_grpo1_summary.json)).

### Step 4 — Halo Mid-SFT2 (STEM + Math + IF + Multi-Turn Stateful Tool-Use)
- **Dataset Builder:** [data/build_sft2_rlvr_data.py](data/build_sft2_rlvr_data.py) — builds `1,295 × 32k` zero-leakage varlen blocks (`39.75M` tokens: `Nemotron-v1` math/stem/tool + `Salesforce/APIGen-MT-5k` + `allenai/tulu-3-sft-personas-instruction-following` + synthetic tool-abstention) + `24 × 262k` NIAH replay anchors + `1,306` train / `80` eval RLVR prompts, filtered against **1,399 protected benchmark prefixes** (`google/IFEval`, `MATH-500`, `GPQA-Diamond`, `HumanEval`; **`0` leaked**). Stats: [sft2_rlvr_data_stats.json](results/sft2_rlvr_data_stats.json).
- **Halo Trainer:** [trainers/train_olmicro_sft2_halo.py](trainers/train_olmicro_sft2_halo.py) — `75` opt steps (`grad_accum=8`, `lr=2e-5` cosine, `22.58M` attended tokens + Zorai RPO2 + `262k` NIAH replay; `loss 1.052 → 0.662`, `acc 79.8%`).
- **Diagnostic Finding ([benchmarks_sft2_summary.json](results/benchmarks_sft2_summary.json)):** Mid-SFT2 immediately lifted **BFCL Non-Live `48.94% → 62.98%`**, **Live `39.97% → 56.99%`**, **Irrelevance `36.30% → 67.30%`**, **IFEval `42.70% → 45.66%`**, and **MATH-500 `49.40% → 55.60%`**, while revealing that Nemotron-v1's long traces caused over-thinking (`141/198` GPQA and `407/1000` MMLU-Pro hitting the token cap mid-`<think>`, despite `43.9%` GPQA and `52.3%` MMLU-Pro accuracy on closed-think outputs) and dropped HumanEval due to missing code rows.

### Step 5 — Halo Long2Short + Code Calibration → Online 5-Pillar Verifiable RLVR (`rlvr1/best`)
- **Long2Short + Code Data Builder:** [data/build_long2short_data.py](data/build_long2short_data.py) — `362 × 32k` blocks (`11.32M` concise tokens: concise-think `Nemotron-v1` stem/math `<= 4,500` chars + `tulu-3-sft-personas-math` + `tulu-3-sft-personas-code` + `tulu-3-IF` + `APIGen-MT-5k`, **`0` leaked**). Stats: [long2short_data_stats.json](results/long2short_data_stats.json).
- **5-Pillar Verifiable Environment:** [environments/rlvr_4pillar_env.py](environments/rlvr_4pillar_env.py) — 100% programmatic verifiers across `math` (`math_verify`), `stem_mc` (strict `\boxed{A..D}`), all 24 `allenai/RLVR-IFeval` constraints, `tool_mt` (single/parallel AST + irrelevance abstention + clarification), and `zorai_mt`, plus smooth Long2Short conciseness reward shaping (`-0.90` unclosed `<think>`, `-0.50` 4-gram loop penalty).
- **Halo Trainer:** [trainers/train_olmicro_rlvr_halo.py](trainers/train_olmicro_rlvr_halo.py) — 2-phase single-container Halo B200 run: 25-step Long2Short + Code calibration (`loss=0.6653`, `acc=84.54%`) immediately followed by 45-step Online 5-Pillar Dr. GRPO (`G=8`, dynamic zero-variance retry, `beta_kl=0.03`, NIAH/Zorai anchors).
- **Modal Runner:** [modal/modal_halo_sft2_rlvr.py](modal/modal_halo_sft2_rlvr.py) (`--mode l2s-data`, `--mode l2s-rlvr`, `--mode eval-1m`).
- **Verified Progression ([halo_l2s_rlvr_summary.json](results/halo_l2s_rlvr_summary.json)):** Held-out RLVR pass rate `33.3% → 46.7% → 60.0%`, unclosed `<think>` `36.7% → 0.0%`, `stem_mc 0% → 100%`, `tool_mt 33.3% → 66.7%`, `zorai_mt 100%`.

### Step 6 — Comprehensive Verification (`eval/` + `results/`)
- **1M NIAH (`65k → 1,000,000`):** [eval/eval_olmicro_1m_hf.py](eval/eval_olmicro_1m_hf.py) + [eval/eval_olmicro_1m_niah.py](eval/eval_olmicro_1m_niah.py) → **`15/15 (100.0%)`** ([eval_1m_niah_rlvr1.json](results/eval_1m_niah_rlvr1.json)).
- **Public + RULER-1M Suite:** [eval/run_public_benchmarks.py](eval/run_public_benchmarks.py) (IFEval, HumanEval, GPQA Diamond, MATH-500, MMLU-Pro 1k, RULER-4Task-1M at `64k/256k/524k/960k`).
- **BFCL v3 (17 categories, 4,441 cases):** [eval/run_bfcl_v3.py](eval/run_bfcl_v3.py) (`underscore_to_dot=True` exact OpenAI FC scoring).
- **Modal 1× H100 Orchestrator:** [modal/modal_olmicro_benchmarks.py](modal/modal_olmicro_benchmarks.py) → [benchmarks_rlvr1_summary.json](results/benchmarks_rlvr1_summary.json).

---

## Quick Reproduction

> **No secrets are stored in this repository.** Export `HF_TOKEN` (for gated downloads or Hub uploads) and `OPENROUTER_API_KEY` (only if running LLM-judged Zorai Gate 1/2) in your environment before running.

### 1. Run Halo Training (inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1× B200 via Modal)
```bash
# Stage 4: Build zero-leakage Mid-SFT2 + 5-Pillar RLVR datasets (CPU, $0 GPU)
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

### 2. Serve Full 1,048,576 Context Locally (1× 24 GB GPU with Patched vLLM 0.33.0)
```bash
# Copy serving/vllm_olmicro.py into vllm/model_executor/models/ and register OlmicroForCausalLM
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve <path-to-checkpoint> \
  --served-model-name olmicro-2.7b-zorai-1m \
  --host 0.0.0.0 --port 8813 \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --max-model-len 1048576 --gpu-memory-utilization 0.84 \
  --trust-remote-code --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser-plugin ft-hf/olmo/serving/vllm_olmicro_reasoning.py \
  --reasoning-parser olmicro_think
```

---

## Halo Competition Compliance Checklist

- [x] **Track:** `ft-hf` (`allenai/olmicro-2.7b-base`) with final manifest & 1-page summary in [competition/submission.yaml](../../competition/submission.yaml) and [competition/SUBMISSION.md](../../competition/SUBMISSION.md).
- [x] **Strict Benchmark Isolation:** Automated 1,399-prefix blacklist (`google/IFEval`, `MATH-500`, `GPQA-Diamond`, `HumanEval`) enforced in both [build_sft2_rlvr_data.py](data/build_sft2_rlvr_data.py) and [build_long2short_data.py](data/build_long2short_data.py) (`0` leaked rows).
- [x] **Zero Secrets & Small Footprint:** All secret paths removed (pure env vars), no weights or large dumps committed (`< 1 MB` total).
- [x] **Partner Disclosure:** Full "Platforms used" breakdown (`Modal`, `OpenRouter`, `White Circle Halo`) documented in [WRITEUP.md](WRITEUP.md) and live on [HF Space](https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo).
- [x] **Public Artifacts & Final Review Ready:** Public checkpoint [mkurman/olmicro-2.7b-zorai-1m](https://huggingface.co/mkurman/olmicro-2.7b-zorai-1m) (`@main` `04db5b5ba3`, Apache 2.0), public HF Space [mkurman/olmicro-2.7b-zorai-1m-halo](https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo), X post (`https://x.com/mkurman88/status/2129842026523078919`), and `final_review: true` all set on branch `work`.
