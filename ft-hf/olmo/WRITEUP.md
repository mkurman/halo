# Olmicro-2.7B-Zorai-1M: Extending a 2.7B Hybrid Gated-DeltaNet + NoPE Model to 1,048,576 Context & Agentic RLVR with White Circle Halo

**Team lead:** @mkurman  
**Track:** `ft-hf` (Post-Training, HuggingFace Track)  
**Partner Tracks:** `modal`, `openrouter`, `white-circle`  
**Base Model:** [`allenai/olmicro-2.7b-base`](https://huggingface.co/allenai/olmicro-2.7b-base)  
**Fine-Tuned Checkpoint:** [`mkurman/olmicro-2.7b-zorai-1m`](https://huggingface.co/mkurman/olmicro-2.7b-zorai-1m) (`@main` `04db5b5ba3`)  
**Live Interactive Writeup (HF Space):** [`mkurman/olmicro-2.7b-zorai-1m-halo`](https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo)  
**Code Path:** `ft-hf/olmo/`

---

## 1. What We Did and Why

Small open-weight models (`2B–4B`) typically face a painful trade-off: standard Transformer KV caches blow up VRAM past 64k–128k tokens, while popular Qwen-family fine-tunes crowd the same architecture. **`allenai/olmicro-2.7b-base`** offers a uniquely compelling hybrid architecture — **24 Gated DeltaNet (`linear_attention`) layers + only 6 NoPE (`full_attention`) layers** — meaning its KV cache is **5× smaller** than a dense Transformer and can serve a **full 1,048,576-token context on a single 24 GB RTX 3090 Ti** using FP8 KV caching.

Out of the box, however, `allenai/olmicro-2.7b-base` is a 64k base model with no chat/tool alignment, collapses on retrieval past 64k due to NoPE attention entropy flattening, repeats stale answers across multi-turn requirement changes, and lags on graduate STEM reasoning and function calling.

Using **White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`)** end-to-end on single-GPU Modal B200 runs, we built a complete 5-stage post-training pipeline — **1M Smooth-NoPE Extension → RPO2 → Online Multi-Turn GRPO → Curated Mid-SFT2 → Long2Short + Code Calibration & Online 5-Pillar Verifiable RLVR** — plus a production **vLLM 0.33.0** serving patch and custom `<think>` reasoning parser.

---

## 2. Method

### 2.1 Smooth NoPE Temperature Scaling & 1M Progressive Extension in Halo
To extend Olmicro's 6 NoPE full-attention layers from `65,536` to `1,048,576` tokens without degrading short-context distributions, we baked smooth Llama-4-style query temperature scaling (`attn_temperature_tuning=True`, `floor_scale=65536.0`, `attn_scale=0.15`) directly into `OlmicroConfig` and `OlmicroForCausalLM` (`ft-hf/olmo/model/`). A fail-closed pre-training parity gate enforces `pos <= 64k max_diff == 0.000000` before every run.

Training ran inside Halo's `DistributedSFTTrainer` + `ParallelismConfig` (`ft-hf/olmo/trainers/train_olmicro_1m_halo.py`) with zero-leakage varlen `cu_seqlens` packing, Flash Linear Attention (`fla` `chunk_gated_delta_rule`), chunked MLP/GDN memory reduction, and progressive context curricula (`32k → 64k → 128k → 256k` NIAH + long-doc + tool replay), reaching **`15/15 (100.0%)` exact retrieval from `65k` to `999,700` tokens** (`33 GB` VRAM on H100).

### 2.2 Preference Optimization (RPO2) & Multi-Turn Anti-Repetition GRPO
To cure multi-turn repetition when user requirements change mid-conversation, we ran:
1. **Halo Varlen-Packed BF16 RPO2** (`train_olmicro_rpo_halo.py`): DPO/SimPO margin + chosen NLL anchor on multi-turn tool & requirement-switch pairs.
2. **Halo Online Multi-Turn GRPO** (`train_olmicro_grpo_halo.py`, `multiturn_grpo_env.py`): Single-prefill `OlmicroDynamicCache.reorder_cache` zero-padding `G=8` rollouts scored by deterministic anti-repetition (4-gram Jaccard vs Turn 1), entity-switch, format-rewrite, and post-tool synthesis verifiers, with Dr. GRPO advantages, PPO clipping, `k3` KL regularization, and interleaved NIAH/RPO anchors.

### 2.3 Curated Mid-SFT2 → Long2Short Calibration → Online 5-Pillar Verifiable RLVR
Benchmarking `grpo1` across 8 public & agentic suites exposed two high-leverage gaps: graduate STEM/math reasoning and function-calling / irrelevance detection (`BFCL v3`). Under a strict ~$20 GPU compute target:
1. **Zero-Leakage Mid-SFT2 (`train_olmicro_sft2_halo.py`):** Built `1,295 × 32k` packed blocks (`39.75M` tokens from `Nemotron-v1` math/stem/tool, `Salesforce/APIGen-MT-5k`, `allenai/tulu-3-IF`, synthetic tool abstention, Zorai RPO2 replay, and `24 × 262k` NIAH anchors), filtered against **1,399 protected benchmark prefixes** (`google/IFEval`, `MATH-500`, `GPQA-Diamond`, `HumanEval`; `0` leaked). Mid-SFT2 lifted BFCL Non-Live by `+14.0 pts`, Live by `+17.0 pts`, Irrelevance by `+31.0 pts`, and MATH-500 by `+6.2 pts`, **but** diagnostics revealed Nemotron-v1's verbose CoTs caused over-thinking (`141/198` GPQA and `407/1000` MMLU-Pro truncated mid-`<think>`, despite `43.9%` GPQA and `52.3%` MMLU-Pro on closed-think completions).
2. **Halo Long2Short + Code Calibration (`build_long2short_data.py`):** 25 Halo opt steps (`8.35M` attended tokens: concise-think Nemotron stem/math `<= 4,500` chars + `tulu-3-math` + `tulu-3-code` + `tulu-3-IF` + `APIGen-MT-5k` + `262k` NIAH replay) recalibrated `<think>` length and restored Python coding.
3. **Halo Online 5-Pillar Verifiable RLVR (`train_olmicro_rlvr_halo.py`, `rlvr_4pillar_env.py`):** 45 steps (`G=8`, dynamic zero-variance retry, `beta_kl=0.03`) across 100% programmatic verifiers: `math` (`math_verify`), `stem_mc` (`\boxed{A..D}`), all 24 `allenai/RLVR-IFeval` constraints, `tool_mt` (single/parallel AST + abstention + clarification), and `zorai_mt`, with smooth Long2Short conciseness rewards (`-0.90` unclosed `<think>`, `-0.50` 4-gram loop penalty). Held-out RLVR pass rate climbed **`33.3% → 60.0%`**, unclosed `<think>` dropped **`36.7% → 0.0%`**, and `stem_mc` jumped **`0% → 100%`**.

### 2.4 Patched vLLM 0.33.0 Serving & `olmicro_think` Reasoning Parser Fix
We implemented `OlmicroForCausalLM` in vLLM 0.33.0 (`serving/vllm_olmicro.py`) and built a strict `<think>...</think>` reasoning parser plugin (`serving/vllm_olmicro_reasoning.py`). During evaluation we diagnosed and fixed a subtle vLLM special-token bug: because `<think>` (`100278`) and `</think>` (`100279`) are special tokens in Olmicro's tokenizer, vLLM's default `skip_special_tokens=True` stripped them before non-streaming `extract_reasoning()` ran. Overriding `adjust_request()` to set `skip_special_tokens = False` + `spaces_between_special_tokens = False` with explicit EOS cleanup fixed non-streaming reasoning separation cleanly (+18.7 pts immediate recovery on IFEval strict).

---

## 3. Results

All final evaluations ran on 1× NVIDIA H100 (`vLLM 0.33.0`, BF16 weights, FP8 KV cache, `1,048,576` max context, `olmicro_think` parser, `bfcl-eval==2026.3.23` with `underscore_to_dot=True`, `lm-eval==0.4.13`, `math-verify==0.9.0`).

| Benchmark | `grpo1` (Pre-Mid-SFT2/RLVR) | `sft2/final` (Mid-SFT2) | **`rlvr1/best` (Final)** | Delta (`grpo1 → rlvr1`) |
|---|---:|---:|---:|---:|
| **1M NIAH (`65k → 999,700` tok)** | `15/15 (100.0%)` | — | **`15/15 (100.0%)`** | `0.0%` (preserved) |
| **RULER-4Task-1M (`64k → 960k`)** | `81.25%` (`39/48`) | — | **`97.92%` (`47/48`)** | **`+16.67%`** (`100%` @ `960k`) |
| **Zorai Gate 1 (mean / peak)** | `0.7163` / `0.7688` | — | **`0.7608` / `0.8000`** | **`+4.45%`** (`0` unk tools) |
| **Zorai Gate 2 (mean / peak)** | `0.4607` / `0.4710` | — | **`0.5640` / `0.5910`** | **`+10.33%`** (`0` unk tools) |
| **BFCL v3 Non-Live AST** | `48.94%` | `62.98%` | **`62.00%`** | **`+13.06%`** (`Py Simple 87.0%`) |
| **BFCL v3 Live AST** | `39.97%` | `56.99%` | **`58.62%`** | **`+18.65%`** (`Rel 93.75%`) |
| **BFCL v3 Irrelevance** | `36.30%` | `67.30%` | **`54.27%`** | **`+17.97%`** |
| **BFCL v3 Multi-Turn Stateful** | `2.75%` | `3.75%` | **`4.50%`** | **`+1.75%`** (`Base 7.50%`) |
| **BFCL v3 3-Pillar Macro** | `30.55%` | `41.24%` | **`42.94%`** | **`+12.39%`** (P95 `3.17s`) |
| **GPQA Diamond (198 Qs)** | `19.70%` / `22.73%` | `12.63%` (`141` cap) | **`27.27%`** (`0` empty) | **`+7.57%` / `+4.54%`** |
| **IFEval (prompt / inst strict)** | `42.70%` / `53.84%` | `45.66%` / `56.59%` | **`44.92%` / `55.40%`** | **`+2.22%` / `+1.56%`** |
| **MATH-500 (`math_verify`)** | `49.40%` (`86` cap) | `55.60%` (`202` cap) | **`50.40%`** (`0` empty) | **`+1.00%`** (`4×` faster) |
| **HumanEval (Pass@1)** | `49.39%` | `28.66%` | **`47.56%`** (`7.8s`) | `-1.83%` (`+18.9%` vs `sft2`) |
| **MMLU-Pro (1k stratified)** | `32.60%` (`152` cap) | `31.00%` (`407` cap) | **`32.10%`** (`0` empty) | `-0.50%` (`0` cap-hits) |

---

## 4. How to Reproduce

See [`ft-hf/olmo/README.md`](README.md) for the exact step-by-step commands covering:
1. CPU zero-leakage dataset builders (`modal/modal_halo_sft2_rlvr.py --mode data` and `--mode l2s-data`).
2. Halo B200 training inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`--mode sft2`, `--mode l2s-rlvr`).
3. 1× H100 verification (`--mode eval-1m` and `modal/modal_olmicro_benchmarks.py`).
4. Local 1,048,576-context serving on a single 24 GB RTX 3090 Ti via patched vLLM 0.33.0.

---

## 5. Platforms Used

- **White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` & `:hopper-1.3.0`):** Core post-training framework for all 5 training stages (`DistributedSFTTrainer`, `ParallelismConfig`, `halo.models.segment_markers`, Blackwell FlashAttention/FLA kernels, BF16 fused AdamW).
- **Modal (`modal.com`):** All serverless GPU and CPU compute — 1× NVIDIA B200 containers for Halo 1M extension, RPO2, Multi-Turn GRPO, Mid-SFT2 (`34 min`), Long2Short + Code Calibration (`20.5 min`), and Online 5-Pillar RLVR (`44.8 min`); 8–16 core CPU workers (`$0` GPU) for dataset curation and zero-leakage packing; 1× NVIDIA H100 containers for 1M NIAH (`8 min`) and full 8-benchmark verification (`28.3 min`). Total compute for the final SFT2 + Long2Short + RLVR + full verification cycle was `~$12.7` on the clean pipeline (`~$21.4` including earlier diagnostic/aborted runs).
- **OpenRouter (`openrouter.ai`):** External LLM-as-a-Judge API used solely during Zorai Gate 1 / Gate 2 agentic rubric evaluation (never used during verifiable RLVR training, which is 100% programmatic).
- **Local Workstation (RTX 3090 Ti 24 GB):** Patched vLLM 0.33.0 full 1,048,576-context serving, parity testing, and interactive verification.

---

## 6. Third-Party Materials (`builds_on`)

- **Base Model:** `allenai/olmicro-2.7b-base` (Allen Institute for AI)
- **Framework & Kernels:** White Circle Halo 1.3.0, Flash Linear Attention (`fla-org/flash-linear-attention`), vLLM 0.33.0
- **Smooth NoPE Scaling Inspiration:** Llama 4 attention temperature tuning (`attn_temperature_tuning`)
- **Public Training Datasets:** `nvidia/Nemotron-Post-Training-Dataset-v1` (stem, math, tool), `Salesforce/APIGen-MT-5k`, `allenai/tulu-3-sft-personas-instruction-following`, `allenai/tulu-3-sft-personas-math`, `allenai/tulu-3-sft-personas-code`, `allenai/RLVR-IFeval`, `allenai/Dolci-Think-RL-7B`
- **Public Evaluation Suites:** `google/IFEval` (`lm-eval`), `HuggingFaceH4/MATH-500` (`math_verify`), `fingertap/GPQA-Diamond`, `TIGER-Lab/MMLU-Pro`, `openai/openai_humaneval`, Berkeley Function Calling Leaderboard (`bfcl-eval==2026.3.23`)

---

## 7. Limitations

- **BFCL v3 Multi-Turn Stateful (`4.50%`):** While up `+64%` relative to `grpo1` (`2.75%`), multi-turn stateful OS/filesystem execution across 4–8 chained turns remains the hardest regime for a 2.7B model and would benefit from multi-turn executable environment RL (sandboxed filesystem/API rollouts inside Halo's async environmental GRPO).
- **Reasoning Depth vs Speed Trade-off on MATH-500:** Long2Short RLVR cut latency `4×` and eliminated all `202/500` cap-hits (`50.4%`, `0` empty), slightly below Mid-SFT2's `55.6%` when allowed 8k tokens; adaptive thinking-budget control (`enable_thinking` effort tiers) is a natural next step.
- **GPQA Diamond (`27.27%`):** Improved `+7.57 pts` over `grpo1` thinking mode, but graduate-level PhD STEM knowledge remains parameter-count bound at 2.7B without much larger verifiable STEM RLVR scale.
- **Single-GPU Scope:** All Halo runs were measured on 1× B200 (`DP=1`); multi-node FSDP2/CP scaling was not tested in this submission.
