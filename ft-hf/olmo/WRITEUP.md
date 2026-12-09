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

Six of thirty layers use full attention. The vLLM patch supports FP8 KV caching; the committed results do not establish peak workstation VRAM at full context.

The original `allenai/olmicro-2.7b-base` is configured for 65,536 positions. The matched evaluation stays within that limit; the extended-context results are reported separately.

Using **White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`)** end-to-end on single-GPU Modal B200 runs, we built a complete 5-stage post-training pipeline — **1M Smooth-NoPE Extension → RPO2 → Online Multi-Turn GRPO → Curated Mid-SFT2 → Long2Short + Code Calibration & Online 5-Pillar Verifiable RLVR** — plus a production **vLLM 0.33.0** serving patch and custom `<think>` reasoning parser.

---

## 2. Method

### 2.1 Smooth NoPE Temperature Scaling & 1M Progressive Extension in Halo
To extend Olmicro's 6 NoPE full-attention layers from `65,536` to `1,048,576` tokens without degrading short-context distributions, we baked smooth Llama-4-style query temperature scaling (`attn_temperature_tuning=True`, `floor_scale=65536.0`, `attn_scale=0.15`) directly into `OlmicroConfig` and `OlmicroForCausalLM` (`ft-hf/olmo/model/`). A fail-closed pre-training parity gate enforces `pos <= 64k max_diff == 0.000000` before every run.

Training ran inside Halo's `DistributedSFTTrainer` + `ParallelismConfig` (`ft-hf/olmo/trainers/train_olmicro_1m_halo.py`) with varlen `cu_seqlens` packing, Flash Linear Attention (`fla` `chunk_gated_delta_rule`), chunked MLP/GDN memory reduction, and progressive context curricula (`32k → 64k → 128k → 256k` NIAH + long-doc + tool replay), reaching **`15/15 (100.0%)` exact retrieval from `65k` to `999,700` tokens**.

### 2.2 Preference Optimization (RPO2) & Multi-Turn Anti-Repetition GRPO
To cure multi-turn repetition when user requirements change mid-conversation, we ran:
1. **Halo Varlen-Packed BF16 RPO2** (`train_olmicro_rpo_halo.py`): DPO/SimPO margin + chosen NLL anchor on multi-turn tool & requirement-switch pairs.
2. **Halo Online Multi-Turn GRPO** (`train_olmicro_grpo_halo.py`, `multiturn_grpo_env.py`): Single-prefill `OlmicroDynamicCache.reorder_cache` zero-padding `G=8` rollouts scored by deterministic anti-repetition (4-gram Jaccard vs Turn 1), entity-switch, format-rewrite, and post-tool synthesis verifiers, with Dr. GRPO advantages, PPO clipping, `k3` KL regularization, and interleaved NIAH/RPO anchors.

### 2.3 Curated Mid-SFT2 → Long2Short Calibration → Online 5-Pillar Verifiable RLVR
Benchmarking `grpo1` across 8 public & agentic suites exposed two high-leverage gaps: graduate STEM/math reasoning and function-calling / irrelevance detection (`BFCL v3`). Under a strict ~$20 GPU compute target:
1. **Mid-SFT2:** Curated math, STEM, instruction-following and tool-use data, plus NIAH replay anchors. Its data builder recorded zero drops for the counted prefix-screen paths.
2. **Halo Long2Short + Code Calibration (`build_long2short_data.py`):** 25 Halo opt steps (`8.35M` attended tokens: concise-think Nemotron stem/math `<= 4,500` chars + `tulu-3-math` + `tulu-3-code` + `tulu-3-IF` + `APIGen-MT-5k` + `262k` NIAH replay) recalibrated `<think>` length and restored Python coding.
3. **Halo Online 5-Pillar Verifiable RLVR (`train_olmicro_rlvr_halo.py`, `rlvr_4pillar_env.py`):** 45 steps (`G=8`, dynamic zero-variance retry, `beta_kl=0.03`) across 100% programmatic verifiers: `math` (`math_verify`), `stem_mc` (`\boxed{A..D}`), all 24 `allenai/RLVR-IFeval` constraints, `tool_mt` (single/parallel AST + abstention + clarification), and `zorai_mt`, with smooth Long2Short conciseness rewards (`-0.90` unclosed `<think>`, `-0.50` 4-gram loop penalty). The checkpoint-selection subset scored 9/15 at step 45.

### 2.4 Patched vLLM 0.33.0 Serving & `olmicro_think` Reasoning Parser Fix
We implemented `OlmicroForCausalLM` in vLLM 0.33.0 (`serving/vllm_olmicro.py`) and built a strict `<think>...</think>` reasoning parser plugin (`serving/vllm_olmicro_reasoning.py`). During evaluation we diagnosed and fixed a subtle vLLM special-token bug: because `<think>` (`100278`) and `</think>` (`100279`) are special tokens in Olmicro's tokenizer, vLLM's default `skip_special_tokens=True` stripped them before non-streaming `extract_reasoning()` ran. Overriding `adjust_request()` to set `skip_special_tokens = False` + `spaces_between_special_tokens = False` with explicit EOS cleanup preserves the delimiters for non-streaming reasoning separation.

---

## 3. Results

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

## 4. How to Reproduce

See [`ft-hf/olmo/README.md`](README.md) for the exact step-by-step commands covering:
1. CPU dataset builders (`modal/modal_halo_sft2_rlvr.py --mode data` and `--mode l2s-data`).
2. Halo B200 training inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`--mode sft2`, `--mode l2s-rlvr`).
3. 1× H100 verification (`--mode eval-1m` and `modal/modal_olmicro_benchmarks.py`).
4. Local 1,048,576-context serving with FP8 KV caching via patched vLLM 0.33.0.

---

## 5. Platforms Used

- **White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` & `:hopper-1.3.0`):** Core post-training framework for all 5 training stages (`DistributedSFTTrainer`, `ParallelismConfig`, `halo.models.segment_markers`, Blackwell FlashAttention/FLA kernels, BF16 fused AdamW).
- **Modal (`modal.com`):** All serverless GPU and CPU compute — 1× NVIDIA B200 containers for Halo 1M extension, RPO2, Multi-Turn GRPO, Mid-SFT2 (`34 min`), Long2Short + Code Calibration (`20.5 min`), and Online 5-Pillar RLVR (`44.8 min`); 8–16 core CPU workers (`$0` GPU) for dataset curation and packing; 1× NVIDIA H100 containers for 1M NIAH (`8 min`) and full 8-benchmark verification (`28.3 min`). Total compute for the final SFT2 + Long2Short + RLVR + full verification cycle was `~$12.7` on the clean pipeline (`~$21.4` including earlier diagnostic/aborted runs).
- **OpenRouter (`openrouter.ai`):** External LLM-as-a-Judge API used solely during Zorai Gate 1 / Gate 2 agentic rubric evaluation (never used during verifiable RLVR training, which is 100% programmatic).
- **Local workstation:** The repo includes the serving patch and parser, but no full-context workstation run log.

---

## 6. Third-Party Materials (`builds_on`)

- **Base Model:** `allenai/olmicro-2.7b-base` (Allen Institute for AI)
- **Framework & Kernels:** White Circle Halo 1.3.0, Flash Linear Attention (`fla-org/flash-linear-attention`), vLLM 0.33.0
- **Smooth NoPE Scaling Inspiration:** Llama 4 attention temperature tuning (`attn_temperature_tuning`)
- **Public Training Datasets:** `nvidia/Nemotron-Post-Training-Dataset-v1` (stem, math, tool), `Salesforce/APIGen-MT-5k`, `allenai/tulu-3-sft-personas-instruction-following`, `allenai/tulu-3-sft-personas-math`, `allenai/tulu-3-sft-personas-code`, `allenai/RLVR-IFeval`, `allenai/Dolci-Think-RL-7B`
- **Public Evaluation Suites:** `google/IFEval` (`lm-eval`), `HuggingFaceH4/MATH-500` (`math_verify`), `fingertap/GPQA-Diamond`, `TIGER-Lab/MMLU-Pro`, `openai/openai_humaneval`, Berkeley Function Calling Leaderboard (`bfcl-eval==2026.3.23`)

---

## 7. Limitations

- **BFCL Multi-Turn:** 2.84% → 4.34% on the matched reruns.
- **Historical MATH-500 trade-off:** Mid-SFT2 scored 55.60% with 202 empty responses; final scored 50.40% with none.
- **GPQA:** 22.05% → 26.26% on the matched reruns.
- **Single-GPU Scope:** All Halo runs were measured on 1× B200 (`DP=1`); multi-node FSDP2/CP scaling was not tested in this submission.
