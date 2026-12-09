---
license: apache-2.0
language:
- en
pipeline_tag: text-generation
library_name: transformers
base_model:
- allenai/olmicro-2.7b-base
base_model_relation: finetune
datasets:
- nvidia/Nemotron-SFT-Long-Context-Transduction-v1
- nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1
- nvidia/Nemotron-SFT-SWE-v3.5
- nvidia/Nemotron-SFT-Agentic-v4
- nvidia/Nemotron-SFT-Instruction-Following-Chat-v4
- nvidia/Nemotron-SFT-Science-v2
- nvidia/Nemotron-SFT-OpenCode-v1
- nvidia/Nemotron-Post-Training-Dataset-v1
- Salesforce/APIGen-MT-5k
- allenai/tulu-3-sft-personas-instruction-following
- allenai/tulu-3-sft-personas-math
- allenai/tulu-3-sft-personas-code
- allenai/RLVR-IFeval
- allenai/Dolci-Think-RL-7B
tags:
- white-circle-halo-competition
- halo
- ft-hf
- olmicro
- olmo
- gated-deltanet
- hybrid-attention
- long-context
- 1m-context
- rlvr
- grpo
- function-calling
- tool-use
- reasoning
- vllm
---

# Olmicro-2.7B-Zorai-1M

> **Built for the [White Circle Halo Competition](https://whitecircle.com/halo/competition) (`ft-hf` post-training track).**  
> All post-training stages were executed strictly inside **White Circle Halo** (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on single-GPU Modal NVIDIA B200 containers.

**Olmicro-2.7B-Zorai-1M** is a **2.69B-parameter hybrid Gated DeltaNet + NoPE** reasoning, tool-calling, and **1,048,576-token long-context** model post-trained from [`allenai/olmicro-2.7b-base`](https://huggingface.co/allenai/olmicro-2.7b-base).

Six of thirty layers use full attention. The vLLM patch supports FP8 KV caching; the committed results do not establish peak workstation VRAM at full context.

---

## Model Overview

| Property | Value |
|---|---|
| **Base Model** | [`allenai/olmicro-2.7b-base`](https://huggingface.co/allenai/olmicro-2.7b-base) (`65,536` base context) |
| **Architecture** | `OlmicroForCausalLM` — 30 layers (`24×` Gated DeltaNet + `6×` NoPE Full Attention), `hidden_size=1536`, `vocab_size=100352` |
| **Parameters** | `2.69B` (`BF16`, `568` safetensors) |
| **Context Window** | **`1,048,576` tokens** (`16×` base context) via baked smooth NoPE attention temperature tuning (`attn_temperature_tuning=True`, `floor_scale=65536.0`, `attn_scale=0.15`) |
| **Training Framework** | White Circle Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) |
| **License** | Apache 2.0 (`apache-2.0`) |

---

## Verified Benchmark Results

**Context extension: 65,536 → 1,048,576 configured tokens (16×).**

Three fresh paired H100 runs of `grpo1/best` and `rlvr1/best` used identical vLLM 0.33.0 serving settings (BF16, FP8 KV, `olmicro_think`, 1,048,576-token limit) with paired server seeds 2026–2028. The original 64k base is not the 1M comparator. See the [six run summaries, individual scores, and aggregate](https://github.com/mkurman/halo/blob/work/ft-hf/olmo/results/matched_repeats/aggregate.json).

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

The [original-base check](https://github.com/mkurman/halo/blob/work/ft-hf/olmo/results/matched_retrieval_h100.json) was 27/27 → 27/27 within the base context limit. [Historical progression](https://github.com/mkurman/halo/blob/work/ft-hf/olmo/results/base_vs_final_progression.json) retains the Mid-SFT2, HumanEval, and Zorai measurements, including regressions.

## Post-Training Pipeline (White Circle Halo 1.3.0)

1. **Stage 1 — Progressive 1M Smooth-NoPE Extension (`64k → 256k → 512k → 1M`):** Baked smooth Llama-4-style query temperature tuning (`floor_scale=65536.0`, `attn_scale=0.15`, preflight compares positions `0–127` with scaling on and off) and trained with Halo `DistributedSFTTrainer` + varlen `cu_seqlens` packing + Flash Linear Attention (`fla` `chunk_gated_delta_rule`).
2. **Stage 2 — Preference Optimization (Halo RPO2):** Varlen-packed BF16 DPO/SimPO + NLL anchor on multi-turn tool-use and requirement-switch pairs.
3. **Stage 3 — Online Multi-Turn Anti-Repetition GRPO (`grpo1`):** Zero-padding single-prefill `OlmicroDynamicCache.reorder_cache` `G=8` rollouts scored by deterministic anti-repetition (4-gram Jaccard), entity-switch, format-rewrite, and post-tool synthesis verifiers.
4. **Stage 4 — Curated Mid-SFT2:** `39.75M` tokens (`1,295 × 32k` blocks + `24 × 262k` NIAH anchors) from `Nemotron-v1`, `APIGen-MT-5k`, `tulu-3-IF`, and tool abstention, screened for exact normalized prefixes from four datasets (zero recorded drops).
5. **Stage 5 — Long2Short + Code Calibration → Online 5-Pillar Verifiable RLVR (`rlvr1/best`):** 25-step concise-think + Python code calibration (`11.32M` tokens, `0` recorded prefix drops) followed by 45-step Online 5-Pillar Dr. GRPO (`math_verify`, strict STEM-MC, all 24 `RLVR-IFeval` constraints, stateful/parallel tool AST + irrelevance abstention, and Zorai multi-turn switching) with smooth conciseness rewards (`-0.90` unclosed `<think>`, `-0.50` 4-gram loop penalty). The checkpoint-selection subset scored 9/15 at step 45.

---

## Usage

### 1. Transformers (Python)

> Requires `trust_remote_code=True` (bundled `configuration_olmicro.py` & `modeling_olmicro.py` carry smooth NoPE 1M temperature tuning) and `flash-linear-attention` for optimal speed.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "mkurman/olmicro-2.7b-zorai-1m"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

messages = [
    {"role": "user", "content": "Explain why hybrid Gated DeltaNet + NoPE models excel at 1M context."}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, temperature=0.6, top_p=0.95)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False))
```

### 2. Local Serving Recipe (Patched vLLM 0.33.0)

Using the vLLM model patch (`vllm_olmicro.py`) and custom `olmicro_think` reasoning parser plugin (`vllm_olmicro_reasoning.py`) from the `ft-hf/olmo/serving/` submission folder:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve mkurman/olmicro-2.7b-zorai-1m \
  --served-model-name olmicro-2.7b-zorai-1m \
  --host 0.0.0.0 --port 8813 \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --max-model-len 1048576 --gpu-memory-utilization 0.84 \
  --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser-plugin vllm_olmicro_reasoning.py \
  --reasoning-parser olmicro_think
```

---

## Limitations & Responsible Use

- **Scale:** At 2.69B parameters, graduate-level PhD recall (`GPQA Diamond 27.27%`) and deeply chained stateful multi-turn execution (`BFCL Multi-Turn 4.50%`) remain constrained compared to larger frontier models.
- **Hallucinations:** As with any compact LLM, outputs should be verified in safety-critical, medical, legal, or financial workflows.
- **Contamination screening:** The builders compare exact normalized prefixes from four datasets. Zero recorded drops does not establish no overlap.

---

## License & Attribution

- Released under **Apache License 2.0** (`apache-2.0`), matching the upstream `allenai/olmicro-2.7b-base` architecture and datasets (please also observe individual upstream dataset terms where applicable, including NVIDIA Nemotron dataset licensing).
- Built with **White Circle Halo 1.3.0** for the **White Circle Halo Competition (`ft-hf`)** on **Modal** (`B200`/`H100`).
