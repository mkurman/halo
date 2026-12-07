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

Because only **6 of its 30 layers** use full attention (NoPE) while **24 layers** use linear-time Gated DeltaNet (`linear_attention`), its KV cache is **5× smaller** than a dense Transformer — enabling **full 1,048,576-token serving on a single 24 GB RTX 3090 Ti** via patched vLLM 0.33.0 with FP8 KV caching.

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

Evaluated on 1× NVIDIA H100 (`vLLM 0.33.0`, BF16 weights, FP8 KV cache, `max_model_len=1048576`, custom `olmicro_think` parser, `bfcl-eval==2026.3.23` with `underscore_to_dot=True`, `lm-eval==0.4.13`, `math-verify==0.9.0`).

| Benchmark | Pre-Mid-SFT2/RLVR (`grpo1`) | **Final (`rlvr1/best`)** | Delta | Notes |
|---|---:|---:|---:|---|
| **1M NIAH (`65k → 999,700` tok, 3 depths)** | `15/15 (100.0%)` | **`15/15 (100.0%)`** | `0.0%` | `3/3` exact retrieval at `999,700` tokens (`33 GB` H100 VRAM) |
| **RULER-4Task-1M (`64k → 960k`, 48 cases)** | `81.25%` (`39/48`) | **`97.92%` (`47/48`)** | **`+16.67%`** | **`100.0%` at `960k`** (`MK 100%`, `MV 100%`, `VarTrack 100%`, `MT-Switch 91.7%`) |
| **BFCL v3 Non-Live AST** | `48.94%` | **`62.00%`** | **`+13.06%`** | `Python Simple 87.0%`, `Multiple 83.0%`, `JS 60.0%`, `Java 57.0%` |
| **BFCL v3 Live AST** | `39.97%` | **`58.62%`** | **`+18.65%`** | `Relevance 93.75%`, `Live Parallel 75.0%` |
| **BFCL v3 Irrelevance Detection** | `36.30%` | **`54.27%`** | **`+17.97%`** | `Live Irrelevance 55.20%`, `Non-Live 53.33%` |
| **BFCL v3 Multi-Turn Stateful** | `2.75%` | **`4.50%`** | **`+1.75%`** | `Base 7.50%`, `Long Context 5.50%`, `Miss Param 4.50%` |
| **BFCL v3 3-Pillar Macro Mean** | `30.55%` | **`42.94%`** | **`+12.39%`** | P95 latency `3.17s` |
| **GPQA Diamond (198 graduate STEM Qs)** | `19.70%` think / `22.73%` no-think | **`27.27%`** (`54/198`) | **`+7.57%` / `+4.54%`** | `0` empty responses |
| **IFEval (google/IFEval, 541 prompts)** | `42.70%` / `53.84%` | **`44.92%` / `55.40%`** strict | **`+2.22%` / `+1.56%`** | Loose: `47.32%` / `58.03%`, `0` empty responses |
| **MATH-500 (`math_verify`, 500 problems)** | `49.40%` (`86` cap-hits) | **`50.40%`** (`252/500`) | **`+1.00%`** | `0` empty responses |
| **HumanEval (Pass@1, 164 problems)** | `49.39%` (`28.66%` at Mid-SFT2) | **`47.56%`** (`78/164`) | `-1.83%` | Recovered `+18.9%` from Mid-SFT2 in `7.8s` |
| **MMLU-Pro (1,000 stratified)** | `32.60%` (`152` cap-hits) | **`32.10%`** (`321/1000`) | `-0.50%` | `0` empty responses (`Biology 63.3%`, `Health 44.1%`) |
| **Zorai Agentic Gate 1 (mean / peak)** | `0.7163` / `0.7688` | **`0.7608` / `0.8000`** | **`+4.45%`** | `0` unknown tools |
| **Zorai Agentic Gate 2 (mean / peak)** | `0.4607` / `0.4710` | **`0.5640` / `0.5910`** | **`+10.33%`** | `implicit_followup 0.929`, `sft_summarize 0.755`, `0` unk |

*(Baseline `allenai/olmicro-2.7b-base` is a 64k-context pretrained base model without chat/tool alignment and collapses on NIAH retrieval past 64k without smooth NoPE temperature scaling.)*

---

## Post-Training Pipeline (White Circle Halo 1.3.0)

1. **Stage 1 — Progressive 1M Smooth-NoPE Extension (`64k → 256k → 512k → 1M`):** Baked smooth Llama-4-style query temperature tuning (`floor_scale=65536.0`, `attn_scale=0.15`, verified bit-identical `max_diff=0.000000` for `pos <= 64k`) and trained with Halo `DistributedSFTTrainer` + zero-leakage varlen `cu_seqlens` packing + Flash Linear Attention (`fla` `chunk_gated_delta_rule`).
2. **Stage 2 — Preference Optimization (Halo RPO2):** Varlen-packed BF16 DPO/SimPO + NLL anchor on multi-turn tool-use and requirement-switch pairs.
3. **Stage 3 — Online Multi-Turn Anti-Repetition GRPO (`grpo1`):** Zero-padding single-prefill `OlmicroDynamicCache.reorder_cache` `G=8` rollouts scored by deterministic anti-repetition (4-gram Jaccard), entity-switch, format-rewrite, and post-tool synthesis verifiers.
4. **Stage 4 — Curated Zero-Leakage Mid-SFT2:** `39.75M` tokens (`1,295 × 32k` blocks + `24 × 262k` NIAH anchors) from `Nemotron-v1`, `APIGen-MT-5k`, `tulu-3-IF`, and tool abstention, filtered against **1,399 protected benchmark prefixes** (`google/IFEval`, `MATH-500`, `GPQA-Diamond`, `HumanEval`; `0` leaked).
5. **Stage 5 — Long2Short + Code Calibration → Online 5-Pillar Verifiable RLVR (`rlvr1/best`):** 25-step concise-think + Python code calibration (`11.32M` tokens, `0` leaked) followed by 45-step Online 5-Pillar Dr. GRPO (`math_verify`, strict STEM-MC, all 24 `RLVR-IFeval` constraints, stateful/parallel tool AST + irrelevance abstention, and Zorai multi-turn switching) with smooth conciseness rewards (`-0.90` unclosed `<think>`, `-0.50` 4-gram loop penalty). Held-out RLVR pass rate climbed **`33.3% → 60.0%`** with **`0/15` unclosed `<think>`**.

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

### 2. Full 1,048,576-Context Serving on 1× 24 GB GPU (Patched vLLM 0.33.0)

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
- **Benchmark Isolation:** All training pipelines enforce an automated 1,399-prefix blacklist excluding `google/IFEval`, `HuggingFaceH4/MATH-500`, `fingertap/GPQA-Diamond`, and `openai/openai_humaneval`.

---

## License & Attribution

- Released under **Apache License 2.0** (`apache-2.0`), matching the upstream `allenai/olmicro-2.7b-base` architecture and datasets (please also observe individual upstream dataset terms where applicable, including NVIDIA Nemotron dataset licensing).
- Built with **White Circle Halo 1.3.0** for the **White Circle Halo Competition (`ft-hf`)** on **Modal** (`B200`/`H100`).
