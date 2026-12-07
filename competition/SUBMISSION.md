# Submission

## Track

- Track: ft-hf
- Model: allenai/olmicro-2.7b-base
- Fine-tuned checkpoint: https://huggingface.co/mkurman/olmicro-2.7b-zorai-1m (`@main` commit `04db5b5ba3`, `@1m_halo_rlvr1` commit `008412aab6`)
- Public writeup (HF Space): https://huggingface.co/spaces/mkurman/olmicro-2.7b-zorai-1m-halo
- X announcement post: https://x.com/mkurman88/status/2129842026523078919
- Best-use tracks: modal, openrouter, white-circle
- Team lead: @mkurman
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `allenai/olmicro-2.7b-base` (24 Gated DeltaNet + 6 NoPE full-attention layers, 64k base context) strictly inside White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) through a 5-stage pipeline: (1) baked smooth NoPE attention temperature scaling (`floor_scale=65536`, `attn_scale=0.15`) + progressive 1M context extension (`ft-hf/olmo/trainers/train_olmicro_1m_halo.py`), (2) varlen-packed BF16 RPO2 (`train_olmicro_rpo_halo.py`), (3) Online Multi-Turn Anti-Repetition GRPO (`train_olmicro_grpo_halo.py`), (4) zero-leakage Mid-SFT2 on STEM/Math/IF/Multi-Turn tools (`train_olmicro_sft2_halo.py`), and (5) Long2Short + Python Code calibration followed by Online 5-Pillar Verifiable RLVR (`train_olmicro_rlvr_halo.py`, `rlvr_4pillar_env.py`). We also added a vLLM 0.33.0 model patch and fixed non-streaming `<think>`/`</think>` special-token stripping in our custom `olmicro_think` reasoning parser (`ft-hf/olmo/serving/`), enabling full 1,048,576-token serving on a single 24 GB RTX 3090 Ti.

## Result

Measured on 1× NVIDIA H100 (vLLM 0.33.0, BF16 weights, FP8 KV, `max_model_len=1048576`, `olmicro_think`, seed `2026`; `grpo1` baseline vs final `rlvr1/best`, while `allenai/olmicro-2.7b-base` is 64k-only and fails past 64k):

- **1M NIAH (`65k → 999,700` tok, 3 depths):** `15/15 (100.0%)` preserved (`eval_1m_niah_rlvr1.json`)
- **RULER-4Task-1M (`64k → 960k`, 48 cases):** `81.25%` → **`97.92%`** (`+16.67 pts`; `100.0%` at `960k`)
- **BFCL v3 (all 17 cats, 4,441 cases):** Non-Live `48.94% → 62.00%` (`+13.06`), Live `39.97% → 58.62%` (`+18.65`), Irrelevance `36.30% → 54.27%` (`+17.97`), Multi-Turn `2.75% → 4.50%` (`+1.75`), 3-Pillar Macro `30.55% → 42.94%` (`+12.39`, P95 `3.17s`)
- **GPQA Diamond (198 STEM Qs):** `19.70%` (think) / `22.73%` (no-think) → **`27.27%`** (`+7.57` / `+4.54 pts`, `0` empty)
- **IFEval (541):** `42.70% / 53.84%` → **`44.92% / 55.40%`** strict (`47.32% / 58.03%` loose, `0` empty)
- **MATH-500 (`math_verify`):** `49.40%` → **`50.40%`** (`+1.00 pt`, `0` empty vs `86` cap-hits)
- **Zorai Agentic Suite:** Gate 1 `0.7163 → 0.7608` (`0.800` peak), Gate 2 `0.4607 → 0.5640` (`0.591` peak), `0` unknown tools
- **Slowdowns / flat points:** HumanEval `49.39% → 47.56%` (`-1.83 pts`, recovered `+18.9 pts` from Mid-SFT2's `28.66%`); MMLU-Pro 1k `32.60% → 32.10%` (`-0.50 pts`, `0` empty vs `152` cap-hits)
- **Held-out 5-pillar RLVR (`sft2 → rlvr1`):** `33.3% → 60.0%` pass rate, unclosed `<think>` `36.7% → 0.0%`

## How to reproduce

```bash
MODAL_GPU=B200 modal run --detach ft-hf/olmo/modal/modal_halo_sft2_rlvr.py --mode l2s-rlvr --rlvr-steps 45 --rlvr-lr 2e-6
```

Requires 1× NVIDIA B200 (`~65 min` for Phase A Long2Short + Phase B RLVR; `~34 min` for Mid-SFT2) and 1× NVIDIA H100 (`~36 min` for `15/15` 1M NIAH + full 8-benchmark verification). Full step-by-step commands are in `ft-hf/olmo/README.md`.

## What it builds on

`allenai/olmicro-2.7b-base`, White Circle Halo 1.3.0, `fla-org/flash-linear-attention`, `vllm-project/vllm`, `nvidia/Nemotron-Post-Training-Dataset-v1`, `Salesforce/APIGen-MT-5k`, `allenai/tulu-3-sft-personas-{instruction-following,math,code}`, `allenai/RLVR-IFeval`, `allenai/Dolci-Think-RL-7B`.

## Limits

BFCL v3 Multi-Turn Stateful remains modest at 2.7B (`4.50%`), Long2Short traded ~5 pts of 8k-budget MATH-500 (`55.6% → 50.4%`) for `4×` latency reduction and `0` empty responses while lifting GPQA `+14.6 pts` and HumanEval `+18.9 pts` vs Mid-SFT2, and all training was measured on 1× B200 (`DP=1`).

## Acknowledgment

- Rules read and accepted by: @mkurman, 2026-12-02
