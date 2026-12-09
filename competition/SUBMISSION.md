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

We extended `allenai/olmicro-2.7b-base` with smooth NoPE query scaling and post-trained it through context extension, RPO2, multi-turn anti-repetition GRPO, Mid-SFT2, and Long2Short followed by programmatic five-pillar RLVR. The repository also includes the vLLM model integration and reasoning parser.

## Result

**Context extension: 65,536 → 1,048,576 configured tokens (16×).** The final checkpoint passed **15/15** NIAH cases in every run, up to **999,700 prompt tokens**. The original base is out of scope above 65,536 tokens.

**Three matched H100 repeats, already-extended `grpo1` → final `rlvr1/best`:** RULER **77.08% → 98.61%** (+21.53 pts; `37/48, 37/48, 37/48` → `47/48, 47/48, 48/48`); BFCL wrapper macro **32.65% → 42.41%**; strict IFEval prompt **41.59% → 46.21%** and instruction **52.76% → 56.67%**. Both sides used the same serving settings and test cases. [All scores and runs](../ft-hf/olmo/results/matched_repeats/aggregate.json).

**Within-window regression check:** Original base and final each passed **27/27** over three seeded grids.

## How to reproduce

From the submission checkout in the Halo Hopper image, run both public checkpoint pins on one H100:

```bash
python -u ft-hf/olmo/eval/eval_matched_retrieval.py --out /tmp/olmicro-matched-retrieval.json
```

The scorer needs no serving endpoint. It is not present at the unmodified Halo `base_commit`. [Project recipes](../ft-hf/olmo/README.md) cover the separate 1M suites.

## What it builds on

`allenai/olmicro-2.7b-base`, White Circle Halo 1.3.0, `fla-org/flash-linear-attention`, `vllm-project/vllm`, `nvidia/Nemotron-Post-Training-Dataset-v1`, `Salesforce/APIGen-MT-5k`, `allenai/tulu-3-sft-personas-{instruction-following,math,code}`, `allenai/RLVR-IFeval`, `allenai/Dolci-Think-RL-7B`.

## Limits

NIAH is in-domain synthetic retrieval. The extended-context results compare two already-extended checkpoints; the original base is evaluated only within its designed window. The [historical stage scorecard](../ft-hf/olmo/results/base_vs_final_progression.json) retains earlier results and regressions.

## Acknowledgment

- Rules read and accepted by: @mkurman, 2026-12-02
