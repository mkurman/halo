#!/usr/bin/env python3
"""Score pinned Olmicro checkpoints on the same seeded, within-64k retrieval grid."""

import argparse
import gc
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_olmicro_1m_hf import (
    _patch_no_causal_mask,
    _register_1m_infer_attn,
    _verify_chunked_prefill_parity,
    greedy_generate_chunked,
)

BASE = "allenai/olmicro-2.7b-base@7a7826f1f95306b8e8f11da69a4ae6905dceab89"
FINAL = "mkurman/olmicro-2.7b-zorai-1m@008412aab6b7df077fcaf9d0277858fa79f279c7"
SEEDS = (2026, 2027, 2028)
LENGTHS = (4096, 16384, 61440)
DEPTHS = (25, 50, 75)
MAX_NEW = 128
CONTEXT_LIMIT = 65536


def build_case(seed, length, depth, tokenizer):
    rng = random.Random(f"{seed}:{length}:{depth}")
    code = f"AZ-{rng.randrange(10**8):08d}"
    code_alt = f"BZ-{rng.randrange(10**8):08d}"
    site = f"site-{rng.randrange(10**6):06d}"
    rows = (
        "A courier annotated the delivery schedule while the depot stayed closed.",
        "The survey crew recorded water levels before the north pier reopened.",
        "An inventory review listed replacement valves for a routine inspection.",
        "The records desk copied the inspection report and filed the original.",
    )
    head = "Operations register:\n"
    record = f"\nMaintenance record: {site} uses access label {code}. Its spare label is {code_alt}.\n"
    tail = f"\nQuestion: Which access label does {site} use (not its spare label)?\nAnswer:"
    filler = []
    tokens = len(tokenizer.encode(head + record + tail, add_special_tokens=False))
    row_tokens = [len(tokenizer.encode(row + "\n", add_special_tokens=False)) for row in rows]
    while tokens < length - 32:
        idx = rng.randrange(len(rows))
        filler.append(rows[idx] + "\n")
        tokens += row_tokens[idx]
    i = len(filler) * depth // 100
    return head + "".join(filler[:i]) + record + "".join(filler[i:]) + tail, code


def answer_hits(text, expected):
    visible = text.rsplit("</think>", 1)[-1]
    if "<think>" in visible:
        return False
    labels = re.findall(r"\b[A-Z]{2}-[0-9]{8}\b", visible)
    return bool(labels) and labels[0] == expected


def run(checkpoints, output):
    if not torch.cuda.is_available():
        raise RuntimeError("The matched Olmicro eval requires CUDA")
    started = time.monotonic()
    base_repo, base_rev = BASE.rsplit("@", 1)
    reference_tok = AutoTokenizer.from_pretrained(base_repo, revision=base_rev, trust_remote_code=True)
    cases = [(seed, length, depth, *build_case(seed, length, depth, reference_tok))
             for seed in SEEDS for length in LENGTHS for depth in DEPTHS]
    _register_1m_infer_attn()
    report = {
        "protocol": "Matched retrieval grid: identical raw prompts and prompt token IDs, greedy BF16, no chat template",
        "seeds": SEEDS, "nominal_lengths": LENGTHS, "depth_percent": DEPTHS,
        "max_new_tokens": MAX_NEW, "context_limit": CONTEXT_LIMIT,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(), "models": {},
    }
    for checkpoint in checkpoints:
        repo, revision = checkpoint.rsplit("@", 1)
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
        for _, _, _, prompt, _ in cases:
            ids = reference_tok.encode(prompt, add_special_tokens=False)
            if len(ids) + MAX_NEW > CONTEXT_LIMIT or ids != tokenizer.encode(prompt, add_special_tokens=False):
                raise ValueError(f"Prompt token IDs differ or exceed common context for {checkpoint}")
        model = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, trust_remote_code=True, dtype=torch.bfloat16,
            attn_implementation="olmicro_1m_infer_bf16",
        ).cuda().eval()
        _patch_no_causal_mask(model)
        _verify_chunked_prefill_parity(model)
        rows = []
        for seed, length, depth, prompt, code in cases:
            text, tokens, elapsed = greedy_generate_chunked(model, tokenizer, prompt, max_new_tokens=MAX_NEW)
            hit = answer_hits(text, code)
            rows.append({"seed": seed, "target_tokens": length, "depth_pct": depth, "prompt_tokens": tokens,
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "expected": code,
                         "pass": hit, "answer": text, "seconds": round(elapsed, 3)})
            print(f"{repo} seed={seed} len={tokens} depth={depth} pass={hit} {elapsed:.2f}s", flush=True)
        reps = [{"seed": seed, "hits": sum(row["pass"] for row in rows if row["seed"] == seed),
                 "total": len(LENGTHS) * len(DEPTHS)} for seed in SEEDS]
        report["models"][checkpoint] = {"repeats": reps, "hits": sum(row["pass"] for row in rows),
                                        "total": len(rows), "rows": rows}
        del model
        gc.collect()
        torch.cuda.empty_cache()
    report["wall_seconds"] = round(time.monotonic() - started, 2)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(BASE, FINAL), help="Score one pin; default scores both in one job")
    parser.add_argument("--out", default="/tmp/olmicro-matched-retrieval.json")
    args = parser.parse_args()
    run((args.model,) if args.model else (BASE, FINAL), args.out)


if __name__ == "__main__":
    main()
