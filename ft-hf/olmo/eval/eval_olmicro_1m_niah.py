#!/usr/bin/env python3
"""Evaluate Olmicro-2.7B-1M up to 1,048,576 (1M) context on local RTX 3090 Ti via patched vLLM 0.33.0!

Uses FP8 KV cache (`kv_cache_dtype='fp8'`) so 6 full-attention layers x 8 KV heads x 128 dim = 12 KB/token
(~12 GiB at 1M tokens + 5.1 GiB BF16 weights = fits on a single 24 GB RTX 3090 Ti!).
Tests multi-depth NIAH (25%, 50%, 75%) across 32k, 64k, 128k, 256k, 512k, and ~1M tokens!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

FILLER_PARAS = [
    "Distributed storage engines achieve predictable tail latency by separating commit-log fsync groups from background compaction queues and bounding write-amplification factors across tiered NVMe namespaces.",
    "Coastal meteorological stations calibrate barometric drift every six hours using dual quartz pressure transducers paired with aspirated platinum resistance thermometers shielded from direct solar radiation.",
    "Modern compiler toolchains lower structured control flow into static single-assignment graphs before performing alias-aware loop invariant code motion and target-specific vector register allocation.",
    "Subalpine botanists monitor cushion-plant flowering phenology across elevation transects to quantify snowmelt timing shifts and pollinator synchrony in short high-altitude growing seasons.",
    "Precision machining cells compensate for spindle thermal expansion using inline laser interferometers that sample tool-tip offsets between roughing and finishing passes.",
    "Hydrographic survey vessels fuse multibeam sonar swaths with inertial motion measurements and real-time kinematic satellite fixes to map submarine canyons at decimeter vertical resolution.",
    "Distributed consensus protocols bound failover latency by tuning election timeouts relative to p99 inter-rack round-trip times while avoiding unnecessary leadership churn during transient congestion.",
    "Artisanal sourdough fermentation balances homofermentative lactobacilli and wild yeasts through hydration ratio, ambient dough temperature, and periodic coil folds that strengthen gluten networks.",
]


def build_niah_prompt(tok, target_len: int, depth_frac: float, code: str, *, render: bool = True):
    needle = f"\n\n[SECRET CODE] The verification code for project Helios is {code}.\n\n"
    header = "Below is a long archive of numbered technical and scientific notes.\n\n"
    footer = "\n\nQuestion: What is the exact verification code for project Helios? Reply with just the code."
    sample_block = "\n\n".join(f"Entry #{i+1:05d}: {p}" for i, p in enumerate(FILLER_PARAS)) + "\n\n"
    block_toks = len(tok.encode(sample_block, add_special_tokens=False))
    overhead = len(tok.encode(header + needle + footer, add_special_tokens=False)) + 64
    n_blocks = max(2, (target_len - overhead) // max(1, block_toks))
    insert_at = max(1, min(n_blocks - 1, int(round(n_blocks * depth_frac))))
    parts = [header]
    entry_num = 1
    for i in range(n_blocks):
        if i == insert_at:
            parts.append(needle)
        lines = []
        for p in FILLER_PARAS:
            lines.append(f"Entry #{entry_num:05d}: {p}")
            entry_num += 1
        parts.append("\n\n".join(lines) + "\n\n")
    parts.append(footer)
    msgs = [
        {"role": "system", "content": "You are a precise assistant. Answer strictly from the provided archive."},
        {"role": "user", "content": "".join(parts)},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) if render else msgs


def evaluate_endpoint(tok, endpoint, model, lengths, depths, output):
    """Score the same NIAH grid without loading another server."""
    from run_public_benchmarks import extract_answer_and_reasoning, post_chat

    rows = []
    for length in lengths:
        for depth in depths:
            code = f"OM1M-{length // 1000}K-{int(round(depth * 100))}"
            # Build the same messages as the offline path, but let vLLM render them once.
            prompt = build_niah_prompt(tok, length, depth, code, render=False)
            response = post_chat(endpoint, model, prompt, max_tokens=160, temperature=0.0, timeout=600)
            answer, _, finish = extract_answer_and_reasoning(response)
            count = response.get("usage", {}).get("prompt_tokens")
            rows.append({"length": length, "depth": depth, "expected": code, "prompt_tokens": count,
                         "answer": answer, "finish_reason": finish, "pass": code in answer})
            print(f"[niah] len={length} prompt_tokens={count} depth={depth} pass={rows[-1]['pass']}", flush=True)
    output.write_text(json.dumps({"summary": {"hits": sum(row["pass"] for row in rows), "total": len(rows)},
                                  "rows": rows}, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--endpoint")
    ap.add_argument("--served-model")
    ap.add_argument("--max-model-len", type=int, default=1048576)
    ap.add_argument("--kv-cache-dtype", default="fp8", choices=["auto", "fp8"])
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--lens", default="32768,65536,131072,262144,524288,960000")
    ap.add_argument("--depths", default="0.25,0.50,0.75")
    ap.add_argument("--out", default="runs/eval_olmicro_27b_1m_niah.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    lens = [int(x) for x in args.lens.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]

    if args.endpoint:
        if not args.served_model:
            ap.error("--endpoint requires --served-model")
        evaluate_endpoint(tok, args.endpoint, args.served_model, lens, depths, Path(args.out))
        return

    print(f"[1m-eval] Loading {args.model} (max_model_len={args.max_model_len:,}, kv={args.kv_cache_dtype}, util={args.gpu_mem_util})...", flush=True)
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=1,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
    )
    print(f"[1m-eval] Loaded in {time.time()-t0:.1f}s!", flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=160)

    results = []
    for L in lens:
        if L >= args.max_model_len - 512:
            print(f"[1m-eval] Skipping L={L:,} (>= max_model_len={args.max_model_len:,})", flush=True)
            continue
        hits = 0
        for d in depths:
            dpct = int(round(d * 100))
            code = f"OM1M-{L//1000}K-{dpct}"
            prompt = build_niah_prompt(tok, L, d, code)
            ptoks = len(tok.encode(prompt, add_special_tokens=False))
            ts = time.time()
            out = llm.generate([prompt], sp, use_tqdm=False)[0].outputs[0].text
            dt = time.time() - ts
            hit = code in out
            hits += int(hit)
            ans_snip = out.split("</think>")[-1].strip().replace("\n", " ")[:60]
            print(f"  L={L:7,d} (toks={ptoks:7,d}) depth={dpct:2d}% -> {'PASS' if hit else 'FAIL'} ({dt:5.1f}s) | {ans_snip}", flush=True)
            results.append({"len": L, "prompt_toks": ptoks, "depth": f"{dpct}%", "code": code, "hit": hit, "sec": round(dt, 1), "text": out})
        print(f"=== L={L:,}: {hits}/{len(depths)} ===\n", flush=True)

    total_hit = sum(r["hit"] for r in results)
    summary = {"model": args.model, "max_model_len": args.max_model_len, "kv_cache_dtype": args.kv_cache_dtype, "pass": total_hit, "total": len(results), "results": results}
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[1m-eval] TOTAL NIAH: {total_hit}/{len(results)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
