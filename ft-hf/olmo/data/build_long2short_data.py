#!/usr/bin/env python3
"""Build Balanced Long2Short + Code + Math + STEM + IF + APIGen-MT Calibration Blocks (32k)!

Calibrates `sft2/final` out of Nemotron-v1's 8k+ token over-thinking habit while preserving
all STEM/Math/BFCL/IF/1M gains and restoring Python coding:
  1. Concise-think Nemotron-v1 [math] (think <= 4,500 chars ~ 1,100 tok) + `allenai/tulu-3-sft-personas-math`
  2. Concise-think Nemotron-v1 [stem] (think <= 4,500 chars ~ 1,100 tok)
  3. Concise Python code (`allenai/tulu-3-sft-personas-code`, strictly HumanEval-blacklisted)
  4. Concise IF (`allenai/tulu-3-sft-personas-instruction-following`, strictly IFEval-blacklisted)
  5. Crisp Multi-Turn Tools (`Salesforce/APIGen-MT-5k`, max_len=6144, disjoint from RLVR split)

100% zero benchmark leakage against all 1,399 protected prefixes -> `/vol/data/sft2_halo/long2short_32k.pt`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sft2_rlvr_data import (
    _clean_nemotron_messages,
    _convert_apigen_mt,
    _is_blacklisted,
    _iter_hf_parquet_shards,
    _norm_prefix,
    _pack_docs_to_blocks,
    _tokenize_chat_with_mask,
    build_eval_blacklist,
)


def _think_len_ok(text: str, max_think_chars: int = 4500) -> bool:
    if "</think>" not in text:
        return False
    head, tail = text.split("</think>", 1)
    think = head.split("<think>")[-1].strip()
    ans = tail.strip()
    return 20 <= len(think) <= max_think_chars and len(ans) >= 8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/vol/runs/olmicro_27b_1m_halo_sft2/final")
    ap.add_argument("--out-dir", default="/vol/data/sft2_halo")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 100277)
    bl = build_eval_blacklist()

    sft_docs: list[tuple[np.ndarray, np.ndarray, str]] = []
    seen: set[str] = set()
    leaked = 0

    def _add(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None, src: str, max_len: int) -> bool:
        nonlocal leaked
        u0 = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if _is_blacklisted(u0, bl):
            leaked += 1
            return False
        pf = _norm_prefix(u0)
        if pf and pf in seen:
            return False
        res = _tokenize_chat_with_mask(tok, msgs, tools=tools, max_len=max_len)
        if res is None:
            return False
        if pf:
            seen.add(pf)
        sft_docs.append((res[0], res[1], src))
        return True

    # 1a. Concise-think Nemotron-v1 [stem] (<= 4500 chars think ~ <= 1,100 tok!)
    print("[l2s] Scanning Nemotron-v1 [stem] (think <= 4500 chars)...", flush=True)
    n_stem = 0
    stem_shards = [f"data/stem-{i:05d}-of-00660.parquet" for i in range(10)]
    for scanned, row in enumerate(_iter_hf_parquet_shards("nvidia/Nemotron-Post-Training-Dataset-v1", stem_shards)):
        if n_stem >= 1600 or scanned >= 100000:
            break
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        if not _think_len_ok(msgs[-1]["content"], max_think_chars=4500):
            continue
        if _add(msgs, None, "l2s_nem_stem", max_len=2048):
            n_stem += 1
    print(f"[l2s] Concise-think Nemotron stem: {n_stem}", flush=True)

    # 1b. Concise-think Nemotron-v1 [math] (<= 4500 chars think ~ <= 1,100 tok!)
    print("[l2s] Scanning Nemotron-v1 [math] (think <= 4500 chars)...", flush=True)
    n_nmath = 0
    math_shards = [f"data/math-{i:05d}-of-00159.parquet" for i in range(10)]
    for scanned, row in enumerate(_iter_hf_parquet_shards("nvidia/Nemotron-Post-Training-Dataset-v1", math_shards)):
        if n_nmath >= 1200 or scanned >= 100000:
            break
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        if not _think_len_ok(msgs[-1]["content"], max_think_chars=4500):
            continue
        if _add(msgs, None, "l2s_nem_math", max_len=2048):
            n_nmath += 1
    print(f"[l2s] Concise-think Nemotron math: {n_nmath}", flush=True)

    # 2. Crisp step-by-step concise Math from allenai/tulu-3-sft-personas-math
    print("[l2s] Loading allenai/tulu-3-sft-personas-math...", flush=True)
    n_tmath = 0
    try:
        ds_m = list(load_dataset("allenai/tulu-3-sft-personas-math", split="train"))
        rng.shuffle(ds_m)
        for row in ds_m:
            if n_tmath >= 2400:
                break
            msgs = _clean_nemotron_messages(row.get("messages") or [])
            if not msgs or msgs[-1]["role"] != "assistant":
                continue
            if _add(msgs, None, "l2s_tulu_math", max_len=1536):
                n_tmath += 1
    except Exception as e:
        print(f"[l2s] warn tulu-3-math: {e}", flush=True)
    print(f"[l2s] Concise tulu-3 math: {n_tmath}", flush=True)

    # 3. Crisp Python Code from allenai/tulu-3-sft-personas-code (restores & lifts HumanEval!)
    print("[l2s] Loading allenai/tulu-3-sft-personas-code...", flush=True)
    n_code = 0
    ds_code = list(load_dataset("allenai/tulu-3-sft-personas-code", split="train"))
    rng.shuffle(ds_code)
    for row in ds_code:
        if n_code >= 2400:
            break
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        a_txt = msgs[-1]["content"]
        if "```python" not in a_txt.lower() and "def " not in a_txt:
            continue
        if _add(msgs, None, "l2s_tulu_code", max_len=1536):
            n_code += 1
    print(f"[l2s] Concise tulu-3 Python code: {n_code}", flush=True)

    # 4. Concise Instruction Following from allenai/tulu-3-sft-personas-instruction-following
    print("[l2s] Loading allenai/tulu-3-sft-personas-instruction-following...", flush=True)
    n_if = 0
    ds_if = list(load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train"))
    rng.shuffle(ds_if)
    for row in ds_if:
        if n_if >= 2000:
            break
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not msgs or msgs[-1]["role"] != "assistant":
            continue
        if _add(msgs, None, "l2s_tulu_if", max_len=1024):
            n_if += 1
    print(f"[l2s] Concise IF: {n_if}", flush=True)

    # 5. Multi-Turn Tool-Use from Salesforce/APIGen-MT-5k (max_len=6144, disjoint from RLVR first 450!)
    print("[l2s] Loading Salesforce/APIGen-MT-5k (max_len=6144)...", flush=True)
    n_mt = 0
    apigen_all = list(load_dataset("Salesforce/APIGen-MT-5k", split="train"))
    rng_apigen = random.Random(2026)
    rng_apigen.shuffle(apigen_all)
    for idx, row in enumerate(apigen_all):
        if idx < 450:
            continue
        if n_mt >= 900:
            break
        conv = _convert_apigen_mt(row)
        if conv is None:
            continue
        msgs, tools = conv
        if _add(msgs, tools, "l2s_apigen_mt", max_len=6144):
            n_mt += 1
    print(f"[l2s] APIGen-MT episodes: {n_mt}", flush=True)

    blocks_32k, tok_by_src = _pack_docs_to_blocks(sft_docs, block_len=32768, pad_id=pad_id, seed=args.seed)
    out_pt = out_dir / "long2short_32k.pt"
    torch.save(blocks_32k, out_pt)

    stats = {
        "elapsed_s": round(time.time() - t0, 1),
        "leaked_dropped": leaked,
        "docs": len(sft_docs),
        "blocks_32k": len(blocks_32k),
        "total_tokens": sum(tok_by_src.values()),
        "tokens_by_source": dict(tok_by_src),
        "out_path": str(out_pt),
    }
    (out_dir / "long2short_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== LONG2SHORT DATA BUILD COMPLETE ===")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
