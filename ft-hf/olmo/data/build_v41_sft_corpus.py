#!/usr/bin/env python3
"""Build length-bucketed, short-reasoning, long-context SFT corpus for NeuroBLAST v4.1-450M.

Streams NVIDIA's latest 2026 Nemotron SFT datasets (IF/Chat v4, Agentic v4, SWE v3.5,
OpenCode v1, Math v4, Science v2, Long-Context Transduction v1, Finance Doc-Grounded v1)
plus local train-split Zorai 32k gold trajectories and MSenv3 train examples, applies
per-turn short-reasoning filters, synthesizes multi-depth 16k-256k retrieval/QA packs,
and writes packed fixed-length stage shards (`2k, 4k, 16k, 32k, 128k, 256k`) ready for
zero-stall GPU training on Modal H200/B200.

Packing contract (NeuroBLAST v4.1 exact isolation):
  - Adjacent packed documents are separated by `CONV_PAD_GAP = 32` pad tokens
    (`padding_mask = 0`, `labels = -100`), which completely flushes the 32-tap
    dilated Conv1d state (`kernel_size=5, max_dilation=8 -> history_len=32`).
  - Each document starts at `position_ids = 0` and has exact `cu_seqlens` bounds
    for FlashAttention varlen isolation.
  - Loss is computed strictly on assistant tokens (`<|im_start|>assistant\n ... <|im_end|>\n`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

CONV_PAD_GAP = 32  # (kernel_size - 1) * conv_dilation_max = 4 * 8 = 32

STAGE_SPECS = [
    ("stage1_2k", 2048, 100_000.0, 0.16),
    ("stage2_4k", 4096, 500_000.0, 0.16),
    ("stage3_16k", 16384, 1_000_000.0, 0.18),
    ("stage4_32k", 32768, 2_000_000.0, 0.20),
    ("stage5_128k", 131072, 5_000_000.0, 0.18),
    ("stage6_256k", 262144, 5_000_000.0, 0.12),
]

# Source specs: (tag, category, repo, config, split, max_rc_chars, max_rows_to_scan, target_keep)
NEMOTRON_SOURCES = [
    ("if_chat_len", "if_chat", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", "default", "instruction_following_for_response_length_control", 3600, 30000, 12000),
    ("if_chat_mt", "if_chat", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", "default", "multi_turn_instruction_following", 4000, 30000, 12000),
    ("if_chat_gen", "if_chat", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", "default", "chat", 4000, 35000, 14000),
    ("agentic_tool", "agentic", "nvidia/Nemotron-SFT-Agentic-v4", "default", "tool_calling", 3600, 40000, 18000),
    ("agentic_ka", "agentic_long", "nvidia/Nemotron-SFT-Agentic-v4", "default", "knowledge_agent", 5200, 20000, 6000),
    ("swe_v35", "swe", "nvidia/Nemotron-SFT-SWE-v3.5", "default", "train", 6500, 12000, 3500),
    ("opencode_gen", "code", "nvidia/Nemotron-SFT-OpenCode-v1", "default", "general", 5200, 25000, 8000),
    ("opencode_bash", "code", "nvidia/Nemotron-SFT-OpenCode-v1", "default", "bash_only_tool", 5200, 15000, 4000),
    ("math_v4", "math", "nvidia/Nemotron-SFT-Math-v4", "default", "train", 6000, 60000, 12000),
    ("science_rqa", "science", "nvidia/Nemotron-SFT-Science-v2", "rqa", "train", 4000, 30000, 10000),
    ("science_so", "science", "nvidia/Nemotron-SFT-Science-v2", "so", "train", 4000, 20000, 6000),
    ("longctx_transd", "longctx", "nvidia/Nemotron-SFT-Long-Context-Transduction-v1", "default", "train", 4000, 20000, 6000),
    ("finance_docqa", "longctx", "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1", "default", "train", 4800, 20000, 6000),
]

# Per-stage category weights (sum to 1.0)
STAGE_MIX = {
    "stage1_2k": {"if_chat": 0.28, "agentic": 0.28, "code": 0.16, "math": 0.15, "science": 0.13},
    "stage2_4k": {"if_chat": 0.24, "agentic": 0.25, "code": 0.19, "math": 0.15, "science": 0.13, "longctx": 0.04},
    "stage3_16k": {"swe": 0.20, "agentic_long": 0.18, "longctx": 0.14, "synth_niah": 0.16, "code": 0.10, "if_chat": 0.10, "agentic": 0.06, "math": 0.06},
    "stage4_32k": {"zorai": 0.16, "swe": 0.22, "agentic_long": 0.14, "synth_niah": 0.18, "longctx": 0.10, "if_chat": 0.08, "code": 0.06, "math": 0.06},
    "stage5_128k": {"swe": 0.24, "synth_niah": 0.34, "zorai": 0.10, "agentic_long": 0.12, "longctx": 0.08, "if_chat": 0.06, "code": 0.03, "math": 0.03},
    "stage6_256k": {"synth_niah": 0.42, "swe": 0.20, "zorai": 0.10, "agentic_long": 0.08, "if_chat": 0.08, "agentic": 0.04, "code": 0.04, "math": 0.04},
}


def _normalize_tool_call(tc: Any) -> dict | None:
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = fn.get("name")
    if not name or not isinstance(name, str):
        return None
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    if not isinstance(args, (dict, str)):
        args = {}
    return {"function": {"name": name, "arguments": args}}


def normalize_messages_and_tools(
    raw_messages: list[dict],
    raw_tools: Any = None,
    max_rc_chars: int = 4500,
) -> tuple[list[dict], list[dict] | None] | None:
    """Normalize a conversation to our chat_template.jinja schema & enforce short reasoning."""
    if not raw_messages or not isinstance(raw_messages, list):
        return None

    tools = None
    if raw_tools:
        if isinstance(raw_tools, str):
            try:
                raw_tools = json.loads(raw_tools)
            except Exception:
                raw_tools = None
        if isinstance(raw_tools, list) and raw_tools:
            tools = raw_tools

    out_msgs = []
    has_assistant = False
    for m in raw_messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content")
        if isinstance(content, list):
            # Flatten OpenAI content-part lists
            parts = []
            for p in content:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        elif content is None:
            content = ""
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        if role == "assistant":
            rc = m.get("reasoning_content")
            if rc is None:
                rc = ""
            elif not isinstance(rc, str):
                rc = str(rc)
            # Extract inline <think>...</think> if present
            if not rc and "</think>" in content:
                pre, post = content.split("</think>", 1)
                rc = pre.split("<think>")[-1].strip()
                content = post.lstrip("\n")
            if len(rc) > max_rc_chars:
                return None  # Reject overly long R1 rambling traces!

            raw_tcs = m.get("tool_calls")
            tcs = []
            if isinstance(raw_tcs, list):
                for tc in raw_tcs:
                    ntc = _normalize_tool_call(tc)
                    if ntc is not None:
                        tcs.append(ntc)

            if not content.strip() and not tcs:
                continue
            msg = {"role": "assistant", "content": content, "reasoning_content": rc}
            if tcs:
                msg["tool_calls"] = tcs
            out_msgs.append(msg)
            has_assistant = True
        else:
            out_msgs.append({"role": role, "content": content})

    if not has_assistant or len(out_msgs) < 2:
        return None
    return out_msgs, tools


def tokenize_with_assistant_mask(
    tok,
    messages: list[dict],
    tools: list[dict] | None,
    im_start_id: int,
    im_end_id: int,
    assistant_prefix_ids: list[int],
) -> tuple[list[int], list[int]] | None:
    """Render conversation via chat_template and build fast, exact assistant-only loss mask.

    Returns (input_ids, loss_mask_01) where loss_mask_01[i] == 1 iff token i belongs to
    an assistant turn body or its closing `<|im_end|>` token (excluding `<|im_start|>assistant\\n`).
    """
    try:
        rendered = tok.apply_chat_template(
            messages,
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return None
    ids = tok.encode(rendered, add_special_tokens=False)
    if len(ids) < 16:
        return None

    n = len(ids)
    mask = [0] * n
    plen = len(assistant_prefix_ids)
    i = 0
    n_asst = 0
    while i < n:
        if ids[i] == im_start_id and ids[i : i + plen] == assistant_prefix_ids:
            j = i + plen
            while j < n:
                mask[j] = 1
                n_asst += 1
                if ids[j] == im_end_id:
                    # Also include trailing newline token after <|im_end|> if present
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    if n_asst < 4:
        return None
    return ids, mask


def load_local_zorai_and_msenv(
    tok,
    zorai_path: str | None,
    msenv3_path: str | None,
    im_start_id: int,
    im_end_id: int,
    asst_prefix_ids: list[int],
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    """Load strictly train-split local Zorai 32k gold trajectories and MSenv3 train examples."""
    zorai_docs: list[tuple[list[int], list[int]]] = []
    msenv_docs: list[tuple[list[int], list[int]]] = []

    if zorai_path and Path(zorai_path).exists():
        with open(zorai_path) as f:
            for line in f:
                row = json.loads(line)
                msgs = row.get("messages")
                tools = row.get("tools")
                norm = normalize_messages_and_tools(msgs, tools, max_rc_chars=4000)
                if norm is None:
                    continue
                res = tokenize_with_assistant_mask(tok, norm[0], norm[1], im_start_id, im_end_id, asst_prefix_ids)
                if res is not None:
                    zorai_docs.append(res)
        print(f"[local] Loaded {len(zorai_docs)} Zorai train trajectories from {zorai_path}", flush=True)

    if msenv3_path and Path(msenv3_path).exists():
        with open(msenv3_path) as f:
            for line in f:
                row = json.loads(line)
                msgs = row.get("messages")
                if not msgs:
                    continue
                tools = row.get("tools")
                norm = normalize_messages_and_tools(msgs, tools, max_rc_chars=3600)
                if norm is None:
                    continue
                res = tokenize_with_assistant_mask(tok, norm[0], norm[1], im_start_id, im_end_id, asst_prefix_ids)
                if res is not None:
                    msenv_docs.append(res)
        print(f"[local] Loaded {len(msenv_docs)} MSenv3 train trajectories from {msenv3_path}", flush=True)

    return zorai_docs, msenv_docs


def synthesize_multi_needle_doc(
    rng: random.Random,
    tok,
    haystack_chunks: list[str],
    target_tokens: int,
    im_start_id: int,
    im_end_id: int,
    asst_prefix_ids: list[int],
) -> tuple[list[int], list[int]] | None:
    """Build a realistic multi-turn long-context retrieval + synthesis trajectory at target_tokens.

    Uses real Nemotron prose/code paragraphs as haystack filler, plants 6-12 structured
    service/record needles across depths 5%-95%, and generates 3-5 multi-turn assistant Q&A
    exchanges (exact lookup, cross-depth comparison, aggregation, and absent-fact refusal)
    with crisp short `<think>` reasoning.
    """
    if not haystack_chunks:
        return None
    n_needles = 6 if target_tokens <= 32768 else (10 if target_tokens <= 131072 else 14)
    # Approximate chars needed (~3.6 chars/token)
    target_chars = int(target_tokens * 3.55)
    # Reserve ~2500 chars for the multi-turn Q&A tail
    body_chars = max(2000, target_chars - 3000)

    services = ["atlas", "beacon", "cipher", "delta", "ember", "forge", "glyph", "helix",
                "ion", "jade", "kestrel", "lumen", "mosaic", "nexus", "orbit", "prism",
                "quartz", "relay", "spire", "trident", "umbra", "vector", "warden", "zenith"]
    regions = ["eu-central-1", "us-east-2", "ap-south-1", "eu-west-2", "us-west-1"]
    chosen_svcs = rng.sample(services, n_needles)
    needles = []
    for idx, svc in enumerate(chosen_svcs):
        code = f"NB-{rng.randint(1000, 9999)}-{chr(65 + idx)}"
        port = rng.randint(7000, 9899)
        lat_ms = rng.randint(12, 480)
        reg = rng.choice(regions)
        needles.append({
            "service": svc,
            "code": code,
            "port": port,
            "lat_ms": lat_ms,
            "region": reg,
            "text": (
                f"\n[SERVICE REGISTRY ENTRY #{idx + 1}] "
                f"service={svc} | release_code={code} | port={port} | "
                f"p99_latency_ms={lat_ms} | primary_region={reg}\n"
            ),
        })

    # Assemble haystack with evenly spaced needles across 4%..96%
    segment_chars = body_chars // (n_needles + 1)
    parts = ["Below is an archive of technical notes, logs, and embedded service registry entries.\n\n"]
    for i in range(n_needles + 1):
        cur = 0
        while cur < segment_chars:
            chunk = haystack_chunks[rng.randrange(len(haystack_chunks))]
            parts.append(chunk)
            parts.append("\n\n")
            cur += len(chunk) + 2
        if i < n_needles:
            parts.append(needles[i]["text"])
    doc_text = "".join(parts)

    # Build 4 grounded Q&A turns touching early, middle, late, and cross-document needles
    early = needles[0]
    mid = needles[n_needles // 2]
    late = needles[-1]
    fastest = min(needles, key=lambda x: x["lat_ms"])
    slowest = max(needles, key=lambda x: x["lat_ms"])
    pair_a, pair_b = early, late
    lat_diff = abs(pair_a["lat_ms"] - pair_b["lat_ms"])
    higher = pair_a if pair_a["lat_ms"] >= pair_b["lat_ms"] else pair_b

    messages = [
        {"role": "system", "content": "You are a precise technical assistant. Answer strictly from the provided archive."},
        {
            "role": "user",
            "content": (
                f"{doc_text}\n\n"
                f"Question 1: What are the release_code, port, and primary_region for service `{early['service']}`?"
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": (
                f"Locate SERVICE REGISTRY ENTRY for `{early['service']}` near the start of the archive: "
                f"release_code={early['code']}, port={early['port']}, primary_region={early['region']}."
            ),
            "content": (
                f"For `{early['service']}`:\n"
                f"- **release_code:** `{early['code']}`\n"
                f"- **port:** `{early['port']}`\n"
                f"- **primary_region:** `{early['region']}`"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question 2: Compare `p99_latency_ms` between `{pair_a['service']}` and `{pair_b['service']}`. "
                f"Which one is higher and by how many milliseconds?"
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": (
                f"`{pair_a['service']}` has p99_latency_ms={pair_a['lat_ms']} ms; "
                f"`{pair_b['service']}` has p99_latency_ms={pair_b['lat_ms']} ms. "
                f"Difference = |{pair_a['lat_ms']} - {pair_b['lat_ms']}| = {lat_diff} ms; higher is `{higher['service']}`."
            ),
            "content": (
                f"`{pair_a['service']}` has `p99_latency_ms = {pair_a['lat_ms']} ms` and "
                f"`{pair_b['service']}` has `p99_latency_ms = {pair_b['lat_ms']} ms`. "
                f"`{higher['service']}` is higher by **{lat_diff} ms**."
            ),
        },
        {
            "role": "user",
            "content": f"Question 3: What is the release_code for `{mid['service']}`, and which service in the entire archive has the lowest p99_latency_ms?",
        },
        {
            "role": "assistant",
            "reasoning_content": (
                f"`{mid['service']}` has release_code={mid['code']}. "
                f"Checking all {n_needles} registry entries: lowest latency is `{fastest['service']}` at {fastest['lat_ms']} ms "
                f"(highest is `{slowest['service']}` at {slowest['lat_ms']} ms)."
            ),
            "content": (
                f"- `{mid['service']}` release_code: `{mid['code']}`\n"
                f"- Lowest p99_latency_ms: **`{fastest['service']}`** (`{fastest['lat_ms']} ms`, port `{fastest['port']}`)"
            ),
        },
        {
            "role": "user",
            "content": "Question 4: What is the port for service `phantom_db`?",
        },
        {
            "role": "assistant",
            "reasoning_content": "Scan all service registry entries: `phantom_db` is not listed anywhere in the archive.",
            "content": "The archive does not contain any registry entry for `phantom_db`.",
        },
    ]

    res = tokenize_with_assistant_mask(tok, messages, None, im_start_id, im_end_id, asst_prefix_ids)
    if res is None:
        return None
    ids, mask = res
    if len(ids) > target_tokens:
        # Trim slightly if over budget while preserving the entire Q&A tail!
        # Find where Question 1 starts and trim excess filler right before it.
        excess = len(ids) - target_tokens + 64
        # Keep first 12% of doc + skip excess in the middle-first segment? Safer: only accept if <= target_tokens
        if excess > 0:
            return None
    return ids, mask


def pack_documents_into_blocks(
    docs: list[tuple[list[int], list[int]]],
    seq_len: int,
    pad_id: int,
    rng: random.Random,
    target_tokens: int,
) -> list[dict[str, np.ndarray]]:
    """Pack variable-length tokenized docs into fixed `seq_len` blocks with 32-pad Conv1d isolation.

    Each block stores:
      - `input_ids`: int32[seq_len]
      - `loss_mask`: uint8[seq_len]  (1 on assistant tokens, 0 elsewhere)
      - `padding_mask`: uint8[seq_len] (1 on real doc tokens, 0 on 32-pad separators & trailing pad)
      - `position_ids`: int32[seq_len] (resets to 0 at every packed doc start)
      - `cu_seqlens`: int32[n_segs + 1] (exact FlashAttention varlen boundaries; separator gaps are
        their own tiny masked segments or excluded by causal varlen boundaries!)
    """
    if not docs:
        return []
    n_blocks_target = max(1, target_tokens // seq_len)
    blocks: list[dict[str, np.ndarray]] = []
    order = list(range(len(docs)))
    rng.shuffle(order)
    ptr = 0

    def next_doc():
        nonlocal ptr
        if ptr >= len(order):
            rng.shuffle(order)
            ptr = 0
        d = docs[order[ptr]]
        ptr += 1
        return d

    for _ in range(n_blocks_target):
        inp = np.full(seq_len, pad_id, dtype=np.int32)
        lmask = np.zeros(seq_len, dtype=np.uint8)
        pmask = np.zeros(seq_len, dtype=np.uint8)
        pos = np.zeros(seq_len, dtype=np.int32)
        cu = [0]

        cursor = 0
        placed_any = False
        tries = 0
        while cursor < seq_len - 64 and tries < 24:
            ids, m = next_doc()
            tries += 1
            if len(ids) > seq_len:
                if not placed_any:
                    # Truncate only as last resort if a single doc slightly exceeds seq_len
                    ids = ids[:seq_len]
                    m = m[:seq_len]
                else:
                    continue
            gap = CONV_PAD_GAP if placed_any else 0
            if cursor + gap + len(ids) > seq_len:
                if not placed_any:
                    ids = ids[:seq_len]
                    m = m[:seq_len]
                    gap = 0
                else:
                    continue
            if gap > 0:
                # 32-token zero-masked separator flushes all dilated Conv1d taps!
                # Also give the separator its own varlen segment so attention never crosses it.
                cursor += gap
                cu.append(cursor)
            L = len(ids)
            inp[cursor : cursor + L] = ids
            lmask[cursor : cursor + L] = m
            pmask[cursor : cursor + L] = 1
            pos[cursor : cursor + L] = np.arange(L, dtype=np.int32)
            cursor += L
            cu.append(cursor)
            placed_any = True
            tries = 0
            if seq_len - cursor < 128:
                break

        if cursor < seq_len:
            cu.append(seq_len)

        if int(lmask.sum()) == 0:
            continue
        blocks.append({
            "input_ids": inp,
            "loss_mask": lmask,
            "padding_mask": pmask,
            "position_ids": pos,
            "cu_seqlens": np.asarray(cu, dtype=np.int32),
        })
    return blocks


def _stream_one_source(work_args):
    """Worker process: stream, filter, and tokenize one NVIDIA Nemotron SFT split."""
    (tag, cat, repo, cfg, split, max_rc, max_scan, target_keep, model_dir, im_start_id, im_end_id, asst_prefix_ids) = work_args
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    t0 = time.time()
    kept_docs: list[tuple[list[int], list[int]]] = []
    chunks: list[str] = []
    scanned = 0
    print(f"[stream] START {tag:16s} ({repo} / {cfg} / {split}) target={target_keep}", flush=True)
    try:
        ds = load_dataset(repo, cfg, split=split, streaming=True)
        for row in ds:
            scanned += 1
            msgs = row.get("messages")
            tools = row.get("tools")
            norm = normalize_messages_and_tools(msgs, tools, max_rc_chars=max_rc)
            if norm is not None:
                res = tokenize_with_assistant_mask(
                    tok, norm[0], norm[1], im_start_id, im_end_id, asst_prefix_ids
                )
                if res is not None:
                    kept_docs.append(res)
                    if len(chunks) < 600:
                        for m in norm[0]:
                            c = m.get("content") or ""
                            if 300 <= len(c) <= 4000 and "<tool_call>" not in c:
                                chunks.append(c)
                                if len(chunks) >= 600:
                                    break
            if len(kept_docs) >= target_keep or scanned >= max_scan:
                break
    except Exception as e:
        print(f"[warn] {tag} failed after {len(kept_docs)}/{scanned}: {type(e).__name__}: {str(e)[:180]}", flush=True)
    print(f"[stream] DONE  {tag:16s} kept={len(kept_docs):5d} / scanned={scanned:5d} ({time.time()-t0:.1f}s)", flush=True)
    return tag, cat, kept_docs, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/mnt/e/gitlab/ai/grpo-llm-evaluator/models/neuroblast-v4.1-450M-base")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--zorai-demos", default="/mnt/e/gitlab/ai/grpo-llm-evaluator/runs/zorai_teacher_train120/teacher_demos.jsonl")
    ap.add_argument("--msenv3-train", default="/mnt/e/gitlab/ai/grpo-llm-evaluator/data/msenv3/train.jsonl")
    ap.add_argument("--total-tokens", type=int, default=500_000_000, help="Total curriculum tokens across all 6 stages")
    ap.add_argument("--workers", type=int, default=13, help="Parallel worker processes for HF streaming + tokenization")
    ap.add_argument("--smoke", action="store_true", help="Fast tiny corpus (~2M tokens, 2k/4k/16k) for local/CI verification")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 65537
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    asst_prefix_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    print(f"[init] pad={pad_id} im_start={im_start_id} im_end={im_end_id} asst_prefix={asst_prefix_ids}", flush=True)

    # 1. Load local gold datasets (strictly train splits!)
    zorai_docs, msenv_docs = load_local_zorai_and_msenv(
        tok, args.zorai_demos, args.msenv3_train, im_start_id, im_end_id, asst_prefix_ids
    )

    # 2. Stream NVIDIA Nemotron SFT datasets in parallel across all available CPU cores!
    from concurrent.futures import ProcessPoolExecutor

    by_cat: dict[str, list[tuple[list[int], list[int]]]] = defaultdict(list)
    by_cat["zorai"] = zorai_docs
    if msenv_docs:
        by_cat["msenv"] = msenv_docs
    haystack_chunks: list[str] = []

    sources = NEMOTRON_SOURCES[:4] if args.smoke else NEMOTRON_SOURCES
    work_items = []
    for tag, cat, repo, cfg, split, max_rc, max_scan, target_keep in sources:
        if args.smoke:
            max_scan = min(max_scan, 120)
            target_keep = min(target_keep, 40)
        work_items.append((
            tag, cat, repo, cfg, split, max_rc, max_scan, target_keep,
            args.model_dir, im_start_id, im_end_id, asst_prefix_ids,
        ))

    n_workers = min(args.workers, len(work_items), os.cpu_count() or 4)
    print(f"[stream] Launching {len(work_items)} Nemotron streams across {n_workers} parallel workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for tag, cat, kept_docs, chunks in pool.map(_stream_one_source, work_items):
            by_cat[cat].extend(kept_docs)
            if len(haystack_chunks) < 7000:
                haystack_chunks.extend(chunks)

    # Ensure haystack_chunks has fallback text if smoke mode had few prose chunks
    if len(haystack_chunks) < 50:
        for i in range(100):
            haystack_chunks.append(
                f"Engineering report section {i}: distributed storage throughput remained steady at "
                f"{120 + (i * 17) % 400} MB/s across {4 + i % 12} nodes with checkpoint interval {30 + i % 60}s."
            )

    # Print category length stats
    print("\n=== Harvested Category Summary ===", flush=True)
    for cat, items in sorted(by_cat.items()):
        if not items:
            continue
        lens = sorted(len(x[0]) for x in items)
        print(
            f"  {cat:14s}: n={len(items):6d}  tok[p50={lens[len(lens)//2]:6d} p90={lens[int(len(lens)*0.9)]:6d} max={lens[-1]:6d}]",
            flush=True,
        )

    # 3. Build stage-by-stage packed shards (2k -> 4k -> 16k -> 32k -> 128k -> 256k)
    stages = STAGE_SPECS[:3] if args.smoke else STAGE_SPECS
    total_toks = 2_000_000 if args.smoke else args.total_tokens
    weight_sum = sum(s[3] for s in stages)
    manifest = {"model_dir": args.model_dir, "total_tokens_target": total_toks, "stages": []}

    for stage_name, seq_len, rope_theta, frac in stages:
        stage_toks = int(total_toks * (frac / weight_sum))
        # Ensure at least a few blocks even in smoke mode
        stage_toks = max(stage_toks, seq_len * (4 if args.smoke else 8))
        mix = STAGE_MIX[stage_name]

        # Synthesize fresh multi-depth needle retrieval docs for 16k+ stages!
        niah_docs: list[tuple[list[int], list[int]]] = []
        if "synth_niah" in mix:
            niah_toks_need = int(stage_toks * mix["synth_niah"])
            n_niah_target = max(4 if args.smoke else 32, min(400, (niah_toks_need // seq_len) + 4))
            print(f"[{stage_name}] Synthesizing {n_niah_target} multi-needle retrieval docs at ~{seq_len} tok...", flush=True)
            attempts = 0
            while len(niah_docs) < n_niah_target and attempts < n_niah_target * 3:
                attempts += 1
                # Vary length between 75% and 96% of seq_len so needles span full depth
                tgt = int(seq_len * rng.uniform(0.72, 0.94))
                d = synthesize_multi_needle_doc(
                    rng, tok, haystack_chunks, tgt, im_start_id, im_end_id, asst_prefix_ids
                )
                if d is not None:
                    niah_docs.append(d)
            print(f"[{stage_name}] Synthesized {len(niah_docs)} multi-needle docs.", flush=True)

        # Build weighted pool of docs for this stage
        stage_pool: list[tuple[list[int], list[int]]] = []
        cat_counts: dict[str, int] = {}
        for cat, w in mix.items():
            pool = niah_docs if cat == "synth_niah" else by_cat.get(cat, [])
            if not pool:
                continue
            # Filter to docs that fit cleanly into this stage's seq_len (with small tolerance)
            eligible = [d for d in pool if len(d[0]) <= seq_len]
            if not eligible:
                # For long-context stages where some SWE/Zorai docs slightly exceed, allow truncation fallback
                eligible = sorted(pool, key=lambda d: len(d[0]))[: max(8, len(pool) // 4)]
            # Sample proportional to token budget `stage_toks * w`
            cat_tok_budget = int(stage_toks * w)
            acc = 0
            picked = 0
            while acc < cat_tok_budget:
                d = eligible[rng.randrange(len(eligible))]
                stage_pool.append(d)
                acc += min(len(d[0]), seq_len) + CONV_PAD_GAP
                picked += 1
            cat_counts[cat] = picked

        blocks = pack_documents_into_blocks(stage_pool, seq_len, pad_id, rng, stage_toks)
        shard_path = out_dir / f"{stage_name}.pt"
        torch.save(blocks, shard_path)
        actual_toks = len(blocks) * seq_len
        asst_toks = sum(int(b["loss_mask"].sum()) for b in blocks)
        info = {
            "name": stage_name,
            "seq_len": seq_len,
            "rope_theta": rope_theta,
            "num_blocks": len(blocks),
            "total_tokens": actual_toks,
            "assistant_tokens": asst_toks,
            "assistant_frac": round(asst_toks / max(1, actual_toks), 4),
            "shard": shard_path.name,
            "cat_docs": cat_counts,
        }
        manifest["stages"].append(info)
        print(
            f"[{stage_name:11s}] saved {len(blocks):5d} blocks x {seq_len:6d} = {actual_toks/1e6:6.2f}M tok "
            f"(asst={asst_toks/1e6:5.2f}M, {info['assistant_frac']*100:.1f}%) -> {shard_path.name}",
            flush=True,
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[DONE] Built corpus in {time.time() - t_start:.1f}s -> {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
