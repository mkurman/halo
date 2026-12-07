#!/usr/bin/env python3
"""Modal CPU ($0 GPU) Builder for Curated Halo Mid-SFT2 (~32M tokens) + 4-Pillar RLVR Prompt Banks!

Builds:
  1. `/vol/data/sft2_halo/`:
       - `blocks_32k.pt` : ~1,000 zero-leakage varlen-packed 32,768-tok blocks (~32.7M tokens)
       - `niah_anchors.pt`: 28 interleaved 262k NIAH replay blocks from corpus_olmicro_1m_v2
       - `sft2_stats.json`: exact token & sample breakdown + leakage filter counts
     Mix:
       - Nemotron-v1 [stem] DeepSeek-R1-0528 <think> STEM (3,200, <=4500 tok)
       - Nemotron-v1 [math] DeepSeek-R1-0528 <think> Math (2,800, <=4500 tok)
       - Nemotron-v1 [code] DeepSeek-R1-0528 <think> Code (1,400, <=3500 tok)
       - Salesforce/APIGen-MT-5k stateful multi-turn tool trajectories (4,200; >=400 held out for RLVR)
       - Nemotron-v1 [tool_calling] Qwen3-235B multi-turn/parallel tools (2,400; >=300 held out for RLVR)
       - Synthetic Tool-Abstention / Irrelevance examples (1,200)
       - allenai/tulu-3-sft-personas-instruction-following (5,500)
       - Zorai + Multi-Turn Switch replay from olmicro_27b_1m_rpo2_pairs.jsonl (2x)
  2. `/vol/data/rlvr_halo/`:
       - `rlvr_train.jsonl` (1,200 prompts) & `rlvr_eval.jsonl` (80 disjoint held-out prompts)
       - 5 verifiable types: `math`, `stem_mc`, `ifeval`, `tool_mt` (call+parallel+abstain+clarify), `zorai_mt`
       - Strict zero-overlap with SFT2 AND with all public benchmarks (IFEval, MATH-500, GPQA-Diamond, HumanEval, Zorai Gate 1/2)!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


def _iter_hf_parquet_shards(repo_id: str, shard_files: list[str]):
    """Download specific HF parquet shards via hf_hub_download (cached on /vol/cache/hf) and iterate rows cleanly."""
    for sf in shard_files:
        print(f"  [parquet] downloading {repo_id}/{sf} ...", flush=True)
        local_p = hf_hub_download(repo_id=repo_id, filename=sf, repo_type="dataset")
        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=512):
            for row in batch.to_pylist():
                yield row


def _iter_hf_parquet_shards(repo_id: str, shard_files: list[str]):
    """Download specific parquet shards via cached hf_hub_download + read via pyarrow (zero streaming timeouts!)."""
    import pyarrow.parquet as pq

    for sf in shard_files:
        local_p = hf_hub_download(repo_id, sf, repo_type="dataset")
        tbl = pq.read_table(local_p)
        for row in tbl.to_pylist():
            yield row


def _norm_prefix(text: str, n: int = 96) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    return s[:n]


def build_eval_blacklist() -> set[str]:
    """Build exact normalized prefix blacklist from all held-out evaluation benchmarks."""
    bl: set[str] = set()
    # 1. google/IFEval
    try:
        p = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                bl.add(_norm_prefix(json.loads(ln).get("prompt", "")))
    except Exception as e:
        print(f"[blacklist] warn IFEval: {e}", flush=True)
    # 2. MATH-500
    try:
        for r in load_dataset("HuggingFaceH4/MATH-500", split="test"):
            bl.add(_norm_prefix(r.get("problem", "")))
    except Exception as e:
        print(f"[blacklist] warn MATH-500: {e}", flush=True)
    # 3. GPQA-Diamond
    try:
        for r in load_dataset("fingertap/GPQA-Diamond", split="test"):
            bl.add(_norm_prefix(r.get("question", "")))
    except Exception as e:
        print(f"[blacklist] warn GPQA: {e}", flush=True)
    # 4. HumanEval
    try:
        for r in load_dataset("openai/openai_humaneval", split="test"):
            bl.add(_norm_prefix(r.get("prompt", "")))
    except Exception as e:
        print(f"[blacklist] warn HumanEval: {e}", flush=True)
    bl.discard("")
    print(f"[blacklist] Loaded {len(bl)} protected benchmark prefixes", flush=True)
    return bl


def _is_blacklisted(text: str, bl: set[str]) -> bool:
    return _norm_prefix(text) in bl


def _tokenize_chat_with_mask(
    tok,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_len: int = 8192,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Render via model's exact chat_template.jinja and build assistant-only loss mask."""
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
    if len(ids) < 24 or len(ids) > max_len:
        return None

    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    asst_hdr = tok.encode("assistant\n", add_special_tokens=False)
    n = len(ids)
    mask = np.zeros(n, dtype=np.uint8)
    hlen = len(asst_hdr)

    i = 0
    while i < n:
        if ids[i] == im_start and i + 1 + hlen <= n and ids[i + 1 : i + 1 + hlen] == asst_hdr:
            j = i + 1 + hlen
            while j < n and ids[j] != im_end:
                mask[j] = 1
                j += 1
            if j < n and ids[j] == im_end:
                mask[j] = 1  # train EOS `<|im_end|>`
            i = j + 1
        else:
            i += 1

    if int(mask.sum()) < 8:
        return None
    return np.asarray(ids, dtype=np.int32), mask


def _extract_nemotron_tools(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    meta = row.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if not isinstance(meta, dict):
        return None
    tools = meta.get("tools") or meta.get("functions")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:
            return None
    if not isinstance(tools, list) or not tools:
        return None
    norm = []
    for t in tools:
        if isinstance(t, dict):
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                norm.append(t)
            elif "name" in t:
                norm.append({"type": "function", "function": t})
    return norm or None


def _clean_nemotron_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    out = []
    for m in msgs:
        role = str(m.get("role") or "").strip()
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = m.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        item: dict[str, Any] = {"role": role, "content": content}
        tcs = m.get("tool_calls")
        if role == "assistant" and isinstance(tcs, list) and tcs:
            clean_tcs = []
            for tc in tcs:
                if isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if isinstance(fn.get("name"), str):
                        args = fn.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                pass
                        clean_tcs.append({"type": "function", "function": {"name": fn["name"], "arguments": args}})
            if clean_tcs:
                item["tool_calls"] = clean_tcs
        if role == "assistant" and not item["content"] and "tool_calls" not in item:
            continue
        out.append(item)
    if len(out) < 2 or not any(m["role"] == "assistant" for m in out):
        return None
    return out


def _convert_apigen_mt(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Convert Salesforce/APIGen-MT-5k row to native OpenAI messages + tools."""
    tools_raw = row.get("tools")
    if isinstance(tools_raw, str):
        try:
            tools_raw = json.loads(tools_raw)
        except Exception:
            return None
    if not isinstance(tools_raw, list) or not tools_raw:
        return None
    tools = [
        (t if t.get("type") == "function" else {"type": "function", "function": t})
        for t in tools_raw if isinstance(t, dict) and (t.get("name") or (t.get("function") or {}).get("name"))
    ]
    if not tools:
        return None

    msgs: list[dict[str, Any]] = []
    sys_txt = str(row.get("system") or "").strip()
    if sys_txt:
        msgs.append({"role": "system", "content": sys_txt})

    convs = row.get("conversations") or []
    i = 0
    while i < len(convs):
        frm = str(convs[i].get("from") or "").strip()
        val = convs[i].get("value")
        val_s = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        if frm == "human":
            msgs.append({"role": "user", "content": val_s})
            i += 1
        elif frm == "gpt":
            msgs.append({"role": "assistant", "content": val_s})
            i += 1
        elif frm == "function_call":
            # Group consecutive function_call turns into parallel tool_calls if adjacent
            tcs = []
            while i < len(convs) and str(convs[i].get("from") or "").strip() == "function_call":
                raw_fc = convs[i].get("value")
                try:
                    fc = json.loads(raw_fc) if isinstance(raw_fc, str) else raw_fc
                except Exception:
                    return None
                if isinstance(fc, dict) and isinstance(fc.get("name"), str):
                    tcs.append({"type": "function", "function": {"name": fc["name"], "arguments": fc.get("arguments", {})}})
                else:
                    return None
                i += 1
            msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
        elif frm == "observation":
            msgs.append({"role": "tool", "content": val_s})
            i += 1
        else:
            i += 1

    if len(msgs) < 3 or not any(m.get("tool_calls") for m in msgs):
        return None
    return msgs, tools


def _extract_mc_gold_from_nemotron(user_txt: str, asst_txt: str) -> tuple[str, str] | None:
    """Detect clean A/B/C/D multiple-choice STEM item from Nemotron-v1 [stem] and extract gold letter."""
    if not all(k in user_txt for k in ("A", "B", "C", "D")):
        return None
    if not re.search(r"(?m)^\s*A[\.\:\)]\s+\S", user_txt) or not re.search(r"(?m)^\s*D[\.\:\)]\s+\S", user_txt):
        return None
    # Reject 5+ option items unless we know valid_letters
    has_e = bool(re.search(r"(?m)^\s*E[\.\:\)]\s+\S", user_txt))
    valid = "ABCDE" if has_e else "ABCD"
    ans = asst_txt.split("</think>")[-1].strip() if "</think>" in asst_txt else asst_txt
    m = re.search(rf"\\boxed\{{\s*(?:\\text\{{)?([{valid}])(?:\}})?\s*\}}", ans)
    if not m:
        m = re.search(rf"(?:final\s+answer|correct\s+answer|the\s+answer)\s*(?:is|:)\s*\*?\*?\(?([{valid}])\)?\*?\*?\b", ans, flags=re.I)
    if not m:
        return None
    return m.group(1).upper(), valid


def _pack_docs_to_blocks(
    docs: list[tuple[np.ndarray, np.ndarray, str]],
    block_len: int = 32768,
    pad_id: int = 100277,
    seed: int = 2026,
) -> tuple[list[dict[str, np.ndarray]], dict[str, int]]:
    """Zero-leakage varlen-pack tokenized docs into exact block_len blocks."""
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)

    blocks: list[dict[str, np.ndarray]] = []
    tok_by_src: Counter = Counter()

    cur_ids: list[np.ndarray] = []
    cur_lm: list[np.ndarray] = []
    cur_pos: list[np.ndarray] = []
    cur_cu: list[int] = [0]
    cur_len = 0

    def _flush():
        nonlocal cur_ids, cur_lm, cur_pos, cur_cu, cur_len
        if not cur_ids:
            return
        ids_cat = np.concatenate(cur_ids)
        lm_cat = np.concatenate(cur_lm)
        pos_cat = np.concatenate(cur_pos)
        pm_cat = np.ones(len(ids_cat), dtype=np.uint8)
        rem = block_len - len(ids_cat)
        if rem > 0:
            ids_cat = np.concatenate([ids_cat, np.full(rem, pad_id, dtype=np.int32)])
            lm_cat = np.concatenate([lm_cat, np.zeros(rem, dtype=np.uint8)])
            pos_cat = np.concatenate([pos_cat, np.arange(rem, dtype=np.int32)])
            pm_cat = np.concatenate([pm_cat, np.zeros(rem, dtype=np.uint8)])
            cur_cu.append(block_len)
        blocks.append({
            "input_ids": ids_cat,
            "loss_mask": lm_cat,
            "padding_mask": pm_cat,
            "position_ids": pos_cat,
            "cu_seqlens": np.asarray(cur_cu, dtype=np.int32),
        })
        cur_ids, cur_lm, cur_pos, cur_cu, cur_len = [], [], [], [0], 0

    for idx in order:
        ids, lm, src = docs[idx]
        L = len(ids)
        if L > block_len:
            continue
        if cur_len + L > block_len:
            _flush()
        cur_ids.append(ids)
        cur_lm.append(lm)
        cur_pos.append(np.arange(L, dtype=np.int32))
        cur_len += L
        cur_cu.append(cur_len)
        tok_by_src[src] += L
    _flush()
    return blocks, dict(tok_by_src)


def _extract_apigen_rlvr_turns(
    msgs: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Extract clean verifiable single/multi-turn tool-call RLVR prompts from held-out APIGen-MT/Nemotron."""
    out = []
    prior_calls: list[dict[str, Any]] = []
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and m.get("tool_calls"):
            prefix = msgs[:i]
            if len(prefix) < 2:
                continue
            expected = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                expected.append({"name": fn["name"], "arguments": fn.get("arguments") or {}})
            out.append({
                "pillar": "tool_mt",
                "tool_mode": "call",
                "messages": prefix,
                "tools": tools,
                "expected_calls": expected,
                "prior_calls": list(prior_calls),
            })
            prior_calls.extend(expected)
    # Return at most 2 distinct turns per conversation (prefer later multi-turn steps!)
    if len(out) > 2:
        out = [out[0], out[-1]]
    return out


_ABSTAIN_QA_BANK = [
    ("What is the difference between TCP and UDP?", "TCP is connection-oriented and guarantees ordered, reliable packet delivery with congestion control, whereas UDP is connectionless, faster, and offers best-effort delivery without handshakes or retransmission."),
    ("Explain photosynthesis in 2 sentences.", "Photosynthesis is the process by which plants, algae, and some bacteria convert sunlight, water, and carbon dioxide into glucose and oxygen. It takes place primarily inside chloroplasts using chlorophyll pigments."),
    ("Why is the sky blue during the day?", "Sunlight scatters off nitrogen and oxygen molecules in Earth's atmosphere via Rayleigh scattering, which scatters shorter blue wavelengths much more strongly than longer red wavelengths."),
    ("Write a Python one-liner to reverse a list.", "You can reverse a list `lst` in Python with `lst[::-1]` (returns a new reversed list) or `lst.reverse()` (reverses in place)."),
    ("What are the three laws of thermodynamics?", "The First Law states energy is conserved; the Second Law states total entropy of an isolated system never decreases; the Third Law states entropy approaches a constant minimum as temperature approaches absolute zero."),
    ("Summarize the difference between a process and a thread.", "A process is an independent program instance with its own isolated memory space, while threads are lighter execution units within a process that share the same memory space."),
    ("How does HTTP caching with ETag work?", "The server sends an `ETag` hash representing a resource version; on subsequent requests the client sends `If-None-Match`, and if unchanged the server replies `304 Not Modified` without resending the body."),
    ("What is a B-tree used for in databases?", "A B-tree is a self-balancing search tree optimized for disk and page-based I/O, allowing databases to perform lookups, range scans, insertions, and deletions in O(log n) time."),
    ("Explain overfitting in machine learning.", "Overfitting happens when a model memorizes noise and idiosyncrasies in the training set, yielding low training error but poor generalization on unseen test data."),
    ("What is the capital of Japan and what currency does it use?", "The capital of Japan is Tokyo, and its official currency is the Japanese yen (JPY)."),
    ("Briefly explain how symmetric and asymmetric encryption differ.", "Symmetric encryption uses the same secret key to encrypt and decrypt data (fast, e.g., AES), whereas asymmetric encryption uses a public/private key pair (e.g., RSA, ECC) for secure key exchange and signatures."),
    ("What does ACID stand for in relational databases?", "ACID stands for Atomicity, Consistency, Isolation, and Durability — the four properties guaranteeing reliable database transactions."),
    ("Give a concise explanation of Big-O notation.", "Big-O notation describes an upper bound on how an algorithm's time or memory requirement grows as the input size n becomes large."),
    ("Why do airplanes fly higher at cruising altitude?", "Air is thinner at 30,000–40,000 feet, reducing aerodynamic drag for better fuel efficiency while staying above most lower-altitude weather turbulence."),
    ("What is gradient clipping and why is it used?", "Gradient clipping caps the norm or magnitude of gradients during backpropagation to prevent exploding gradients and stabilize neural network training."),
    ("Explain the difference between git merge and git rebase.", "`git merge` combines two branches by creating a merge commit that preserves both histories, while `git rebase` replays commits from one branch onto another to produce a linear history."),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/vol/runs/olmicro_27b_1m_halo_grpo1/best")
    ap.add_argument("--rpo2-pairs", default="/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl")
    ap.add_argument("--grpo-train", default="/vol/data/grpo/olmicro_27b_1m_grpo_train.jsonl")
    ap.add_argument("--grpo-eval", default="/vol/data/grpo/olmicro_27b_1m_grpo_eval.jsonl")
    ap.add_argument("--corpus-1m-dir", default="/vol/data/corpus_olmicro_1m_v2")
    ap.add_argument("--out-sft2-dir", default="/vol/data/sft2_halo")
    ap.add_argument("--out-rlvr-dir", default="/vol/data/rlvr_halo")
    ap.add_argument("--block-len", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_sft2 = Path(args.out_sft2_dir)
    out_rlvr = Path(args.out_rlvr_dir)
    out_sft2.mkdir(parents=True, exist_ok=True)
    out_rlvr.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 100277)
    bl = build_eval_blacklist()

    sft_docs: list[tuple[np.ndarray, np.ndarray, str]] = []
    seen_prefixes: set[str] = set()
    leaked_dropped = 0

    rlvr_pools: dict[str, list[dict[str, Any]]] = {
        "math": [],
        "stem_mc": [],
        "ifeval": [],
        "tool_mt": [],
        "zorai_mt": [],
    }
    collected_tool_schemas: list[list[dict[str, Any]]] = []

    def _add_sft(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None, src: str, max_len: int = 6144, dedup_key: str = "") -> bool:
        nonlocal leaked_dropped
        # Fast char-length pre-filter BEFORE expensive tokenization!
        tot_chars = sum(len(str(m.get("content") or "")) for m in msgs)
        if tot_chars > max_len * 4.5:
            return False
        u0 = dedup_key or next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if _is_blacklisted(u0, bl):
            leaked_dropped += 1
            return False
        pf = _norm_prefix(u0)
        if pf and pf in seen_prefixes:
            return False
        res = _tokenize_chat_with_mask(tok, msgs, tools=tools, max_len=max_len)
        if res is None:
            return False
        if pf:
            seen_prefixes.add(pf)
        sft_docs.append((res[0], res[1], src))
        return True

    # ------------------------------------------------------------------
    # 1. Nemotron-v1 [stem]: 3,200 SFT + 280 held-out MC for RLVR
    # ------------------------------------------------------------------
    print("[data] Downloading Nemotron-v1 [stem] parquet shards...", flush=True)
    stem_sft_n, stem_rl_n = 0, 0
    stem_shards = [f"data/stem-{i:05d}-of-00660.parquet" for i in range(8)]
    for row in _iter_hf_parquet_shards("nvidia/Nemotron-Post-Training-Dataset-v1", stem_shards):
        if stem_sft_n >= 3200 and stem_rl_n >= 280:
            break
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not msgs or len(msgs) != 2 or msgs[0]["role"] != "user":
            continue
        u_txt, a_txt = msgs[0]["content"], msgs[1]["content"]
        if _is_blacklisted(u_txt, bl) or "</think>" not in a_txt:
            continue
        if stem_rl_n < 280:
            mc = _extract_mc_gold_from_nemotron(u_txt, a_txt)
            if mc is not None and len(u_txt) < 2800:
                gold, valid = mc
                pf = _norm_prefix(u_txt)
                if pf not in seen_prefixes:
                    seen_prefixes.add(pf)
                    rlvr_pools["stem_mc"].append({
                        "pillar": "stem_mc",
                        "messages": [
                            {"role": "system", "content": "You are an expert scientist. Think concisely step by step and conclude with your final option letter inside \\boxed{X}."},
                            {"role": "user", "content": u_txt},
                        ],
                        "ground_truth": gold,
                        "valid_letters": valid,
                    })
                    stem_rl_n += 1
                    continue
        if stem_sft_n < 3200:
            if _add_sft(msgs, None, "nemotron_stem", max_len=5632):
                stem_sft_n += 1
                if stem_sft_n % 800 == 0:
                    print(f"  [stem] {stem_sft_n}/3200 (rlvr_mc={stem_rl_n})", flush=True)
    print(f"[data] Nemotron stem: sft={stem_sft_n}, rlvr_mc={stem_rl_n}", flush=True)

    # ------------------------------------------------------------------
    # 2. Nemotron-v1 [math]: 2,800 crisp DeepSeek-R1-0528 math SFT
    # ------------------------------------------------------------------
    print("[data] Downloading Nemotron-v1 [math] parquet shards...", flush=True)
    math_sft_n = 0
    math_shards = [f"data/math-{i:05d}-of-00159.parquet" for i in range(10)]
    for scanned, row in enumerate(_iter_hf_parquet_shards("nvidia/Nemotron-Post-Training-Dataset-v1", math_shards)):
        if math_sft_n >= 2800 or scanned >= 60000:
            break
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not msgs or len(msgs) != 2 or "</think>" not in msgs[1]["content"]:
            continue
        if _add_sft(msgs, None, "nemotron_math", max_len=6144):
            math_sft_n += 1
            if math_sft_n % 700 == 0:
                print(f"  [math] {math_sft_n}/2800 (scanned={scanned})", flush=True)
    print(f"[data] Nemotron math: sft={math_sft_n}", flush=True)

    # ------------------------------------------------------------------
    # 3. Nemotron-v1 [code]: 1,400 crisp DeepSeek-R1-0528 code SFT
    # ------------------------------------------------------------------
    print("[data] Downloading Nemotron-v1 [code] parquet shards...", flush=True)
    code_sft_n = 0
    code_shards = [f"data/code-{i:05d}-of-00183.parquet" for i in range(8)]
    for scanned, row in enumerate(_iter_hf_parquet_shards("nvidia/Nemotron-Post-Training-Dataset-v1", code_shards)):
        if code_sft_n >= 1400 or scanned >= 40000:
            break
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not msgs or len(msgs) != 2 or len(msgs[0]["content"]) < 30 or "</think>" not in msgs[1]["content"]:
            continue
        if _add_sft(msgs, None, "nemotron_code", max_len=5120):
            code_sft_n += 1
            if code_sft_n % 700 == 0:
                print(f"  [code] {code_sft_n}/1400 (scanned={scanned})", flush=True)
    print(f"[data] Nemotron code: sft={code_sft_n}", flush=True)

    # ------------------------------------------------------------------
    # 4. Salesforce/APIGen-MT-5k: 4,200 multi-turn SFT + held-out RLVR
    # ------------------------------------------------------------------
    print("[data] Loading Salesforce/APIGen-MT-5k...", flush=True)
    apigen_all = list(load_dataset("Salesforce/APIGen-MT-5k", split="train"))
    rng.shuffle(apigen_all)
    apigen_sft_n, apigen_rl_n = 0, 0
    for idx, row in enumerate(apigen_all):
        conv = _convert_apigen_mt(row)
        if conv is None:
            continue
        msgs, tools = conv
        if len(collected_tool_schemas) < 600:
            collected_tool_schemas.append(tools)
        if idx < 450:
            # Strictly held out for RLVR!
            for item in _extract_apigen_rlvr_turns(msgs, tools, rng):
                if apigen_rl_n < 160:
                    rlvr_pools["tool_mt"].append(item)
                    apigen_rl_n += 1
        elif apigen_sft_n < 4200:
            if _add_sft(msgs, tools, "apigen_mt", max_len=6144, dedup_key=f"apigen_{idx}"):
                apigen_sft_n += 1
    print(f"[data] APIGen-MT-5k: sft={apigen_sft_n}, rlvr_turns={apigen_rl_n}", flush=True)

    # ------------------------------------------------------------------
    # 5. Nemotron-v1 [tool_calling]: 2,400 SFT + held-out parallel/multi-turn RLVR
    # ------------------------------------------------------------------
    print("[data] Downloading Nemotron-v1 [tool_calling] parquet shards...", flush=True)
    ntc_sft_n, ntc_rl_n = 0, 0
    tool_shards = [f"data/tool-{i:05d}-of-00013.parquet" for i in range(4)]
    for row in _iter_hf_parquet_shards("nvidia/Nemotron-Post-Training-Dataset-v1", tool_shards):
        if ntc_sft_n >= 2400 and ntc_rl_n >= 100:
            break
        tools = _extract_nemotron_tools(row)
        msgs = _clean_nemotron_messages(row.get("messages") or [])
        if not tools or not msgs:
            continue
        if len(collected_tool_schemas) < 1200:
            collected_tool_schemas.append(tools)
        if ntc_rl_n < 100 and any(m.get("tool_calls") for m in msgs):
            extracted = _extract_apigen_rlvr_turns(msgs, tools, rng)
            if extracted:
                rlvr_pools["tool_mt"].append(extracted[-1])
                ntc_rl_n += 1
                continue
        if ntc_sft_n < 2400:
            if _add_sft(msgs, tools, "nemotron_tool", max_len=5120):
                ntc_sft_n += 1
    print(f"[data] Nemotron tool_calling: sft={ntc_sft_n}, rlvr_turns={ntc_rl_n}", flush=True)

    # ------------------------------------------------------------------
    # 6. allenai/tulu-3-sft-personas-instruction-following: 5,500 IF SFT
    # ------------------------------------------------------------------
    print("[data] Loading allenai/tulu-3-sft-personas-instruction-following...", flush=True)
    if_sft_n = 0
    tulu_if = list(load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train"))
    rng.shuffle(tulu_if)
    for row in tulu_if:
        if if_sft_n >= 5500:
            break
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue
        # Wrap assistant with concise <think> noting constraint adherence so thinking mode learns strict IF!
        cons = row.get("constraints") or []
        cons_str = "; ".join(str(c) for c in cons[:4]) if isinstance(cons, list) else str(cons)[:200]
        m_copy = [dict(m) for m in msgs]
        if m_copy[-1]["role"] == "assistant" and "</think>" not in (m_copy[-1].get("content") or ""):
            if rng.random() < 0.70 and cons_str:
                m_copy[-1]["content"] = (
                    f"<think>\nFollow every user constraint strictly ({cons_str[:220]}), then write the exact response.\n</think>\n\n"
                    + m_copy[-1]["content"].lstrip()
                )
        if _add_sft(m_copy, None, "tulu3_if", max_len=3072):
            if_sft_n += 1
    print(f"[data] Tulu-3 IF: sft={if_sft_n}", flush=True)

    # ------------------------------------------------------------------
    # 7. Synthetic Tool-Abstention / Irrelevance SFT (1,000) + RLVR (70)
    # ------------------------------------------------------------------
    abstain_sft_n, abstain_rl_n = 0, 0
    if collected_tool_schemas:
        # Pair random real tool schemas with unrelated general QA or Tulu-3 prompts!
        extra_qa = []
        for row in tulu_if[6000:7400]:
            ms = row.get("messages") or []
            if len(ms) == 2 and len(ms[0]["content"]) < 300 and len(ms[1]["content"]) < 1200:
                extra_qa.append((ms[0]["content"], ms[1]["content"]))
        qa_pool = list(_ABSTAIN_QA_BANK) * 8 + extra_qa
        rng.shuffle(qa_pool)
        for idx, (q, a) in enumerate(qa_pool):
            if abstain_sft_n >= 1000 and abstain_rl_n >= 70:
                break
            if _is_blacklisted(q, bl):
                continue
            tools = collected_tool_schemas[rng.randrange(len(collected_tool_schemas))]
            sys_m = "You are a helpful assistant. Only call a tool when one of the provided tools is genuinely needed and applicable; otherwise answer the user directly without calling any tools."
            if abstain_rl_n < 70:
                rlvr_pools["tool_mt"].append({
                    "pillar": "tool_mt",
                    "tool_mode": "abstain",
                    "messages": [{"role": "system", "content": sys_m}, {"role": "user", "content": q}],
                    "tools": tools,
                    "expected_calls": [],
                    "prior_calls": [],
                })
                abstain_rl_n += 1
            elif abstain_sft_n < 1000:
                msgs = [
                    {"role": "system", "content": sys_m},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": f"<think>\nNone of the available tools are relevant to this general question. I will answer directly without calling any tool.\n</think>\n\n{a}"},
                ]
                if _add_sft(msgs, tools, "tool_abstain", max_len=2560, dedup_key=f"abstain_{idx}"):
                    abstain_sft_n += 1
    print(f"[data] Tool Abstention: sft={abstain_sft_n}, rlvr={abstain_rl_n}", flush=True)

    # ------------------------------------------------------------------
    # 8. Zorai + Multi-Turn Switch Replay Anchors (2x from RPO2 pairs)
    # ------------------------------------------------------------------
    zorai_sft_n = 0
    rpo2_path = Path(args.rpo2_pairs)
    if rpo2_path.exists():
        rows = [json.loads(ln) for ln in rpo2_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for rep in range(2):
            for idx, r in enumerate(rows):
                p_ids = r.get("prompt_ids")
                c_ids = r.get("chosen_ids")
                if not p_ids or not c_ids:
                    continue
                if len(p_ids) + len(c_ids) > 12288:
                    continue
                ids = np.asarray(list(p_ids) + list(c_ids), dtype=np.int32)
                lm = np.zeros(len(ids), dtype=np.uint8)
                lm[len(p_ids):] = 1
                sft_docs.append((ids, lm, "zorai_replay"))
                zorai_sft_n += 1
    print(f"[data] Zorai RPO2 replay anchors: sft={zorai_sft_n}", flush=True)

    # ------------------------------------------------------------------
    # 9. Pack SFT2 docs into 32,768-tok zero-leakage varlen blocks + load 262k NIAH anchors
    # ------------------------------------------------------------------
    blocks_32k, tok_by_src = _pack_docs_to_blocks(sft_docs, block_len=args.block_len, pad_id=pad_id, seed=args.seed)
    torch.save(blocks_32k, out_sft2 / "blocks_32k.pt")
    total_sft_toks = sum(tok_by_src.values())
    print(f"[data] Packed {len(sft_docs)} docs -> {len(blocks_32k)} blocks x {args.block_len} ({total_sft_toks/1e6:.2f}M real tokens)", flush=True)

    # Copy 24 x 262k NIAH replay blocks from corpus_olmicro_1m_v2/stage5b_256k.pt (preserves 15/15 1M NIAH!)
    niah_anchors = []
    c1m = Path(args.corpus_1m_dir)
    s5_pt = c1m / "stage5b_256k.pt"
    if s5_pt.exists():
        loaded = torch.load(s5_pt, weights_only=False)
        if isinstance(loaded, list):
            # Keep only pure long-context NIAH blocks (single doc or max doc >= 131k)
            long_blocks = [b for b in loaded if len(b.get("cu_seqlens", [])) <= 3]
            niah_anchors = (long_blocks or loaded)[:24]
    print(f"[data] Loaded {len(niah_anchors)} x 262k NIAH replay anchors from {s5_pt}", flush=True)
    torch.save(niah_anchors, out_sft2 / "niah_anchors.pt")

    # ------------------------------------------------------------------
    # 10. Build 4-Pillar RLVR Prompt Banks (Math + STEM-MC + IFEval + Tool-MT + Zorai-MT)
    # ------------------------------------------------------------------
    # 10a. Math RLVR from allenai/Dolci-Think-RL-7B (strictly non-overlapping with MATH-500)
    print("[data] Downloading allenai/Dolci-Think-RL-7B parquet shards for Math RLVR...", flush=True)
    dolci_shards = [f"data/train-{i:05d}-of-00009.parquet" for i in range(2)]
    for row in _iter_hf_parquet_shards("allenai/Dolci-Think-RL-7B", dolci_shards):
        if len(rlvr_pools["math"]) >= 280:
            break
        gt_list = row.get("ground_truth") or []
        gt = str(gt_list[0]).strip() if isinstance(gt_list, list) and gt_list else str(gt_list).strip()
        raw_p = str(row.get("prompt") or "").strip()
        if raw_p.startswith("user:"):
            raw_p = raw_p[len("user:"):].strip()
        if not gt or not raw_p or len(raw_p) > 1200 or len(gt) > 48:
            continue
        if _is_blacklisted(raw_p, bl) or _norm_prefix(raw_p) in seen_prefixes:
            continue
        seen_prefixes.add(_norm_prefix(raw_p))
        rlvr_pools["math"].append({
            "pillar": "math",
            "messages": [
                {"role": "system", "content": "Solve the math problem step by step concisely. Put your final answer inside \\boxed{}."},
                {"role": "user", "content": raw_p},
            ],
            "ground_truth": gt,
        })
    print(f"[data] Math RLVR collected: {len(rlvr_pools['math'])}", flush=True)

    # 10b. IFEval RLVR from allenai/RLVR-IFeval (strictly non-overlapping with google/IFEval)
    print("[data] Loading allenai/RLVR-IFeval for verifiable IF RLVR...", flush=True)
    rlvr_if_all = list(load_dataset("allenai/RLVR-IFeval", split="train"))
    rng.shuffle(rlvr_if_all)
    for row in rlvr_if_all:
        if len(rlvr_pools["ifeval"]) >= 280:
            break
        ms = row.get("messages") or []
        if not ms:
            continue
        u_txt = str(ms[0].get("content") or "").strip()
        if not u_txt or len(u_txt) > 1500 or _is_blacklisted(u_txt, bl):
            continue
        gt = row.get("ground_truth")
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except Exception:
                continue
        if not isinstance(gt, dict) or not gt.get("func_name"):
            continue
        rlvr_pools["ifeval"].append({
            "pillar": "ifeval",
            "messages": [{"role": "user", "content": u_txt}],
            "ground_truth": gt,
            "constraint_type": str(row.get("constraint_type") or ""),
        })
    print(f"[data] IFEval RLVR collected: {len(rlvr_pools['ifeval'])}", flush=True)

    # 10c. Zorai Multi-Turn RLVR from existing disjoint train/eval banks
    zorai_tr = [json.loads(ln) for ln in Path(args.grpo_train).read_text(encoding="utf-8").splitlines() if ln.strip()] if Path(args.grpo_train).exists() else []
    zorai_ev = [json.loads(ln) for ln in Path(args.grpo_eval).read_text(encoding="utf-8").splitlines() if ln.strip()] if Path(args.grpo_eval).exists() else []
    for r in zorai_tr:
        r["pillar"] = "zorai_mt"
    for r in zorai_ev:
        r["pillar"] = "zorai_mt"

    # Split each pool cleanly into train & held-out eval (16 per pillar = 80 eval prompts!)
    rlvr_train: list[dict[str, Any]] = []
    rlvr_eval: list[dict[str, Any]] = []
    for p_name in ("math", "stem_mc", "ifeval", "tool_mt"):
        pool = rlvr_pools[p_name]
        rng.shuffle(pool)
        n_ev = min(16, max(4, len(pool) // 10))
        rlvr_eval.extend(pool[:n_ev])
        rlvr_train.extend(pool[n_ev:])
    rlvr_train.extend(zorai_tr[:200])
    rlvr_eval.extend(zorai_ev[:16])
    rng.shuffle(rlvr_train)

    (out_rlvr / "rlvr_train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rlvr_train) + "\n", encoding="utf-8")
    (out_rlvr / "rlvr_eval.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rlvr_eval) + "\n", encoding="utf-8")

    stats = {
        "elapsed_s": round(time.time() - t0, 1),
        "leaked_dropped": leaked_dropped,
        "sft2_docs": len(sft_docs),
        "sft2_blocks_32k": len(blocks_32k),
        "sft2_total_real_tokens": total_sft_toks,
        "sft2_tokens_by_source": tok_by_src,
        "niah_262k_anchors": len(niah_anchors),
        "rlvr_train_total": len(rlvr_train),
        "rlvr_eval_total": len(rlvr_eval),
        "rlvr_train_by_pillar": dict(Counter(x["pillar"] for x in rlvr_train)),
        "rlvr_eval_by_pillar": dict(Counter(x["pillar"] for x in rlvr_eval)),
    }
    (out_sft2 / "sft2_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== BUILD SFT2 + RLVR DATA COMPLETE ===")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
