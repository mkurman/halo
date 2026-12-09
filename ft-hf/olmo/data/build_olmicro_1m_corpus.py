#!/usr/bin/env python3
"""Build progressive 128k -> 256k -> 512k -> 1M (1,048,576) long-context extension corpus
for Olmicro-2.7B (NoPE + 4:1 Gated DeltaNet) on 16-core CPU ($0 GPU).

Uses:
  - Real diverse Nemotron prose/code/finance/SWE documents as haystacks & multi-doc QA
  - Diverse multi-depth needle formats (2%..98% depth: registry entries, project memos,
    secret verification codes, config records, cross-depth comparisons, absent-fact refusals)
  - Anti-forgetting replay of verified Zorai Gate 1+2 gold demos & RPO1 chosen trajectories
    (strictly train split, 0 eval overlap!)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import build_v41_sft_corpus as b

CONV_PAD_GAP = 32

STAGE_SPECS_1M = [
    ("stage4_128k", 131072, 80),
    ("stage5_256k", 262144, 40),
    ("stage6_512k", 524288, 16),
    ("stage7_1m", 1048576, 8),
]

# Focused high-signal 256k -> 512k -> 1M convergence preset (starts from stage5_256k with Llama-4 NoPE scaling!)
STAGE_SPECS_1M_V2 = [
    ("stage5b_256k", 262144, 36),
    ("stage6b_512k", 524288, 36),
    ("stage7b_1m", 1048576, 22),
]

# Distinct numbered-log filler sentences (ZERO overlap with eval_olmicro_1m_niah.py FILLER_PARAS!)
LOG_FILLER_NOTES = [
    "Telemetry ingest workers batch metric frames into compressed columnar blocks before flushing segments to cold object storage buckets.",
    "Geothermal borehole sensors log downhole pressure gradients and silica scaling rates across seasonal reinjection cycles.",
    "Automated wafer inspection rigs cross-check brightfield defect maps against reference reticle layouts to flag systematic lithography drift.",
    "Alpine glaciologists deploy differential GPS stakes along ablation zones to track summer surface-velocity accelerations.",
    "Maritime container terminals schedule gantry crane handoffs using rolling-horizon berth queues that minimize rehandle moves.",
    "Acoustic telemetry arrays on subsea pipelines filter impeller harmonics before isolating low-frequency leak signatures.",
    "Battery management firmware balances cell-group state-of-charge windows during regenerative braking bursts at sub-zero temperatures.",
    "Astronomical spectrographs recalibrate wavelength solutions between exposures using hollow-cathode thorium-argon emission lamps.",
]

# Focused high-diversity Nemotron streams for rich real-text haystacks + long-ctx docs
STREAMS_1M = [
    ("longctx_transd", "longctx", "nvidia/Nemotron-SFT-Long-Context-Transduction-v1", None, "train", 1600, 4000, 2500),
    ("finance_docqa", "longctx", "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1", None, "train", 1600, 4000, 2500),
    ("swe_v35", "swe", "nvidia/Nemotron-SFT-SWE-v3.5", None, "train", 1600, 2500, 1200),
    ("agentic_tool", "agentic", "nvidia/Nemotron-SFT-Agentic-v4", None, "tool_calling", 1200, 4000, 2500),
    ("if_chat_mt", "if_chat", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v4", None, "multi_turn_instruction_following", 1000, 4000, 2500),
    ("science_rqa", "prose", "nvidia/Nemotron-SFT-Science-v2", "rqa", "train", 1000, 4000, 2500),
    ("opencode_gen", "code", "nvidia/Nemotron-SFT-OpenCode-v1", None, "general", 1000, 3000, 2000),
]


def _stream_worker(args_tuple):
    tag, cat, repo, cfg, split, max_rc, max_scan, target_keep, model_dir, im_start_id, im_end_id, asst_prefix_ids = args_tuple
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    t0 = time.time()
    docs = []
    chunks = []
    scanned = 0
    print(f"[1m-stream] START {tag:16s} target={target_keep}", flush=True)
    try:
        ds = load_dataset(repo, cfg, split=split, streaming=True)
        for row in ds:
            scanned += 1
            msgs = row.get("messages")
            tools = row.get("tools")
            norm = b.normalize_messages_and_tools(msgs, tools, max_rc_chars=max_rc)
            if norm is not None:
                res = b.tokenize_with_assistant_mask(tok, norm[0], norm[1], im_start_id, im_end_id, asst_prefix_ids)
                if res is not None:
                    docs.append(res)
                    if len(chunks) < 2500:
                        for m in norm[0]:
                            c = m.get("content") or ""
                            if 400 <= len(c) <= 8000 and "<tool_call>" not in c:
                                chunks.append(c)
                                if len(chunks) >= 2500:
                                    break
            if len(docs) >= target_keep or scanned >= max_scan:
                break
    except Exception as e:
        print(f"[1m-warn] {tag} failed after {len(docs)}/{scanned}: {type(e).__name__}: {str(e)[:180]}", flush=True)
    print(f"[1m-stream] DONE  {tag:16s} docs={len(docs):5d} chunks={len(chunks):5d} ({time.time()-t0:.1f}s)", flush=True)
    return tag, cat, docs, chunks


def load_rpo_chosen_replay(tok, rpo_pairs_path: str, im_start_id: int, im_end_id: int, asst_prefix_ids: list[int]):
    """Load chosen trajectories from RPO1 train pairs as anti-forgetting replay (already verified 0 eval overlap).
    Supports both pre-tokenized {'ids', 'spans'} format (train_olmicro_rpo) and raw message format."""
    out = []
    if not rpo_pairs_path or not Path(rpo_pairs_path).exists():
        return out
    with open(rpo_pairs_path) as f:
        for line in f:
            row = json.loads(line)
            chosen_raw = row.get("chosen")
            if isinstance(chosen_raw, dict) and "ids" in chosen_raw and "spans" in chosen_raw:
                ids = [int(x) for x in chosen_raw["ids"]]
                if len(ids) < 16:
                    continue
                lmask = [0] * len(ids)
                for sp in chosen_raw["spans"]:
                    s, e = int(sp[0]), int(sp[1])
                    for p in range(max(0, s), min(len(ids), e)):
                        lmask[p] = 1
                if sum(lmask) >= 4:
                    out.append((ids, lmask))
                continue
            prompt_msgs = row.get("prompt") or []
            tools = row.get("tools")
            if isinstance(chosen_raw, dict):
                chosen_msgs = chosen_raw.get("messages") if "messages" in chosen_raw else [chosen_raw]
            elif isinstance(chosen_raw, list):
                chosen_msgs = chosen_raw
            else:
                continue
            if isinstance(prompt_msgs, dict):
                prompt_msgs = [prompt_msgs]
            msgs = list(prompt_msgs) + list(chosen_msgs)
            norm = b.normalize_messages_and_tools(msgs, tools, max_rc_chars=3600)
            if norm is None:
                continue
            res = b.tokenize_with_assistant_mask(tok, norm[0], norm[1], im_start_id, im_end_id, asst_prefix_ids)
            if res is not None:
                out.append(res)
    print(f"[1m-local] Loaded {len(out)} RPO1 chosen replay trajectories from {rpo_pairs_path}", flush=True)
    return out


def synthesize_1m_multi_needle_doc(
    rng: random.Random,
    tok,
    chunk_toks: list[list[int]],
    target_tokens: int,
    im_start_id: int,
    im_end_id: int,
    asst_prefix_ids: list[int],
    rich_qa: bool = False,
    log_haystack: bool = False,
    log_chunk_toks: list[list[int]] | None = None,
) -> tuple[list[int], list[int]] | None:
    """Fast token-level assembly of a 128k..1M multi-needle retrieval & synthesis doc using pre-tokenized real prose
    (or distinct numbered-log) chunks!
    """
    active_chunks = log_chunk_toks if (log_haystack and log_chunk_toks) else chunk_toks
    if not active_chunks:
        return None
    n_needles = 10 if target_tokens <= 131072 else (14 if target_tokens <= 262144 else (18 if target_tokens <= 524288 else 22))

    projects = [
        "Helios", "Aether", "Boreal", "Cinder", "Draco", "Echelon", "Falcon", "Gargoyle",
        "Horizon", "Icarus", "Juniper", "Krypton", "Labyrinth", "Meridian", "Nebula", "Obsidian",
        "Polaris", "Quasar", "Solstice", "Tempest", "Umbra", "Vanguard", "Warden", "Zephyr",
    ]
    cities = ["Warsaw", "Zurich", "Kyoto", "Lisbon", "Reykjavik", "Tallinn", "Osaka", "Bergen", "Porto", "Graz"]
    chosen_proj = rng.sample(projects, n_needles)
    needles = []
    for idx, proj in enumerate(chosen_proj):
        code = f"{rng.choice(['NB', 'OM', 'ZX', 'KV'])}-{rng.randint(1000, 9999)}-{chr(65 + (idx % 26))}{rng.randint(10, 99)}"
        port = rng.randint(7000, 9999)
        lat = rng.randint(8, 650)
        city = rng.choice(cities)
        style = idx % 3
        if style == 0:
            txt = f"\n\n[SECRET CODE] The verification code for project {proj} is {code}. (datacenter={city}, port={port}, p99_ms={lat})\n\n"
        elif style == 1:
            txt = f"\n\n[SERVICE REGISTRY #{idx+1}] project={proj} | verification_code={code} | city={city} | port={port} | p99_latency_ms={lat}\n\n"
        else:
            txt = f"\n\n--- ARCHIVE MEMO ({proj}) ---\nVerification code: {code}\nPrimary hub: {city}\nListening port: {port}\nMeasured p99 latency: {lat} ms\n---\n\n"
        needles.append({
            "project": proj,
            "code": code,
            "port": port,
            "lat": lat,
            "city": city,
            "toks": tok.encode(txt, add_special_tokens=False),
        })

    # Build Q&A suffix first so we know its exact token length
    early = needles[0]
    q1_idx = max(1, n_needles // 4)
    mid = needles[n_needles // 2]
    q3_idx = min(n_needles - 2, (3 * n_needles) // 4)
    late = needles[-1]
    fastest = min(needles, key=lambda x: x["lat"])
    slowest = max(needles, key=lambda x: x["lat"])
    absent_proj = f"Chronos-{rng.randint(40, 99)}"

    qa_msgs = [
        {"role": "assistant", "reasoning_content": f"Project {early['project']} appears early in the archive with code {early['code']}.", "content": early["code"]},
        {"role": "user", "content": f"What are the verification code, hub city, and port for project {mid['project']}?"},
        {"role": "assistant", "reasoning_content": f"Locate project {mid['project']} near the middle of the archive: code={mid['code']}, city={mid['city']}, port={mid['port']}.", "content": f"- **verification_code:** `{mid['code']}`\n- **city:** `{mid['city']}`\n- **port:** `{mid['port']}`"},
        {"role": "user", "content": f"Now give me ONLY the exact verification code for project {late['project']}."},
        {"role": "assistant", "reasoning_content": f"Project {late['project']} is near the end of the archive: code={late['code']}.", "content": late["code"]},
        {"role": "user", "content": f"What is the verification code for project {needles[q1_idx]['project']} and project {needles[q3_idx]['project']}?"},
        {"role": "assistant", "reasoning_content": f"Check both entries: {needles[q1_idx]['project']} -> {needles[q1_idx]['code']}; {needles[q3_idx]['project']} -> {needles[q3_idx]['code']}.", "content": f"- **{needles[q1_idx]['project']}:** `{needles[q1_idx]['code']}`\n- **{needles[q3_idx]['project']}:** `{needles[q3_idx]['code']}`"},
        {"role": "user", "content": f"Between `{fastest['project']}` and `{slowest['project']}`, which has lower p99 latency, and by how many ms? Also, is project `{absent_proj}` in the archive?"},
        {"role": "assistant", "reasoning_content": f"{fastest['project']} has {fastest['lat']} ms vs {slowest['project']} with {slowest['lat']} ms (diff={slowest['lat']-fastest['lat']} ms). {absent_proj} does not appear.", "content": f"`{fastest['project']}` has lower p99 latency ({fastest['lat']} ms vs {slowest['lat']} ms — {slowest['lat'] - fastest['lat']} ms faster). Project `{absent_proj}` is not present in the archive."},
    ]

    if rich_qa:
        # Query EVERY remaining needle across 5%..95% depths (5x more retrieval supervision per block, ~1300 asst toks!)
        asked = {0, q1_idx, n_needles // 2, q3_idx, n_needles - 1}
        extra_idxs = [i for i in range(n_needles) if i not in asked]
        rng.shuffle(extra_idxs)
        for k_i, ni in enumerate(extra_idxs[:12]):
            nd = needles[ni]
            if k_i % 3 == 0:
                qa_msgs.append({"role": "user", "content": f"What is the exact verification code for project {nd['project']}? Reply with just the code."})
                qa_msgs.append({"role": "assistant", "reasoning_content": f"Retrieve code for project {nd['project']}: {nd['code']}.", "content": nd["code"]})
            elif k_i % 3 == 1:
                qa_msgs.append({"role": "user", "content": f"Give the verification code and listening port for project {nd['project']}."})
                qa_msgs.append({"role": "assistant", "reasoning_content": f"Project {nd['project']}: code={nd['code']}, port={nd['port']}.", "content": f"`{nd['code']}` (port `{nd['port']}`)"})
            else:
                qa_msgs.append({"role": "user", "content": f"Which datacenter city hosts project {nd['project']}, and what is its code and p99 latency?"})
                qa_msgs.append({"role": "assistant", "reasoning_content": f"Project {nd['project']} is hosted in {nd['city']} with code {nd['code']} and p99={nd['lat']} ms.", "content": f"Project `{nd['project']}` runs in **{nd['city']}** (`{nd['code']}`, `{nd['lat']} ms` p99)."})

    # Header & Turn 1 question wrapper tokens
    sys_prefix = tok.encode(
        "<|im_start|>system\nYou are a precise long-context assistant. Retrieve facts strictly from the provided archive.<|im_end|>\n"
        "<|im_start|>user\nBelow is a long technical archive containing embedded project verification codes and memos.\n\n",
        add_special_tokens=False,
    )
    q1_suffix = tok.encode(
        f"\n\nQuestion: What is the exact verification code for project {early['project']}? Reply with just the code.<|im_end|>\n",
        add_special_tokens=False,
    )

    # Encode QA tail and compute assistant mask on the tail cleanly
    tail_ids: list[int] = []
    tail_mask: list[int] = []
    for m in qa_msgs:
        if m["role"] == "user":
            u_toks = tok.encode(f"<|im_start|>user\n{m['content']}<|im_end|>\n", add_special_tokens=False)
            tail_ids.extend(u_toks)
            tail_mask.extend([0] * len(u_toks))
        else:
            a_pref = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
            body = f"<think>\n{m['reasoning_content']}\n</think>\n\n{m['content']}<|im_end|>\n"
            a_body = tok.encode(body, add_special_tokens=False)
            tail_ids.extend(a_pref)
            tail_mask.extend([0] * len(a_pref))
            tail_ids.extend(a_body)
            tail_mask.extend([1] * len(a_body))

    needle_toks_total = sum(len(n["toks"]) for n in needles)
    overhead = len(sys_prefix) + len(q1_suffix) + len(tail_ids) + needle_toks_total
    # Leave generous slack so per-segment chunk lengths never exceed target_tokens
    body_budget = max(2000, int(target_tokens * 0.96) - overhead)
    seg_budget = body_budget // (n_needles + 1)
    sep_toks = tok.encode("\n\n", add_special_tokens=False)

    doc_ids = list(sys_prefix)
    for i in range(n_needles + 1):
        cur = 0
        while cur < seg_budget:
            c = active_chunks[rng.randrange(len(active_chunks))]
            if cur > 0 and cur + len(c) + len(sep_toks) > seg_budget:
                # Truncate last chunk cleanly to exact remaining budget instead of overshooting!
                rem_c = seg_budget - cur - len(sep_toks)
                if rem_c > 32:
                    doc_ids.extend(c[:rem_c])
                    doc_ids.extend(sep_toks)
                break
            doc_ids.extend(c)
            doc_ids.extend(sep_toks)
            cur += len(c) + len(sep_toks)
        if i < n_needles:
            doc_ids.extend(needles[i]["toks"])

    doc_ids.extend(q1_suffix)
    prompt_len = len(doc_ids)
    doc_ids.extend(tail_ids)
    loss_mask = [0] * prompt_len + tail_mask

    assert len(doc_ids) <= target_tokens, f"Overshoot: {len(doc_ids)} > {target_tokens}"
    return doc_ids, loss_mask


def pack_into_blocks(docs: list[tuple[list[int], list[int]]], seq_len: int, pad_id: int, rng: random.Random, n_blocks_target: int):
    """Pack documents into fixed `seq_len` blocks with 32-pad gap & exact cu_seqlens."""
    blocks = []
    # Separate single-block huge docs (> 0.65 * seq_len) vs packable shorter docs
    rng.shuffle(docs)
    cur_ids, cur_pmask, cur_pos, cur_lmask = [], [], [], []
    cu = [0]

    def flush_block():
        nonlocal cur_ids, cur_pmask, cur_pos, cur_lmask, cu
        if not cur_ids:
            return
        rem = seq_len - len(cur_ids)
        if rem > 0:
            cur_ids.extend([pad_id] * rem)
            cur_pmask.extend([0] * rem)
            cur_pos.extend([0] * rem)
            cur_lmask.extend([0] * rem)
            cu.append(seq_len)
        blocks.append({
            "input_ids": np.asarray(cur_ids, dtype=np.int32),
            "padding_mask": np.asarray(cur_pmask, dtype=np.uint8),
            "position_ids": np.asarray(cur_pos, dtype=np.int32),
            "loss_mask": np.asarray(cur_lmask, dtype=np.uint8),
            "cu_seqlens": np.asarray(cu, dtype=np.int32),
        })
        cur_ids, cur_pmask, cur_pos, cur_lmask = [], [], [], []
        cu = [0]

    for d_ids, d_lmask in docs:
        if len(blocks) >= n_blocks_target:
            break
        if len(d_ids) > seq_len:
            d_ids = d_ids[:seq_len]
            d_lmask = d_lmask[:seq_len]
        need = len(d_ids) + (CONV_PAD_GAP if cur_ids else 0)
        if cur_ids and len(cur_ids) + need > seq_len:
            flush_block()
            if len(blocks) >= n_blocks_target:
                break
        if cur_ids:
            cur_ids.extend([pad_id] * CONV_PAD_GAP)
            cur_pmask.extend([0] * CONV_PAD_GAP)
            cur_pos.extend([0] * CONV_PAD_GAP)
            cur_lmask.extend([0] * CONV_PAD_GAP)
            cu.append(len(cur_ids))
        L = len(d_ids)
        cur_ids.extend(d_ids)
        cur_pmask.extend([1] * L)
        cur_pos.extend(range(L))
        cur_lmask.extend(d_lmask)
        cu.append(len(cur_ids))

    if cur_ids and len(blocks) < n_blocks_target:
        flush_block()
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--zorai-demos", default="/vol/data/zorai_all_train_gold_demos.jsonl")
    ap.add_argument("--rpo-pairs", default="/vol/data/rpo/olmicro_27b_rpo1_pairs.jsonl")
    ap.add_argument("--preset", default="v1", choices=["v1", "v2"])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 100277
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    asst_prefix_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    print(f"[1m-build] pad={pad_id} im_start={im_start_id} im_end={im_end_id}", flush=True)

    # 1. Local anti-forgetting Zorai + RPO1 chosen replay
    zorai_docs, _ = b.load_local_zorai_and_msenv(tok, args.zorai_demos, "", im_start_id, im_end_id, asst_prefix_ids)
    rpo_replay = load_rpo_chosen_replay(tok, args.rpo_pairs, im_start_id, im_end_id, asst_prefix_ids)
    replay_docs = zorai_docs + rpo_replay
    print(f"[1m-local] Total anti-forgetting replay pool: {len(replay_docs)} trajectories", flush=True)

    # 2. Stream diverse Nemotron datasets in parallel
    by_cat: dict[str, list[tuple[list[int], list[int]]]] = defaultdict(list)
    raw_chunks: list[str] = []
    work_items = [
        (tag, cat, repo, cfg, split, max_rc, max_scan, target_keep, args.model_dir, im_start_id, im_end_id, asst_prefix_ids)
        for tag, cat, repo, cfg, split, max_rc, max_scan, target_keep in STREAMS_1M
    ]
    n_workers = min(args.workers, len(work_items), os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for tag, cat, docs, chunks in pool.map(_stream_worker, work_items):
            by_cat[cat].extend(docs)
            raw_chunks.extend(chunks)

    print(f"[1m-build] Pre-tokenizing {len(raw_chunks)} real prose/code haystack chunks...", flush=True)
    rng.shuffle(raw_chunks)
    raw_chunks = raw_chunks[:12000]
    chunk_toks = [tok.encode(c, add_special_tokens=False) for c in raw_chunks]
    chunk_toks = [c for c in chunk_toks if 80 <= len(c) <= 2500]
    # Pre-tokenize numbered-log filler blocks (distinct from eval!) for 25% of v2 NIAH docs
    log_chunk_toks = []
    for base_i in range(0, 1200, 8):
        blk = "\n\n".join(f"Log #{base_i+j+1:05d}: {LOG_FILLER_NOTES[(base_i + j) % len(LOG_FILLER_NOTES)]}" for j in range(8))
        log_chunk_toks.append(tok.encode(blk, add_special_tokens=False))
    print(f"[1m-build] Ready: {len(chunk_toks)} prose chunks + {len(log_chunk_toks)} numbered-log chunks", flush=True)

    long_real_docs = by_cat["longctx"] + by_cat["swe"] + by_cat["agentic"] + by_cat["if_chat"] + by_cat["code"]
    manifest = {"model_dir": args.model_dir, "preset": args.preset, "stages": []}
    stage_specs = STAGE_SPECS_1M_V2 if args.preset == "v2" else STAGE_SPECS_1M
    rich_qa = (args.preset == "v2")

    for st_name, seq_len, n_blocks in stage_specs:
        st_t0 = time.time()
        if args.preset == "v2":
            # 67% rich 16-turn multi-depth NIAH (75% prose + 25% numbered-log), 16.5% real longctx, 16.5% Zorai+RPO1 replay
            n_niah_blocks = max(6, int(round(n_blocks * 0.67)))
            n_real_blocks = max(3, int(round(n_blocks * 0.165)))
            n_replay_blocks = max(3, n_blocks - n_niah_blocks - n_real_blocks)
        else:
            n_niah_blocks = max(4, int(round(n_blocks * 0.55)))
            n_real_blocks = max(2, int(round(n_blocks * 0.25)))
            n_replay_blocks = max(2, n_blocks - n_niah_blocks - n_real_blocks)

        print(f"\n[{st_name}] Building {n_blocks} blocks x {seq_len:,} tok (niah={n_niah_blocks}, real={n_real_blocks}, replay={n_replay_blocks}, rich_qa={rich_qa})...", flush=True)

        # Build NIAH blocks (1 full-span doc per block, 84%..96% of seq_len)
        niah_docs = []
        attempts = 0
        while len(niah_docs) < n_niah_blocks and attempts < n_niah_blocks * 4:
            attempts += 1
            tgt = int(seq_len * rng.uniform(0.84, 0.96))
            use_log = rich_qa and (len(niah_docs) % 4 == 3)  # 25% numbered-log haystacks
            d = synthesize_1m_multi_needle_doc(
                rng, tok, chunk_toks, tgt, im_start_id, im_end_id, asst_prefix_ids,
                rich_qa=rich_qa, log_haystack=use_log, log_chunk_toks=log_chunk_toks,
            )
            if d is not None:
                niah_docs.append(d)
        niah_blocks = pack_into_blocks(niah_docs, seq_len, pad_id, rng, n_niah_blocks)
        assert len(niah_blocks) == n_niah_blocks, f"Expected {n_niah_blocks} NIAH blocks, got {len(niah_blocks)}!"

        # Build real long-ctx blocks by sampling enough docs to fill n_real_blocks * seq_len
        real_pool = []
        acc = 0
        need_real = int(n_real_blocks * seq_len * 1.15)
        while acc < need_real and long_real_docs:
            d = long_real_docs[rng.randrange(len(long_real_docs))]
            real_pool.append(d)
            acc += min(len(d[0]), seq_len) + CONV_PAD_GAP
        real_blocks = pack_into_blocks(real_pool, seq_len, pad_id, rng, n_real_blocks)

        # Build anti-forgetting Zorai + RPO1 replay blocks
        rep_pool = []
        acc = 0
        need_rep = int(n_replay_blocks * seq_len * 1.15)
        while acc < need_rep and replay_docs:
            d = replay_docs[rng.randrange(len(replay_docs))]
            rep_pool.append(d)
            acc += min(len(d[0]), seq_len) + CONV_PAD_GAP
        replay_blocks = pack_into_blocks(rep_pool, seq_len, pad_id, rng, n_replay_blocks)

        all_blocks = niah_blocks + real_blocks + replay_blocks
        rng.shuffle(all_blocks)
        shard_path = out_dir / f"{st_name}.pt"
        torch.save(all_blocks, shard_path)
        actual_toks = len(all_blocks) * seq_len
        asst_toks = sum(int(bl["loss_mask"].sum()) for bl in all_blocks)
        info = {
            "name": st_name,
            "seq_len": seq_len,
            "num_blocks": len(all_blocks),
            "total_tokens": actual_toks,
            "assistant_tokens": asst_toks,
            "assistant_frac": round(asst_toks / max(1, actual_toks), 4),
            "shard": shard_path.name,
            "breakdown": {"niah": len(niah_blocks), "real": len(real_blocks), "replay": len(replay_blocks)},
        }
        manifest["stages"].append(info)
        print(
            f"[{st_name:11s}] saved {len(all_blocks):3d} blocks x {seq_len:7d} = {actual_toks/1e6:5.2f}M tok "
            f"(asst={asst_toks/1e6:4.2f}M, {info['assistant_frac']*100:.2f}%) in {time.time()-st_t0:.1f}s",
            flush=True,
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[1m-build] COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
