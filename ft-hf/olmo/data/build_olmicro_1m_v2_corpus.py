#!/usr/bin/env python3
"""Build calibrated 256k -> 512k -> 1M (1,048,576) extension corpus v2 for Olmicro-2.7B Halo training ($0 GPU CPU).

Upgrades over v1:
  1. Loads ALL 503 verified RPO1 chosen trajectories (pre-tokenized `ids` + `spans`) + 196 Zorai gold demos = ~699 anti-forgetting trajectories!
  2. Mixes BOTH diverse real Nemotron prose/code/finance/SWE haystacks (~68%) AND disjoint structured/repetitive telemetry-log haystacks (~32%)
     so NoPE attention learns to suppress coherent repeated-key distractors (zero overlap with eval_olmicro_1m_niah.py vocabulary!).
  3. 8 rich multi-depth retrieval/synthesis turns per NIAH doc (~650 assistant tokens vs ~250 in v1 -> 2.6x denser gradient per 1M pass!).
  4. Calibrated stage sizes: 32x256k -> 36x512k -> 20x1M (3.5x more 1M NIAH steps and 2.7x more 512k NIAH steps than v1!).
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
import build_olmicro_1m_corpus as c1

CONV_PAD_GAP = 32

STAGE_SPECS_V2 = [
    # (name, seq_len, n_diverse_niah, n_log_niah, n_real, n_replay)
    ("stage5b_256k", 262144, 14, 6, 6, 6),
    ("stage6b_512k", 524288, 16, 8, 6, 6),
    ("stage7b_1m", 1048576, 10, 4, 3, 3),
]

# Completely disjoint from eval_olmicro_1m_niah.py (NO "Entry #", NO "Helios", NO "OM1M-", NO FILLER_PARAS!)
STRUCTURED_LOG_TEMPLATES = [
    "TelemetryFrame [{idx:05d}]: Optical ring bus synchronized phase-locked clock ticks across redundant fiber spans with bounded jitter under thermal load.",
    "TelemetryFrame [{idx:05d}]: Cryogenic valve manifold maintained nominal helium flow while pressure transducers logged sub-millibar drift across chamber seals.",
    "TelemetryFrame [{idx:05d}]: Automated greenhouse irrigation adjusted nutrient conductivity using inline dielectric probes and nocturnal evapotranspiration forecasts.",
    "TelemetryFrame [{idx:05d}]: Tidal turbine gearbox bearings held steady lubricant viscosity as harmonic accelerometers filtered low-frequency swell vibrations.",
    "TelemetryFrame [{idx:05d}]: Rail signaling interlock verified axle-counter occupancy states before releasing speed-profile clearances along the mountain grade.",
    "TelemetryFrame [{idx:05d}]: Seismic borehole array streamed three-axis geophone packets through lossless delta compression over microwave backhaul links.",
    "TelemetryFrame [{idx:05d}]: Microgrid battery inverter balanced reactive power factor during cloud-edge photovoltaic ramps using droop-controlled setpoints.",
    "TelemetryFrame [{idx:05d}]: Acoustic buoy network correlated humpback vocalization bearings with salinity profiles gathered by drifting Argo floats.",
    "TelemetryFrame [{idx:05d}]: Cleanroom laminar airflow hoods verified particle counter baselines after HEPA differential-pressure calibration cycles.",
    "TelemetryFrame [{idx:05d}]: Satellite ground station tracked S-band Doppler shift across low-elevation passes with dual-polarization cryocooled amplifiers.",
]

CODENAMES = [
    "Albatross", "Basilisk", "Cobalt", "Dandelion", "Emerald", "Fjord", "Granite", "Halcyon",
    "Indigo", "Jasmine", "Kestrel", "Lantern", "Marigold", "Nautilus", "Opal", "Peregrine",
    "Quartz", "Redwood", "Saffron", "Thistle", "Urchin", "Verbena", "Willow", "Xenon",
    "Yarrow", "Zircon", "Amber", "Birch", "Cedar", "Dahlia", "Eider", "Flint",
]

HUBS = ["Gdansk", "Bern", "Sapporo", "Braga", "Akureyri", "Tartu", "Sendai", "Tromso", "Coimbra", "Linz", "Krakow", "Basel"]


def load_rpo_chosen_pretokenized(rpo_pairs_path: str) -> list[tuple[list[int], list[int]]]:
    """Load pre-tokenized `chosen` trajectories (`ids` + `spans`) from olmicro_27b_rpo1_pairs.jsonl."""
    out: list[tuple[list[int], list[int]]] = []
    if not rpo_pairs_path or not Path(rpo_pairs_path).exists():
        return out
    seen_hashes: set[int] = set()
    with open(rpo_pairs_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ch = row.get("chosen")
            if not isinstance(ch, dict) or "ids" not in ch or "spans" not in ch:
                continue
            ids = [int(x) for x in ch["ids"]]
            spans = ch["spans"]
            if not ids or not spans:
                continue
            h = hash((len(ids), tuple(ids[:24]), tuple(ids[-24:])))
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            lmask = [0] * len(ids)
            for s, e in spans:
                s_i = max(0, int(s))
                e_i = min(len(ids), int(e))
                for p in range(s_i, e_i):
                    lmask[p] = 1
            if sum(lmask) > 0:
                out.append((ids, lmask))
    print(f"[1m-v2] Loaded {len(out)} unique pre-tokenized RPO1 chosen replay trajectories!", flush=True)
    return out


def _build_rich_needles_and_qa(rng: random.Random, tok, n_needles: int, mode: str):
    names = rng.sample(CODENAMES, n_needles)
    needles = []
    for idx, name in enumerate(names):
        pfx = rng.choice(["TK", "SR", "VX", "QL", "MN", "PR"])
        code = f"{pfx}-{rng.randint(10000, 99999)}-{chr(65 + (idx % 26))}{rng.randint(10, 99)}"
        port = rng.randint(4100, 9899)
        lat = rng.randint(5, 890)
        hub = rng.choice(HUBS)
        owner = rng.choice(["ops-alpha", "infra-east", "core-net", "data-mesh", "edge-west", "sec-audit"])
        style = idx % 4
        if style == 0:
            txt = f"\n\n[KEY VAULT] The secret token for module {name} is {code}. (site={hub}, port={port}, p99_ms={lat}, team={owner})\n\n"
        elif style == 1:
            txt = f"\n\n[REGISTRY RECORD #{idx+1}] module={name} | token={code} | site={hub} | port={port} | p99_ms={lat} | owner={owner}\n\n"
        elif style == 2:
            txt = f"\n\n=== CONFIG BRIEF: {name} ===\nSecret token: {code}\nSite: {hub}\nPort: {port}\nLatency p99: {lat} ms\nOwner: {owner}\n===\n\n"
        else:
            txt = f"\n\nNOTE ({name}): Use verification token `{code}` when connecting to {hub}:{port} (measured p99={lat} ms, maintained by {owner}).\n\n"
        needles.append({
            "name": name, "code": code, "port": port, "lat": lat, "hub": hub, "owner": owner,
            "toks": tok.encode(txt, add_special_tokens=False),
        })

    # Pick 8 distinct depth positions spanning 2% -> 98%!
    picks = [
        needles[0],
        needles[max(1, n_needles // 6)],
        needles[max(2, n_needles // 3)],
        needles[n_needles // 2],
        needles[min(n_needles - 3, (2 * n_needles) // 3)],
        needles[min(n_needles - 2, (5 * n_needles) // 6)],
        needles[-1],
    ]
    fastest = min(needles, key=lambda x: x["lat"])
    slowest = max(needles, key=lambda x: x["lat"])
    absent_name = f"Phantom-{rng.randint(100, 999)}"

    # Shuffle which needle is Turn 1 so Turn 1 covers early, mid, AND late depths equally!
    t1_target = rng.choice([picks[0], picks[2], picks[3], picks[5], picks[6]])
    t2_a, t2_b = picks[1], picks[4]
    t3_t = picks[3] if t1_target is not picks[3] else picks[0]
    t4_t = picks[6] if t1_target is not picks[6] else picks[2]
    t5_t = picks[5] if t1_target is not picks[5] else picks[1]

    qa_msgs = [
        {
            "role": "assistant",
            "reasoning_content": f"Locate module {t1_target['name']} in the archive: its exact token is {t1_target['code']}.",
            "content": t1_target["code"],
        },
        {
            "role": "user",
            "content": f"What are the secret token, site, port, and owner for module {t3_t['name']}?",
        },
        {
            "role": "assistant",
            "reasoning_content": f"From the record for {t3_t['name']}: token={t3_t['code']}, site={t3_t['hub']}, port={t3_t['port']}, owner={t3_t['owner']}.",
            "content": f"- **token:** `{t3_t['code']}`\n- **site:** `{t3_t['hub']}`\n- **port:** `{t3_t['port']}`\n- **owner:** `{t3_t['owner']}`",
        },
        {
            "role": "user",
            "content": f"Reply with ONLY the exact secret token for module {t4_t['name']}.",
        },
        {
            "role": "assistant",
            "reasoning_content": f"Module {t4_t['name']} has token {t4_t['code']}.",
            "content": t4_t["code"],
        },
        {
            "role": "user",
            "content": f"Give the secret tokens and ports for both `{t2_a['name']}` and `{t2_b['name']}`.",
        },
        {
            "role": "assistant",
            "reasoning_content": f"Checking both modules: {t2_a['name']} -> {t2_a['code']} (port {t2_a['port']}); {t2_b['name']} -> {t2_b['code']} (port {t2_b['port']}).",
            "content": f"- **{t2_a['name']}:** `{t2_a['code']}` (port `{t2_a['port']}`)\n- **{t2_b['name']}:** `{t2_b['code']}` (port `{t2_b['port']}`)",
        },
        {
            "role": "user",
            "content": f"What is the exact secret token and p99 latency for module `{t5_t['name']}`?",
        },
        {
            "role": "assistant",
            "reasoning_content": f"Module {t5_t['name']} lists token {t5_t['code']} and p99 latency {t5_t['lat']} ms.",
            "content": f"Module `{t5_t['name']}` uses token `{t5_t['code']}` with p99 latency `{t5_t['lat']} ms`.",
        },
        {
            "role": "user",
            "content": f"Between `{fastest['name']}` and `{slowest['name']}`, which has lower p99 latency and by how many ms? Also, is module `{absent_name}` listed?",
        },
        {
            "role": "assistant",
            "reasoning_content": f"{fastest['name']} has {fastest['lat']} ms vs {slowest['name']} with {slowest['lat']} ms (delta {slowest['lat'] - fastest['lat']} ms). {absent_name} is absent.",
            "content": f"`{fastest['name']}` has lower p99 latency ({fastest['lat']} ms vs {slowest['lat']} ms — {slowest['lat'] - fastest['lat']} ms faster). Module `{absent_name}` is not present in the archive.",
        },
    ]

    sys_prefix = tok.encode(
        "<|im_start|>system\nYou are a precise long-context assistant. Retrieve facts strictly from the provided archive.<|im_end|>\n"
        f"<|im_start|>user\nBelow is a long {'telemetry log stream' if mode == 'log' else 'technical archive'} containing embedded module tokens and configuration records.\n\n",
        add_special_tokens=False,
    )
    q1_suffix = tok.encode(
        f"\n\nQuestion: What is the exact secret token for module {t1_target['name']}? Reply with just the token.<|im_end|>\n",
        add_special_tokens=False,
    )

    tail_ids: list[int] = []
    tail_mask: list[int] = []
    for m in qa_msgs:
        if m["role"] == "user":
            u_toks = tok.encode(f"<|im_start|>user\n{m['content']}<|im_end|>\n", add_special_tokens=False)
            tail_ids.extend(u_toks)
            tail_mask.extend([0] * len(u_toks))
        else:
            a_pref = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
            a_body = tok.encode(f"<think>\n{m['reasoning_content']}\n</think>\n\n{m['content']}<|im_end|>\n", add_special_tokens=False)
            tail_ids.extend(a_pref)
            tail_mask.extend([0] * len(a_pref))
            tail_ids.extend(a_body)
            tail_mask.extend([1] * len(a_body))

    return needles, sys_prefix, q1_suffix, tail_ids, tail_mask


def synthesize_diverse_prose_niah(rng: random.Random, tok, chunk_toks: list[list[int]], target_tokens: int):
    n_needles = 14 if target_tokens <= 262144 else (18 if target_tokens <= 524288 else 22)
    needles, sys_prefix, q1_suffix, tail_ids, tail_mask = _build_rich_needles_and_qa(rng, tok, n_needles, mode="prose")
    overhead = len(sys_prefix) + len(q1_suffix) + len(tail_ids) + sum(len(n["toks"]) for n in needles)
    body_budget = max(2000, int(target_tokens * 0.96) - overhead)
    seg_budget = body_budget // (n_needles + 1)
    sep_toks = tok.encode("\n\n", add_special_tokens=False)

    doc_ids = list(sys_prefix)
    for i in range(n_needles + 1):
        cur = 0
        while cur < seg_budget:
            c = chunk_toks[rng.randrange(len(chunk_toks))]
            if cur > 0 and cur + len(c) + len(sep_toks) > seg_budget:
                rem = seg_budget - cur - len(sep_toks)
                if rem > 32:
                    doc_ids.extend(c[:rem])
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
    assert len(doc_ids) <= target_tokens
    return doc_ids, loss_mask


def synthesize_structured_log_niah(rng: random.Random, tok, target_tokens: int):
    """Numbered repetitive telemetry log stream (disjoint vocabulary from eval) to train NoPE distractor suppression!"""
    n_needles = 14 if target_tokens <= 262144 else (18 if target_tokens <= 524288 else 22)
    needles, sys_prefix, q1_suffix, tail_ids, tail_mask = _build_rich_needles_and_qa(rng, tok, n_needles, mode="log")
    overhead = len(sys_prefix) + len(q1_suffix) + len(tail_ids) + sum(len(n["toks"]) for n in needles)
    body_budget = max(2000, int(target_tokens * 0.96) - overhead)
    seg_budget = body_budget // (n_needles + 1)

    # Pre-build a rotating pool of numbered log batches (fast token-level assembly)
    order = list(STRUCTURED_LOG_TEMPLATES)
    rng.shuffle(order)
    batch_pool: list[list[int]] = []
    idx = rng.randint(1, 500)
    for _ in range(180):
        lines = []
        for tmpl in order:
            lines.append(tmpl.format(idx=idx))
            idx += 1
        batch_pool.append(tok.encode("\n\n".join(lines) + "\n\n", add_special_tokens=False))

    doc_ids = list(sys_prefix)
    b_ptr = 0
    for i in range(n_needles + 1):
        cur = 0
        while cur < seg_budget:
            c = batch_pool[b_ptr % len(batch_pool)]
            b_ptr += 1
            if cur > 0 and cur + len(c) > seg_budget:
                rem = seg_budget - cur
                if rem > 32:
                    doc_ids.extend(c[:rem])
                break
            doc_ids.extend(c)
            cur += len(c)
        if i < n_needles:
            doc_ids.extend(needles[i]["toks"])

    doc_ids.extend(q1_suffix)
    prompt_len = len(doc_ids)
    doc_ids.extend(tail_ids)
    loss_mask = [0] * prompt_len + tail_mask
    assert len(doc_ids) <= target_tokens
    return doc_ids, loss_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--zorai-demos", default="/vol/data/zorai_all_train_gold_demos.jsonl")
    ap.add_argument("--rpo-pairs", default="/vol/data/rpo/olmicro_27b_rpo1_pairs.jsonl")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=2026)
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

    # 1. Anti-forgetting replay pool: 196 Zorai gold demos + 503 RPO1 chosen trajectories!
    zorai_docs, _ = b.load_local_zorai_and_msenv(tok, args.zorai_demos, "", im_start_id, im_end_id, asst_prefix_ids)
    rpo_docs = load_rpo_chosen_pretokenized(args.rpo_pairs)
    replay_docs = zorai_docs + rpo_docs
    print(f"[1m-v2] Replay pool: {len(zorai_docs)} Zorai gold + {len(rpo_docs)} RPO1 chosen = {len(replay_docs)} trajectories", flush=True)

    # 2. Stream Nemotron diverse datasets in parallel
    by_cat: dict[str, list[tuple[list[int], list[int]]]] = defaultdict(list)
    raw_chunks: list[str] = []
    work_items = [
        (tag, cat, repo, cfg, split, max_rc, max_scan, target_keep, args.model_dir, im_start_id, im_end_id, asst_prefix_ids)
        for tag, cat, repo, cfg, split, max_rc, max_scan, target_keep in c1.STREAMS_1M
    ]
    n_workers = min(args.workers, len(work_items), os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for tag, cat, docs, chunks in pool.map(c1._stream_worker, work_items):
            by_cat[cat].extend(docs)
            raw_chunks.extend(chunks)

    rng.shuffle(raw_chunks)
    raw_chunks = raw_chunks[:12000]
    chunk_toks = [tok.encode(c, add_special_tokens=False) for c in raw_chunks]
    chunk_toks = [c for c in chunk_toks if 80 <= len(c) <= 2500]
    print(f"[1m-v2] Tokenized {len(chunk_toks)} diverse haystack chunks", flush=True)

    long_real_docs = by_cat["longctx"] + by_cat["swe"] + by_cat["agentic"] + by_cat["if_chat"] + by_cat["code"]
    manifest = {"model_dir": args.model_dir, "version": "v2_halo_nope_calibrated", "stages": []}

    for st_name, seq_len, n_div, n_log, n_real, n_rep in STAGE_SPECS_V2:
        st_t0 = time.time()
        n_total = n_div + n_log + n_real + n_rep
        print(f"\n[{st_name}] Building {n_total} blocks x {seq_len:,} (div_niah={n_div}, log_niah={n_log}, real={n_real}, replay={n_rep})...", flush=True)

        div_docs = [synthesize_diverse_prose_niah(rng, tok, chunk_toks, int(seq_len * rng.uniform(0.85, 0.97))) for _ in range(n_div)]
        log_docs = [synthesize_structured_log_niah(rng, tok, int(seq_len * rng.uniform(0.85, 0.97))) for _ in range(n_log)]
        niah_blocks = c1.pack_into_blocks(div_docs + log_docs, seq_len, pad_id, rng, n_div + n_log)
        assert len(niah_blocks) == n_div + n_log

        real_pool, acc = [], 0
        while acc < int(n_real * seq_len * 1.15) and long_real_docs:
            d = long_real_docs[rng.randrange(len(long_real_docs))]
            real_pool.append(d)
            acc += min(len(d[0]), seq_len) + CONV_PAD_GAP
        real_blocks = c1.pack_into_blocks(real_pool, seq_len, pad_id, rng, n_real)

        rep_pool, acc = [], 0
        while acc < int(n_rep * seq_len * 1.15) and replay_docs:
            d = replay_docs[rng.randrange(len(replay_docs))]
            rep_pool.append(d)
            acc += min(len(d[0]), seq_len) + CONV_PAD_GAP
        replay_blocks = c1.pack_into_blocks(rep_pool, seq_len, pad_id, rng, n_rep)

        all_blocks = niah_blocks + real_blocks + replay_blocks
        rng.shuffle(all_blocks)
        shard_path = out_dir / f"{st_name}.pt"
        torch.save(all_blocks, shard_path)
        actual_toks = len(all_blocks) * seq_len
        asst_toks = sum(int(bl["loss_mask"].sum()) for bl in all_blocks)
        info = {
            "name": st_name, "seq_len": seq_len, "num_blocks": len(all_blocks),
            "total_tokens": actual_toks, "assistant_tokens": asst_toks,
            "assistant_frac": round(asst_toks / max(1, actual_toks), 4),
            "shard": shard_path.name,
            "breakdown": {"div_niah": n_div, "log_niah": n_log, "real": len(real_blocks), "replay": len(replay_blocks)},
        }
        manifest["stages"].append(info)
        print(
            f"[{st_name:12s}] saved {len(all_blocks):2d} blocks x {seq_len:7d} = {actual_toks/1e6:5.2f}M tok "
            f"(asst={asst_toks/1e6:4.2f}M) in {time.time()-st_t0:.1f}s",
            flush=True,
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[1m-v2] COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
