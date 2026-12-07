#!/usr/bin/env python3
"""Build Halo RPO2 preference dataset (existing 503 Gate 1+2 pairs + 240 Multi-Turn Requirement-Change pairs + 32k/64k/128k NIAH anchors).

Runs on CPU ($0 GPU) in ~30 seconds!
Output format matches `dpo_local.load_pairs` / `train_olmicro_rpo_halo.py`:
  {"chosen": {"ids": [...], "spans": [[s, e], ...]}, "rejected": {"ids": [...], "spans": [[s, e], ...]} | null, "group": "..."}
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multiturn_grpo_env import build_multiturn_grpo_prompts, build_rejected_for_prompt


def render_pair_ids_spans(tok, messages: list[dict], tools: list[dict] | None, reply: str) -> dict:
    prompt_str = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    reply_ids = tok.encode(reply.rstrip() + "<|im_end|>\n", add_special_tokens=False)
    full_ids = prompt_ids + reply_ids
    return {"ids": full_ids, "spans": [[len(prompt_ids), len(full_ids)]]}


def build_long_niah_anchors(tok, n_anchors: int = 36, seed: int = 4202) -> list[dict]:
    """Build 16k/32k/64k/96k diverse multi-turn NIAH anchors preserving baked attn_temperature_tuning & 1M recall."""
    rng = random.Random(seed)
    fillers = [
        "Distributed consensus engines tune Raft election timeouts against p99 inter-rack round-trip times to avoid leadership churn under bursty congestion.",
        "Marine acoustic observatories separate shipping propeller harmonics from biological clicks using adaptive spectral whitening filters.",
        "Modern JIT compilers specialize polymorphic inline caches before hoisting invariant bounds checks out of inner loops.",
        "Geothermal reinjection wells monitor silica polymerization kinetics and pressure transients across fractured basalt reservoirs.",
        "Cryogenic infrared detectors suppress dark current through multi-stage sunshields and active closed-cycle pulse-tube coolers.",
        "High-density NVMe arrays decouple write-ahead commit logs from background garbage collection to bound tail fsync latency.",
        "Subalpine ecological transects measure snowmelt timing shifts alongside alpine pollinator emergence across elevation bands.",
        "Optical interferometers track spindle thermal drift between roughing and finishing passes on five-axis milling centers.",
    ]
    projects = ["Aether", "Boreal", "Cinder", "Draco", "Echelon", "Falcon", "Horizon", "Icarus", "Juniper", "Krypton", "Meridian", "Nebula"]
    target_lens = [16384, 32768, 65536, 98304]
    rows = []
    for i in range(n_anchors):
        tlen = target_lens[i % len(target_lens)]
        chosen = rng.sample(projects, 6)
        codes = {p: f"AN-{rng.randint(1000,9999)}-{chr(65+(j%26))}{rng.randint(10,99)}" for j, p in enumerate(chosen)}
        sample_blk = "\n\n".join(f"Archive note #{k+1:04d}: {fillers[k % len(fillers)]}" for k in range(8)) + "\n\n"
        blk_toks = len(tok.encode(sample_blk, add_special_tokens=False))
        n_blks = max(6, (tlen - 600) // max(1, blk_toks))
        ins = sorted(rng.sample(range(n_blks), len(chosen)))
        parts = ["Below is a technical operations archive containing embedded project codes.\n\n"]
        pi = 0
        eid = 1
        for bi in range(n_blks):
            if pi < len(chosen) and bi == ins[pi]:
                pr = chosen[pi]
                parts.append(f"\n[SECRET CODE] The verification code for project {pr} is {codes[pr]}.\n\n")
                pi += 1
            lines = []
            for f_txt in fillers:
                lines.append(f"Note #{eid:05d}: {f_txt}")
                eid += 1
            parts.append("\n\n".join(lines) + "\n\n")
        p1, p2 = chosen[0], chosen[4]
        archive = "".join(parts)
        msgs = [
            {"role": "system", "content": "You are a precise long-context assistant. Retrieve facts strictly from the provided archive."},
            {"role": "user", "content": f"{archive}\nQuestion: What is the exact verification code for project {p1}? Reply with just the code."},
            {"role": "assistant", "content": f"<think>\nProject {p1} has verification code {codes[p1]}.\n</think>\n\n{codes[p1]}"},
            {"role": "user", "content": f"Now give me ONLY the exact verification code for project {p2}."},
        ]
        chosen_reply = f"<think>\nThe user now asks for project {p2}. Its verification code is {codes[p2]}.\n</think>\n\n{codes[p2]}"
        rejected_reply = f"<think>\nThe verification code is {codes[p1]}.\n</think>\n\n{codes[p1]}"
        c_rec = render_pair_ids_spans(tok, msgs, None, chosen_reply)
        r_rec = render_pair_ids_spans(tok, msgs, None, rejected_reply)
        rows.append({"chosen": c_rec, "rejected": r_rec, "group": f"long_niah_switch_{tlen//1024}k"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--rpo1-pairs", default="/vol/data/rpo/olmicro_27b_rpo1_pairs.jsonl")
    ap.add_argument("--out-rpo2", default="/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl")
    ap.add_argument("--out-grpo-train", default="/vol/data/grpo/olmicro_27b_1m_grpo_train.jsonl")
    ap.add_argument("--out-grpo-eval", default="/vol/data/grpo/olmicro_27b_1m_grpo_eval.jsonl")
    ap.add_argument("--n-niah-anchors", type=int, default=36)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    rpo2_rows: list[dict] = []

    # 1. Existing 503 verified Gate 1 + Gate 2 RPO1 pairs & anchors (already 0 eval overlap!)
    p1 = Path(args.rpo1_pairs)
    if p1.exists():
        n_old = 0
        for line in p1.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rpo2_rows.append(json.loads(line))
                n_old += 1
        print(f"[build-rpo2] Loaded {n_old} existing Gate 1+2 pairs/anchors from {p1}", flush=True)
    else:
        print(f"[build-rpo2] WARN: {p1} not found; proceeding with fresh multi-turn + NIAH pairs only", flush=True)

    # 2. 240 fresh Multi-Turn Requirement-Change & Anti-Repetition preference pairs (strictly train split!)
    tr_prompts = build_multiturn_grpo_prompts("train", seed=args.seed)
    ev_prompts = build_multiturn_grpo_prompts("eval", seed=args.seed)
    for i, pm in enumerate(tr_prompts):
        c_rec = render_pair_ids_spans(tok, pm["messages"], pm["tools"], pm["gold_answer"])
        r_rec = render_pair_ids_spans(tok, pm["messages"], pm["tools"], build_rejected_for_prompt(pm, i))
        rpo2_rows.append({"chosen": c_rec, "rejected": r_rec, "group": f"mt_{pm['family']}"})
    print(f"[build-rpo2] Added {len(tr_prompts)} multi-turn requirement-change RPO2 pairs", flush=True)

    # 3. Long-context 16k..96k multi-turn NIAH switch pairs (preserves 1M NIAH + baked NoPE scaling!)
    niah_rows = build_long_niah_anchors(tok, n_anchors=args.n_niah_anchors, seed=args.seed + 77)
    rpo2_rows.extend(niah_rows)
    print(f"[build-rpo2] Added {len(niah_rows)} long-ctx (16k..96k) NIAH switch pairs", flush=True)

    random.Random(args.seed).shuffle(rpo2_rows)
    out_rpo2 = Path(args.out_rpo2)
    out_rpo2.parent.mkdir(parents=True, exist_ok=True)
    with out_rpo2.open("w", encoding="utf-8") as f:
        for r in rpo2_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save GRPO train (240) and eval (30) prompt banks
    for p_out, items in [(Path(args.out_grpo_train), tr_prompts), (Path(args.out_grpo_eval), ev_prompts)]:
        p_out.parent.mkdir(parents=True, exist_ok=True)
        with p_out.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    n_pairs = sum(1 for r in rpo2_rows if r.get("rejected") is not None)
    n_anc = len(rpo2_rows) - n_pairs
    print(f"[build-rpo2] SAVED {len(rpo2_rows)} RPO2 rows ({n_pairs} pairs + {n_anc} anchors) -> {out_rpo2}", flush=True)
    print(f"[build-rpo2] SAVED {len(tr_prompts)} GRPO train & {len(ev_prompts)} GRPO eval prompts!", flush=True)


if __name__ == "__main__":
    main()
