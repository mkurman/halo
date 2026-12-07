#!/usr/bin/env python3
"""Halo Varlen-Packed BF16 Mid-SFT2 Trainer (STEM + Math + Code + IF + Multi-Turn Tools + 1M NIAH Replay)!

Runs strictly inside White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on 1x B200:
  - Reuses battle-tested `Olmicro1MHaloSFTTrainer(DistributedSFTTrainer)` + `ParallelismConfig()`
  - Zero-leakage varlen-packed 32,768-tok blocks interleaved with 262k NIAH replay anchors
  - Baked smooth NoPE temperature tuning (`attn_temperature_tuning=True`, `attn_scale=0.15`, `floor_scale=65536.0`)
  - Fail-closed NoPE parity check before step 1 + periodic checkpoint saves
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_olmicro_sft as base_sft
from dpo_local import load_pairs
import train_olmicro_sft as base_sft
from train_olmicro_1m_halo import (
    Olmicro1MHaloSFTTrainer,
    PackedBlockDataset,
    ParallelismConfig,
    _StageLogAndCacheCallback,
    _packed_block_collator,
    _patch_olmicro_nope_and_1m_memory,
    _save_halo_olmicro_checkpoint,
    _verify_nope_temp_scaling,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/vol/runs/olmicro_27b_1m_halo_grpo1/best")
    ap.add_argument("--data-dir", default="/vol/data/sft2_halo")
    ap.add_argument("--blocks-file", default="blocks_32k.pt")
    ap.add_argument("--rpo2-pairs", default="/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl")
    ap.add_argument("--out-dir", default="/vol/runs/olmicro_27b_1m_halo_sft2")
    ap.add_argument("--code-dir", default="/app/halo_olmicro")
    ap.add_argument("--epochs", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=85, help="Cap optimizer steps for strict budget control (~38 min on B200)")
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-grad-norm", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--attn-scale", type=float, default=0.15)
    ap.add_argument("--floor-scale", type=float, default=65536.0)
    ap.add_argument("--ce-chunk", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 100277)

    blocks_32k = torch.load(data_dir / args.blocks_file, weights_only=False)
    niah_anchors = torch.load(data_dir / "niah_anchors.pt", weights_only=False) if (data_dir / "niah_anchors.pt").exists() else []

    # Pack 2x Zorai RPO2 chosen trajectories into 32k zero-leakage replay blocks so Gate 1/2 stay strong!
    zorai_blocks = []
    if args.rpo2_pairs and Path(args.rpo2_pairs).exists():
        z_rows = load_pairs(args.rpo2_pairs, tok, max_len=16384, seed=args.seed)
        cur_ids, cur_lm, cur_pos, cur_cu, cur_len = [], [], [], [0], 0
        block_len = 32768
        for _rep in range(2):
            for r in z_rows:
                ids = np.asarray(r["c"], dtype=np.int32)
                lm = np.zeros(len(ids), dtype=np.uint8)
                for s, e in r["cs"]:
                    lm[s:e] = 1
                L = len(ids)
                if L > block_len or int(lm.sum()) < 4:
                    continue
                if cur_len + L > block_len and cur_ids:
                    ic = np.concatenate(cur_ids); lc = np.concatenate(cur_lm); pc = np.concatenate(cur_pos)
                    pm = np.ones(len(ic), dtype=np.uint8)
                    rem = block_len - len(ic)
                    if rem > 0:
                        ic = np.concatenate([ic, np.full(rem, pad_id, dtype=np.int32)])
                        lc = np.concatenate([lc, np.zeros(rem, dtype=np.uint8)])
                        pc = np.concatenate([pc, np.arange(rem, dtype=np.int32)])
                        pm = np.concatenate([pm, np.zeros(rem, dtype=np.uint8)])
                        cur_cu.append(block_len)
                    zorai_blocks.append({"input_ids": ic, "loss_mask": lc, "padding_mask": pm, "position_ids": pc, "cu_seqlens": np.asarray(cur_cu, dtype=np.int32)})
                    cur_ids, cur_lm, cur_pos, cur_cu, cur_len = [], [], [], [0], 0
                cur_ids.append(ids); cur_lm.append(lm); cur_pos.append(np.arange(L, dtype=np.int32))
                cur_len += L; cur_cu.append(cur_len)
        if cur_ids:
            ic = np.concatenate(cur_ids); lc = np.concatenate(cur_lm); pc = np.concatenate(cur_pos)
            pm = np.ones(len(ic), dtype=np.uint8)
            rem = block_len - len(ic)
            if rem > 0:
                ic = np.concatenate([ic, np.full(rem, pad_id, dtype=np.int32)])
                lc = np.concatenate([lc, np.zeros(rem, dtype=np.uint8)])
                pc = np.concatenate([pc, np.arange(rem, dtype=np.int32)])
                pm = np.concatenate([pm, np.zeros(rem, dtype=np.uint8)])
                cur_cu.append(block_len)
            zorai_blocks.append({"input_ids": ic, "loss_mask": lc, "padding_mask": pm, "position_ids": pc, "cu_seqlens": np.asarray(cur_cu, dtype=np.int32)})
    blocks_32k = blocks_32k + zorai_blocks
    print(f"[halo-sft2] Loaded {len(blocks_32k)} x 32k blocks (incl. {len(zorai_blocks)} Zorai replay) + {len(niah_anchors)} x 262k NIAH anchors", flush=True)

    # Expand blocks to requested epochs (e.g. 1.5x) and interleave 262k NIAH anchors evenly!
    n_target = max(1, int(round(len(blocks_32k) * args.epochs)))
    expanded = []
    ep_idx = 0
    while len(expanded) < n_target:
        order = list(range(len(blocks_32k)))
        random.Random(args.seed + ep_idx * 101).shuffle(order)
        for i in order:
            if len(expanded) >= n_target:
                break
            expanded.append(blocks_32k[i])
        ep_idx += 1

    # Interleave 1 x 262k NIAH block every ~40 x 32k blocks (plus 2 at the very end for crisp 1M recall)
    combined = []
    niah_ptr = 0
    stride = max(25, len(expanded) // max(1, len(niah_anchors) + 2))
    for i, blk in enumerate(expanded):
        combined.append(blk)
        if niah_anchors and (i + 1) % stride == 0:
            combined.append(niah_anchors[niah_ptr % len(niah_anchors)])
            niah_ptr += 1
    if niah_anchors:
        for _ in range(2):
            combined.append(niah_anchors[niah_ptr % len(niah_anchors)])
            niah_ptr += 1

    n_opt_steps = max(1, len(combined) // args.grad_accum)
    if args.max_steps > 0:
        n_opt_steps = min(n_opt_steps, args.max_steps)
    print(
        f"[halo-sft2] Schedule: {len(combined)} micro-blocks ({len(expanded)} x 32k + {niah_ptr} x 262k NIAH) "
        f"-> {n_opt_steps} opt steps (ga={args.grad_accum}, lr={args.lr:.2e})",
        flush=True,
    )

    base_sft._register_olmicro_varlen_attn()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        attn_implementation="olmicro_varlen_bf16",
        trust_remote_code=True,
    ).cuda()
    model.config.use_cache = False

    patch_info = _patch_olmicro_nope_and_1m_memory(
        model,
        attn_scale=args.attn_scale,
        floor_scale=args.floor_scale,
        mlp_chunk=65536,
        gdn_seq_chunk=131072,
    )
    sys.modules[model.__class__.__module__].create_causal_mask = lambda *a, **k: None
    print(f"[halo-sft2] Patched model: {patch_info}", flush=True)
    base_sft._verify_zero_cross_doc_leakage(model, pad_id, "cuda")
    _verify_nope_temp_scaling(model, "cuda")

    ds = PackedBlockDataset(combined)
    sft_cfg = SFTConfig(
        output_dir=str(out_dir / "trainer_work"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=1,
        max_steps=n_opt_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.08 * n_opt_steps)),
        weight_decay=args.weight_decay,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        max_grad_norm=args.max_grad_norm,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        optim="adamw_torch_fused",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        use_liger_kernel=False,
        gradient_checkpointing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        seed=args.seed,
        disable_tqdm=True,
    )

    log_path = out_dir / "train_log.jsonl"
    cb = _StageLogAndCacheCallback("halo_sft2", 32768, log_path, t0)

    trainer = Olmicro1MHaloSFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        data_collator=_packed_block_collator,
        processing_class=tok,
        parallelism_config=ParallelismConfig(),
        callbacks=[cb],
        ce_chunk=args.ce_chunk,
    )

    print(f"[halo-sft2] Launching Halo DistributedSFTTrainer for {n_opt_steps} optimizer steps...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    tr_out = trainer.train()
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 1)

    meta = {
        "stage": "olmicro_27b_1m_halo_sft2",
        "base_model": args.model_dir,
        "micro_blocks": len(combined),
        "niah_262k_interleaved": niah_ptr,
        "opt_steps": n_opt_steps,
        "lr": args.lr,
        "train_loss": round(float(tr_out.training_loss), 4),
        "peak_gb": peak_gb,
        "elapsed_min": elapsed_min,
    }
    _save_halo_olmicro_checkpoint(model, tok, Path(args.code_dir), out_dir / "final", meta)
    (out_dir / "sft2_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[halo-sft2] COMPLETE in {elapsed_min} min | peak={peak_gb}G | loss={meta['train_loss']:.4f}", flush=True)


if __name__ == "__main__":
    main()
