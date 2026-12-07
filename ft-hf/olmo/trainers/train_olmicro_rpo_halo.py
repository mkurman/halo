#!/usr/bin/env python3
"""Halo Varlen-Packed BF16 RPO2 (DPO + alpha*NLL) Trainer for Olmicro-2.7B-1M inside White Circle Halo!

Runs inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on 1x B200:
  - Uses Halo's `DistributedSFTTrainer` + `ParallelismConfig()` + `WorldMetrics` + `halo.models.segment_markers`
  - Exact zero-cross-document-leakage varlen packing (`olmicro_varlen_bf16` + `fla` `chunk_gated_delta_rule(cu_seqlens=...)`)
  - Preserves baked-in smooth NoPE log-temperature tuning (`attn_temperature_tuning=True`, `attn_scale=0.15`, `floor_scale=65536.0`)
  - Precomputes reference log-probs once before training (no second model in VRAM!), then packs up to 96k tokens per step
  - Mandatory fail-closed unit tests before step 1: packed-vs-solo logp parity + NoPE temperature scaling identity check
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import pkgutil
import random
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig

import halo
import halo.models.segment_markers as halo_seg
from halo.trainers.sft import DistributedSFTTrainer

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_olmicro_sft as base_sft
from dpo_local import load_pairs
from train_olmicro_1m_halo import (
    _patch_olmicro_nope_and_1m_memory,
    _save_halo_olmicro_checkpoint,
    _verify_nope_temp_scaling,
)

halo_seg._PACKING_MEASURED_DENSE_MODEL_TYPES = halo_seg._PACKING_MEASURED_DENSE_MODEL_TYPES | frozenset({"olmicro"})


def _find_parallelism_config():
    for mod_name in ("halo.config", "halo.parallelism", "halo.distributed", "halo.trainers.config", "halo.trainers"):
        try:
            m = importlib.import_module(mod_name)
            if hasattr(m, "ParallelismConfig"):
                return getattr(m, "ParallelismConfig")
        except Exception:
            pass
    for _, name, _ in pkgutil.walk_packages(halo.__path__, halo.__name__ + "."):
        try:
            m = importlib.import_module(name)
            if hasattr(m, "ParallelismConfig"):
                return getattr(m, "ParallelismConfig")
        except Exception:
            pass
    raise ImportError("Could not locate ParallelismConfig in halo package")


ParallelismConfig = _find_parallelism_config()
PAD_GAP = 32


def _chunk_neg_ce(lm_head, h_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
    logits = lm_head(h_chunk.to(lm_head.weight.dtype))
    return -F.cross_entropy(logits.float(), y_chunk, reduction="none")


def pack_sequences(seqs: list[tuple[list[int], list[list[int]]]], pad_id: int, device: str):
    ids_parts, pmask_parts, pos_parts = [], [], []
    cu_all = [0]
    tgt_pos_parts, tgt_seq_parts = [], []
    offset = 0
    max_seg = 1
    for seq_idx, (toks, spans) in enumerate(seqs):
        if seq_idx > 0:
            ids_parts.append(np.full(PAD_GAP, pad_id, dtype=np.int64))
            pmask_parts.append(np.zeros(PAD_GAP, dtype=np.int64))
            pos_parts.append(np.zeros(PAD_GAP, dtype=np.int64))
            offset += PAD_GAP
            cu_all.append(offset)
        L = len(toks)
        if L > max_seg:
            max_seg = L
        ids_parts.append(np.asarray(toks, dtype=np.int64))
        pmask_parts.append(np.ones(L, dtype=np.int64))
        pos_parts.append(np.arange(L, dtype=np.int64))
        lmask = np.zeros(L - 1, dtype=bool)
        for a, b in spans:
            lo = max(1, int(a)) - 1
            hi = min(L, int(b)) - 1
            if hi > lo:
                lmask[lo:hi] = True
        rel_pos = np.nonzero(lmask)[0]
        if len(rel_pos) > 0:
            tgt_pos_parts.append(offset + rel_pos)
            tgt_seq_parts.append(np.full(len(rel_pos), seq_idx, dtype=np.int64))
        offset += L
        cu_all.append(offset)

    input_ids = torch.from_numpy(np.concatenate(ids_parts)).unsqueeze(0).to(device, non_blocking=True)
    padding_mask = torch.from_numpy(np.concatenate(pmask_parts)).unsqueeze(0).to(device, non_blocking=True)
    position_ids = torch.from_numpy(np.concatenate(pos_parts)).unsqueeze(0).to(device, non_blocking=True)
    cu_t = torch.tensor(cu_all, dtype=torch.int32, device=device)
    if tgt_pos_parts:
        tgt_pos = torch.from_numpy(np.concatenate(tgt_pos_parts)).to(device, non_blocking=True)
        tgt_seq = torch.from_numpy(np.concatenate(tgt_seq_parts)).to(device, non_blocking=True)
    else:
        tgt_pos = torch.zeros(0, dtype=torch.long, device=device)
        tgt_seq = torch.zeros(0, dtype=torch.long, device=device)
    return input_ids, padding_mask, position_ids, cu_t, max_seg, tgt_pos, tgt_seq


def packed_seq_logps(model, seqs, pad_id: int, device: str, ce_chunk: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    n_seqs = len(seqs)
    input_ids, padding_mask, position_ids, cu_t, max_seg, tgt_pos, tgt_seq = pack_sequences(seqs, pad_id, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(
            input_ids=input_ids,
            attention_mask=padding_mask,
            position_ids=position_ids,
            cu_seq_lens_q=cu_t,
            cu_seq_lens_k=cu_t,
            max_length_q=max_seg,
            max_length_k=max_seg,
            use_cache=False,
        ).last_hidden_state[0, :-1]

    if tgt_pos.numel() == 0:
        return torch.zeros(n_seqs, device=device, dtype=torch.float32), torch.zeros(n_seqs, device=device, dtype=torch.float32)

    hs = h[tgt_pos]
    ys = input_ids[0, 1:][tgt_pos]
    parts = []
    for s in range(0, hs.shape[0], ce_chunk):
        if torch.is_grad_enabled():
            parts.append(checkpoint(_chunk_neg_ce, model.lm_head, hs[s : s + ce_chunk], ys[s : s + ce_chunk], use_reentrant=False))
        else:
            parts.append(_chunk_neg_ce(model.lm_head, hs[s : s + ce_chunk], ys[s : s + ce_chunk]))
    tok_lp = torch.cat(parts)
    lp_sum = torch.zeros(n_seqs, device=device, dtype=torch.float32).index_add(0, tgt_seq, tok_lp)
    tok_cnt = torch.zeros(n_seqs, device=device, dtype=torch.float32).index_add(0, tgt_seq, torch.ones_like(tok_lp))
    return lp_sum, tok_cnt


def _verify_packed_rpo_parity(model, rows: list[dict], pad_id: int, device: str) -> None:
    sample = [r for r in rows if r["r"] is not None][:2]
    if len(sample) < 2:
        return
    seqs = [(sample[0]["c"][:512], [[min(400, len(sample[0]["c"][:512]) - 16), len(sample[0]["c"][:512])]]),
            (sample[1]["c"][:512], [[min(400, len(sample[1]["c"][:512]) - 16), len(sample[1]["c"][:512])]])]
    model.eval()
    with torch.no_grad():
        lp_p, cnt_p = packed_seq_logps(model, seqs, pad_id, device)
        lp_0, _ = packed_seq_logps(model, [seqs[0]], pad_id, device)
        lp_1, _ = packed_seq_logps(model, [seqs[1]], pad_id, device)
    d0 = abs(float((lp_p[0] - lp_0[0]).item())) / max(1.0, float(cnt_p[0].item()))
    d1 = abs(float((lp_p[1] - lp_1[0]).item())) / max(1.0, float(cnt_p[1].item()))
    print(f"[halo-rpo-check] packed vs solo per-tok logp diff: seq0={d0:.5f}, seq1={d1:.5f}", flush=True)
    assert max(d0, d1) < 0.05, f"Packed RPO parity FAILED: d0={d0}, d1={d1}"


def build_packed_rpo_steps(rows: list[dict], token_budget: int, max_rows_per_step: int, seed: int) -> list[list[dict]]:
    """Greedy length-sorted packing into steps of <= token_budget (both chosen & rejected counted)."""
    def _row_toks(r):
        return len(r["c"]) + (len(r["r"]) + PAD_GAP if r["r"] is not None else 0) + PAD_GAP

    ordered = sorted(rows, key=_row_toks)
    steps, cur, cur_t = [], [], 0
    for r in ordered:
        rt = _row_toks(r)
        if cur and (cur_t + rt > token_budget or len(cur) >= max_rows_per_step):
            steps.append(cur)
            cur, cur_t = [], 0
        cur.append(r)
        cur_t += rt
    if cur:
        steps.append(cur)
    random.Random(seed).shuffle(steps)
    return steps


class RPOPackedDataset(Dataset):
    def __init__(self, steps: list[list[dict]]):
        self.steps = steps

    def __len__(self) -> int:
        return len(self.steps)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"rows": self.steps[idx]}


class OlmicroHaloRPOTrainer(DistributedSFTTrainer):
    """Halo DistributedSFTTrainer running exact varlen-packed BF16 RPO (DPO + alpha*NLL) on OlmicroForCausalLM."""

    def __init__(self, *args, pad_id: int, beta: float, alpha: float, ce_chunk: int = 8192, **kwargs):
        super().__init__(*args, **kwargs)
        self.pad_id = pad_id
        self.beta = beta
        self.alpha = alpha
        self.ce_chunk = ce_chunk
        self.last_rpo_stats: dict[str, float] = {}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        rows = inputs["rows"]
        device = next(model.parameters()).device
        pair_idx = [i for i, r in enumerate(rows) if r["r"] is not None]
        seqs = [(r["c"], r["cs"]) for r in rows] + [(rows[i]["r"], rows[i]["rs"]) for i in pair_idx]

        lp_all, cnt_all = packed_seq_logps(model, seqs, self.pad_id, str(device), ce_chunk=self.ce_chunk)
        n = len(rows)
        pi_c, cnt_c = lp_all[:n], cnt_all[:n].clamp(min=1.0)

        # Anchor / SFT NLL term on ALL chosen sequences
        nll_loss = (-pi_c / cnt_c).mean()
        dpo_loss = torch.zeros((), device=device, dtype=torch.float32)
        acc_val = 0.0
        margin_val = 0.0

        if pair_idx:
            pi_cp = pi_c[pair_idx]
            pi_rp = lp_all[n:]
            ref_cp = torch.tensor([rows[i]["ref_c"] for i in pair_idx], device=device, dtype=torch.float32)
            ref_rp = torch.tensor([rows[i]["ref_r"] for i in pair_idx], device=device, dtype=torch.float32)
            logits_dpo = self.beta * ((pi_cp - ref_cp) - (pi_rp - ref_rp))
            dpo_loss = -F.logsigmoid(logits_dpo).mean()
            with torch.no_grad():
                acc_val = float((logits_dpo > 0).float().mean().item())
                margin_val = float(logits_dpo.mean().item())
            loss = dpo_loss + self.alpha * nll_loss
        else:
            loss = self.alpha * nll_loss

        self.last_rpo_stats = {
            "dpo": round(float(dpo_loss.detach().item()), 4),
            "nll": round(float(nll_loss.detach().item()), 4),
            "acc": round(acc_val, 3),
            "margin": round(margin_val, 3),
            "n_rows": n,
            "n_pairs": len(pair_idx),
        }
        mode = "train" if model.training else "eval"
        tot_toks = sum(len(s) for s, _ in seqs)
        self._loss_metrics[mode].sum("attended_tokens", tot_toks * int(model.training))
        self._loss_metrics[mode].fraction("dpo_acc", torch.tensor(acc_val * max(1, len(pair_idx)), device=device), max(1, len(pair_idx)))
        outputs = SimpleNamespace(loss=loss, logits=None)
        return (loss, outputs) if return_outputs else loss


class _RPOLogCallback(TrainerCallback):
    def __init__(self, trainer_ref: list, log_path: Path, t0: float):
        self.trainer_ref = trainer_ref
        self.log_path = log_path
        self.t0 = t0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        tr = self.trainer_ref[0]
        st = getattr(tr, "last_rpo_stats", {})
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        torch.cuda.reset_peak_memory_stats()
        rec = {
            "step": state.global_step,
            "total_steps": state.max_steps,
            "loss": round(float(logs.get("loss", 0.0)), 4),
            "grad_norm": round(float(logs.get("grad_norm", 0.0)), 3),
            "lr": float(logs.get("learning_rate", 0.0)),
            "peak_gb": round(peak_gb, 1),
            "min": round((time.time() - self.t0) / 60.0, 2),
            **st,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[halo-rpo2] step {state.global_step:3d}/{state.max_steps} | loss={rec['loss']:.4f} "
            f"dpo={rec.get('dpo',0):.4f} nll={rec.get('nll',0):.4f} acc={rec.get('acc',0):.2f} "
            f"margin={rec.get('margin',0):+.2f} gn={rec['grad_norm']:5.2f} lr={rec['lr']:.2e} "
            f"peak={peak_gb:5.1f}G ({rec['min']:.1f}m)",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--code-dir", default="/app/halo_olmicro")
    ap.add_argument("--lr", type=float, default=4.0e-6)
    ap.add_argument("--beta", type=float, default=0.10)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--token-budget", type=int, default=98304)
    ap.add_argument("--max-rows-per-step", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=102400)
    ap.add_argument("--ce-chunk", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    base_sft._register_olmicro_varlen_attn()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    code_dir = Path(args.code_dir)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    tok.model_max_length = 1048576
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 100277

    rows = load_pairs(args.pairs, tok, args.max_len, args.seed)
    n_pairs = sum(1 for r in rows if r["r"] is not None)
    print(f"[halo-rpo2] Loaded {len(rows)} rows ({n_pairs} pairs + {len(rows)-n_pairs} anchors) from {args.pairs}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="olmicro_varlen_bf16", trust_remote_code=True
    ).cuda()
    model.config.use_cache = False
    attn_scale = float(getattr(model.config, "attn_scale", 0.15))
    floor_scale = float(getattr(model.config, "floor_scale", 65536.0))
    info = _patch_olmicro_nope_and_1m_memory(model, attn_scale=attn_scale, floor_scale=floor_scale, mlp_chunk=65536, gdn_seq_chunk=131072)
    sys.modules[model.__class__.__module__].create_causal_mask = lambda *a, **k: None
    print(f"[halo-rpo2] Patched: {info} + no_4d_causal_mask", flush=True)

    _verify_packed_rpo_parity(model, rows, pad_id, "cuda")
    _verify_nope_temp_scaling(model, "cuda")

    # Precompute exact reference log-probs once (and cache to disk so retries take 0.1s!)
    ref_cache_path = out_root / "ref_logps_cache.json"
    t_ref = time.time()
    loaded_cache = False
    if ref_cache_path.exists():
        try:
            cache_obj = json.loads(ref_cache_path.read_text(encoding="utf-8"))
            if cache_obj.get("n_rows") == len(rows) and cache_obj.get("n_pairs") == n_pairs:
                for idx_s, vals in cache_obj["refs"].items():
                    ri = int(idx_s)
                    rows[ri]["ref_c"], rows[ri]["ref_r"] = float(vals[0]), float(vals[1])
                loaded_cache = True
                print(f"[halo-rpo2] Loaded cached ref log-probs for {n_pairs} pairs from {ref_cache_path}", flush=True)
        except Exception:
            pass
    if not loaded_cache:
        model.eval()
        for ri, r in enumerate(rows):
            r["_orig_idx"] = ri
        ref_steps = build_packed_rpo_steps(rows, token_budget=max(args.token_budget, 196608), max_rows_per_step=32, seed=args.seed)
        refs_dict: dict[str, list[float]] = {}
        with torch.no_grad():
            for st_rows in ref_steps:
                pair_idx = [i for i, r in enumerate(st_rows) if r["r"] is not None]
                if not pair_idx:
                    continue
                seqs = [(st_rows[i]["c"], st_rows[i]["cs"]) for i in pair_idx] + [(st_rows[i]["r"], st_rows[i]["rs"]) for i in pair_idx]
                lp, _ = packed_seq_logps(model, seqs, pad_id, "cuda", ce_chunk=args.ce_chunk)
                m = len(pair_idx)
                for k, ridx in enumerate(pair_idx):
                    rc, rr = float(lp[k].item()), float(lp[m + k].item())
                    st_rows[ridx]["ref_c"] = rc
                    st_rows[ridx]["ref_r"] = rr
                    refs_dict[str(st_rows[ridx]["_orig_idx"])] = [rc, rr]
        ref_cache_path.write_text(json.dumps({"n_rows": len(rows), "n_pairs": n_pairs, "refs": refs_dict}), encoding="utf-8")
        torch.cuda.empty_cache()
        print(f"[halo-rpo2] Precomputed & cached ref log-probs for {n_pairs} pairs across {len(ref_steps)} steps in {time.time()-t_ref:.1f}s", flush=True)

    model.train()

    steps = build_packed_rpo_steps(rows, token_budget=args.token_budget, max_rows_per_step=args.max_rows_per_step, seed=args.seed + 1)
    ds = RPOPackedDataset(steps)
    grad_accum = max(1, int(args.grad_accum))
    opt_steps = max(1, math.ceil(len(steps) * args.epochs / grad_accum))
    print(
        f"[halo-rpo2] Training {args.epochs} epoch x {len(steps)} micro-steps (grad_accum={grad_accum} -> {opt_steps} opt steps, "
        f"budget={args.token_budget:,}, lr={args.lr:.1e}, beta={args.beta}, alpha={args.alpha})",
        flush=True,
    )

    t0 = time.time()
    log_path = out_root / "rpo2_log.jsonl"
    trainer_box: list[Any] = [None]
    sft_cfg = SFTConfig(
        output_dir=str(out_root / "_tmp"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        warmup_steps=max(2, opt_steps // 10),
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.15},
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        optim="adamw_torch_fused",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        use_liger_kernel=False,
        gradient_checkpointing=False,
        max_length=args.max_len,
        dataset_kwargs={"skip_prepare_dataset": True},
        seed=args.seed,
        disable_tqdm=True,
    )

    torch.cuda.reset_peak_memory_stats()
    trainer = OlmicroHaloRPOTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        processing_class=tok,
        data_collator=lambda batch: batch[0],
        parallelism_config=ParallelismConfig(),
        pad_id=pad_id,
        beta=args.beta,
        alpha=args.alpha,
        ce_chunk=args.ce_chunk,
        callbacks=[_RPOLogCallback(trainer_box, log_path, t0)],
    )
    trainer_box[0] = trainer
    trainer.train()

    _save_halo_olmicro_checkpoint(
        model, tok, code_dir, out_root / "final",
        {
            "trainer": "halo.trainers.sft.DistributedSFTTrainer (RPO2)",
            "base_model": args.model_dir,
            "rows": len(rows),
            "pairs": n_pairs,
            "beta": args.beta,
            "alpha": args.alpha,
            "lr": args.lr,
            "total_min": round((time.time() - t0) / 60.0, 2),
        },
    )
    shutil.rmtree(out_root / "_tmp", ignore_errors=True)
    print(f"[halo-rpo2] COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_root / 'final'}", flush=True)


if __name__ == "__main__":
    main()
