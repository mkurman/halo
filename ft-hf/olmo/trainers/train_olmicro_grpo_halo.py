#!/usr/bin/env python3
"""Halo Online Multi-Turn Anti-Repetition & Requirement-Change GRPO Trainer for Olmicro-2.7B-1M!

Runs inside White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on 1x B200:
  - Uses Halo's `DistributedSFTTrainer` + `ParallelismConfig()` + `WorldMetrics` + `halo.models.segment_markers`
  - Fast zero-padding batched rollouts: single prefill + `OlmicroDynamicCache.reorder_cache` -> G=8 parallel BF16 decode
  - Deterministic tamper-proof multi-turn verifier (`multiturn_grpo_env.score_multiturn_completion`):
      * Hard anti-repetition penalty (4-gram Jaccard vs Turn 1 answer) when requirements change
      * Entity-switch web_search without old-topic bleed
      * Strict format rewrites (JSON / Mermaid / 3-bullet / Markdown table)
      * Constraint flips & pushback (Python AST + line limits, exclusions, replacements)
      * Post-tool non-empty synthesis (kills empty </think> responses & redundant tool loops)
      * Long-context multi-turn switch (prevents repeating Project A when asked for Project B)
  - Exact zero-leakage varlen-packed BF16 Dr. GRPO + PPO-clip + k3 KL against frozen RPO2 ref + interleaved NIAH/RPO anchors
  - Mandatory fail-closed parity checks before step 1 + held-out 30-prompt greedy eval every 20 steps (saves `best` + `final`)
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import pkgutil
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from trl import SFTConfig

import halo
import halo.models.segment_markers as halo_seg
from halo.trainers.sft import DistributedSFTTrainer

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_olmicro_sft as base_sft
from dpo_local import load_pairs
from multiturn_grpo_env import score_multiturn_completion
from train_olmicro_1m_halo import (
    _patch_olmicro_nope_and_1m_memory,
    _save_halo_olmicro_checkpoint,
    _verify_nope_temp_scaling,
)
from train_olmicro_rpo_halo import PAD_GAP, _chunk_neg_ce, pack_sequences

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


def _register_olmicro_grpo_attn() -> None:
    """Register unified attention supporting BOTH packed cu_seq_lens_q training AND cached decode (Tq==1 is_causal=False)!"""
    import inspect
    from torch.nn.attention.varlen import varlen_attn

    _va_has_gqa = "enable_gqa" in inspect.signature(varlen_attn).parameters

    def _va(q, k, v, cu_q, cu_k, ml_q, ml_k, scale, gqa):
        if _va_has_gqa:
            return varlen_attn(q, k, v, cu_q, cu_k, ml_q, ml_k, scale=scale, window_size=(-1, 0), enable_gqa=gqa)
        return varlen_attn(q, k, v, cu_q, cu_k, ml_q, ml_k, scale=scale, window_size=(-1, 0))

    def olmicro_grpo_bf16(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        **kwargs,
    ):
        B, Hq, Tq, D = query.shape
        Hkv = key.shape[1]
        Tk = key.shape[2]
        cu_q = kwargs.get("cu_seq_lens_q")
        max_q = kwargs.get("max_length_q")

        if cu_q is None:
            # Generation / uncached or cached prefill/decode path
            is_c = (Tq > 1 and Tq == Tk)
            out = F.scaled_dot_product_attention(
                query.to(torch.bfloat16),
                key.to(torch.bfloat16),
                value.to(torch.bfloat16),
                is_causal=is_c,
                enable_gqa=(Hq != Hkv),
                scale=scaling,
            )
            return out.transpose(1, 2), None

        q = query.transpose(1, 2).reshape(B * Tq, Hq, D).contiguous().to(torch.bfloat16)
        k = key.transpose(1, 2).reshape(B * Tk, Hkv, D).contiguous().to(torch.bfloat16)
        v = value.transpose(1, 2).reshape(B * Tk, Hkv, D).contiguous().to(torch.bfloat16)
        cu = cu_q.to(device=q.device, dtype=torch.int32)
        ml = int(max_q) if max_q is not None else int((cu[1:] - cu[:-1]).max().item())
        out = _va(q, k, v, cu, cu, ml, ml, scaling, (Hq != Hkv))
        return out.reshape(B, Tq, Hq, D).to(query.dtype), None

    ALL_ATTENTION_FUNCTIONS["olmicro_grpo_bf16"] = olmicro_grpo_bf16


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Vectorized top-p sampling over [B, V] logits (greedy if temperature <= 0)."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / max(1e-5, temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        choice = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
def generate_group_rollouts(
    model,
    prompt_ids: list[int],
    group_size: int,
    max_new_tokens: int,
    eos_ids: set[int],
    temperature: float = 0.85,
    top_p: float = 0.95,
    device: str = "cuda",
) -> list[list[int]]:
    """Zero-padding single-prefill + `OlmicroDynamicCache.reorder_cache` -> G parallel BF16 rollouts!"""
    was_training = model.training
    model.eval()
    prev_use_cache = model.config.use_cache
    model.config.use_cache = True

    x0 = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=x0, past_key_values=None, use_cache=True, logits_to_keep=1)
    past = out.past_key_values
    first_logits = out.logits[:, -1, :].expand(group_size, -1)  # [G, V]

    if group_size > 1:
        past.reorder_cache(torch.zeros(group_size, dtype=torch.long, device=device))

    nxt = _sample_next_token(first_logits, temperature=temperature, top_p=top_p)  # [G]
    eos_t = torch.tensor(sorted(eos_ids), dtype=torch.long, device=device)
    finished = torch.isin(nxt, eos_t)
    gen_cols = [nxt.tolist()]

    for _ in range(max_new_tokens - 1):
        if bool(finished.all().item()):
            break
        cur = nxt.unsqueeze(1)  # [G, 1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=cur, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        nxt = _sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
        nxt = torch.where(finished, eos_t[0], nxt)
        gen_cols.append(nxt.tolist())
        finished = finished | torch.isin(nxt, eos_t)

    del past, out
    model.config.use_cache = prev_use_cache
    if was_training:
        model.train()

    # Trim each completion right after its first EOS token (keeping EOS so model learns clean stopping!)
    completions: list[list[int]] = []
    for g in range(group_size):
        seq = []
        for col in gen_cols:
            t = col[g]
            seq.append(t)
            if t in eos_ids:
                break
        completions.append(seq)
    return completions


def packed_token_logps(
    model,
    seqs: list[tuple[list[int], list[list[int]]]],
    pad_id: int,
    device: str,
    ce_chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact per-token log-probs [K] and sequence index [K] for all completion tokens across packed seqs."""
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
        return torch.zeros(0, device=device, dtype=torch.float32), torch.zeros(0, device=device, dtype=torch.long)

    hs = h[tgt_pos]
    ys = input_ids[0, 1:][tgt_pos]
    parts = []
    for s in range(0, hs.shape[0], ce_chunk):
        if torch.is_grad_enabled():
            parts.append(checkpoint(_chunk_neg_ce, model.lm_head, hs[s : s + ce_chunk], ys[s : s + ce_chunk], use_reentrant=False))
        else:
            parts.append(_chunk_neg_ce(model.lm_head, hs[s : s + ce_chunk], ys[s : s + ce_chunk]))
    return torch.cat(parts), tgt_seq


@torch.no_grad()
def _verify_batched_gen_and_logp_parity(model, tok, pad_id: int, eos_ids: set[int], device: str) -> None:
    """Fail-closed check: (1) G=3 reorder_cache greedy matches G=1 greedy bit-for-bit; (2) packed token logp == solo!"""
    p_str = tok.apply_chat_template(
        [{"role": "user", "content": "Reply with the exact word: CALIBRATED"}],
        tokenize=False, add_generation_prompt=True,
    )
    p_ids = tok.encode(p_str, add_special_tokens=False)
    g1 = generate_group_rollouts(model, p_ids, group_size=1, max_new_tokens=16, eos_ids=eos_ids, temperature=0.0, device=device)[0]
    g3 = generate_group_rollouts(model, p_ids, group_size=3, max_new_tokens=16, eos_ids=eos_ids, temperature=0.0, device=device)
    same = all(x == g1 for x in g3)
    print(f"[halo-grpo-check] reorder_cache G=3 vs G=1 greedy match={same} (len={len(g1)}, txt={tok.decode(g1)!r})", flush=True)
    assert same, f"Batched reorder_cache greedy diverged: g1={g1} vs g3={g3}"

    # Verify packed token logp matches solo
    s0 = (p_ids + g1, [[len(p_ids), len(p_ids) + len(g1)]])
    lp_p, seq_i = packed_token_logps(model, [s0, s0], pad_id, device)
    lp_s, _ = packed_token_logps(model, [s0], pad_id, device)
    diff = float((lp_p[seq_i == 1] - lp_s).abs().mean().item())
    print(f"[halo-grpo-check] packed vs solo token logp mean_diff={diff:.6f}", flush=True)
    assert diff < 0.05, f"Packed GRPO logp parity failed: {diff}"


@torch.no_grad()
def evaluate_multiturn_suite(model, tok, eval_prompts: list[dict[str, Any]], eos_ids: set[int], max_new: int = 384) -> dict[str, Any]:
    """Greedy evaluation on the 30 held-out multi-turn requirement-change prompts."""
    by_fam: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    n_empty = 0
    n_rep = 0
    n_pass = 0
    for pm in eval_prompts:
        p_str = tok.apply_chat_template(pm["messages"], tools=pm.get("tools"), tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        comp_ids = generate_group_rollouts(model, p_ids, group_size=1, max_new_tokens=max_new, eos_ids=eos_ids, temperature=0.0)[0]
        comp_txt = tok.decode(comp_ids, skip_special_tokens=False)
        for stop_s in ("<|im_end|>", "<|endoftext|>"):
            comp_txt = comp_txt.replace(stop_s, "")
        sc, info = score_multiturn_completion(pm, comp_txt)
        all_scores.append(sc)
        by_fam[pm["family"]].append(sc)
        if sc >= 0.70:
            n_pass += 1
        if sc <= -0.49 and not info.get("degenerate"):
            n_empty += 1
        if info.get("repeat_jaccard", 0.0) > 0.28:
            n_rep += 1

    return {
        "mean_reward": round(sum(all_scores) / max(1, len(all_scores)), 4),
        "pass_rate": round(n_pass / max(1, len(all_scores)), 4),
        "pass_count": f"{n_pass}/{len(all_scores)}",
        "empty_count": n_empty,
        "repeat_count": n_rep,
        "by_family": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_fam.items())},
    }


class StepIndexDataset(Dataset):
    def __init__(self, n_steps: int):
        self.n_steps = n_steps

    def __len__(self) -> int:
        return self.n_steps

    def __getitem__(self, idx: int) -> dict[str, int]:
        return {"step_idx": idx}


class OlmicroHaloOnlineGRPOTrainer(DistributedSFTTrainer):
    """Halo DistributedSFTTrainer executing true Online Multi-Turn Dr. GRPO + PPO-clip + k3 KL + Anchor Preservation!"""

    def __init__(
        self,
        *args,
        ref_model,
        tok,
        train_prompts: list[dict[str, Any]],
        eval_prompts: list[dict[str, Any]],
        anchor_rows: list[dict[str, Any]],
        pad_id: int,
        eos_ids: set[int],
        group_size: int = 8,
        prompts_per_step: int = 2,
        max_new_tokens: int = 384,
        temperature: float = 0.85,
        beta_kl: float = 0.04,
        clip_eps: float = 0.20,
        anchor_every: int = 8,
        anchor_weight: float = 0.25,
        ce_chunk: int = 4096,
        seed: int = 2026,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ref_model = ref_model
        self.tok = tok
        self.train_prompts = train_prompts
        self.eval_prompts = eval_prompts
        self.anchor_rows = anchor_rows
        self.pad_id = pad_id
        self.eos_ids = eos_ids
        self.group_size = group_size
        self.prompts_per_step = prompts_per_step
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.beta_kl = beta_kl
        self.clip_eps = clip_eps
        self.anchor_every = anchor_every
        self.anchor_weight = anchor_weight
        self.ce_chunk = ce_chunk
        self.rng = random.Random(seed)
        self.pass_ema: dict[str, float] = {p["id"]: 0.5 for p in train_prompts}
        self.last_grpo_stats: dict[str, Any] = {}

        # Pre-tokenize all 240 train prompts once!
        self.prompt_ids_cache: dict[str, list[int]] = {}
        for pm in train_prompts:
            p_str = tok.apply_chat_template(pm["messages"], tools=pm.get("tools"), tokenize=False, add_generation_prompt=True)
            self.prompt_ids_cache[pm["id"]] = tok.encode(p_str, add_special_tokens=False)

    def _pick_prompts(self) -> list[dict[str, Any]]:
        """Prioritized sampling: focus compute on prompts with 0.05 < pass_ema < 0.92, with 25% uniform exploration."""
        active = [p for p in self.train_prompts if self.pass_ema[p["id"]] < 0.92]
        pool = active if len(active) >= self.prompts_per_step else self.train_prompts
        chosen = []
        for _ in range(self.prompts_per_step):
            if self.rng.random() < 0.25:
                chosen.append(self.rng.choice(self.train_prompts))
            else:
                # Sample inversely weighted by pass_ema (harder prompts get more love!)
                cand = self.rng.sample(pool, min(8, len(pool)))
                cand.sort(key=lambda x: self.pass_ema[x["id"]])
                chosen.append(cand[0])
        return chosen

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        step_idx = int(inputs["step_idx"])
        device = next(model.parameters()).device
        t_roll = time.time()

        picked = self._pick_prompts()
        kept_seqs: list[tuple[list[int], list[list[int]]]] = []
        kept_advs: list[float] = []
        all_rewards: list[float] = []
        n_groups_kept = 0
        n_rep = 0
        n_empty = 0

        # 1. On-policy batched rollout generation (G=8 per prompt)
        for pm in picked:
            p_ids = self.prompt_ids_cache[pm["id"]]
            comps = generate_group_rollouts(
                model, p_ids, group_size=self.group_size, max_new_tokens=self.max_new_tokens,
                eos_ids=self.eos_ids, temperature=self.temperature, device=str(device),
            )
            rewards = []
            for c_ids in comps:
                txt = self.tok.decode(c_ids, skip_special_tokens=False)
                for st in ("<|im_end|>", "<|endoftext|>"):
                    txt = txt.replace(st, "")
                r, info = score_multiturn_completion(pm, txt)
                rewards.append(r)
                if info.get("repeat_jaccard", 0.0) > 0.28:
                    n_rep += 1
                if r <= -0.49 and not info.get("degenerate"):
                    n_empty += 1
            all_rewards.extend(rewards)
            pass_frac = sum(1 for r in rewards if r >= 0.70) / len(rewards)
            self.pass_ema[pm["id"]] = 0.7 * self.pass_ema[pm["id"]] + 0.3 * pass_frac

            mean_r = sum(rewards) / len(rewards)
            advs = [r - mean_r for r in rewards]  # Dr. GRPO: group-centered, no noisy std division!
            if max(abs(a) for a in advs) < 1e-3:
                continue  # zero-variance group -> skip
            n_groups_kept += 1
            for c_ids, a in zip(comps, advs):
                if len(c_ids) < 2 or abs(a) < 1e-4:
                    continue
                full_ids = p_ids + c_ids
                kept_seqs.append((full_ids, [[len(p_ids), len(full_ids)]]))
                kept_advs.append(a)

        roll_s = time.time() - t_roll

        # 2. Exact zero-leakage varlen-packed GRPO + k3 KL backward
        pg_loss = torch.zeros((), device=device, dtype=torch.float32)
        kl_val = torch.zeros((), device=device, dtype=torch.float32)
        if kept_seqs:
            with torch.no_grad():
                ref_lp, _ = packed_token_logps(self.ref_model, kept_seqs, self.pad_id, str(device), ce_chunk=self.ce_chunk)
            new_lp, seq_idx = packed_token_logps(model, kept_seqs, self.pad_id, str(device), ce_chunk=self.ce_chunk)
            old_lp = new_lp.detach()  # pure on-policy step (ratio=1 at fwd, exact policy gradient + clip guard)
            adv_t = torch.tensor(kept_advs, device=device, dtype=torch.float32)[seq_idx]
            ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            s1 = ratio * adv_t
            s2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            # Dr. GRPO token-level average across kept trajectories
            pg_loss = -torch.minimum(s1, s2).mean()
            diff_kl = (ref_lp - new_lp).clamp(-10.0, 10.0)
            kl_val = (torch.exp(diff_kl) - diff_kl - 1.0).clamp(max=20.0).mean()
            loss = pg_loss + self.beta_kl * kl_val
        else:
            # Zero-variance step: anchor step keeps optimizer & 1M NIAH healthy!
            loss = None

        # 3. Periodic NIAH / Gate 1+2 anchor preservation (prevents ANY 1M context or Gate 1/2 drift!)
        anc_nll_val = 0.0
        if self.anchor_rows and (loss is None or (step_idx + 1) % self.anchor_every == 0):
            anc = self.rng.choice(self.anchor_rows)
            anc_lp, _ = packed_token_logps(model, [(anc["c"], anc["cs"])], self.pad_id, str(device), ce_chunk=self.ce_chunk)
            anc_nll = -anc_lp.mean() if anc_lp.numel() > 0 else torch.zeros((), device=device)
            anc_nll_val = float(anc_nll.detach().item())
            loss = (self.anchor_weight * anc_nll) if loss is None else (loss + self.anchor_weight * anc_nll)

        if loss is None:
            # Fallback dummy zero loss connected to params
            loss = sum(p.sum() * 0.0 for p in model.parameters() if p.requires_grad)

        mean_rew = sum(all_rewards) / max(1, len(all_rewards))
        pass_rate = sum(1 for r in all_rewards if r >= 0.70) / max(1, len(all_rewards))
        self.last_grpo_stats = {
            "reward": round(mean_rew, 4),
            "pass_rate": round(pass_rate, 3),
            "kept_grps": f"{n_groups_kept}/{len(picked)}",
            "kept_seqs": len(kept_seqs),
            "pg": round(float(pg_loss.detach().item()), 4),
            "kl": round(float(kl_val.detach().item()), 4),
            "anc_nll": round(anc_nll_val, 4),
            "rep": n_rep,
            "empty": n_empty,
            "roll_s": round(roll_s, 1),
        }
        mode = "train" if model.training else "eval"
        tot_toks = sum(len(s) for s, _ in kept_seqs) if kept_seqs else 1
        self._loss_metrics[mode].sum("attended_tokens", tot_toks * int(model.training))
        self._loss_metrics[mode].fraction("grpo_pass_rate", torch.tensor(pass_rate * len(all_rewards), device=device), max(1, len(all_rewards)))
        outputs = SimpleNamespace(loss=loss, logits=None)
        return (loss, outputs) if return_outputs else loss


class _GRPOEvalAndLogCallback(TrainerCallback):
    def __init__(self, trainer_box: list, out_root: Path, code_dir: Path, eval_every: int, log_path: Path, t0: float):
        self.trainer_box = trainer_box
        self.out_root = out_root
        self.code_dir = code_dir
        self.eval_every = eval_every
        self.log_path = log_path
        self.t0 = t0
        self.best_reward = -999.0

    def _run_eval(self, step: int, model):
        tr = self.trainer_box[0]
        ev = evaluate_multiturn_suite(model, tr.tok, tr.eval_prompts, tr.eos_ids, max_new=tr.max_new_tokens)
        print(
            f"\n[halo-grpo-eval] step={step:3d} | mean_reward={ev['mean_reward']:.4f} | pass={ev['pass_count']} "
            f"({ev['pass_rate']*100:.1f}%) | empty={ev['empty_count']} | repeat={ev['repeat_count']} | {ev['by_family']}\n",
            flush=True,
        )
        with (self.out_root / "eval_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **ev}) + "\n")
        if ev["mean_reward"] > self.best_reward:
            self.best_reward = ev["mean_reward"]
            _save_halo_olmicro_checkpoint(
                model, tr.tok, self.code_dir, self.out_root / "best",
                {"trainer": "halo_online_grpo", "step": step, "eval": ev},
            )
            print(f"[halo-grpo-eval] NEW BEST ({self.best_reward:.4f}) saved -> {self.out_root / 'best'}", flush=True)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._run_eval(0, model)

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        tr = self.trainer_box[0]
        st = getattr(tr, "last_grpo_stats", {})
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
            f"[halo-grpo] step {state.global_step:3d}/{state.max_steps} | rew={rec.get('reward',0):+.3f} "
            f"pass={rec.get('pass_rate',0)*100:4.1f}% grps={rec.get('kept_grps','?')} kl={rec.get('kl',0):.4f} "
            f"rep={rec.get('rep',0)} emp={rec.get('empty',0)} gn={rec['grad_norm']:5.2f} "
            f"roll={rec.get('roll_s',0):4.1f}s peak={peak_gb:5.1f}G ({rec['min']:.1f}m)",
            flush=True,
        )
        if state.global_step > 0 and state.global_step % self.eval_every == 0:
            self._run_eval(state.global_step, model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-prompts", required=True)
    ap.add_argument("--eval-prompts", required=True)
    ap.add_argument("--anchor-pairs", default="/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--code-dir", default="/app/halo_olmicro")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--lr", type=float, default=1.5e-6)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--anchor-every", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--ce-chunk", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _register_olmicro_grpo_attn()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    code_dir = Path(args.code_dir)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    tok.model_max_length = 1048576
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 100277
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    eos_ids = {int(x) for x in eos_ids if x is not None and int(x) >= 0}

    train_prompts = [json.loads(l) for l in Path(args.train_prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_prompts = [json.loads(l) for l in Path(args.eval_prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    anchor_rows = []
    if args.anchor_pairs and Path(args.anchor_pairs).exists():
        # Keep anchors <= 65k so anchor micro-steps stay blazing fast (~1s) while protecting 64k+ NIAH & Gate 1/2!
        anchor_rows = load_pairs(args.anchor_pairs, tok, max_len=65536, seed=args.seed)
    print(f"[halo-grpo] Loaded {len(train_prompts)} train prompts, {len(eval_prompts)} eval prompts, {len(anchor_rows)} anchors", flush=True)

    # Policy model (BF16 + olmicro_grpo_bf16 + baked NoPE temp tuning)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="olmicro_grpo_bf16", trust_remote_code=True
    ).cuda()
    model.config.use_cache = False
    attn_scale = float(getattr(model.config, "attn_scale", 0.15))
    floor_scale = float(getattr(model.config, "floor_scale", 65536.0))
    info = _patch_olmicro_nope_and_1m_memory(model, attn_scale=attn_scale, floor_scale=floor_scale, mlp_chunk=65536, gdn_seq_chunk=131072)
    sys.modules[model.__class__.__module__].create_causal_mask = lambda *a, **k: None
    print(f"[halo-grpo] Patched policy: {info} + no_4d_causal_mask", flush=True)

    # Frozen reference model on B200 (only 5.1 GiB of 183 GiB!)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="olmicro_grpo_bf16", trust_remote_code=True
    ).cuda().eval()
    ref_model.config.use_cache = False
    for p in ref_model.parameters():
        p.requires_grad_(False)
    print("[halo-grpo] Loaded frozen BF16 ref_model (5.1 GiB) for exact k3 KL", flush=True)

    # Mandatory fail-closed checks BEFORE step 1!
    _verify_batched_gen_and_logp_parity(model, tok, pad_id, eos_ids, "cuda")
    _verify_nope_temp_scaling(model, "cuda")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    t0 = time.time()
    log_path = out_root / "grpo_log.jsonl"
    trainer_box: list[Any] = [None]
    ds = StepIndexDataset(args.steps)
    sft_cfg = SFTConfig(
        output_dir=str(out_root / "_tmp"),
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=args.lr,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        warmup_steps=max(4, args.steps // 12),
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.25},
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        optim="adamw_torch_fused",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        use_liger_kernel=False,
        gradient_checkpointing=False,
        max_length=65536,
        dataset_kwargs={"skip_prepare_dataset": True},
        seed=args.seed,
        disable_tqdm=True,
    )

    cb = _GRPOEvalAndLogCallback(trainer_box, out_root, code_dir, args.eval_every, log_path, t0)
    torch.cuda.reset_peak_memory_stats()
    trainer = OlmicroHaloOnlineGRPOTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        processing_class=tok,
        data_collator=lambda batch: batch[0],
        parallelism_config=ParallelismConfig(),
        ref_model=ref_model,
        tok=tok,
        train_prompts=train_prompts,
        eval_prompts=eval_prompts,
        anchor_rows=anchor_rows,
        pad_id=pad_id,
        eos_ids=eos_ids,
        group_size=args.group_size,
        prompts_per_step=args.prompts_per_step,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        beta_kl=args.beta_kl,
        clip_eps=args.clip_eps,
        anchor_every=args.anchor_every,
        ce_chunk=args.ce_chunk,
        seed=args.seed,
        callbacks=[cb],
    )
    trainer_box[0] = trainer
    trainer.train()

    # Final eval + save final checkpoint
    final_ev = evaluate_multiturn_suite(model, tok, eval_prompts, eos_ids, max_new=args.max_new_tokens)
    print(f"\n[halo-grpo-eval] FINAL step={args.steps} | {json.dumps(final_ev)}", flush=True)
    _save_halo_olmicro_checkpoint(
        model, tok, code_dir, out_root / "final",
        {
            "trainer": "halo.trainers.sft.DistributedSFTTrainer (Online Multi-Turn GRPO)",
            "base_model": args.model_dir,
            "steps": args.steps,
            "group_size": args.group_size,
            "beta_kl": args.beta_kl,
            "final_eval": final_ev,
            "best_reward": cb.best_reward,
            "total_min": round((time.time() - t0) / 60.0, 2),
        },
    )
    if final_ev["mean_reward"] >= cb.best_reward:
        _save_halo_olmicro_checkpoint(
            model, tok, code_dir, out_root / "best",
            {"trainer": "halo_online_grpo", "step": args.steps, "eval": final_ev},
        )
    shutil.rmtree(out_root / "_tmp", ignore_errors=True)
    print(f"[halo-grpo] COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_root / 'best'} & {out_root / 'final'}", flush=True)


if __name__ == "__main__":
    main()
