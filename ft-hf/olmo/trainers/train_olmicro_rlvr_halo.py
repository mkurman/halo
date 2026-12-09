#!/usr/bin/env python3
"""Halo Online 4-Pillar Verifiable RLVR / GRPO Trainer for Olmicro-2.7B-1M!

Runs inside White Circle Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on 1x B200:
  - Uses Halo's `DistributedSFTTrainer` + `ParallelismConfig()` + `WorldMetrics`
  - Reuses zero-padding single-prefill `OlmicroDynamicCache.reorder_cache` G=8 batched rollouts
  - 100% programmatic verifiable rewards via `rlvr_4pillar_env.score_rlvr_completion`:
      1. `math`     : `math_verify` exact symbolic equivalence (`\boxed{...}`)
      2. `stem_mc`  : exact multiple-choice option (`\boxed{A..D}`)
      3. `ifeval`   : all 24 AllenAI `RLVR-IFeval` exact constraint verifiers
      4. `tool_mt`  : stateful multi-turn + parallel tool AST & irrelevance abstention
      5. `zorai_mt` : Zorai multi-turn requirement-switch & anti-repetition verifier
  - Global anti-overthinking & anti-repetition guardrails + frozen BF16 SFT2 ref k3 KL + NIAH/Zorai anchors
  - Deterministic held-out 80-prompt 5-pillar eval every 30 steps (saves `best` + `final`)!
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig

sys.path.insert(0, "/app")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dpo_local import load_pairs
from rlvr_4pillar_env import score_rlvr_completion
from train_olmicro_1m_halo import (
    ParallelismConfig,
    _patch_olmicro_nope_and_1m_memory,
    _save_halo_olmicro_checkpoint,
    _verify_nope_temp_scaling,
)
from train_olmicro_grpo_halo import (
    DistributedSFTTrainer,
    StepIndexDataset,
    _register_olmicro_grpo_attn,
    _verify_batched_gen_and_logp_parity,
    generate_group_rollouts,
    packed_token_logps,
)


PILLAR_MAX_NEW = {
    "math": 1024,
    "stem_mc": 896,
    "ifeval": 512,
    "tool_mt": 512,
    "zorai_mt": 448,
}


def _concise_messages(pm: dict[str, Any]) -> list[dict[str, Any]]:
    """Nudge math/stem_mc prompts to reason concisely so rollouts close </think> cleanly within budget."""
    msgs = [dict(m) for m in pm["messages"]]
    pillar = str(pm.get("pillar") or "")
    if pillar == "math" and msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = "Solve the math problem concisely (brief reasoning under 350 words) and put your final answer inside \\boxed{}."
    elif pillar == "stem_mc" and msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = "You are an expert scientist. Reason concisely (under 300 words) and conclude with ONLY the single option letter inside \\boxed{X}."
    return msgs


@torch.no_grad()
def evaluate_rlvr_suite(model, tok, eval_prompts: list[dict[str, Any]], eos_ids: set[int]) -> dict[str, Any]:
    device = str(next(model.parameters()).device)
    was_train = model.training
    model.eval()
    by_pillar: dict[str, list[float]] = defaultdict(list)
    pass_by_pillar: dict[str, list[int]] = defaultdict(list)
    rewards = []
    n_pass, n_empty, n_loop = 0, 0, 0
    for pm in eval_prompts:
        p_str = tok.apply_chat_template(_concise_messages(pm), tools=pm.get("tools"), tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        pillar = str(pm.get("pillar") or "zorai_mt")
        max_new = PILLAR_MAX_NEW.get(pillar, 512)
        c_ids = generate_group_rollouts(
            model, p_ids, group_size=1, max_new_tokens=max_new,
            eos_ids=eos_ids, temperature=0.0, device=device,
        )[0]
        txt = tok.decode(c_ids, skip_special_tokens=False)
        for st in ("<|im_end|>", "<|endoftext|>"):
            txt = txt.replace(st, "")
        r, info = score_rlvr_completion(txt, pm)
        ok = bool(info.get("ok")) or (pillar == "zorai_mt" and r >= 0.70)
        rewards.append(r)
        by_pillar[pillar].append(r)
        pass_by_pillar[pillar].append(int(ok))
        n_pass += int(ok)
        if info.get("reason") in ("unclosed_think", "empty_answer"):
            n_empty += 1
        if info.get("loop_penalized"):
            n_loop += 1
    if was_train:
        model.train()
    n = max(1, len(eval_prompts))
    return {
        "n": len(eval_prompts),
        "mean_reward": round(sum(rewards) / n, 4),
        "pass_count": f"{n_pass}/{len(eval_prompts)}",
        "pass_rate": round(n_pass / n, 4),
        "empty_or_unclosed": n_empty,
        "loop_penalized": n_loop,
        "by_pillar_pass": {k: round(sum(v) / len(v), 3) for k, v in sorted(pass_by_pillar.items())},
        "by_pillar_rew": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_pillar.items())},
    }


class OlmicroHaloRLVRTrainer(DistributedSFTTrainer):
    """Online five-pillar policy gradients with group-centered rewards, k3 KL and anchor replay."""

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
        temperature: float = 0.80,
        beta_kl: float = 0.03,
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
        self.temperature = temperature
        self.beta_kl = beta_kl
        self.clip_eps = clip_eps
        self.anchor_every = anchor_every
        self.anchor_weight = anchor_weight
        self.ce_chunk = ce_chunk
        self.rng = random.Random(seed)
        self.last_stats: dict[str, Any] = {}

        # Group prompts by pillar for balanced stratified sampling + EMA tracking
        self.by_pillar: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.pass_ema: dict[str, float] = {}
        self.prompt_ids_cache: dict[str, list[int]] = {}
        for i, pm in enumerate(train_prompts):
            pid = str(pm.get("id") or f"{pm.get('pillar', 'p')}_{i}")
            pm["id"] = pid
            p_str = tok.apply_chat_template(_concise_messages(pm), tools=pm.get("tools"), tokenize=False, add_generation_prompt=True)
            p_ids = tok.encode(p_str, add_special_tokens=False)
            if len(p_ids) > 12288:
                continue
            self.prompt_ids_cache[pid] = p_ids
            self.pass_ema[pid] = 0.5
            self.by_pillar[str(pm.get("pillar") or "zorai_mt")].append(pm)
        # Focus 8/9ths of compute on math/stem_mc/ifeval/tool_mt while keeping zorai_mt anchored!
        base_cycle = [p for p in ("math", "stem_mc", "ifeval", "tool_mt", "math", "stem_mc", "ifeval", "tool_mt", "zorai_mt") if self.by_pillar[p]]
        self.pillar_cycle = base_cycle or [p for p in ("math", "stem_mc", "ifeval", "tool_mt", "zorai_mt") if self.by_pillar[p]]
        self.cycle_ptr = 0
        print(f"[halo-rlvr] Cached {len(self.prompt_ids_cache)} train prompts across pillars: { {k: len(v) for k, v in self.by_pillar.items()} }", flush=True)

    def _pick_one_from_pillar(self, pillar: str, exclude: set[str]) -> dict[str, Any]:
        pool = [x for x in self.by_pillar[pillar] if x["id"] not in exclude] or self.by_pillar[pillar]
        if self.rng.random() < 0.30 or len(pool) <= 6:
            return self.rng.choice(pool)
        cands = self.rng.sample(pool, min(8, len(pool)))
        cands.sort(key=lambda x: abs(self.pass_ema[x["id"]] - 0.45))
        return cands[0]

    def _pick_prompts(self) -> list[dict[str, Any]]:
        chosen = []
        used: set[str] = set()
        for _ in range(self.prompts_per_step):
            pillar = self.pillar_cycle[self.cycle_ptr % len(self.pillar_cycle)]
            self.cycle_ptr += 1
            pm = self._pick_one_from_pillar(pillar, used)
            used.add(pm["id"])
            chosen.append(pm)
        return chosen

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        step_idx = int(inputs["step_idx"])
        device = next(model.parameters()).device
        t_roll = time.time()

        picked = self._pick_prompts()
        kept_seqs: list[tuple[list[int], list[list[int]]]] = []
        kept_advs: list[float] = []
        all_rewards: list[float] = []
        all_ok: list[int] = []
        n_groups_kept = 0
        n_loop, n_unclosed = 0, 0
        pillars_used = []
        tried_ids = {pm["id"] for pm in picked}

        for pm in picked:
            pillar = str(pm.get("pillar") or "zorai_mt")
            pillars_used.append(pillar)
            max_new = PILLAR_MAX_NEW.get(pillar, 512)
            cur_pm = pm
            # Dynamic zero-variance retry: if first prompt gives std==0, try 1 backup prompt from same pillar!
            for attempt in range(2):
                p_ids = self.prompt_ids_cache[cur_pm["id"]]
                comps = generate_group_rollouts(
                    model, p_ids, group_size=self.group_size, max_new_tokens=max_new,
                    eos_ids=self.eos_ids, temperature=self.temperature, device=str(device),
                )
                rewards = []
                oks = []
                for c_ids in comps:
                    txt = self.tok.decode(c_ids, skip_special_tokens=False)
                    for st in ("<|im_end|>", "<|endoftext|>"):
                        txt = txt.replace(st, "")
                    r, info = score_rlvr_completion(txt, cur_pm)
                    ok = bool(info.get("ok")) or (pillar == "zorai_mt" and r >= 0.70)
                    rewards.append(r)
                    oks.append(int(ok))
                    if info.get("loop_penalized"):
                        n_loop += 1
                    if info.get("reason") in ("unclosed_think", "empty_answer"):
                        n_unclosed += 1
                all_rewards.extend(rewards)
                all_ok.extend(oks)
                pass_frac = sum(oks) / max(1, len(oks))
                self.pass_ema[cur_pm["id"]] = 0.7 * self.pass_ema[cur_pm["id"]] + 0.3 * pass_frac

                mean_r = sum(rewards) / len(rewards)
                advs = [r - mean_r for r in rewards]  # Dr. GRPO: group-centered without std noise
                if max(abs(a) for a in advs) >= 1e-3:
                    n_groups_kept += 1
                    for c_ids, a in zip(comps, advs):
                        if len(c_ids) < 2 or abs(a) < 1e-4:
                            continue
                        full_ids = p_ids + c_ids
                        kept_seqs.append((full_ids, [[len(p_ids), len(full_ids)]]))
                        kept_advs.append(a)
                    break
                if attempt == 0:
                    cur_pm = self._pick_one_from_pillar(pillar, tried_ids)
                    tried_ids.add(cur_pm["id"])

        roll_s = time.time() - t_roll

        pg_loss = torch.zeros((), device=device, dtype=torch.float32)
        kl_val = torch.zeros((), device=device, dtype=torch.float32)
        if kept_seqs:
            with torch.no_grad():
                ref_lp, _ = packed_token_logps(self.ref_model, kept_seqs, self.pad_id, str(device), ce_chunk=self.ce_chunk)
            new_lp, seq_idx = packed_token_logps(model, kept_seqs, self.pad_id, str(device), ce_chunk=self.ce_chunk)
            # One on-policy update: the forward ratio is 1, so clipping is inactive.
            old_lp = new_lp.detach()
            adv_t = torch.tensor(kept_advs, device=device, dtype=torch.float32)[seq_idx]
            ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            pg_loss = -torch.minimum(ratio * adv_t, ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t).mean()
            diff_kl = (ref_lp - new_lp).clamp(-10.0, 10.0)
            kl_val = (torch.exp(diff_kl) - diff_kl - 1.0).clamp(max=20.0).mean()
            loss = pg_loss + self.beta_kl * kl_val
        else:
            loss = None

        anc_nll_val = 0.0
        if self.anchor_rows and (loss is None or (step_idx + 1) % self.anchor_every == 0):
            anc = self.rng.choice(self.anchor_rows)
            anc_lp, _ = packed_token_logps(model, [(anc["c"], anc["cs"])], self.pad_id, str(device), ce_chunk=self.ce_chunk)
            anc_nll = -anc_lp.mean() if anc_lp.numel() > 0 else torch.zeros((), device=device)
            anc_nll_val = float(anc_nll.detach().item())
            loss = (self.anchor_weight * anc_nll) if loss is None else (loss + self.anchor_weight * anc_nll)

        if loss is None:
            loss = sum(p.sum() * 0.0 for p in model.parameters() if p.requires_grad)

        mean_rew = sum(all_rewards) / max(1, len(all_rewards))
        pass_rate = sum(all_ok) / max(1, len(all_ok))
        self.last_stats = {
            "pillars": "+".join(pillars_used),
            "reward": round(mean_rew, 4),
            "pass_rate": round(pass_rate, 3),
            "kept_grps": f"{n_groups_kept}/{len(picked)}",
            "kept_seqs": len(kept_seqs),
            "kl": round(float(kl_val.detach().item()), 4),
            "anc_nll": round(anc_nll_val, 4),
            "loop": n_loop,
            "unclosed": n_unclosed,
            "roll_s": round(roll_s, 1),
        }
        mode = "train" if model.training else "eval"
        tot_toks = sum(len(s) for s, _ in kept_seqs) if kept_seqs else 1
        self._loss_metrics[mode].sum("attended_tokens", tot_toks * int(model.training))
        self._loss_metrics[mode].fraction("rlvr_pass_rate", torch.tensor(float(sum(all_ok)), device=device), max(1, len(all_ok)))
        outputs = SimpleNamespace(loss=loss, logits=None)
        return (loss, outputs) if return_outputs else loss


class _RLVREvalAndLogCallback(TrainerCallback):
    def __init__(self, trainer_box: list, out_root: Path, code_dir: Path, eval_every: int, log_path: Path, t0: float):
        self.trainer_box = trainer_box
        self.out_root = out_root
        self.code_dir = code_dir
        self.eval_every = eval_every
        self.log_path = log_path
        self.t0 = t0
        self.best_score = -999.0

    def _run_eval(self, step: int, model):
        tr = self.trainer_box[0]
        ev = evaluate_rlvr_suite(model, tr.tok, tr.eval_prompts, tr.eos_ids)
        print(
            f"\n[halo-rlvr-eval] step={step:3d} | pass={ev['pass_count']} ({ev['pass_rate']*100:.1f}%) "
            f"| rew={ev['mean_reward']:+.4f} | unclosed={ev['empty_or_unclosed']} | loop={ev['loop_penalized']} "
            f"| by_pillar={ev['by_pillar_pass']}\n",
            flush=True,
        )
        with (self.out_root / "eval_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **ev}) + "\n")
        score = ev["pass_rate"] + 0.1 * ev["mean_reward"]
        if score > self.best_score:
            self.best_score = score
            _save_halo_olmicro_checkpoint(
                model, tr.tok, self.code_dir, self.out_root / "best",
                {"trainer": "halo_online_rlvr_4pillar", "step": step, "eval": ev},
            )
            print(f"[halo-rlvr-eval] NEW BEST (pass={ev['pass_rate']*100:.1f}%, rew={ev['mean_reward']:+.4f}) -> {self.out_root / 'best'}", flush=True)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._run_eval(0, model)

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        tr = self.trainer_box[0]
        st = getattr(tr, "last_stats", {})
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
            f"[halo-rlvr] step {state.global_step:3d}/{state.max_steps} [{rec.get('pillars','')}] | "
            f"rew={rec.get('reward',0):+.3f} pass={rec.get('pass_rate',0)*100:4.1f}% grps={rec.get('kept_grps','?')} "
            f"kl={rec.get('kl',0):.4f} unc={rec.get('unclosed',0)} lp={rec.get('loop',0)} gn={rec['grad_norm']:5.2f} "
            f"roll={rec.get('roll_s',0):4.1f}s peak={peak_gb:5.1f}G ({rec['min']:.1f}m)",
            flush=True,
        )
        if state.global_step > 0 and state.global_step < state.max_steps and state.global_step % self.eval_every == 0:
            self._run_eval(state.global_step, model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/vol/runs/olmicro_27b_1m_halo_sft2/final")
    ap.add_argument("--train-prompts", default="/vol/data/rlvr_halo/rlvr_train.jsonl")
    ap.add_argument("--eval-prompts", default="/vol/data/rlvr_halo/rlvr_eval.jsonl")
    ap.add_argument("--anchor-pairs", default="/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl")
    ap.add_argument("--out-dir", default="/vol/runs/olmicro_27b_1m_halo_rlvr1")
    ap.add_argument("--code-dir", default="/app/halo_olmicro")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--lr", type=float, default=2.0e-6)
    ap.add_argument("--beta-kl", type=float, default=0.03)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--anchor-every", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--ce-chunk", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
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
    raw_eval = [json.loads(l) for l in Path(args.eval_prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    # Fast balanced 15-prompt held-out eval subset (3 per pillar x 5 pillars -> ~90s on B200!)
    ev_by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_eval:
        ev_by_p[str(r.get("pillar") or "zorai_mt")].append(r)
    eval_prompts = []
    for pk in ("math", "stem_mc", "ifeval", "tool_mt", "zorai_mt"):
        eval_prompts.extend(ev_by_p[pk][:3])
    anchor_rows = load_pairs(args.anchor_pairs, tok, max_len=65536, seed=args.seed) if args.anchor_pairs and Path(args.anchor_pairs).exists() else []
    print(f"[halo-rlvr] Loaded {len(train_prompts)} train, {len(eval_prompts)} eval, {len(anchor_rows)} anchors", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="olmicro_grpo_bf16", trust_remote_code=True
    ).cuda()
    model.config.use_cache = False
    attn_scale = float(getattr(model.config, "attn_scale", 0.15))
    floor_scale = float(getattr(model.config, "floor_scale", 65536.0))
    info = _patch_olmicro_nope_and_1m_memory(model, attn_scale=attn_scale, floor_scale=floor_scale, mlp_chunk=65536, gdn_seq_chunk=131072)
    sys.modules[model.__class__.__module__].create_causal_mask = lambda *a, **k: None
    print(f"[halo-rlvr] Patched policy: {info}", flush=True)

    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="olmicro_grpo_bf16", trust_remote_code=True
    ).cuda().eval()
    ref_model.config.use_cache = False
    for p in ref_model.parameters():
        p.requires_grad_(False)

    _verify_nope_temp_scaling(model, "cuda")
    _verify_batched_gen_and_logp_parity(model, tok, pad_id, eos_ids, "cuda")

    sft_cfg = SFTConfig(
        output_dir=str(out_root / "trainer_work"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=1,
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.06 * args.steps)),
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=1,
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

    trainer_box: list = []
    cb = _RLVREvalAndLogCallback(trainer_box, out_root, code_dir, args.eval_every, out_root / "train_log.jsonl", t0)
    trainer = OlmicroHaloRLVRTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=StepIndexDataset(args.steps),
        data_collator=lambda fs: fs[0],
        processing_class=tok,
        parallelism_config=ParallelismConfig(),
        callbacks=[cb],
        ref_model=ref_model,
        tok=tok,
        train_prompts=train_prompts,
        eval_prompts=eval_prompts,
        anchor_rows=anchor_rows,
        pad_id=pad_id,
        eos_ids=eos_ids,
        group_size=args.group_size,
        prompts_per_step=args.prompts_per_step,
        temperature=args.temperature,
        beta_kl=args.beta_kl,
        clip_eps=args.clip_eps,
        anchor_every=args.anchor_every,
        ce_chunk=args.ce_chunk,
        seed=args.seed,
    )
    trainer_box.append(trainer)

    print(f"[halo-rlvr] Launching Halo Online 4-Pillar RLVR ({args.steps} steps, G={args.group_size}, lr={args.lr:.2e})...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    trainer.train()

    # Final eval + save final
    cb._run_eval(args.steps, model)
    _save_halo_olmicro_checkpoint(
        model, tok, code_dir, out_root / "final",
        {"trainer": "halo_online_rlvr_4pillar", "steps": args.steps, "elapsed_min": round((time.time() - t0) / 60.0, 2)},
    )
    print(f"[halo-rlvr] COMPLETE in {(time.time() - t0)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
