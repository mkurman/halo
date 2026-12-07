"""Small local DPO / RPO for the 150M NeuroBLAST (one GPU) on self-sampled preference pairs
(harvest_self_sft.py select --pairs -> pairs.jsonl: rendered prompt + chosen ids (verified correct, judged when
no-call) + rejected ids (same prompt, reward <= --neg-max, length-matched)).

loss = -logsigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))) + alpha * NLL(chosen) / |chosen|   (RPO, Pang et al. 2024)
The reference is the starting model; its sequence log-probs are computed once before training (no second model in
memory). The NLL term keeps the chosen likelihood from falling (DPO on small models lowers both sides otherwise).

  python dpo_local.py --model G2B --pairs data/harvest/neg_g3/pairs.jsonl --out .../rest-dpo1 --lr 1e-6 --beta 0.1
Also: multi-turn trajectories (loss on every assistant span) and NLL-only rows (SFT), mixable in one run;
`--pairs file:n` keeps a random n rows of that file.
"""

import argparse
import glob
import json
import math
import os
import random
import shutil
import time

import torch
import torch.nn.functional as F


def load_pairs(spec, tok, max_len, seed):
    """Rows from one file; `path:n` keeps a seeded random n. Accepted formats, all mapped to
    {c, cs, r, rs, group}: c/r = full token ids, cs/rs = [start, end) spans that carry the loss (assistant tokens):
      * pair:        prompt + completion_ids + rejected_ids          (harvest_self_sft select --pairs, numcopy_pairs)
      * SFT row:     prompt + completion_ids (no rejected_ids)       (harvest_self_sft select) -> NLL only
      * trajectory:  {"chosen": {ids, spans}, "rejected": {ids, spans} | null}   (multistep_env.py pairs / demos)
    """
    path, n = (spec.rsplit(":", 1) + [None])[:2] if ":" in os.path.basename(spec) else (spec, None)
    lines = open(path).read().splitlines()
    if n:
        random.Random(seed).shuffle(lines)
        lines = lines[: int(n)]
    rows = []
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if "c" in r and "cs" in r:
            # SelfReplayBuffer / rsi_replay.jsonl / rsi_pairs.jsonl native token-id format
            row = {"c": r["c"], "cs": r["cs"], "r": r.get("r"), "rs": r.get("rs")}
        elif "chosen" in r:
            c, rj = r["chosen"], r.get("rejected")
            row = {"c": c["ids"], "cs": c["spans"], "r": rj["ids"] if rj else None, "rs": rj["spans"] if rj else None}
        else:
            pi = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            c, rj = r["completion_ids"], r.get("rejected_ids")
            row = {"c": pi + c, "cs": [[len(pi), len(pi) + len(c)]], "r": pi + rj if rj else None,
                   "rs": [[len(pi), len(pi) + len(rj)]] if rj else None}
        if max(len(row["c"]), len(row["r"] or [])) > max_len or not row["cs"]:
            continue
        row["group"] = r.get("group", r.get("kind", "?"))
        rows.append(row)
    return rows


def rlen(r):
    return max(len(r["c"]), len(r["r"] or []))


def batches(rows, budget, seed):
    rows = sorted(rows, key=rlen)
    out, cur, cur_seqs = [], [], 0
    for r in rows:
        k = 2 if r["r"] is not None else 1
        if cur and (cur_seqs + k) * rlen(r) > budget:
            out.append(cur)
            cur, cur_seqs = [], 0
        cur.append(r)
        cur_seqs += k
    if cur:
        out.append(cur)
    random.Random(seed).shuffle(out)
    return out


def _bucket_len(T: int) -> int:
    for b in (1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 40960, 49152, 65536):
        if T <= b:
            return b
    return ((T + 4095) // 4096) * 4096


def collate(mb, pad_id, device, bucket: bool = False):
    """rows 0..n-1 = chosen of every row, then the rejected of the rows that have one (pair_idx = their row index).
    mask marks loss targets (shifted: position t predicts token t+1)."""
    pair_idx = [i for i, r in enumerate(mb) if r["r"] is not None]
    seqs = [(r["c"], r["cs"]) for r in mb] + [(mb[i]["r"], mb[i]["rs"]) for i in pair_idx]
    T = max(len(s) for s, _ in seqs)
    if bucket:
        T = _bucket_len(T)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T - 1), dtype=torch.bool)
    for i, (s, spans) in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        for a_, b_ in spans:
            mask[i, a_ - 1:b_ - 1] = True
    return ids.to(device), mask.to(device), pair_idx


def _chunk_logp(model, hc, yc):
    logits = model.lm_head(hc.to(model.lm_head.weight.dtype))
    sc = getattr(model, "_softcap", None)
    if sc is not None:
        logits = sc(logits)
    return -F.cross_entropy(logits.float(), yc, reduction="none")


def seq_logps(model, ids, mask, chunk=1024, fp32_backbone=False, split_numel=40000):
    """sum of completion-token log-probs per row, and token counts. The head runs only on completion positions, in
    checkpointed chunks, so a single [chunk, 65k] fp32 block is alive at a time (the GPU is shared)."""
    if ids.shape[0] > 1 and ids.numel() > split_numel:
        lps, cnts = [], []
        for i in range(ids.shape[0]):
            lp_i, cnt_i = seq_logps(model, ids[i : i + 1], mask[i : i + 1], chunk=chunk, fp32_backbone=fp32_backbone, split_numel=split_numel)
            lps.append(lp_i)
            cnts.append(cnt_i)
        return torch.cat(lps, dim=0), torch.cat(cnts, dim=0)
    from torch.utils.checkpoint import checkpoint
    is_v43 = getattr(model.config, "model_type", "") == "neuroblast_v43"
    ctx = torch.amp.autocast("cuda", enabled=False) if fp32_backbone else torch.autocast("cuda", dtype=torch.bfloat16)
    with ctx:
        h = model.model(
            input_ids=ids,
            attention_mask={"full_attention": None} if (fp32_backbone and not is_v43) else None,
            use_cache=False,
        ).last_hidden_state[:, :-1]
        rows, pos = mask.nonzero(as_tuple=True)
        hs, ys = h[rows, pos], ids[:, 1:][rows, pos]
        parts = []
        for s in range(0, hs.shape[0], chunk):
            if torch.is_grad_enabled():
                parts.append(checkpoint(_chunk_logp, model, hs[s:s + chunk], ys[s:s + chunk], use_reentrant=False))
            else:
                parts.append(_chunk_logp(model, hs[s:s + chunk], ys[s:s + chunk]))
    lp = torch.cat(parts)
    out = torch.zeros(ids.shape[0], device=ids.device, dtype=torch.float32).index_add(0, rows, lp)
    return out, mask.float().sum(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the chosen NLL (RPO); 0 = plain DPO")
    ap.add_argument("--length-norm", action="store_true", help="Length-normalize DPO log-prob ratios per assistant token (prevents multi-turn saturation)")
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--tokens-per-mb", type=int, default=4096, help="padded tokens per micro-batch (chosen+rejected)")
    ap.add_argument("--pairs-per-step", type=int, default=64)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--fp32-backbone", action="store_true", help="FP32+TF32 backbone with BF16-only FlashAttention (required for NeuroBLAST v4.1-450M)")
    ap.add_argument("--bf16", action="store_true", help="Load and train model natively in BF16 (recommended for 1B-4B models like Olmicro-2.7B)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0, help="Save intermediate checkpoint to --out every N steps")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    rows = []
    for p in a.pairs:
        rows += load_pairs(p, tok, a.max_len, a.seed)
    random.Random(a.seed).shuffle(rows)
    if a.max_pairs:
        rows = rows[: a.max_pairs]
    by = {}
    for r in rows:
        by[r["group"]] = by.get(r["group"], 0) + 1
    n_pair = sum(r["r"] is not None for r in rows)
    print(f"[dpo] {len(rows)} rows ({n_pair} pairs, {len(rows) - n_pair} NLL-only): {by}", flush=True)

    device = "cuda"
    cfg_peek = json.loads(open(os.path.join(a.model, "config.json")).read()) if os.path.exists(os.path.join(a.model, "config.json")) else {}
    is_v43 = cfg_peek.get("model_type") == "neuroblast_v43"
    if a.fp32_backbone:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_cudnn_sdp(False)
        if is_v43:
            import sys
            import train_v46_longctx_sft as _v46_rt
            model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, dtype=torch.float32).to(device)
            _v46_rt.patch_v46_runtime(model, gla_impl="auto")
            _m_mod = sys.modules[model.__class__.__module__]
            # Always use BF16 Flash varlen + Triton FLA even on single-doc rows (survives grad_ckpt recompute!)
            model.model._docs = lambda pos: {
                "doc_ids": _m_mod.doc_ids_from_position_ids(pos),
                "position_ids": pos,
                "block_mask": None,
            }
            print("[dpo] Enabled FP32+TF32 backbone for NeuroBLAST v46 (varlen_attn + fla)", flush=True)
        else:
            import train_v41_longctx_sft as _v41_attn  # registers "neuroblast_bf16_flash"
            model = AutoModelForCausalLM.from_pretrained(
                a.model, trust_remote_code=True, dtype=torch.float32, attn_implementation="sdpa"
            ).to(device)
            model.config._attn_implementation = "neuroblast_bf16_flash"
            model.config.use_cache = False
            model.config.aux_loss_weight = 0.0
            model.config.dropout = 0.0
            model.config.attention_dropout = 0.0
            print("[dpo] Enabled FP32+TF32 backbone with BF16-only FlashAttention (neuroblast_bf16_flash)", flush=True)
    else:
        load_dtype = torch.bfloat16 if a.bf16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, dtype=load_dtype).to(device)
        model.config.use_cache = False
    model.config.fused_linear_ce = False
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    is_olmicro = cfg_peek.get("model_type") == "olmicro"
    # reference log-probs (the starting model), once
    # For GDN/FLA models (olmicro), force B=1 + bucketed T so Triton compiles <=10 shapes instead of 600+!
    split_numel = 1 if is_olmicro else (131072 if a.tokens_per_mb >= 32768 else 40000)
    ce_chunk = 4096 if is_olmicro else 1024
    model.eval()
    t0 = time.time()
    pair_rows = [r for r in rows if r["r"] is not None]  # NLL-only rows need no reference
    for mb in batches(pair_rows, a.tokens_per_mb, a.seed):
        ids, mask, pidx = collate(mb, pad_id, device, bucket=is_olmicro)
        with torch.no_grad():
            lp, _ = seq_logps(model, ids, mask, chunk=ce_chunk, fp32_backbone=a.fp32_backbone, split_numel=split_numel)
        n = len(mb)
        for j, i in enumerate(pidx):
            mb[i]["ref_c"], mb[i]["ref_r"] = float(lp[i]), float(lp[n + j])
    gap = sum(r["ref_c"] - r["ref_r"] for r in pair_rows) / max(1, len(pair_rows))
    print(f"[dpo] reference log-probs in {(time.time() - t0) / 60:.1f} min; mean ref (chosen - rejected) {gap:.2f}", flush=True)
    if a.dry_run:
        return
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    n_epochs = math.ceil(a.epochs)
    plan = []
    for e in range(n_epochs):
        mbs = batches(rows, a.tokens_per_mb, a.seed + 1 + e)
        if e == n_epochs - 1 and a.epochs < n_epochs:
            mbs = mbs[: int(len(mbs) * (a.epochs - e))]
        plan += mbs
    steps, cur, cnt = [], [], 0
    for mb in plan:
        cur.append(mb)
        cnt += len(mb)
        if cnt >= a.pairs_per_step:
            steps.append(cur)
            cur, cnt = [], 0
    if cur:
        steps.append(cur)
    print(f"[dpo] {len(plan)} micro-batches -> {len(steps)} optimizer steps", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.0, fused=True)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        t = (s - a.warmup) / max(1, len(steps) - a.warmup)
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))

    def _save_ckpt(tag: str = ""):
        os.makedirs(a.out, exist_ok=True)
        done_flag = os.path.join(a.out, ".stage_done")
        if os.path.exists(done_flag):
            os.remove(done_flag)
        model.save_pretrained(a.out, safe_serialization=True)
        tok.save_pretrained(a.out)
        for f in glob.glob(os.path.join(a.model, "*.py")) + glob.glob(os.path.join(a.model, "chat_template.jinja")):
            shutil.copy(f, a.out)
        if os.path.exists(os.path.join(a.model, "generation_config.json")):
            shutil.copy(os.path.join(a.model, "generation_config.json"), a.out)
        json.dump(vars(a), open(os.path.join(a.out, "dpo_local_args.json"), "w"), indent=1)
        if tag == "final" or not tag:
            open(done_flag, "w").write(f"{time.time():.0f}\n")
        print(f"[dpo] saved {a.out}" + (f" ({tag})" if tag else ""), flush=True)

    model.train()
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    t0 = time.time()
    for s, step in enumerate(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        n_pairs = sum(len(mb) for mb in step)  # rows in this step (the loss normalizer)
        n_dpo = max(1, sum(r["r"] is not None for mb in step for r in mb))
        agg = {"loss": 0.0, "dpo": 0.0, "nll": 0.0, "acc": 0.0, "margin": 0.0, "dc": 0.0, "dr": 0.0}
        for mb in step:
            ids, mask, pidx = collate(mb, pad_id, device, bucket=is_olmicro)
            lp, ntok = seq_logps(model, ids, mask, chunk=ce_chunk, fp32_backbone=a.fp32_backbone, split_numel=split_numel)
            n = len(mb)
            nll = -lp[:n] / ntok[:n].clamp(min=1)
            loss = a.alpha * nll.sum()
            if pidx:
                ref_c = torch.tensor([mb[i]["ref_c"] for i in pidx], device=device)
                ref_r = torch.tensor([mb[i]["ref_r"] for i in pidx], device=device)
                dc, dr = lp[pidx] - ref_c, lp[n:] - ref_r
                if a.length_norm:
                    dc = dc / ntok[pidx].clamp(min=1)
                    dr = dr / ntok[n:].clamp(min=1)
                z = a.beta * (dc - dr)
                dpo = -F.logsigmoid(z)
                loss = loss + dpo.sum()
                for k, v in (("dpo", dpo), ("acc", (z > 0).float()), ("margin", z / a.beta), ("dc", dc), ("dr", dr)):
                    agg[k] += float(v.detach().sum()) / n_dpo
                agg["loss"] += float(dpo.detach().sum()) / n_pairs
            (loss / n_pairs).backward()
            agg["nll"] += float(nll.detach().sum()) / n_pairs
            agg["loss"] += a.alpha * float(nll.detach().sum()) / n_pairs
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = {"step": s + 1, **{k: round(v, 4) for k, v in agg.items()}, "grad_norm": round(gn, 3), "lr": lr_at(s),
               "pairs": n_pairs, "min": round((time.time() - t0) / 60, 2)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if s % 5 == 0 or s == len(steps) - 1:
            print(f"[dpo] step {s + 1}/{len(steps)} loss {agg['loss']:.4f} dpo {agg['dpo']:.4f} nll {agg['nll']:.4f} "
                  f"acc {agg['acc']:.2f} margin {agg['margin']:.2f} dchosen {agg['dc']:.2f} drejected {agg['dr']:.2f} "
                  f"gn {gn:.2f} {(time.time() - t0) / 60:.1f} min", flush=True)
        if a.save_every > 0 and (s + 1) % a.save_every == 0 and (s + 1) < len(steps):
            _save_ckpt(f"step {s + 1}/{len(steps)}")

    _save_ckpt("final")


if __name__ == "__main__":
    main()
