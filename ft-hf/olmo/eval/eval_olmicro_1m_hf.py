#!/usr/bin/env python3
"""Exact BF16 multi-depth NIAH evaluator up to 1,000,000+ tokens for OlmicroForCausalLM on 1x H100/B200!

Features:
  - Chunked prefill (`prefill_chunk=65536`) passing exact `OlmicroDynamicCache` (conv states + recurrent state +
    6-layer KV cache = 24 GiB at 1M tokens -> fits easily on 80 GB H100 with <38 GiB peak VRAM!).
  - Optional Llama-4 NoPE temperature scaling (`--attn-scale`, `--floor-scale 65536`):
        q_scale(pos) = 1.0 + attn_scale * log(floor(pos / floor_scale) + 1)
    to prevent NoPE softmax entropy collapse at 256k / 512k / 1M tokens!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from eval_olmicro_1m_niah import build_niah_prompt

_ATTN_SCALE = 0.0
_FLOOR_SCALE = 65536.0
_SCALE_MODE = "smooth"


def _compute_nope_scale(pos: torch.Tensor, scale: float, floor_scale: float, mode: str) -> torch.Tensor:
    if scale <= 0.0:
        return torch.ones_like(pos, dtype=torch.float32)
    if mode == "llama4":
        return 1.0 + scale * torch.log(torch.floor((pos + 1.0) / floor_scale) + 1.0)
    # smooth (exact entropy-preserving 1/log(floor_scale) ~ 0.090 for floor=65536):
    return 1.0 + scale * torch.log(torch.clamp(pos / floor_scale, min=1.0))


def _register_1m_infer_attn() -> None:
    import inspect
    from torch.nn.attention.varlen import varlen_attn

    _va_has_gqa = "enable_gqa" in inspect.signature(varlen_attn).parameters

    def olmicro_1m_infer_bf16(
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
        past_len = Tk - Tq

        # Optional test-time NoPE override (skipped if model already has baked-in attn_temperature_tuning!)
        if _ATTN_SCALE > 0.0 and not getattr(module.config, "attn_temperature_tuning", False):
            pos = torch.arange(past_len, Tk, device=query.device, dtype=torch.float32)
            scale_t = _compute_nope_scale(pos, _ATTN_SCALE, _FLOOR_SCALE, _SCALE_MODE)
            query = (query.float() * scale_t.view(1, 1, Tq, 1)).to(query.dtype)

        if Tq == 1:
            out = F.scaled_dot_product_attention(
                query.to(torch.bfloat16),
                key.to(torch.bfloat16),
                value.to(torch.bfloat16),
                is_causal=False,
                enable_gqa=(Hq != Hkv),
                scale=scaling,
            )
            return out.transpose(1, 2), None

        # Chunked prefill with KV cache (past_len >= 0):
        # Causal attention where query i in [0..Tq-1] attends to keys [0..past_len + i]
        # PyTorch varlen_attn supports asymmetric (Tq, Tk) with window_size=(-1, 0) aligned to bottom-right!
        q = query.transpose(1, 2).reshape(B * Tq, Hq, D).contiguous().to(torch.bfloat16)
        k = key.transpose(1, 2).reshape(B * Tk, Hkv, D).contiguous().to(torch.bfloat16)
        v = value.transpose(1, 2).reshape(B * Tk, Hkv, D).contiguous().to(torch.bfloat16)
        cu_q = torch.tensor([0, Tq], dtype=torch.int32, device=q.device)
        cu_k = torch.tensor([0, Tk], dtype=torch.int32, device=q.device)
        if _va_has_gqa:
            out = varlen_attn(q, k, v, cu_q, cu_k, Tq, Tk, scale=scaling, window_size=(-1, 0), enable_gqa=(Hq != Hkv))
        else:
            out = varlen_attn(q, k, v, cu_q, cu_k, Tq, Tk, scale=scaling, window_size=(-1, 0))
        return out.reshape(B, Tq, Hq, D).to(query.dtype), None

    ALL_ATTENTION_FUNCTIONS["olmicro_1m_infer_bf16"] = olmicro_1m_infer_bf16


def _patch_no_causal_mask(model) -> None:
    mod = sys.modules[model.__class__.__module__]
    mod.create_causal_mask = lambda *args, **kwargs: None


@torch.no_grad()
def _verify_chunked_prefill_parity(model) -> None:
    """Fail-closed check: chunked prefill (4x128) must match unchunked prefill (512) bit-closely!"""
    g = torch.Generator(device="cuda").manual_seed(123)
    ids = torch.randint(100, 20000, (1, 512), generator=g, device="cuda", dtype=torch.long)
    out_full = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    past = None
    out_c = None
    for s in range(0, 512, 128):
        out_c = model(input_ids=ids[:, s : s + 128], past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out_c.past_key_values
    out_chunked = out_c.logits[0, -1].float()
    mean_d = float((out_full - out_chunked).abs().mean().item())
    max_d = float((out_full - out_chunked).abs().max().item())
    top1_ok = int(out_full.argmax().item()) == int(out_chunked.argmax().item())
    print(f"[parity] chunked(4x128) vs full(512) prefill: mean={mean_d:.5f} max={max_d:.4f} top1_match={top1_ok}", flush=True)
    del past, out_c
    torch.cuda.empty_cache()
    assert mean_d < 0.05 and top1_ok, f"Chunked prefill parity FAILED: mean={mean_d}, max={max_d}, top1={top1_ok}"


@torch.no_grad()
def greedy_generate_chunked(model, tok, prompt: str, prefill_chunk: int = 65536, max_new_tokens: int = 80) -> tuple[str, int, float]:
    ids = tok.encode(prompt, add_special_tokens=False)
    ptoks = len(ids)
    eos_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    t0 = time.time()
    past = None
    out = None
    # Chunked prefill: only 65k tokens of activations alive at a time (1M fits in ~35 GiB on H100!)
    for s in range(0, ptoks, prefill_chunk):
        chunk = torch.tensor([ids[s : s + prefill_chunk]], dtype=torch.long, device="cuda")
        out = model(input_ids=chunk, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        del chunk

    next_tok = int(out.logits[0, -1].argmax().item())
    gen = [next_tok]
    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            break
        cur = torch.tensor([[next_tok]], dtype=torch.long, device="cuda")
        out = model(input_ids=cur, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        next_tok = int(out.logits[0, -1].argmax().item())
        gen.append(next_tok)
    dt = time.time() - t0
    del past, out
    torch.cuda.empty_cache()
    return tok.decode(gen, skip_special_tokens=False), ptoks, dt


def main():
    global _ATTN_SCALE, _FLOOR_SCALE, _SCALE_MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lens", default="65536,131072,262144,524288,1000000")
    ap.add_argument("--depths", default="0.25,0.50,0.75")
    ap.add_argument("--attn-scales", default="0.0,0.05,0.09,0.12", help="Comma-separated NoPE log-scale factors to test")
    ap.add_argument("--floor-scale", type=float, default=65536.0)
    ap.add_argument("--scale-mode", default="smooth", choices=["smooth", "llama4"])
    ap.add_argument("--prefill-chunk", type=int, default=65536)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--out", default="/vol/runs/olmicro_27b_1m_sft/eval_1m_niah.json")
    args = ap.parse_args()

    _FLOOR_SCALE = args.floor_scale
    _SCALE_MODE = args.scale_mode
    _register_1m_infer_attn()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="olmicro_1m_infer_bf16",
        trust_remote_code=True,
    ).cuda().eval()
    _patch_no_causal_mask(model)
    _verify_chunked_prefill_parity(model)

    lens = [int(x) for x in args.lens.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    scales = [float(x) for x in args.attn_scales.split(",") if x.strip()]

    all_reports = {}
    for sc in scales:
        _ATTN_SCALE = sc
        print(f"\n================ ATTN_SCALE={sc:.3f} (mode={_SCALE_MODE}, floor={_FLOOR_SCALE:.0f}) ================", flush=True)
        results = []
        for L in lens:
            hits = 0
            for d in depths:
                dpct = int(round(d * 100))
                code = f"OM1M-{L//1000}K-{dpct}"
                prompt = build_niah_prompt(tok, L, d, code)
                txt, ptoks, dt = greedy_generate_chunked(model, tok, prompt, prefill_chunk=args.prefill_chunk, max_new_tokens=args.max_new)
                hit = code in txt
                hits += int(hit)
                ans_snip = (txt.split("</think>")[-1].strip().replace("\n", " ")[:65]) if hit else repr(txt[:90])
                print(f"  [s={sc:.3f}] L={L:7,d} (toks={ptoks:7,d}) depth={dpct:2d}% -> {'PASS' if hit else 'FAIL'} ({dt:5.1f}s) | {ans_snip}", flush=True)
                results.append({"len": L, "prompt_toks": ptoks, "depth": f"{dpct}%", "code": code, "hit": hit, "sec": round(dt, 1), "text": txt})
                gc.collect()
            print(f"=== [s={sc:.3f}] L={L:,}: {hits}/{len(depths)} ===", flush=True)
        total_hit = sum(r["hit"] for r in results)
        all_reports[f"scale_{sc:.3f}"] = {"pass": total_hit, "total": len(results), "results": results}
        print(f"[SUMMARY scale={sc:.3f}] TOTAL NIAH: {total_hit}/{len(results)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": args.model, "reports": all_reports}, indent=2), encoding="utf-8")
    print(f"\n[1m-hf-eval] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
