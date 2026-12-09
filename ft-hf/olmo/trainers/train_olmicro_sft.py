#!/usr/bin/env python3
"""Long-context + short-reasoning packed SFT trainer for allenai/olmicro-2.7b-base (OlmicroForCausalLM).

Architecture: 30 layers = 24 Gated DeltaNet (4:1) + 6 NoPE Full Attention (head_dim=128, per-head QK norm,
sigmoid attention gate, peri-norm, embed_scale * embed_norm), native 65,536 context!

Zero cross-document leakage on packed sequences:
  - Full-attention layers (6/30): PyTorch native `varlen_attn` via `"olmicro_varlen_bf16"` with exact `cu_seq_lens_q`.
  - Gated DeltaNet layers (24/30):
      * Patched `apply_mask_to_padding_states` works for B >= 1, zeroing the 32-pad gap to flush 4-tap Conv1d.
      * Patched `OlmicroLinearAttentionDecoderLayer.forward` + `OlmicroGatedDeltaNet.forward` forwards `cu_seq_lens_q`
        into `fla.ops.gated_delta_rule.chunk_gated_delta_rule(..., cu_seqlens=cu_seqlens)`.
  - Mandatory fail-closed packed-vs-solo cross-doc isolation check before step 1!
  - Chunked assistant-only CE (`ce_chunk=4096`) + bundles `configuration_olmicro.py` & `modeling_olmicro.py` in every checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def _register_olmicro_varlen_attn() -> None:
    """Register PyTorch native varlen_attn (FlashAttention) with exact cu_seq_lens_q isolation."""
    import inspect
    from torch.nn.attention.varlen import varlen_attn

    _va_params = inspect.signature(varlen_attn).parameters
    _va_has_gqa = "enable_gqa" in _va_params

    def _va(q, k, v, cu_q, cu_k, ml_q, ml_k, scale, gqa):
        if _va_has_gqa:
            return varlen_attn(q, k, v, cu_q, cu_k, ml_q, ml_k, scale=scale, window_size=(-1, 0), enable_gqa=gqa)
        return varlen_attn(q, k, v, cu_q, cu_k, ml_q, ml_k, scale=scale, window_size=(-1, 0))

    class _ContigGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out.contiguous()

    def olmicro_varlen_bf16(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        **kwargs,
    ):
        B, Hq, T, D = query.shape
        Hkv = key.shape[1]
        cu_q = kwargs.get("cu_seq_lens_q")
        max_q = kwargs.get("max_length_q")
        if cu_q is None:
            out = F.scaled_dot_product_attention(
                query.to(torch.bfloat16),
                key.to(torch.bfloat16),
                value.to(torch.bfloat16),
                is_causal=True,
                enable_gqa=(Hq != Hkv),
                scale=scaling,
            )
            return out.transpose(1, 2), None

        q = query.transpose(1, 2).reshape(B * T, Hq, D).contiguous().to(torch.bfloat16)
        k = key.transpose(1, 2).reshape(B * T, Hkv, D).contiguous().to(torch.bfloat16)
        v = value.transpose(1, 2).reshape(B * T, Hkv, D).contiguous().to(torch.bfloat16)
        cu = cu_q.to(device=q.device, dtype=torch.int32)
        ml = int(max_q) if max_q is not None else int((cu[1:] - cu[:-1]).max().item())

        # For packed multi-doc blocks > 131k tokens (e.g. 512k/1M replay blocks with many docs),
        # group along exact doc boundaries into <=131k chunks so cuDNN workspace stays tiny (<60 GiB)!
        if B == 1 and T > 131072 and cu.numel() > 3:
            cu_list = cu.tolist()
            outs = []
            seg_start = 0
            cur_cu = [0]

            def _run_sub(s_i: int, e_i: int, sub_cu_l: list[int]):
                scu = torch.tensor(sub_cu_l, dtype=torch.int32, device=q.device)
                sml = max(sub_cu_l[j] - sub_cu_l[j - 1] for j in range(1, len(sub_cu_l)))
                return _va(
                    q[s_i:e_i].contiguous(), k[s_i:e_i].contiguous(), v[s_i:e_i].contiguous(),
                    scu, scu, sml, sml, scaling, (Hq != Hkv),
                )

            for end in cu_list[1:]:
                if end - seg_start > 131072 and len(cur_cu) > 1:
                    sub_end = seg_start + cur_cu[-1]
                    outs.append(_ContigGrad.apply(_run_sub(seg_start, sub_end, cur_cu)))
                    seg_start = sub_end
                    cur_cu = [0, end - seg_start]
                else:
                    cur_cu.append(end - seg_start)
            if seg_start < T:
                outs.append(_ContigGrad.apply(_run_sub(seg_start, T, cur_cu)))
            out = torch.cat(outs, dim=0)
            return out.reshape(B, T, Hq, D).to(query.dtype), None

        if q.numel() >= (1 << 31) - 1 and Hq % 2 == 0 and Hkv % 2 == 0:
            # cuDNN varlen_attn requires q & grad_out extent*stride < 2^31 (T=1M x 16 x 128 = 2^31 exactly!).
            # Splitting along independent attention heads + _ContigGrad is 100% bit-exact & supports up to 2M ctx!
            hq2, hkv2 = Hq // 2, Hkv // 2
            def _half_attn(qh, kh, vh):
                return _ContigGrad.apply(
                    _va(qh, kh, vh, cu, cu, ml, ml, scaling, (hq2 != hkv2))
                )
            o1 = _half_attn(q[:, :hq2].contiguous(), k[:, :hkv2].contiguous(), v[:, :hkv2].contiguous())
            o2 = _half_attn(q[:, hq2:].contiguous(), k[:, hkv2:].contiguous(), v[:, hkv2:].contiguous())
            out = torch.cat([o1, o2], dim=1)
        else:
            out = _va(q, k, v, cu, cu, ml, ml, scaling, (Hq != Hkv))
        return out.reshape(B, T, Hq, D).to(query.dtype), None

    ALL_ATTENTION_FUNCTIONS["olmicro_varlen_bf16"] = olmicro_varlen_bf16


def _patch_olmicro_packed_isolation(model) -> str:
    """Patch loaded modeling_olmicro so B=1 packed sequences have exact zero cross-doc leakage in GDN + Conv1d."""
    mod = sys.modules[model.__class__.__module__]

    # 1. Fix apply_mask_to_padding_states so B=1 packed sequences also zero out 32-pad separators!
    def _apply_mask_b1(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None):
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == hidden_states.shape[1]:
            return (hidden_states * attention_mask[:, :, None].to(hidden_states.dtype))
        return hidden_states

    mod.apply_mask_to_padding_states = _apply_mask_b1

    # 2. Forward **kwargs (cu_seq_lens_q) through OlmicroLinearAttentionDecoderLayer -> linear_attn
    def _linear_layer_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        use_cache: bool | None = False,
        position_embeddings=None,
        output_attentions: bool | None = False,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ffn_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    mod.OlmicroLinearAttentionDecoderLayer.forward = _linear_layer_forward

    # 3. Patch OlmicroGatedDeltaNet.forward to pass cu_seqlens into fla chunk_gated_delta_rule
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr

    def _gdn_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = mod.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        use_cache = cache_params is not None
        use_precomputed = use_cache and cache_params.has_previous_state()

        conv_state_q = cache_params.conv_states_q[self.layer_idx] if cache_params else None
        conv_state_k = cache_params.conv_states_k[self.layer_idx] if cache_params else None
        conv_state_v = cache_params.conv_states_v[self.layer_idx] if cache_params else None
        recurrent_state = cache_params.recurrent_states[self.layer_idx] if cache_params else None

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        cu_q = kwargs.get("cu_seq_lens_q")
        if cu_q is not None:
            cu_q = cu_q.to(device=q.device, dtype=torch.int32)

        packed_cu = cu_q if cu_q is not None and cu_q.numel() > 2 else None
        if packed_cu is not None and use_cache:
            raise ValueError("Packed Olmicro GDN does not support a decode cache")

        q, new_conv_state_q = self.q_conv1d(
            q, cache=conv_state_q, use_precomputed=use_precomputed, output_final_state=use_cache,
            cu_seqlens=packed_cu,
        )
        k, new_conv_state_k = self.k_conv1d(
            k, cache=conv_state_k, use_precomputed=use_precomputed, output_final_state=use_cache,
            cu_seqlens=packed_cu,
        )
        v, new_conv_state_v = self.v_conv1d(
            v, cache=conv_state_v, use_precomputed=use_precomputed, output_final_state=use_cache,
            cu_seqlens=packed_cu,
        )

        # Also zero post-conv states at pad positions so padded tokens contribute zero keys/values
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[1] == seq_len:
            m = attention_mask[:, :, None].to(q.dtype)
            q = q * m
            k = k * m
            v = v * m

        if cache_params is not None:
            cache_params.conv_states_q[self.layer_idx] = new_conv_state_q
            cache_params.conv_states_k[self.layer_idx] = new_conv_state_k
            cache_params.conv_states_v[self.layer_idx] = new_conv_state_v

        q = q.view(batch_size, seq_len, -1, self.head_k_dim)
        k = k.view(batch_size, seq_len, -1, self.head_k_dim)
        v = v.view(batch_size, seq_len, -1, self.head_v_dim)

        if self.num_v_heads > self.num_k_heads:
            expand_ratio = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(expand_ratio, dim=2)
            k = k.repeat_interleave(expand_ratio, dim=2)

        beta = self.b_proj(hidden_states).sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2.0

        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias)

        if use_precomputed and seq_len == 1:
            output, new_recurrent_state = self.recurrent_gated_delta_rule(
                q, k, v, g=g, beta=beta,
                initial_state=recurrent_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            output, new_recurrent_state = fla_chunk_gdr(
                q=q, k=k, v=v, g=g, beta=beta,
                initial_state=recurrent_state if use_precomputed else None,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_q,
            )

        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = new_recurrent_state

        gate = self.g_proj(hidden_states)
        output = output.reshape(-1, self.head_v_dim)
        gate = gate.reshape(-1, self.head_v_dim)
        output = self.o_norm(output, gate)
        output = output.reshape(batch_size, seq_len, -1)
        return self.o_proj(output)

    mod.OlmicroGatedDeltaNet.forward = _gdn_forward
    return "fla_chunk_gated_delta_rule + b1_pad_mask + cu_seqlens"


def _verify_zero_cross_doc_leakage(model, device: str) -> None:
    """Compare an adjacent packed suffix across prefixes and with a standalone forward."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(1234)
    doc_a = torch.randint(100, 50000, (1, 128), generator=g, dtype=torch.long, device=device)
    doc_b = torch.randint(100, 50000, (1, 96), generator=g, dtype=torch.long, device=device)
    other_a = torch.randint(100, 50000, doc_a.shape, generator=g, device=device)
    packed_pmask = torch.ones((1, 224), dtype=torch.long, device=device)
    packed_pos = torch.cat([
        torch.arange(128, device=device),
        torch.arange(96, device=device),
    ]).unsqueeze(0)
    cu = torch.tensor([0, 128, 224], dtype=torch.int32, device=device)

    def _packed_suffix(prefix):
        return model.model(
            input_ids=torch.cat([prefix, doc_b], dim=1),
            attention_mask=packed_pmask,
            position_ids=packed_pos,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=128,
            max_length_k=128,
            use_cache=False,
        ).last_hidden_state[:, 128:]

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_packed = _packed_suffix(doc_a)
        h_changed = _packed_suffix(other_a)
        pos_b = torch.arange(96, device=device).unsqueeze(0)
        cu_b = torch.tensor([0, 96], dtype=torch.int32, device=device)
        h_solo = model.model(
            input_ids=doc_b,
            attention_mask=torch.ones_like(doc_b),
            position_ids=pos_b,
            cu_seq_lens_q=cu_b,
            cu_seq_lens_k=cu_b,
            max_length_q=96,
            max_length_k=96,
            use_cache=False,
        ).last_hidden_state

    torch.testing.assert_close(h_packed, h_changed, atol=0, rtol=0)
    max_diff = float((h_packed.float() - h_solo.float()).abs().max().item())
    mean_diff = float((h_packed.float() - h_solo.float()).abs().mean().item())
    print(f"[isolation-check] packed vs solo Doc B hidden diff: max={max_diff:.5f}, mean={mean_diff:.6f}", flush=True)
    assert mean_diff < 0.05, f"Cross-doc leakage detected! mean_diff={mean_diff}, max_diff={max_diff}"


def _chunk_ce(lm_head, h_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
    logits = lm_head(h_chunk)
    return F.cross_entropy(logits.float(), y_chunk, reduction="sum")


def compute_packed_ce(model, batch_blocks: list[dict[str, np.ndarray]], device: str, ce_chunk: int = 4096) -> tuple[torch.Tensor, int]:
    ids_parts, pmask_parts, pos_parts, lmask_parts = [], [], [], []
    cu_all = [0]
    offset = 0
    max_seg = 1
    for b in batch_blocks:
        ids = np.asarray(b["input_ids"], dtype=np.int64)
        pmask = np.asarray(b["padding_mask"], dtype=np.int64)
        pos = np.asarray(b["position_ids"], dtype=np.int64)
        lmask = np.asarray(b["loss_mask"], dtype=np.uint8)
        cu = np.asarray(b["cu_seqlens"], dtype=np.int32)
        T = len(ids)
        ids_parts.append(ids)
        pmask_parts.append(pmask)
        pos_parts.append(pos)
        lmask_parts.append(lmask)
        for seg_idx in range(1, len(cu)):
            seg_len = int(cu[seg_idx] - cu[seg_idx - 1])
            if seg_len > max_seg:
                max_seg = seg_len
            cu_all.append(offset + int(cu[seg_idx]))
        offset += T

    input_ids = torch.from_numpy(np.concatenate(ids_parts)).unsqueeze(0).to(device, non_blocking=True)
    padding_mask = torch.from_numpy(np.concatenate(pmask_parts)).unsqueeze(0).to(device, non_blocking=True)
    position_ids = torch.from_numpy(np.concatenate(pos_parts)).unsqueeze(0).to(device, non_blocking=True)
    loss_mask = torch.from_numpy(np.concatenate(lmask_parts)).to(device, non_blocking=True)
    cu_t = torch.tensor(cu_all, dtype=torch.int32, device=device)

    valid_next = (loss_mask[1:] > 0) & (padding_mask[0, :-1] > 0) & (padding_mask[0, 1:] > 0)
    if len(cu_all) > 2:
        bnds = torch.tensor(cu_all[1:-1], dtype=torch.long, device=device)
        valid_next[bnds - 1] = False

    n_tok = int(valid_next.sum().item())
    if n_tok == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 0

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

    hs = h[valid_next]
    ys = input_ids[0, 1:][valid_next]
    loss_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
    for s in range(0, hs.shape[0], ce_chunk):
        loss_sum = loss_sum + checkpoint(
            _chunk_ce, model.lm_head, hs[s : s + ce_chunk], ys[s : s + ce_chunk], use_reentrant=False
        )
    return loss_sum, n_tok


def save_checkpoint(model, tok, src_model_dir: Path, out_dir: Path, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / ".stage_done"
    if done_flag.exists():
        done_flag.unlink()
    model.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="10GB")
    tok.save_pretrained(str(out_dir))
    # Preserve trust_remote_code modeling files & auto_map!
    for pyf in ("configuration_olmicro.py", "modeling_olmicro.py"):
        src_f = src_model_dir / pyf
        if src_f.exists():
            shutil.copy2(src_f, out_dir / pyf)
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if getattr(model.config, "attn_temperature_tuning", False):
        cfg["attn_temperature_tuning"] = True
        cfg["attn_scale"] = float(getattr(model.config, "attn_scale", 0.1))
        cfg["floor_scale"] = float(getattr(model.config, "floor_scale", 8192.0))
    cfg.setdefault("auto_map", {
        "AutoConfig": "configuration_olmicro.OlmicroConfig",
        "AutoModel": "modeling_olmicro.OlmicroModel",
        "AutoModelForCausalLM": "modeling_olmicro.OlmicroForCausalLM",
    })
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "sft_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    done_flag.write_text(f"{time.time():.0f}\n", encoding="utf-8")
    print(f"[save] Saved clean Olmicro checkpoint -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stages", default="")
    ap.add_argument("--peak-lr", type=float, default=2.5e-5)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-tokens", type=int, default=262144)
    ap.add_argument("--mb-tokens", type=int, default=65536)
    ap.add_argument("--ce-chunk", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _register_olmicro_varlen_attn()

    corpus_dir = Path(args.corpus_dir)
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    stages = manifest["stages"]
    if args.stages:
        wanted = {s.strip() for s in args.stages.split(",") if s.strip()}
        stages = [s for s in stages if s["name"] in wanted]
    assert stages, "No matching stages in manifest.json!"
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    src_model_dir = Path(args.model_dir)

    start_stage_idx = 0
    init_dir = args.model_dir
    if args.resume:
        for idx, st in enumerate(stages):
            sd = out_root / st["name"]
            if (sd / ".stage_done").exists():
                start_stage_idx = idx + 1
                init_dir = str(sd)
            else:
                break
        if start_stage_idx >= len(stages) and (out_root / "final" / ".stage_done").exists():
            print("[olmicro-sft] All stages already complete!", flush=True)
            return
        print(f"[olmicro-sft] Resuming from stage {start_stage_idx}/{len(stages)} ({init_dir})", flush=True)

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(init_dir, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 100277
    model = AutoModelForCausalLM.from_pretrained(
        init_dir,
        dtype=torch.bfloat16,
        attn_implementation="olmicro_varlen_bf16",
        trust_remote_code=True,
    ).to(device)
    model.config.use_cache = False

    patch_info = _patch_olmicro_packed_isolation(model)
    print(f"[olmicro-sft] Registered olmicro_varlen_bf16 + patched GDN: {patch_info}", flush=True)

    _verify_zero_cross_doc_leakage(model, device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    stage_steps = []
    for st in stages:
        seq_len = int(st["seq_len"])
        n_blocks = int(st["num_blocks"])
        blocks_per_step = max(1, args.batch_tokens // seq_len)
        stage_steps.append(max(1, math.ceil(n_blocks / blocks_per_step)))
    total_steps = sum(stage_steps)
    warmup_steps = max(8, int(total_steps * args.warmup_frac))
    print(f"[olmicro-sft] {len(stages)} stages -> {total_steps} total steps (warmup={warmup_steps}, peak_lr={args.peak_lr:.1e})", flush=True)

    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "norm" not in n.lower() and "embed" not in n.lower():
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.peak_lr * (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.peak_lr * (args.min_lr_frac + (1.0 - args.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t))))

    global_step = sum(stage_steps[:start_stage_idx])
    log_f = open(out_root / "train_log.jsonl", "a", encoding="utf-8")
    t0 = time.time()

    model.train()
    for st_idx in range(start_stage_idx, len(stages)):
        st = stages[st_idx]
        st_name = st["name"]
        seq_len = int(st["seq_len"])
        blocks: list[dict[str, np.ndarray]] = torch.load(corpus_dir / st["shard"], weights_only=False)
        random.Random(args.seed + st_idx).shuffle(blocks)

        blocks_per_step = max(1, args.batch_tokens // seq_len)
        blocks_per_mb = max(1, args.mb_tokens // seq_len)
        print(
            f"\n=== Stage {st_idx+1}/{len(stages)}: {st_name} | blocks={len(blocks)} x seq={seq_len} "
            f"({len(blocks)*seq_len/1e6:.2f}M tok) | blocks/step={blocks_per_step}, blocks/mb={blocks_per_mb} ===",
            flush=True,
        )
        st_t0 = time.time()
        for step_start in range(0, len(blocks), blocks_per_step):
            step_blocks = blocks[step_start : step_start + blocks_per_step]
            lr = lr_at(global_step)
            for pg in opt.param_groups:
                pg["lr"] = lr

            total_asst_tok = 0
            mb_list = [step_blocks[i : i + blocks_per_mb] for i in range(0, len(step_blocks), blocks_per_mb)]
            for mb in mb_list:
                for b in mb:
                    lm = np.asarray(b["loss_mask"], dtype=np.uint8)
                    pm = np.asarray(b["padding_mask"], dtype=np.uint8)
                    cu = np.asarray(b["cu_seqlens"], dtype=np.int32)
                    v = (lm[1:] > 0) & (pm[:-1] > 0) & (pm[1:] > 0)
                    if len(cu) > 2:
                        v[cu[1:-1] - 1] = False
                    total_asst_tok += int(v.sum())
            if total_asst_tok == 0:
                continue

            step_loss_val = 0.0
            for mb in mb_list:
                loss_sum, n_tok = compute_packed_ce(model, mb, device, ce_chunk=args.ce_chunk)
                if n_tok > 0:
                    (loss_sum / total_asst_tok).backward()
                    step_loss_val += float(loss_sum.detach().item()) / total_asst_tok

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1

            rec = {
                "stage": st_name, "step": global_step, "total_steps": total_steps,
                "loss": round(step_loss_val, 4), "grad_norm": round(gn, 3), "lr": lr,
                "asst_toks": total_asst_tok, "min": round((time.time() - t0) / 60.0, 2),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            if global_step % 10 == 0 or step_start + blocks_per_step >= len(blocks):
                print(
                    f"[{st_name:10s}] step {global_step:4d}/{total_steps} | loss={step_loss_val:.4f} "
                    f"gn={gn:5.2f} lr={lr:.2e} asst_tok={total_asst_tok:6d} ({(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )

        save_checkpoint(model, tok, src_model_dir, out_root / st_name, {"stage": st_name, "global_step": global_step, "stage_min": round((time.time() - st_t0) / 60.0, 2)})

    save_checkpoint(model, tok, src_model_dir, out_root / "final", {"stage": "final", "global_step": global_step, "total_min": round((time.time() - t0) / 60.0, 2)})
    print(f"\n[olmicro-sft] ALL STAGES COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_root / 'final'}", flush=True)


if __name__ == "__main__":
    main()
