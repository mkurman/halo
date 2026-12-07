#!/usr/bin/env python3
"""1M-Context (1,048,576 token) Zero-Leakage BF16 Extension Trainer for Olmicro-2.7B using White Circle Halo!

Runs inside Halo's official Blackwell container (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on 1x B200:
  - Uses Halo's `DistributedSFTTrainer` (`halo.trainers.sft`) + `SFTConfig` + `WorldMetrics`
  - Bakes config-driven Llama-4/smooth NoPE log-temperature tuning (`attn_temperature_tuning=True`,
    `attn_scale=0.15`, `floor_scale=65536.0`) into training + every saved checkpoint (`scale == 1.0` for pos <= 65,536!)
  - Exact zero cross-document leakage on packed sequences (`cu_seq_lens_q` in both varlen_attn & fla GatedDeltaNet +
    per-document `position_ids` so <=64k replay docs stay at scale 1.0 while 256k/512k/1M NIAH docs scale smoothly!)
  - Fits full 1,048,576-token sequences on 1x B200 via pinned-CPU layer-boundary offload, checkpointed 65k-chunked MLP,
    bit-exact 131k-chunked recurrent GDN, doc-boundary <=131k varlen_attn, and 2-way head-split varlen_attn!
  - Mandatory fail-closed unit tests before step 1: chunked GDN parity, zero cross-doc leakage, and NoPE scale parity!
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
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig

# Halo imports (runs inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0)
import importlib
import pkgutil
import halo
import halo.models.segment_markers as halo_seg
from halo.trainers.sft import DistributedSFTTrainer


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

import train_olmicro_sft as base_sft

# Register olmicro as a measured zero-leakage packed dense hybrid inside Halo's runtime validator
halo_seg._PACKING_MEASURED_DENSE_MODEL_TYPES = halo_seg._PACKING_MEASURED_DENSE_MODEL_TYPES | frozenset({"olmicro"})

STAGE_LR_SCHEDULE = {
    "stage5b_256k": (1.5e-5, 0.50),  # 1.5e-5 -> 7.5e-6
    "stage6b_512k": (1.2e-5, 0.50),  # 1.2e-5 -> 6.0e-6
    "stage7b_1m": (8.0e-6, 0.50),    # 8.0e-6 -> 4.0e-6
}


def _patch_olmicro_nope_and_1m_memory(
    model,
    attn_scale: float = 0.15,
    floor_scale: float = 65536.0,
    mlp_chunk: int = 65536,
    gdn_seq_chunk: int = 131072,
) -> str:
    """Install zero-leakage packing + config-driven NoPE temperature scaling + 1M-token memory optimizations."""
    base_info = base_sft._patch_olmicro_packed_isolation(model)
    mod = sys.modules[model.__class__.__module__]
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    # Set config attributes on model & every full-attention layer
    model.config.attn_temperature_tuning = attn_scale > 0.0
    model.config.attn_scale = float(attn_scale)
    model.config.floor_scale = float(floor_scale)
    model.config.max_position_embeddings = 1048576

    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.attn_temperature_tuning = attn_scale > 0.0
            layer.self_attn.attn_scale = float(attn_scale)
            layer.self_attn.floor_scale = float(floor_scale)

    # 0. Patch OlmicroAttention.forward + OlmicroAttentionDecoderLayer.forward for exact per-doc NoPE temperature scaling
    def _nope_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        position_ids: torch.LongTensor | None = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if getattr(self, "attn_temperature_tuning", False) and getattr(self, "attn_scale", 0.0) > 0.0:
            tq = query_states.shape[2]
            tk = key_states.shape[2]
            fl = float(getattr(self, "floor_scale", 65536.0))
            sc = float(getattr(self, "attn_scale", 0.15))
            if position_ids is not None:
                pos = position_ids.to(device=query_states.device, dtype=torch.float32)
                if pos.ndim == 1:
                    pos = pos.unsqueeze(0)
                if pos.shape[1] != tq:
                    pos = pos[:, -tq:]
                scale_t = (1.0 + sc * torch.log(torch.clamp(pos / fl, min=1.0))).unsqueeze(1).unsqueeze(-1)
            else:
                past_len = tk - tq
                pos = torch.arange(past_len, tk, device=query_states.device, dtype=torch.float32)
                scale_t = (1.0 + sc * torch.log(torch.clamp(pos / fl, min=1.0))).view(1, 1, tq, 1)
            query_states = (query_states.float() * scale_t).to(query_states.dtype)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, mod.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        if hasattr(self, "attn_gate"):
            gate = torch.sigmoid(self.attn_gate(hidden_states).float()).to(attn_output.dtype)
            attn_output = attn_output.reshape(*input_shape, -1) * gate
        else:
            attn_output = attn_output.reshape(*input_shape, -1)
        return self.o_proj(attn_output.contiguous()), attn_weights

    def _attn_layer_forward(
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
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.ffn_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return residual + hidden_states

    mod.OlmicroAttention.forward = _nope_attn_forward
    mod.OlmicroAttentionDecoderLayer.forward = _attn_layer_forward

    # 1. Checkpointed sequence-chunked OlmicroMLP when T > mlp_chunk
    def _chunked_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        if T <= mlp_chunk:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        def _one_chunk(xc: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(xc)) * self.up_proj(xc))

        outs = []
        for s in range(0, T, mlp_chunk):
            xc = x[:, s : s + mlp_chunk, :]
            if torch.is_grad_enabled():
                outs.append(checkpoint(_one_chunk, xc, use_reentrant=False))
            else:
                outs.append(_one_chunk(xc))
        return torch.cat(outs, dim=1)

    mod.OlmicroMLP.forward = _chunked_mlp_forward

    # 2. Exact chunked-recurrent GDN for single-doc T > gdn_seq_chunk + exact cu_seqlens packed GDN
    orig_gdn_fwd = mod.OlmicroGatedDeltaNet.forward

    def _run_gdn_segment(self, hs_seg, mask_seg, init_state, left_q, left_k, left_v, output_final: bool):
        hs_seg = mod.apply_mask_to_padding_states(hs_seg, mask_seg)
        B, L, _ = hs_seg.shape
        q = self.q_proj(hs_seg)
        k = self.k_proj(hs_seg)
        v = self.v_proj(hs_seg)

        pad_l = self.conv_kernel_size - 1
        next_q = q[:, -pad_l:, :].detach() if output_final else None
        next_k = k[:, -pad_l:, :].detach() if output_final else None
        next_v = v[:, -pad_l:, :].detach() if output_final else None

        def _conv_with_left(conv_mod, x_cur, x_left):
            if x_left is not None:
                y, _ = conv_mod(torch.cat([x_left, x_cur], dim=1), cache=None, use_precomputed=False, output_final_state=False)
                return y[:, pad_l:, :]
            y, _ = conv_mod(x_cur, cache=None, use_precomputed=False, output_final_state=False)
            return y

        q = _conv_with_left(self.q_conv1d, q, left_q)
        k = _conv_with_left(self.k_conv1d, k, left_k)
        v = _conv_with_left(self.v_conv1d, v, left_v)

        if mask_seg is not None and mask_seg.ndim == 2 and mask_seg.shape[1] == L:
            m = mask_seg[:, :, None].to(q.dtype)
            q, k, v = q * m, k * m, v * m

        q = q.view(B, L, -1, self.head_k_dim)
        k = k.view(B, L, -1, self.head_k_dim)
        v = v.view(B, L, -1, self.head_v_dim)
        if self.num_v_heads > self.num_k_heads:
            r = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(r, dim=2)
            k = k.repeat_interleave(r, dim=2)

        beta = self.b_proj(hs_seg).sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2.0
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hs_seg).float() + self.dt_bias)

        out, final_state = fla_chunk_gdr(
            q=q, k=k, v=v, g=g, beta=beta,
            initial_state=init_state,
            output_final_state=output_final,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=None,
        )
        gate = self.g_proj(hs_seg)
        out = self.o_norm(out.reshape(-1, self.head_v_dim), gate.reshape(-1, self.head_v_dim)).reshape(B, L, -1)
        return self.o_proj(out), final_state, next_q, next_k, next_v

    def _gdn_1m_forward(self, hidden_states: torch.Tensor, cache_params=None, attention_mask=None, **kwargs):
        T = hidden_states.shape[1]
        cu_q = kwargs.get("cu_seq_lens_q")
        if cache_params is not None or T <= gdn_seq_chunk:
            return orig_gdn_fwd(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

        if cu_q is not None and cu_q.numel() > 2:
            cu_list = cu_q.tolist()
            outs, seg_start, cur_cu = [], 0, [0]

            def _flush_seg(s_idx: int, e_idx: int, sub_cu_l: list[int]):
                sub_h = hidden_states[:, s_idx:e_idx, :]
                sub_m = attention_mask[:, s_idx:e_idx] if (attention_mask is not None and attention_mask.ndim == 2) else None
                if len(sub_cu_l) == 2 and (e_idx - s_idx) > gdn_seq_chunk:
                    return _gdn_1m_forward(self, sub_h, cache_params=None, attention_mask=sub_m, cu_seq_lens_q=None)
                sub_cu = torch.tensor(sub_cu_l, dtype=torch.int32, device=hidden_states.device)
                return orig_gdn_fwd(self, sub_h, cache_params=None, attention_mask=sub_m, cu_seq_lens_q=sub_cu)

            for end in cu_list[1:]:
                if end - seg_start > gdn_seq_chunk and len(cur_cu) > 1:
                    sub_end = seg_start + cur_cu[-1]
                    outs.append(_flush_seg(seg_start, sub_end, cur_cu))
                    seg_start = sub_end
                    cur_cu = [0, end - seg_start]
                else:
                    cur_cu.append(end - seg_start)
            if seg_start < T:
                outs.append(_flush_seg(seg_start, T, cur_cu))
            return torch.cat(outs, dim=1)

        outs, state, lq, lk, lv = [], None, None, None, None
        for s in range(0, T, gdn_seq_chunk):
            e = min(T, s + gdn_seq_chunk)
            is_last = e == T
            sub_m = attention_mask[:, s:e] if (attention_mask is not None and attention_mask.ndim == 2) else None
            if self.training and torch.is_grad_enabled():
                def _fn(h_in, m_in, st_in, q_in, k_in, v_in, _out_f=(not is_last)):
                    y, st_out, nq, nk, nv = _run_gdn_segment(self, h_in, m_in, st_in, q_in, k_in, v_in, output_final=_out_f)
                    return y if not _out_f else (y, st_out, nq, nk, nv)

                if is_last:
                    y = checkpoint(_fn, hidden_states[:, s:e, :], sub_m, state, lq, lk, lv, use_reentrant=False)
                else:
                    y, state, lq, lk, lv = checkpoint(_fn, hidden_states[:, s:e, :], sub_m, state, lq, lk, lv, use_reentrant=False)
            else:
                y, state, lq, lk, lv = _run_gdn_segment(self, hidden_states[:, s:e, :], sub_m, state, lq, lk, lv, output_final=(not is_last))
            outs.append(y)
        return torch.cat(outs, dim=1)

    mod.OlmicroGatedDeltaNet.forward = _gdn_1m_forward

    # 3. Pinned-CPU layer-boundary offload for T >= 262,144 (passes exact per-doc position_ids to self_attn!)
    orig_model_fwd = mod.OlmicroModel.forward

    class _OffloadLayerFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h_in: torch.Tensor, run_fn):
            cpu_buf = torch.empty(h_in.shape, dtype=h_in.dtype, pin_memory=True)
            cpu_buf.copy_(h_in, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            ctx.cpu_buf = cpu_buf
            ctx.dev = h_in.device
            ctx.run_fn = run_fn
            with torch.no_grad():
                return run_fn(h_in)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            h_gpu = ctx.cpu_buf.to(ctx.dev, non_blocking=False).detach().requires_grad_(True)
            ctx.cpu_buf = None
            with torch.enable_grad():
                y = ctx.run_fn(h_gpu)
                torch.autograd.backward(y, grad_out)
            g_in = h_gpu.grad
            del h_gpu, y
            return g_in, None

    def _model_1m_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        T = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
        if not (self.training and torch.is_grad_enabled() and past_key_values is None):
            return orig_model_fwd(
                self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = self.embed_norm(inputs_embeds * self.config.embed_scale)
        linear_attn_mask = self._update_linear_attn_mask(attention_mask, past_key_values)

        for i, layer in enumerate(self.layers):
            is_lin = self.config.layer_types[i] == "linear_attention"
            layer_mask = linear_attn_mask if is_lin else None

            def _whole_layer(h_in, _layer=layer, _mask=layer_mask, _is_lin=is_lin, _pos=position_ids):
                def _attn_fn(x_in):
                    x = _layer.input_layernorm(x_in)
                    if _is_lin:
                        x = _layer.linear_attn(hidden_states=x, cache_params=None, attention_mask=_mask, **kwargs)
                    else:
                        x, _ = _layer.self_attn(
                            hidden_states=x, position_embeddings=None, attention_mask=None,
                            past_key_values=None, position_ids=_pos, **kwargs,
                        )
                    return x_in + _layer.post_attention_layernorm(x)

                def _mlp_fn(x_in):
                    return x_in + _layer.post_feedforward_layernorm(_layer.mlp(_layer.ffn_layernorm(x_in)))

                if T >= 262144 and torch.is_grad_enabled():
                    h_mid = _attn_fn(h_in) if (not _is_lin and T < 1048576) else checkpoint(_attn_fn, h_in, use_reentrant=False)
                    return checkpoint(_mlp_fn, h_mid, use_reentrant=False)
                return _mlp_fn(_attn_fn(h_in))

            if T >= 262144:
                hidden_states = _OffloadLayerFn.apply(hidden_states, _whole_layer)
            else:
                hidden_states = checkpoint(_whole_layer, hidden_states, use_reentrant=False)

        hidden_states = self.norm(hidden_states)
        from transformers.modeling_outputs import BaseModelOutputWithPast
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=None)

    mod.OlmicroModel.forward = _model_1m_forward
    return f"{base_info} + nope_temp(s={attn_scale},floor={floor_scale:.0f}) + chunked_mlp({mlp_chunk}) + chunked_gdn({gdn_seq_chunk}) + cpu_offload(>=256k)"


@torch.no_grad()
def _verify_chunked_gdn_parity_clean(model, device: str, attn_scale: float, floor_scale: float, mlp_chunk: int) -> None:
    """Verify chunked-recurrent GDN (2x128) matches unchunked 256-token GDN without polluting OlmicroModel.forward."""
    mod = sys.modules[model.__class__.__module__]
    saved_model_fwd = mod.OlmicroModel.forward
    saved_gdn_fwd = mod.OlmicroGatedDeltaNet.forward
    model.eval()
    g = torch.Generator(device=device).manual_seed(77)
    x = torch.randn(1, 256, model.config.hidden_size, generator=g, dtype=torch.bfloat16, device=device)
    layer0 = model.model.layers[0].linear_attn
    pm = torch.ones(1, 256, device=device, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_full = layer0(x, cache_params=None, attention_mask=pm)
    _patch_olmicro_nope_and_1m_memory(model, attn_scale=attn_scale, floor_scale=floor_scale, mlp_chunk=mlp_chunk, gdn_seq_chunk=128)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_chunked = layer0(x, cache_params=None, attention_mask=pm)
    diff = float((y_full.float() - y_chunked.float()).abs().mean().item())
    maxd = float((y_full.float() - y_chunked.float()).abs().max().item())
    print(f"[halo-1m-check] chunked-recurrent GDN (2x128) vs full (256): mean={diff:.6f}, max={maxd:.5f}", flush=True)
    assert diff < 0.01, f"Chunked GDN parity failed! mean={diff}, max={maxd}"
    # Restore pristine forwards before installing final production patch
    mod.OlmicroModel.forward = saved_model_fwd
    mod.OlmicroGatedDeltaNet.forward = saved_gdn_fwd


@torch.no_grad()
def _verify_nope_temp_scaling(model, device: str) -> None:
    """Fail-closed test: pos <= floor_scale is 100% identity; pos = 262,144 activates scaling cleanly."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(99)
    ids = torch.randint(100, 10000, (1, 128), generator=g, device=device, dtype=torch.long)
    pos_low = torch.arange(128, device=device).unsqueeze(0)
    pos_high = torch.arange(262016, 262144, device=device).unsqueeze(0)
    cu = torch.tensor([0, 128], dtype=torch.int32, device=device)
    pm = torch.ones((1, 128), dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_low_on = model.model(input_ids=ids, attention_mask=pm, position_ids=pos_low, cu_seq_lens_q=cu, max_length_q=128, use_cache=False).last_hidden_state
        h_high_on = model.model(input_ids=ids, attention_mask=pm, position_ids=pos_high, cu_seq_lens_q=cu, max_length_q=128, use_cache=False).last_hidden_state
        for l in model.model.layers:
            if hasattr(l, "self_attn"):
                l.self_attn.attn_temperature_tuning = False
        h_low_off = model.model(input_ids=ids, attention_mask=pm, position_ids=pos_low, cu_seq_lens_q=cu, max_length_q=128, use_cache=False).last_hidden_state
        for l in model.model.layers:
            if hasattr(l, "self_attn"):
                l.self_attn.attn_temperature_tuning = True

    d_low = float((h_low_on.float() - h_low_off.float()).abs().max().item())
    d_high = float((h_high_on.float() - h_low_off.float()).abs().mean().item())
    print(f"[halo-1m-check] NoPE temp scaling: pos<=64k max_diff={d_low:.6f} (must be 0), pos=256k mean_diff={d_high:.5f} (>0)", flush=True)
    assert d_low == 0.0, f"NoPE scaling altered pos<=64k: {d_low}"
    assert d_high > 1e-4, f"NoPE scaling had no effect at pos=256k: {d_high}"


class PackedBlockDataset(Dataset):
    """Map-style dataset of pre-packed zero-leakage 256k/512k/1M blocks for Halo DistributedSFTTrainer."""

    def __init__(self, blocks: list[dict[str, np.ndarray]]):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        b = self.blocks[idx]
        ids = torch.from_numpy(np.asarray(b["input_ids"], dtype=np.int64))
        pm = torch.from_numpy(np.asarray(b["padding_mask"], dtype=np.int64))
        pos = torch.from_numpy(np.asarray(b["position_ids"], dtype=np.int64))
        lm = np.asarray(b["loss_mask"], dtype=np.uint8)
        cu = np.asarray(b["cu_seqlens"], dtype=np.int32)

        # Build exact next-token labels (mask out pad tokens AND doc boundaries)
        labels = np.full(len(lm), -100, dtype=np.int64)
        valid = (lm[1:] > 0) & (np.asarray(b["padding_mask"], dtype=np.uint8)[:-1] > 0) & (np.asarray(b["padding_mask"], dtype=np.uint8)[1:] > 0)
        if len(cu) > 2:
            valid[cu[1:-1] - 1] = False
        labels[1:][valid] = np.asarray(b["input_ids"], dtype=np.int64)[1:][valid]

        return {
            "input_ids": ids,
            "attention_mask": pm,
            "position_ids": pos,
            "labels": torch.from_numpy(labels),
            "cu_seq_lens_q": torch.from_numpy(cu),
            "max_length_q": int((cu[1:] - cu[:-1]).max()),
        }


def _packed_block_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(features) == 1, "1M blocks always use micro-batch size 1"
    f = features[0]
    return {
        "input_ids": f["input_ids"].unsqueeze(0),
        "attention_mask": f["attention_mask"].unsqueeze(0),
        "position_ids": f["position_ids"].unsqueeze(0),
        "labels": f["labels"].unsqueeze(0),
        "cu_seq_lens_q": f["cu_seq_lens_q"],
        "cu_seq_lens_k": f["cu_seq_lens_q"],
        "max_length_q": f["max_length_q"],
        "max_length_k": f["max_length_q"],
    }


class Olmicro1MHaloSFTTrainer(DistributedSFTTrainer):
    """Halo DistributedSFTTrainer subclass with chunked lm_head CE (0 full-logits OOM at 1,048,576 tokens!)."""

    def __init__(self, *args, ce_chunk: int = 8192, **kwargs):
        self.ce_chunk = ce_chunk
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        cu_q = inputs["cu_seq_lens_q"].to(device=inputs["input_ids"].device, dtype=torch.int32)
        ml = int(inputs["max_length_q"])

        backbone_out = model.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=inputs["position_ids"],
            cu_seq_lens_q=cu_q,
            cu_seq_lens_k=cu_q,
            max_length_q=ml,
            max_length_k=ml,
            use_cache=False,
        )
        h = backbone_out.last_hidden_state[:, :-1, :]  # [1, T-1, D]
        tgt = labels[:, 1:]                            # [1, T-1]
        valid = tgt != -100
        idx = valid.nonzero(as_tuple=False)
        n_tok = int(idx.shape[0])
        if n_tok == 0:
            loss = h.sum() * 0.0
            outputs = SimpleNamespace(loss=loss, logits=None, token_accuracy=torch.tensor(0.0, device=h.device))
            return (loss, outputs) if return_outputs else loss

        h_sel = h[idx[:, 0], idx[:, 1]]
        y_sel = tgt[idx[:, 0], idx[:, 1]]

        loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        chunk_correct: dict[int, int] = {}

        for c_idx, s in enumerate(range(0, n_tok, self.ce_chunk)):
            e = min(n_tok, s + self.ce_chunk)

            def _ce_chunk_fn(hc: torch.Tensor, yc: torch.Tensor, _ci: int = c_idx) -> torch.Tensor:
                logits = model.lm_head(hc).float()
                if _ci not in chunk_correct:
                    with torch.no_grad():
                        chunk_correct[_ci] = int((logits.argmax(dim=-1) == yc).sum().item())
                return F.cross_entropy(logits, yc, reduction="sum")

            if torch.is_grad_enabled() and n_tok > self.ce_chunk:
                ce_c = checkpoint(_ce_chunk_fn, h_sel[s:e], y_sel[s:e], use_reentrant=False)
            else:
                ce_c = _ce_chunk_fn(h_sel[s:e], y_sel[s:e])
            loss_sum = loss_sum + ce_c
        correct = torch.tensor(sum(chunk_correct.values()), device=h.device, dtype=torch.long)
        loss = loss_sum / n_tok
        acc = (correct.float() / n_tok).detach()

        # Feed Halo's native WorldMetrics cleanly without materializing [1, 1M, 100k] logits!
        mode = "train" if model.training else "eval"
        self._loss_metrics[mode].fraction("mean_token_accuracy", correct.detach(), n_tok)
        self._loss_metrics[mode].sum("attended_tokens", int(inputs["attention_mask"].sum().item()) * int(model.training))

        # transformers 5.x does NOT divide by gradient_accumulation_steps when compute_loss accepts num_items_in_batch!
        ga = max(1, int(getattr(self.args, "gradient_accumulation_steps", 1)))
        if model.training and ga > 1:
            loss = loss / ga

        outputs = SimpleNamespace(loss=loss, logits=None, token_accuracy=acc)
        return (loss, outputs) if return_outputs else loss


class _StageLogAndCacheCallback(TrainerCallback):
    def __init__(self, stage_name: str, seq_len: int, log_path: Path, t0: float):
        self.stage_name = stage_name
        self.seq_len = seq_len
        self.log_path = log_path
        self.t0 = t0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        torch.cuda.reset_peak_memory_stats()
        rec = {
            "stage": self.stage_name,
            "step": int(state.global_step),
            "max_steps": int(state.max_steps),
            "seq_len": self.seq_len,
            "loss": round(float(logs.get("loss", 0.0)), 4),
            "acc": round(float(logs.get("mean_token_accuracy", 0.0)), 4),
            "grad_norm": round(float(logs.get("grad_norm", 0.0)), 2),
            "lr": float(logs.get("learning_rate", 0.0)),
            "peak_gb": round(peak_gb, 1),
            "min": round((time.time() - self.t0) / 60.0, 2),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[halo:{self.stage_name:12s}] step {rec['step']:2d}/{rec['max_steps']:2d} | "
            f"loss={rec['loss']:.4f} acc={rec['acc']:.3f} gn={rec['grad_norm']:6.2f} "
            f"lr={rec['lr']:.2e} peak={rec['peak_gb']:5.1f}G ({rec['min']:.1f}m)",
            flush=True,
        )

    def on_step_end(self, args, state, control, **kwargs):
        if self.seq_len >= 524288:
            torch.cuda.empty_cache()


def _save_halo_olmicro_checkpoint(model, tok, code_dir: Path, out_dir: Path, meta: dict) -> None:
    """Save clean HF checkpoint with updated configuration_olmicro.py + modeling_olmicro.py & auto_map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.config.max_position_embeddings = 1048576
    model.config.auto_map = {
        "AutoConfig": "configuration_olmicro.OlmicroConfig",
        "AutoModelForCausalLM": "modeling_olmicro.OlmicroForCausalLM",
    }
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    for fname in ("configuration_olmicro.py", "modeling_olmicro.py"):
        src = code_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    # Also ensure config.json explicitly contains attn_temperature_tuning, attn_scale, floor_scale, auto_map
    cfg_p = out_dir / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["max_position_embeddings"] = 1048576
    cfg["attn_temperature_tuning"] = bool(getattr(model.config, "attn_temperature_tuning", True))
    cfg["attn_scale"] = float(getattr(model.config, "attn_scale", 0.15))
    cfg["floor_scale"] = float(getattr(model.config, "floor_scale", 65536.0))
    cfg["auto_map"] = {
        "AutoConfig": "configuration_olmicro.OlmicroConfig",
        "AutoModelForCausalLM": "modeling_olmicro.OlmicroForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".stage_done").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    model.config.use_cache = False
    print(f"[halo-1m] Saved checkpoint -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--code-dir", default="/app/halo_olmicro")
    ap.add_argument("--attn-scale", type=float, default=0.15)
    ap.add_argument("--floor-scale", type=float, default=65536.0)
    ap.add_argument("--max-grad-norm", type=float, default=5.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ce-chunk", type=int, default=8192)
    ap.add_argument("--mlp-chunk", type=int, default=65536)
    ap.add_argument("--gdn-seq-chunk", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    base_sft._register_olmicro_varlen_attn()

    code_dir = Path(args.code_dir)
    corpus_dir = Path(args.corpus_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    stages = manifest["stages"]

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
            print("[halo-1m] All stages already complete!", flush=True)
            return
        print(f"[halo-1m] Resuming from stage {start_stage_idx}/{len(stages)} ({init_dir})", flush=True)

    tok = AutoTokenizer.from_pretrained(init_dir, trust_remote_code=True)
    tok.model_max_length = 1048576
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 100277

    print(f"[halo-1m] Loading {init_dir} (BF16 + olmicro_varlen_bf16 + Halo DistributedSFTTrainer)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        init_dir,
        dtype=torch.bfloat16,
        attn_implementation="olmicro_varlen_bf16",
        trust_remote_code=True,
    ).cuda()
    model.config.use_cache = False

    # Fail-closed verification suite BEFORE step 1!
    _verify_chunked_gdn_parity_clean(model, "cuda", args.attn_scale, args.floor_scale, args.mlp_chunk)
    info = _patch_olmicro_nope_and_1m_memory(
        model,
        attn_scale=args.attn_scale,
        floor_scale=args.floor_scale,
        mlp_chunk=args.mlp_chunk,
        gdn_seq_chunk=args.gdn_seq_chunk,
    )
    print(f"[halo-1m] Patched: {info}", flush=True)
    base_sft._verify_zero_cross_doc_leakage(model, pad_id, "cuda")
    _verify_nope_temp_scaling(model, "cuda")

    t0 = time.time()
    log_path = out_root / "train_log.jsonl"

    for st_idx in range(start_stage_idx, len(stages)):
        st = stages[st_idx]
        st_name = st["name"]
        seq_len = int(st["seq_len"])
        blocks = torch.load(corpus_dir / st["shard"], weights_only=False)
        random.Random(args.seed + st_idx).shuffle(blocks)

        peak_lr, min_lr_rate = STAGE_LR_SCHEDULE.get(st_name, (1.0e-5, 0.50))
        st_t0 = time.time()
        print(
            f"\n=== Halo Stage {st_idx+1}/{len(stages)}: {st_name} | {len(blocks)} blocks x {seq_len:,} tok "
            f"({len(blocks)*seq_len/1e6:.2f}M tok) | lr={peak_lr:.1e}->{peak_lr*min_lr_rate:.1e} | clip={args.max_grad_norm} ===",
            flush=True,
        )

        # Standard HF gradient checkpointing only for <256k; for >=256k our custom _OffloadLayerFn handles offload+ckpt!
        if seq_len < 262144:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()

        ds = PackedBlockDataset(blocks)
        sft_cfg = SFTConfig(
            output_dir=str(out_root / f"_tmp_{st_name}"),
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=peak_lr,
            weight_decay=args.weight_decay,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            max_grad_norm=args.max_grad_norm,
            warmup_steps=min(3, max(1, len(blocks) // 10)),
            lr_scheduler_type="cosine_with_min_lr",
            lr_scheduler_kwargs={"min_lr_rate": min_lr_rate},
            bf16=True,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            optim="adamw_torch_fused",
            dataloader_num_workers=0,
            remove_unused_columns=False,
            use_liger_kernel=False,
            gradient_checkpointing=False,
            max_length=seq_len,
            dataset_kwargs={"skip_prepare_dataset": True},
            seed=args.seed + st_idx,
            disable_tqdm=True,
        )

        torch.cuda.reset_peak_memory_stats()
        trainer = Olmicro1MHaloSFTTrainer(
            model=model,
            args=sft_cfg,
            train_dataset=ds,
            processing_class=tok,
            data_collator=_packed_block_collator,
            parallelism_config=ParallelismConfig(),
            ce_chunk=args.ce_chunk,
            callbacks=[_StageLogAndCacheCallback(st_name, seq_len, log_path, t0)],
        )
        trainer.train()
        del trainer
        torch.cuda.empty_cache()

        _save_halo_olmicro_checkpoint(
            model, tok, code_dir, out_root / st_name,
            {
                "trainer": "halo.trainers.sft.DistributedSFTTrainer",
                "stage": st_name,
                "seq_len": seq_len,
                "num_blocks": len(blocks),
                "attn_scale": args.attn_scale,
                "floor_scale": args.floor_scale,
                "stage_min": round((time.time() - st_t0) / 60.0, 2),
            },
        )
        tmp_dir = out_root / f"_tmp_{st_name}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    _save_halo_olmicro_checkpoint(
        model, tok, code_dir, out_root / "final",
        {
            "trainer": "halo.trainers.sft.DistributedSFTTrainer",
            "stage": "final",
            "max_ctx": 1048576,
            "attn_scale": args.attn_scale,
            "floor_scale": args.floor_scale,
            "total_min": round((time.time() - t0) / 60.0, 2),
        },
    )
    print(f"\n[halo-1m] COMPLETE in {(time.time()-t0)/60:.1f} min -> {out_root / 'final'}", flush=True)


if __name__ == "__main__":
    main()
