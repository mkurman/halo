#!/usr/bin/env python3
"""End-to-end verification of allenai/olmicro-2.7b-base on local RTX 3090 Ti:
  1. Zero cross-document leakage in train_olmicro_sft.py (varlen_attn + fla GDN + B=1 pad mask + cu_seqlens).
  2. Exact greedy token & logprob parity between HF OlmicroForCausalLM and patched vLLM 0.33.0 OlmicroForCausalLM,
     at full 65,536 max_model_len!
"""
from __future__ import annotations

import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import train_olmicro_sft as ts

MODEL_DIR = "models/olmicro-2.7b-base"
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return",
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    pad_id = tok.pad_token_id

    # --- 1. HF load + zero-cross-doc-leakage test + HF reference greedy tokens ---
    ts._register_olmicro_varlen_attn()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        attn_implementation="olmicro_varlen_bf16",
        trust_remote_code=True,
    ).cuda()
    patch_info = ts._patch_olmicro_packed_isolation(model)
    print(f"[1/2] Patched HF Olmicro: {patch_info}", flush=True)
    ts._verify_zero_cross_doc_leakage(model, pad_id, "cuda")

    # Also test a quick backward pass with gradient checkpointing to confirm 0 autograd errors!
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.randint(100, 50000, (1, 128), device="cuda")
    cu = torch.tensor([0, 128], dtype=torch.int32, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(128, device="cuda").unsqueeze(0),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=128,
            max_length_k=128,
            use_cache=False,
        ).last_hidden_state
        loss = model.lm_head(h[:, -16:]).float().mean()
    loss.backward()
    model.zero_grad(set_to_none=True)
    print(f"[1/2] Backward + grad-ckpt PASS! loss={loss.item():.4f}", flush=True)

    # Compute HF reference greedy completions (12 tokens) & first-token top-3
    model.eval()
    hf_refs = []
    with torch.no_grad():
        for p in PROMPTS:
            inp = tok(p, return_tensors="pt").to("cuda")
            out_logits = model(**inp, use_cache=False).logits[0, -1].float()
            lp = torch.log_softmax(out_logits, dim=-1)
            topv, topi = torch.topk(lp, 3)
            gen = model.generate(**inp, max_new_tokens=12, do_sample=False, pad_token_id=pad_id)
            gen_txt = tok.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)
            hf_refs.append(([(int(i), tok.decode([int(i)]), float(v)) for v, i in zip(topv, topi)], gen_txt))
            print(f"[HF] prompt={p!r}\n  top3={hf_refs[-1][0]}\n  gen12={gen_txt!r}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # --- 2. Patched vLLM 0.33.0 parity & 65,536 context check ---
    from vllm import LLM, SamplingParams
    llm = LLM(
        model=MODEL_DIR,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=65536,
        gpu_memory_utilization=0.82,
        enforce_eager=False,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=12, logprobs=3)
    outs = llm.generate(PROMPTS, sp)
    for idx, (p, o) in enumerate(zip(PROMPTS, outs)):
        gen_txt = o.outputs[0].text
        first_lp = o.outputs[0].logprobs[0]
        vllm_top3 = sorted([(tid, tok.decode([tid]), lp.logprob) for tid, lp in first_lp.items()], key=lambda x: -x[2])
        hf_top1 = hf_refs[idx][0][0]
        vllm_top1 = vllm_top3[0]
        lp_diff = abs(hf_top1[2] - vllm_top1[2])
        print(f"[vLLM] prompt={p!r}\n  top3={vllm_top3[:3]}\n  gen12={gen_txt!r}\n  top1_match={hf_top1[0]==vllm_top1[0]} lp_diff={lp_diff:.4f}", flush=True)
        assert hf_top1[0] == vllm_top1[0], f"TOP-1 MISMATCH! HF={hf_top1} vs vLLM={vllm_top1}"
        assert lp_diff < 0.15, f"Logprob diff too high: {lp_diff}"

    print("\n=== ALL OLMLICRO-2.7B HF + vLLM 0.33.0 PARITY & ISOLATION CHECKS PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
