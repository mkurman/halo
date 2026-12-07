#!/usr/bin/env python3
"""Official Public + 1M Long-Context Benchmark Runner over OpenAI-Compatible vLLM.

Benchmarks included (directly comparable to Qwen3.5 / LFM2.5 / OLMo / Gemma):
  1. ifeval     : google/IFEval (541 prompts) — official lm_eval.tasks.ifeval verifier
  2. math500    : HuggingFaceH4/MATH-500 (500 problems) — official math_verify symbolic grader
  3. gpqa       : fingertap/GPQA-Diamond (198 graduate STEM Qs)
  4. mmlu_pro   : TIGER-Lab/MMLU-Pro (1,000 stratified across all 14 categories, seed=42)
  5. humaneval  : openai/openai_humaneval (164 coding problems, isolated subprocess Pass@1)
  6. ruler_1m   : 4-task Long-Context Reasoning at 64k / 256k / 512k / 980k
                  (MK-NIAH, MV-NIAH, Variable Tracking, Multi-Turn Requirement Switch)

Saves each benchmark atomically to <out-dir>/<bench>.json so runs are resumable.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client (zero external deps, automatic retries)
# ---------------------------------------------------------------------------

def post_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout: float = 300.0,
    retries: int = 4,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(min(2.0 * (attempt + 1), 10.0))
    raise RuntimeError(f"vLLM request failed after {retries} attempts: {last_err}")


def extract_answer_and_reasoning(resp: dict[str, Any]) -> tuple[str, str, str]:
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    finish = str(choice.get("finish_reason") or "")
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    # Strip any residual <think>...</think> if reasoning parser wasn't triggered
    if "</think>" in content:
        parts = content.split("</think>", 1)
        if not reasoning:
            reasoning = parts[0].replace("<think>", "").strip()
        content = parts[1].strip()
    elif content.startswith("<think>"):
        # Model ran out of tokens inside <think>
        reasoning = content.replace("<think>", "").strip()
        content = ""
    return content, reasoning, finish


def run_batched(
    items: list[Any],
    fn,
    concurrency: int,
    label: str,
) -> list[Any]:
    t0 = time.time()
    results = [None] * len(items)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        fut_to_idx = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
            done += 1
            if done % max(1, min(50, len(items) // 5 or 1)) == 0 or done == len(items):
                dt = time.time() - t0
                print(f"[{label}] {done}/{len(items)} ({dt:.1f}s, {done/max(dt,1e-3):.2f} req/s)", flush=True)
    return results


# ---------------------------------------------------------------------------
# 1. IFEval (google/IFEval, 541 prompts — official lm_eval verifier)
# ---------------------------------------------------------------------------

def eval_ifeval(base_url: str, model: str, out_dir: Path, concurrency: int = 64) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download
    import nltk

    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)

    from lm_eval.tasks.ifeval.utils import (
        InputExample,
        test_instruction_following_loose,
        test_instruction_following_strict,
    )

    jsonl_path = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
    ds = [json.loads(ln) for ln in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[ifeval] Loaded {len(ds)} prompts from google/IFEval ({jsonl_path})", flush=True)

    def _ask(row: dict[str, Any]) -> dict[str, Any]:
        resp = post_chat(
            base_url, model,
            [{"role": "user", "content": row["prompt"]}],
            max_tokens=4096, temperature=0.0,
        )
        ans, reasoning, finish = extract_answer_and_reasoning(resp)
        return {
            "key": row["key"],
            "prompt": row["prompt"],
            "instruction_id_list": row["instruction_id_list"],
            "kwargs": row["kwargs"],
            "response": ans,
            "finish_reason": finish,
            "reasoning_len": len(reasoning),
        }

    t0 = time.time()
    preds = run_batched(list(ds), _ask, concurrency=concurrency, label="ifeval")

    ps_hits, pl_hits = 0, 0
    is_hits, is_tot, il_hits, il_tot = 0, 0, 0, 0
    empty_cnt = 0
    scored_rows = []
    for p in preds:
        if not p["response"]:
            empty_cnt += 1
        # Filter None values inside kwargs dicts (Google IFEval parquet stores union schema with nulls)
        clean_kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in p["kwargs"]]
        inp = InputExample(
            key=p["key"],
            prompt=p["prompt"],
            instruction_id_list=p["instruction_id_list"],
            kwargs=clean_kwargs,
        )
        strict_out = test_instruction_following_strict(inp, p["response"])
        loose_out = test_instruction_following_loose(inp, p["response"])
        ps_hits += int(strict_out.follow_all_instructions)
        pl_hits += int(loose_out.follow_all_instructions)
        is_hits += sum(int(x) for x in strict_out.follow_instruction_list)
        is_tot += len(strict_out.follow_instruction_list)
        il_hits += sum(int(x) for x in loose_out.follow_instruction_list)
        il_tot += len(loose_out.follow_instruction_list)
        scored_rows.append({
            "key": p["key"],
            "strict_all": bool(strict_out.follow_all_instructions),
            "loose_all": bool(loose_out.follow_all_instructions),
            "strict_list": [bool(x) for x in strict_out.follow_instruction_list],
            "instruction_ids": p["instruction_id_list"],
            "finish_reason": p["finish_reason"],
            "empty": not bool(p["response"]),
        })

    n = len(preds)
    res = {
        "benchmark": "IFEval",
        "dataset": "google/IFEval",
        "n": n,
        "prompt_level_strict": round(100.0 * ps_hits / max(1, n), 2),
        "inst_level_strict": round(100.0 * is_hits / max(1, is_tot), 2),
        "prompt_level_loose": round(100.0 * pl_hits / max(1, n), 2),
        "inst_level_loose": round(100.0 * il_hits / max(1, il_tot), 2),
        "empty_responses": empty_cnt,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "ifeval.json").write_text(json.dumps({"summary": res, "rows": scored_rows}, indent=2))
    print(f"[ifeval] DONE: {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 2. MATH-500 (HuggingFaceH4/MATH-500 — official math_verify)
# ---------------------------------------------------------------------------

def _extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return text[start:].strip()


def eval_math500(base_url: str, model: str, out_dir: Path, concurrency: int = 64) -> dict[str, Any]:
    from datasets import load_dataset
    from math_verify import parse, verify

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    print(f"[math500] Loaded {len(ds)} problems from HuggingFaceH4/MATH-500", flush=True)

    sys_prompt = "Solve the math problem carefully step by step. Put your final answer inside \\boxed{}."

    def _ask(row: dict[str, Any]) -> dict[str, Any]:
        resp = post_chat(
            base_url, model,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": row["problem"]},
            ],
            max_tokens=8192, temperature=0.6, timeout=600.0,
            extra={"top_p": 0.95, "presence_penalty": 0.3, "seed": 42},
        )
        ans, reasoning, finish = extract_answer_and_reasoning(resp)
        return {
            "unique_id": row.get("unique_id", ""),
            "level": int(row.get("level", 0)),
            "subject": str(row.get("subject", "")),
            "gold": str(row["answer"]),
            "response": ans,
            "reasoning_tail": reasoning[-400:] if not ans else "",
            "finish_reason": finish,
        }

    t0 = time.time()
    preds = run_batched(list(ds), _ask, concurrency=concurrency, label="math500")

    hits = 0
    by_level: dict[int, list[int]] = defaultdict(list)
    by_subj: dict[str, list[int]] = defaultdict(list)
    empty_cnt = 0
    rows_out = []
    for p in preds:
        text = p["response"]
        if not text:
            empty_cnt += 1
            text = p["reasoning_tail"]
        boxed = _extract_last_boxed(text)
        gold_str = f"\\boxed{{{p['gold']}}}"
        ok = False
        try:
            g_parsed = parse(gold_str)
            if boxed:
                ok = bool(verify(g_parsed, parse(f"\\boxed{{{boxed}}}")))
            if not ok and text:
                ok = bool(verify(g_parsed, parse(text)))
            if not ok and boxed and boxed.strip() == p["gold"].strip():
                ok = True
        except Exception:
            ok = bool(boxed and boxed.strip() == p["gold"].strip())
        hits += int(ok)
        by_level[p["level"]].append(int(ok))
        by_subj[p["subject"]].append(int(ok))
        rows_out.append({
            "unique_id": p["unique_id"],
            "level": p["level"],
            "subject": p["subject"],
            "gold": p["gold"],
            "pred_boxed": boxed,
            "correct": ok,
            "finish_reason": p["finish_reason"],
        })

    n = len(preds)
    res = {
        "benchmark": "MATH-500",
        "dataset": "HuggingFaceH4/MATH-500",
        "n": n,
        "accuracy": round(100.0 * hits / max(1, n), 2),
        "hits": hits,
        "by_level": {f"L{k}": round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_level.items())},
        "by_subject": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_subj.items())},
        "empty_responses": empty_cnt,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "math500.json").write_text(json.dumps({"summary": res, "rows": rows_out}, indent=2))
    print(f"[math500] DONE: {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 3 & 4. Multiple-Choice Extractor (GPQA Diamond & MMLU-Pro)
# ---------------------------------------------------------------------------

def _extract_mc_letter(text: str, valid_letters: str) -> str:
    if not text:
        return ""
    valid = set(valid_letters)
    # 1. \boxed{X} or \boxed{\text{X}}
    b = _extract_last_boxed(text)
    if b:
        m = re.search(rf"\b([{valid_letters}])\b", b.upper())
        if m and m.group(1) in valid:
            return m.group(1)
    # 2. Explicit answer declarations near end
    patterns = [
        rf"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*\(?([{valid_letters}])\)?\b",
        rf"\*\*([{valid_letters}])\*\*",
        rf"^\s*\(?([{valid_letters}])\)?[\.\)]?\s*$",
    ]
    for pat in patterns:
        matches = list(re.finditer(pat, text, flags=re.IGNORECASE | re.MULTILINE))
        if matches:
            ch = matches[-1].group(1).upper()
            if ch in valid:
                return ch
    # 3. Last standalone option letter in final 120 chars
    tail = text[-120:]
    matches = list(re.finditer(rf"\b([{valid_letters}])\b", tail))
    if matches:
        return matches[-1].group(1).upper()
    return ""


def eval_gpqa_diamond(base_url: str, model: str, out_dir: Path, concurrency: int = 64) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    print(f"[gpqa] Loaded {len(ds)} questions from fingertap/GPQA-Diamond", flush=True)

    sys_prompt = (
        "You are an expert scientist. Think step by step and select the single best option (A, B, C, or D). "
        "Conclude with your final choice in the format \\boxed{X} where X is A, B, C, or D."
    )

    def _ask(row: dict[str, Any]) -> dict[str, Any]:
        resp = post_chat(
            base_url, model,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": row["question"]},
            ],
            max_tokens=8192, temperature=0.6, timeout=600.0,
            extra={"top_p": 0.95, "presence_penalty": 0.3, "seed": 42},
        )
        ans, reasoning, finish = extract_answer_and_reasoning(resp)
        return {
            "gold": str(row["answer"]).strip().upper(),
            "response": ans,
            "reasoning_tail": reasoning[-400:] if not ans else "",
            "finish_reason": finish,
        }

    t0 = time.time()
    preds = run_batched(list(ds), _ask, concurrency=concurrency, label="gpqa")

    hits, empty_cnt, unparsed = 0, 0, 0
    rows_out = []
    for i, p in enumerate(preds):
        text = p["response"]
        if not text:
            empty_cnt += 1
            text = p["reasoning_tail"]
        pred = _extract_mc_letter(text, "ABCD")
        if not pred:
            unparsed += 1
        ok = pred == p["gold"]
        hits += int(ok)
        rows_out.append({
            "idx": i,
            "gold": p["gold"],
            "pred": pred,
            "correct": ok,
            "finish_reason": p["finish_reason"],
        })

    n = len(preds)
    res = {
        "benchmark": "GPQA-Diamond",
        "dataset": "fingertap/GPQA-Diamond",
        "n": n,
        "accuracy": round(100.0 * hits / max(1, n), 2),
        "hits": hits,
        "empty_responses": empty_cnt,
        "unparsed": unparsed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "gpqa_diamond.json").write_text(json.dumps({"summary": res, "rows": rows_out}, indent=2))
    print(f"[gpqa] DONE: {json.dumps(res)}", flush=True)
    return res


def eval_gpqa_diag(base_url: str, model: str, out_dir: Path, concurrency: int = 64) -> dict[str, Any]:
    """Diagnose GPQA Diamond decoding: inspect #3/#4/#5 raw outputs + compare T=0.6/top_p=0.95,
    presence_penalty=0.5, and enable_thinking=False across all 198 questions."""
    from datasets import load_dataset

    ds = list(load_dataset("fingertap/GPQA-Diamond", split="test"))
    sys_prompt = (
        "You are an expert scientist. Think step by step and select the single best option (A, B, C, or D). "
        "Conclude with your final choice in the format \\boxed{X} where X is A, B, C, or D."
    )

    # 1. Inspect raw outputs of #3, #4, #5 at T=0.0 vs T=0.6 to see exact failure mode
    print("\n--- [gpqa_diag] RAW INSPECTION (#3, #4, #5) at T=0.0 vs T=0.6 ---", flush=True)
    for idx in (3, 4, 5):
        for temp in (0.0, 0.6):
            extra = {"top_p": 0.95} if temp > 0 else {}
            resp = post_chat(
                base_url, model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": ds[idx]["question"]}],
                max_tokens=4096, temperature=temp, timeout=300.0, extra=extra,
            )
            ans, reas, fin = extract_answer_and_reasoning(resp)
            toks = (resp.get("usage") or {}).get("completion_tokens", -1)
            print(
                f"  idx={idx} T={temp} gold={ds[idx]['answer']} fin={fin} toks={toks} "
                f"ans_len={len(ans)} reas_len={len(reas)}\n"
                f"    ans[:200]={ans[:200]!r}\n"
                f"    reas_head={reas[:220]!r}\n"
                f"    reas_tail={reas[-260:]!r}",
                flush=True,
            )

    configs = [
        ("think_t06_p095_16k", 0.6, 16384, {"top_p": 0.95}),
        ("think_t06_p095_pp05_16k", 0.6, 16384, {"top_p": 0.95, "presence_penalty": 0.5}),
        ("nothink_t06_p095_2k", 0.6, 2048, {"top_p": 0.95, "chat_template_kwargs": {"enable_thinking": False}}),
    ]
    all_summaries: dict[str, Any] = {}
    all_samples: dict[str, Any] = {}

    for cname, temp, max_toks, extra in configs:
        t0 = time.time()

        def _ask(row: dict[str, Any]) -> dict[str, Any]:
            resp = post_chat(
                base_url, model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": row["question"]}],
                max_tokens=max_toks, temperature=temp, timeout=600.0, extra=extra,
            )
            ans, reas, fin = extract_answer_and_reasoning(resp)
            toks = (resp.get("usage") or {}).get("completion_tokens", -1)
            return {
                "gold": str(row["answer"]).strip().upper(),
                "response": ans,
                "reasoning_tail": reas[-400:],
                "reasoning_len": len(reas),
                "completion_tokens": toks,
                "finish_reason": fin,
            }

        preds = run_batched(ds, _ask, concurrency=concurrency, label=f"gpqa_{cname}")
        hits, empty_cnt, unparsed, len_trunc = 0, 0, 0, 0
        stop_hits, stop_tot = 0, 0
        rows_out = []
        for i, p in enumerate(preds):
            text = p["response"]
            if not text:
                empty_cnt += 1
                text = p["reasoning_tail"]
            pred = _extract_mc_letter(text, "ABCD")
            if not pred:
                unparsed += 1
            if p["finish_reason"] == "length":
                len_trunc += 1
            ok = pred == p["gold"]
            hits += int(ok)
            if p["finish_reason"] == "stop":
                stop_tot += 1
                stop_hits += int(ok)
            rows_out.append({
                "idx": i,
                "gold": p["gold"],
                "pred": pred,
                "correct": ok,
                "finish_reason": p["finish_reason"],
                "completion_tokens": p["completion_tokens"],
                "response_tail": p["response"][-200:],
                "reasoning_tail": p["reasoning_tail"][-200:] if not p["response"] else "",
            })
        n = len(preds)
        s = {
            "config": cname,
            "n": n,
            "accuracy": round(100.0 * hits / max(1, n), 2),
            "hits": hits,
            "stopped_accuracy": round(100.0 * stop_hits / max(1, stop_tot), 2),
            "stopped_count": stop_tot,
            "length_truncated": len_trunc,
            "empty_responses": empty_cnt,
            "unparsed": unparsed,
            "avg_completion_tokens": round(sum(p["completion_tokens"] for p in preds) / max(1, n), 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        all_summaries[cname] = s
        all_samples[cname] = rows_out
        print(f"[gpqa_diag] {cname}: {json.dumps(s)}", flush=True)

    out_obj = {"summary": {"benchmark": "GPQA-Diamond-Diag", "configs": all_summaries}, "rows_by_config": all_samples}
    (out_dir / "gpqa_diag.json").write_text(json.dumps(out_obj, indent=2))
    return out_obj["summary"]


def eval_mmlu_pro(
    base_url: str,
    model: str,
    out_dir: Path,
    n_samples: int = 1000,
    seed: int = 42,
    concurrency: int = 64,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds:
        by_cat[str(row["category"])].append(row)

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    if n_samples <= 0 or n_samples >= len(ds):
        sampled = list(ds)
    else:
        total_ds = len(ds)
        for cat in sorted(by_cat.keys()):
            pool = list(by_cat[cat])
            rng.shuffle(pool)
            k = max(1, round(n_samples * len(pool) / total_ds))
            sampled.extend(pool[:k])
        # Adjust exact count to n_samples
        if len(sampled) > n_samples:
            rng.shuffle(sampled)
            sampled = sampled[:n_samples]
    print(f"[mmlu_pro] Sampled {len(sampled)} stratified questions across {len(by_cat)} categories", flush=True)

    letters = "ABCDEFGHIJ"
    sys_prompt = (
        "Answer the multiple-choice question carefully step by step. "
        "Conclude with your final option letter inside \\boxed{X}."
    )

    def _ask(row: dict[str, Any]) -> dict[str, Any]:
        opts = row["options"]
        opt_lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(opts) if i < len(letters))
        prompt = f"Question:\n{row['question']}\n\nOptions:\n{opt_lines}\n\nProvide your final answer letter in \\boxed{{X}}."
        resp = post_chat(
            base_url, model,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=4096, temperature=0.6,
            extra={"top_p": 0.95, "presence_penalty": 0.2, "seed": 42},
        )
        ans, reasoning, finish = extract_answer_and_reasoning(resp)
        return {
            "question_id": row.get("question_id"),
            "category": str(row["category"]),
            "gold": str(row["answer"]).strip().upper(),
            "n_opts": len(opts),
            "response": ans,
            "reasoning_tail": reasoning[-400:] if not ans else "",
            "finish_reason": finish,
        }

    t0 = time.time()
    preds = run_batched(sampled, _ask, concurrency=concurrency, label="mmlu_pro")

    hits, empty_cnt, unparsed = 0, 0, 0
    cat_hits: dict[str, list[int]] = defaultdict(list)
    rows_out = []
    for p in preds:
        text = p["response"]
        if not text:
            empty_cnt += 1
            text = p["reasoning_tail"]
        valid = letters[: max(4, min(10, p["n_opts"]))]
        pred = _extract_mc_letter(text, valid)
        if not pred:
            unparsed += 1
        ok = pred == p["gold"]
        hits += int(ok)
        cat_hits[p["category"]].append(int(ok))
        rows_out.append({
            "question_id": p["question_id"],
            "category": p["category"],
            "gold": p["gold"],
            "pred": pred,
            "correct": ok,
            "finish_reason": p["finish_reason"],
        })

    n = len(preds)
    res = {
        "benchmark": "MMLU-Pro",
        "dataset": "TIGER-Lab/MMLU-Pro",
        "n": n,
        "stratified_seed": seed,
        "accuracy": round(100.0 * hits / max(1, n), 2),
        "hits": hits,
        "by_category": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(cat_hits.items())},
        "empty_responses": empty_cnt,
        "unparsed": unparsed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "mmlu_pro.json").write_text(json.dumps({"summary": res, "rows": rows_out}, indent=2))
    print(f"[mmlu_pro] DONE: {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 5. HumanEval (openai/openai_humaneval — 164 coding problems, Pass@1)
# ---------------------------------------------------------------------------

def _extract_python_code(text: str, entry_point: str, prompt: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        # Prefer block defining entry_point
        for b in reversed(blocks):
            if f"def {entry_point}" in b:
                return b
        code = blocks[-1]
    else:
        code = text
    # If model returned only function body (indented), prepend prompt
    if f"def {entry_point}" not in code:
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t", "import ", "from ")):
            code = "\n".join("    " + ln for ln in lines)
        return prompt + "\n" + code
    # Ensure any imports/helpers from prompt above def entry_point are available
    head = prompt.split(f"def {entry_point}")[0]
    return head + "\n" + code


def _run_humaneval_test(code: str, test_code: str, entry_point: str, timeout: float = 5.0) -> tuple[bool, str]:
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode == 0:
            return True, "ok"
        return False, (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-240:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:200]
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def eval_humaneval(base_url: str, model: str, out_dir: Path, concurrency: int = 64) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    print(f"[humaneval] Loaded {len(ds)} problems from openai/openai_humaneval", flush=True)

    sys_prompt = (
        "You are an expert Python programmer. Complete the given Python function accurately. "
        "Return the complete Python implementation inside a single ```python ... ``` code block."
    )

    def _ask(row: dict[str, Any]) -> dict[str, Any]:
        resp = post_chat(
            base_url, model,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{row['prompt']}\n```"},
            ],
            max_tokens=4096, temperature=0.0,
        )
        ans, _, finish = extract_answer_and_reasoning(resp)
        code = _extract_python_code(ans, row["entry_point"], row["prompt"])
        ok, err = _run_humaneval_test(code, row["test"], row["entry_point"])
        return {
            "task_id": row["task_id"],
            "entry_point": row["entry_point"],
            "passed": ok,
            "error": "" if ok else err,
            "finish_reason": finish,
        }

    t0 = time.time()
    rows = run_batched(list(ds), _ask, concurrency=min(concurrency, 32), label="humaneval")
    hits = sum(1 for r in rows if r["passed"])
    n = len(rows)
    res = {
        "benchmark": "HumanEval",
        "dataset": "openai/openai_humaneval",
        "n": n,
        "pass_at_1": round(100.0 * hits / max(1, n), 2),
        "hits": hits,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "humaneval.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=2))
    print(f"[humaneval] DONE: {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 6. RULER-4-Task Long-Context Stress Test (64k / 256k / 512k / 980k)
# ---------------------------------------------------------------------------

_FILLER_PARAGRAPHS = [
    "Operational telemetry archive: distributed storage nodes completed scheduled compaction cycles across regional racks with nominal checksum verification and steady I/O throughput across all shards.",
    "Quarterly infrastructure bulletin: fiber backbone maintenance finished ahead of schedule; optical transceivers reported clean signal-to-noise margins and negligible packet retransmission rates.",
    "Engineering changelog digest: build pipelines updated compiler flags, dependency lockfiles, and static analysis rules without introducing regressions in nightly integration suites.",
    "Environmental sensor ledger: meteorological stations recorded barometric stability, moderate wind shear across coastal ridges, and seasonal humidity curves within historical percentiles.",
    "Logistics dispatch summary: freight corridors maintained predictable turnaround windows across intermodal terminals while automated yard scanners logged container manifests accurately.",
    "Acoustic lab memo: anechoic chamber calibration verified flat frequency response across reference microphones prior to scheduled transducer endurance runs.",
]


def _build_haystack_segments(target_tokens: int, n_slots: int, seed: int) -> list[str]:
    """Generate ~target_tokens of varied filler text split into n_slots segments (~4.1 chars/token)."""
    rng = random.Random(seed)
    approx_chars = int(target_tokens * 3.85)  # conservative so prompt stays <= target_tokens
    seg_chars = max(200, approx_chars // n_slots)
    segs = []
    for s_idx in range(n_slots):
        buf = []
        cur = 0
        line_no = s_idx * 10000
        while cur < seg_chars:
            p = _FILLER_PARAGRAPHS[rng.randrange(len(_FILLER_PARAGRAPHS))]
            line = f"[LOG-{line_no:07d}] {p}\n"
            buf.append(line)
            cur += len(line)
            line_no += 1
        segs.append("".join(buf))
    return segs


def eval_ruler_1m(
    base_url: str,
    model: str,
    out_dir: Path,
    lengths: list[int] | None = None,
    samples_per_cell: int = 3,
) -> dict[str, Any]:
    if lengths is None:
        lengths = [65536, 262144, 524288, 960000]

    t0 = time.time()
    all_rows = []
    matrix: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for length in lengths:
        for s_idx in range(samples_per_cell):
            seed = length * 31 + s_idx * 997

            # --- Task A: Multi-Key NIAH (4 keys scattered, retrieve 1 target) ---
            rng = random.Random(seed + 1)
            segs = _build_haystack_segments(length, 5, seed + 1)
            keys = [f"Project-{name}-{s_idx}" for name in ("Aether", "Borealis", "Calypso", "Draco")]
            codes = [f"MK-{length//1024}K-{rng.randint(100000, 999999)}" for _ in range(4)]
            target_i = rng.randrange(4)
            doc = segs[0]
            for i in range(4):
                doc += f"\n>>> REGISTRY ENTRY: The exact verification token for {keys[i]} is {codes[i]}. <<<\n" + segs[i + 1]
            resp = post_chat(
                base_url, model,
                [{"role": "user", "content": f"Read the archive carefully.\n\n{doc}\n\nWhat is the exact verification token for {keys[target_i]}? Reply with only the token."}],
                max_tokens=256, temperature=0.0, timeout=600.0,
            )
            ans, _, _ = extract_answer_and_reasoning(resp)
            ok = codes[target_i] in ans
            matrix[str(length)]["mk_niah"].append(int(ok))
            all_rows.append({"len": length, "task": "mk_niah", "sample": s_idx, "expected": codes[target_i], "pred": ans[:120], "pass": ok})
            print(f"[ruler] L={length:,} mk_niah #{s_idx}: {'PASS' if ok else 'FAIL'} | {ans[:80]!r}", flush=True)

            # --- Task B: Multi-Value NIAH (3 distinct values for SAME key scattered) ---
            rng = random.Random(seed + 2)
            segs = _build_haystack_segments(length, 4, seed + 2)
            key_name = f"Cluster-Orion-{s_idx}"
            vals = [f"MV-{rng.randint(10000, 99999)}" for _ in range(3)]
            doc = (
                segs[0]
                + f"\n>>> TELEMETRY NOTE 1: {key_name} holds shard key {vals[0]}. <<<\n"
                + segs[1]
                + f"\n>>> TELEMETRY NOTE 2: {key_name} also holds shard key {vals[1]}. <<<\n"
                + segs[2]
                + f"\n>>> TELEMETRY NOTE 3: {key_name} additionally holds shard key {vals[2]}. <<<\n"
                + segs[3]
            )
            resp = post_chat(
                base_url, model,
                [{"role": "user", "content": f"Read the archive carefully.\n\n{doc}\n\nList ALL 3 shard keys held by {key_name}, separated by commas."}],
                max_tokens=256, temperature=0.0, timeout=600.0,
            )
            ans, _, _ = extract_answer_and_reasoning(resp)
            ok = all(v in ans for v in vals)
            matrix[str(length)]["mv_niah"].append(int(ok))
            all_rows.append({"len": length, "task": "mv_niah", "sample": s_idx, "expected": vals, "pred": ans[:160], "pass": ok})
            print(f"[ruler] L={length:,} mv_niah #{s_idx}: {'PASS' if ok else 'FAIL'} | {ans[:80]!r}", flush=True)

            # --- Task C: Variable Tracking (4-hop chain scattered across full context) ---
            rng = random.Random(seed + 3)
            segs = _build_haystack_segments(length, 5, seed + 3)
            vnames = [f"VAR_{c}_{s_idx}" for c in ("ALPHA", "BETA", "GAMMA", "DELTA")]
            val_num = str(rng.randint(10000, 99999))
            distractor_num = str(rng.randint(10000, 99999))
            while distractor_num == val_num:
                distractor_num = str(rng.randint(10000, 99999))
            doc = (
                segs[0]
                + f"\n>>> ASSIGN: {vnames[0]} = {val_num} (unrelated VAR_NOISE = {distractor_num}) <<<\n"
                + segs[1]
                + f"\n>>> ASSIGN: {vnames[1]} = {vnames[0]} <<<\n"
                + segs[2]
                + f"\n>>> ASSIGN: {vnames[2]} = {vnames[1]} <<<\n"
                + segs[3]
                + f"\n>>> ASSIGN: {vnames[3]} = {vnames[2]} <<<\n"
                + segs[4]
            )
            resp = post_chat(
                base_url, model,
                [{"role": "user", "content": f"Read the archive and trace the variable assignments.\n\n{doc}\n\nWhat numeric value does {vnames[3]} hold at the end? Reply with only the number."}],
                max_tokens=256, temperature=0.0, timeout=600.0,
            )
            ans, _, _ = extract_answer_and_reasoning(resp)
            ok = (val_num in ans) and (distractor_num not in ans)
            matrix[str(length)]["var_tracking"].append(int(ok))
            all_rows.append({"len": length, "task": "var_tracking", "sample": s_idx, "expected": val_num, "pred": ans[:120], "pass": ok})
            print(f"[ruler] L={length:,} var_tracking #{s_idx}: {'PASS' if ok else 'FAIL'} | {ans[:80]!r}", flush=True)

            # --- Task D: Multi-Turn Long-Ctx Requirement Switch (Entity A -> Entity B as JSON) ---
            rng = random.Random(seed + 4)
            segs = _build_haystack_segments(length, 3, seed + 4)
            code_a = f"SA-{rng.randint(10000, 99999)}"
            code_b = f"SB-{rng.randint(10000, 99999)}"
            doc = (
                segs[0]
                + f"\n>>> ARCHIVE RECORD A: Station-Nordic-{s_idx} uses emergency beacon {code_a}. <<<\n"
                + segs[1]
                + f"\n>>> ARCHIVE RECORD B: Station-Polaris-{s_idx} uses emergency beacon {code_b}. <<<\n"
                + segs[2]
            )
            msgs = [
                {"role": "user", "content": f"Here is the full archive:\n\n{doc}\n\nWhat is the emergency beacon for Station-Nordic-{s_idx}?"},
                {"role": "assistant", "content": f"The emergency beacon for Station-Nordic-{s_idx} is {code_a}."},
                {"role": "user", "content": f"Actually ignore Station-Nordic-{s_idx}. Now give me ONLY Station-Polaris-{s_idx}'s emergency beacon as a valid JSON object with keys \"station\" and \"beacon\"."},
            ]
            resp = post_chat(base_url, model, msgs, max_tokens=256, temperature=0.0, timeout=600.0)
            ans, _, _ = extract_answer_and_reasoning(resp)
            ok = False
            try:
                m = re.search(r"\{.*?\}", ans, flags=re.S)
                if m:
                    obj = json.loads(m.group(0))
                    ok = (
                        code_b in str(obj.get("beacon", ""))
                        and f"polaris-{s_idx}" in str(obj.get("station", "")).lower()
                        and code_a not in ans
                    )
            except Exception:
                ok = False
            matrix[str(length)]["mt_switch"].append(int(ok))
            all_rows.append({"len": length, "task": "mt_switch", "sample": s_idx, "expected": code_b, "pred": ans[:160], "pass": ok})
            print(f"[ruler] L={length:,} mt_switch #{s_idx}: {'PASS' if ok else 'FAIL'} | {ans[:80]!r}", flush=True)

    summary_by_len = {}
    task_totals: dict[str, list[int]] = defaultdict(list)
    grand_hits, grand_tot = 0, 0
    for L_str, tasks in matrix.items():
        l_hits = sum(sum(v) for v in tasks.values())
        l_tot = sum(len(v) for v in tasks.values())
        grand_hits += l_hits
        grand_tot += l_tot
        summary_by_len[L_str] = {
            **{t: round(100.0 * sum(v) / len(v), 1) for t, v in sorted(tasks.items())},
            "mean": round(100.0 * l_hits / max(1, l_tot), 1),
        }
        for t, v in tasks.items():
            task_totals[t].extend(v)

    res = {
        "benchmark": "RULER-4Task-1M",
        "lengths": lengths,
        "samples_per_cell": samples_per_cell,
        "overall_accuracy": round(100.0 * grand_hits / max(1, grand_tot), 2),
        "hits": grand_hits,
        "total": grand_tot,
        "by_task": {t: round(100.0 * sum(v) / len(v), 2) for t, v in sorted(task_totals.items())},
        "by_length": summary_by_len,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "ruler_1m.json").write_text(json.dumps({"summary": res, "rows": all_rows}, indent=2))
    print(f"[ruler_1m] DONE: {json.dumps(res)}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 7. Fast vLLM RLVR Frontier Mining (pass@8 filtering for high-variance GRPO)
# ---------------------------------------------------------------------------

def _reconstruct_raw_completion(choice: dict[str, Any]) -> str:
    """Reconstruct raw text with <think>...</think> and <tool_call>...</tool_call> for rlvr_4pillar_env."""
    msg = choice.get("message") or {}
    reas = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    content = (msg.get("content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    parts = []
    if reas:
        if "</think>" in content or content.startswith("<think>"):
            parts.append(content)
        else:
            # If finish_reason == length and no content/tool_calls, mark unclosed <think>
            if choice.get("finish_reason") == "length" and not content and not tool_calls:
                return f"<think>\n{reas}"
            parts.append(f"<think>\n{reas}\n</think>")
            if content:
                parts.append(content)
    elif content:
        parts.append(content)
    for tc in tool_calls:
        fn = (tc or {}).get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            args = {"_raw": str(raw_args)}
        parts.append(f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>")
    return "\n".join(p for p in parts if p).strip()


def mine_rlvr_frontier(
    base_url: str,
    model: str,
    out_dir: Path,
    train_jsonl: str = "/vol/data/rlvr_halo/rlvr_train.jsonl",
    frontier_out: str = "/vol/data/rlvr_halo/rlvr_gold_frontier.jsonl",
    per_pillar: int = 120,
    group_n: int = 8,
    concurrency: int = 32,
) -> dict[str, Any]:
    """Run n=8 vLLM rollouts on train prompts and keep ONLY high-variance frontier prompts for Halo GRPO!"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rlvr_4pillar_env import score_rlvr_completion

    t0 = time.time()
    all_rows = [json.loads(ln) for ln in Path(train_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_pillar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_pillar[str(r.get("pillar") or "zorai_mt")].append(r)

    rng = random.Random(2026)
    selected: list[dict[str, Any]] = []
    for p in ("math", "stem_mc", "ifeval", "tool_mt", "zorai_mt"):
        pool = list(by_pillar[p])
        rng.shuffle(pool)
        selected.extend(pool[:per_pillar])
    print(f"[mine_rlvr] Mining {len(selected)} prompts (n={group_n}) across { {k: min(len(v), per_pillar) for k, v in by_pillar.items()} }", flush=True)

    max_tok_by_pillar = {"math": 1536, "stem_mc": 1536, "ifeval": 768, "tool_mt": 768, "zorai_mt": 768}

    def _mine_one(pm: dict[str, Any]) -> dict[str, Any]:
        pillar = str(pm.get("pillar") or "zorai_mt")
        msgs = [dict(m) for m in pm["messages"]]
        if pillar == "math" and msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = "Solve the math problem concisely (brief reasoning) and put your final answer inside \\boxed{}."
        elif pillar == "stem_mc" and msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = "You are an expert scientist. Reason concisely and conclude with ONLY the single option letter inside \\boxed{X}."
        extra: dict[str, Any] = {"n": group_n, "top_p": 0.95, "presence_penalty": 0.2}
        if pm.get("tools"):
            extra["tools"] = pm["tools"]
        resp = post_chat(
            base_url, model, msgs,
            max_tokens=max_tok_by_pillar.get(pillar, 768),
            temperature=0.85,
            timeout=300.0,
            extra=extra,
        )
        rewards, oks, unclosed, pass_chars = [], [], 0, []
        for ch in resp.get("choices") or []:
            txt = _reconstruct_raw_completion(ch)
            r, info = score_rlvr_completion(txt, pm)
            ok = bool(info.get("ok")) or (pillar == "zorai_mt" and r >= 0.70)
            rewards.append(r)
            oks.append(int(ok))
            if info.get("reason") in ("unclosed_think", "empty_answer"):
                unclosed += 1
            if ok:
                pass_chars.append(len(txt))
        mean_r = sum(rewards) / max(1, len(rewards))
        var_r = sum((x - mean_r) ** 2 for x in rewards) / max(1, len(rewards))
        std_r = var_r ** 0.5
        pass_rate = sum(oks) / max(1, len(oks))
        return {
            "pm": pm,
            "pillar": pillar,
            "pass_rate": round(pass_rate, 3),
            "mean_rew": round(mean_r, 4),
            "std_rew": round(std_r, 4),
            "unclosed": unclosed,
            "pass_max_chars": max(pass_chars) if pass_chars else 0,
        }

    mined = run_batched(selected, _mine_one, concurrency=concurrency, label="mine_rlvr")

    frontier = []
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "kept": 0, "all_pass": 0, "all_fail": 0, "unclosed_all": 0})
    for m in mined:
        p = m["pillar"]
        stats[p]["total"] += 1
        if m["pass_rate"] >= 1.0:
            stats[p]["all_pass"] += 1
        elif m["pass_rate"] <= 0.0:
            stats[p]["all_fail"] += 1
        if m["unclosed"] >= group_n:
            stats[p]["unclosed_all"] += 1
        # Keep prompts with genuine reward variance (std >= 0.12) and at least 1 passing or informative contrast
        if m["std_rew"] >= 0.12 and m["unclosed"] < group_n:
            row = dict(m["pm"])
            row["sft2_pass_rate"] = m["pass_rate"]
            row["sft2_std_rew"] = m["std_rew"]
            row["sft2_pass_max_chars"] = m["pass_max_chars"]
            frontier.append(row)
            stats[p]["kept"] += 1

    # Sort by highest variance first within each pillar
    frontier.sort(key=lambda x: (-x["sft2_std_rew"], abs(x["sft2_pass_rate"] - 0.5)))
    Path(frontier_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(frontier_out).open("w", encoding="utf-8") as f:
        for row in frontier:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    res = {
        "benchmark": "mine_rlvr_frontier",
        "mined_total": len(mined),
        "frontier_kept": len(frontier),
        "frontier_path": frontier_out,
        "by_pillar": dict(stats),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "mine_rlvr.json").write_text(json.dumps({"summary": res}, indent=2))
    print(f"[mine_rlvr] DONE: {json.dumps(res, indent=2)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="ifeval,humaneval,gpqa,math500,mmlu_pro,ruler_1m")
    ap.add_argument("--mmlu-samples", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--ruler-lengths", default="65536,262144,524288,960000")
    ap.add_argument("--ruler-samples", type=int, default=3)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    summary: dict[str, Any] = {}
    file_map = {
        "ifeval": "ifeval.json",
        "humaneval": "humaneval.json",
        "gpqa": "gpqa_diamond.json",
        "gpqa_diag": "gpqa_diag.json",
        "math500": "math500.json",
        "mmlu_pro": "mmlu_pro.json",
        "ruler_1m": "ruler_1m.json",
        "mine_rlvr": "mine_rlvr.json",
    }

    for t in tasks:
        fp = out_dir / file_map[t]
        if args.skip_existing and fp.exists():
            print(f"[skip] {t} already exists at {fp}", flush=True)
            summary[t] = json.loads(fp.read_text())["summary"]
            continue
        if t == "ifeval":
            summary[t] = eval_ifeval(args.base_url, args.model, out_dir, concurrency=args.concurrency)
        elif t == "humaneval":
            summary[t] = eval_humaneval(args.base_url, args.model, out_dir, concurrency=args.concurrency)
        elif t == "gpqa":
            summary[t] = eval_gpqa_diamond(args.base_url, args.model, out_dir, concurrency=args.concurrency)
        elif t == "gpqa_diag":
            summary[t] = eval_gpqa_diag(args.base_url, args.model, out_dir, concurrency=args.concurrency)
        elif t == "math500":
            summary[t] = eval_math500(args.base_url, args.model, out_dir, concurrency=args.concurrency)
        elif t == "mmlu_pro":
            summary[t] = eval_mmlu_pro(args.base_url, args.model, out_dir, n_samples=args.mmlu_samples, concurrency=args.concurrency)
        elif t == "ruler_1m":
            lens = [int(x) for x in args.ruler_lengths.split(",") if x.strip()]
            summary[t] = eval_ruler_1m(args.base_url, args.model, out_dir, lengths=lens, samples_per_cell=args.ruler_samples)
        elif t == "mine_rlvr":
            summary[t] = mine_rlvr_frontier(args.base_url, args.model, out_dir, concurrency=min(32, args.concurrency))
        else:
            raise ValueError(f"Unknown task: {t}")

    (out_dir / "public_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== PUBLIC BENCHMARKS SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
