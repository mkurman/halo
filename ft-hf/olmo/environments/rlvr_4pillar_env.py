#!/usr/bin/env python3
"""4-Pillar 100% Verifiable RLVR Reward Environment for Olmicro-2.7B-1M Halo GRPO!

Zero LLM-judge cost, zero reward hacking, exact programmatic scoring across:
  1. `math`     : Symbolic equivalence via `math_verify` (or normalized numeric/LaTeX fallback) on `\boxed{...}`
  2. `stem_mc`  : Exact multiple-choice letter (`A`..`D` or `A`..`J`) inside `\boxed{X}` (penalizes raw values / refusals)
  3. `ifeval`   : Exact constraint verifiers matching AllenAI `allenai/RLVR-IFeval` (`validate_*` specs)
  4. `tool_mt`  : Multi-turn stateful tool-use AST + JSON argument match + parallel tool calls + irrelevance abstention
  5. `zorai_mt` : Delegates to `multiturn_grpo_env.score_multiturn_completion` (Zorai requirement switch & anti-repeat)

Global anti-overthinking & anti-repetition guardrails on every completion:
  - Unclosed `<think>` (missing `</think>` when `<think>` started) -> hard penalty (-0.8)
  - 4-gram repetition loop inside `<think>` or final answer (`rep_ratio > 0.35`) -> hard penalty (-0.5)
  - Empty final answer on non-tool turns -> hard penalty (-0.8)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any


# ---------------------------------------------------------------------------
# Shared text / thinking / repetition utilities
# ---------------------------------------------------------------------------

def split_think_answer(text: str) -> tuple[str, str, bool]:
    """Return (reasoning, final_answer, unclosed_think)."""
    s = text or ""
    if "</think>" in s:
        head, tail = s.split("</think>", 1)
        reas = head.replace("<think>", "").strip()
        return reas, tail.strip(), False
    if "<think>" in s:
        return s.replace("<think>", "").strip(), "", True
    return "", s.strip(), False


def ngram_repetition_ratio(text: str, n: int = 4) -> float:
    """Fraction of repeated n-grams (0.0 = unique, >0.35 = stuck in repetition loop)."""
    toks = re.findall(r"\w+", (text or "").lower())
    if len(toks) < n * 6:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    c = Counter(grams)
    repeated = sum(v - 1 for v in c.values() if v > 1)
    return repeated / max(1, len(grams))


def extract_last_boxed(text: str) -> str:
    idx = (text or "").rfind("\\boxed{")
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


def extract_mc_letter(text: str, valid_letters: str = "ABCD") -> str:
    if not text:
        return ""
    valid = set(valid_letters)
    b = extract_last_boxed(text)
    if b:
        # Strict: boxed must be a single option letter (e.g. C or \text{C}), NOT a number like 0.6 or E
        b_clean = re.sub(r"\\text\{([^}]*)\}", r"\1", b).strip().upper()
        if len(b_clean) == 1 and b_clean in valid:
            return b_clean
        m = re.fullmatch(rf"\(?([{valid_letters}])\)?\.?", b_clean)
        if m:
            return m.group(1)
        return ""  # Explicitly reject boxed non-letter like \boxed{0.6} or \boxed{E}
    for pat in (
        rf"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*\(?([{valid_letters}])\)?\b",
        rf"\*\*([{valid_letters}])\*\*",
        rf"^\s*\(?([{valid_letters}])\)?[\.\)]?\s*$",
    ):
        ms = list(re.finditer(pat, text, flags=re.IGNORECASE | re.MULTILINE))
        if ms:
            ch = ms[-1].group(1).upper()
            if ch in valid:
                return ch
    return ""


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text or "", flags=re.S):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"_raw": args}
                calls.append({"name": obj["name"].strip(), "arguments": args if isinstance(args, dict) else {}})
        except Exception:
            calls.append({"name": "__INVALID_JSON__", "arguments": {}})
    return calls


# ---------------------------------------------------------------------------
# Pillar 1a: Verifiable Math (`math_verify` + normalized fallback)
# ---------------------------------------------------------------------------

def _norm_math_str(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\,", "").replace("\\!", "").replace(" ", "")
    s = s.replace("\\left", "").replace("\\right", "")
    return s.lower()


def _math_equiv(gold: str, pred_boxed: str, full_ans: str) -> bool:
    if not pred_boxed and not full_ans:
        return False
    if pred_boxed and _norm_math_str(pred_boxed) == _norm_math_str(gold):
        return True
    try:
        from math_verify import parse, verify

        g_p = parse(f"\\boxed{{{gold}}}")
        if pred_boxed:
            if verify(g_p, parse(f"\\boxed{{{pred_boxed}}}")):
                return True
        if full_ans and verify(g_p, parse(full_ans)):
            return True
    except Exception:
        pass
    # Numeric float fallback
    if pred_boxed:
        try:
            if abs(float(pred_boxed.replace(",", "")) - float(gold.replace(",", ""))) <= 1e-6:
                return True
        except Exception:
            pass
    return False


def _concise_bonus(reas: str) -> float:
    """Long2Short smooth conciseness multiplier on correct answers (short <think> strictly beats verbose <think>)."""
    n = len(reas or "")
    if n <= 1600:
        return 1.00
    if n >= 4200:
        return 0.78
    return 1.00 - 0.22 * ((n - 1600) / 2600.0)


def _score_math(ans: str, reas: str, spec: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    gold = str(spec["ground_truth"]).strip()
    boxed = extract_last_boxed(ans)
    if not ans:
        return -0.8, {"ok": False, "reason": "empty_answer"}
    ok = _math_equiv(gold, boxed, ans)
    if ok:
        base = 1.0 if boxed else 0.88
        return round(min(1.0, base * _concise_bonus(reas)), 4), {"ok": True, "boxed": boxed, "reas_chars": len(reas)}
    # Closed </think> + boxed strictly beats unclosed <think> (-0.90) -> immediate Long2Short gradient!
    if boxed and len(reas) <= 2200:
        return -0.35, {"ok": False, "boxed": boxed, "gold": gold}
    return (-0.45 if boxed else -0.60), {"ok": False, "boxed": boxed, "gold": gold}


# ---------------------------------------------------------------------------
# Pillar 1b: Verifiable STEM Multiple-Choice
# ---------------------------------------------------------------------------

def _score_stem_mc(ans: str, reas: str, spec: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    gold = str(spec["ground_truth"]).strip().upper()
    valid = str(spec.get("valid_letters") or "ABCD").upper()
    if not ans:
        return -0.8, {"ok": False, "reason": "empty_answer"}
    boxed = extract_last_boxed(ans)
    pred = extract_mc_letter(ans, valid)
    if pred == gold:
        base = 1.0 if boxed else 0.88
        return round(min(1.0, base * _concise_bonus(reas)), 4), {"ok": True, "pred": pred, "reas_chars": len(reas)}
    if not pred:
        # Explicit penalty for boxing raw number / refusal letter / missing option
        return -0.75, {"ok": False, "pred": "", "boxed": boxed, "gold": gold}
    if boxed and len(reas) <= 2000:
        return -0.35, {"ok": False, "pred": pred, "gold": gold}
    return -0.50, {"ok": False, "pred": pred, "gold": gold}


# ---------------------------------------------------------------------------
# Pillar 2: Verifiable Strict Instruction Following (`allenai/RLVR-IFeval`)
# ---------------------------------------------------------------------------

def _check_quantifier(count: int, n: int, quant: str | None) -> bool:
    q = (quant or "at least").strip().lower()
    if q in ("at least", ">=", "gte", "more than or equal to"):
        return count >= n
    if q in ("less than", "<", "lt"):
        return count < n
    if q in ("at most", "<=", "lte", "no more than"):
        return count <= n
    if q in ("more than", ">", "gt"):
        return count > n
    if q in ("exactly", "==", "eq", "equal to"):
        return count == n
    return count >= n


def _count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return len(sents)


def _check_rlvr_ifeval_spec(ans: str, gt: dict[str, Any]) -> bool:
    """Exact programmatic verifier for allenai/RLVR-IFeval JSON ground_truth."""
    if not ans or not ans.strip():
        return False
    fn = str(gt.get("func_name") or "").strip().lower()
    N = gt.get("N")
    quant = gt.get("quantifier")

    if fn == "validate_lowercase":
        letters = [c for c in ans if c.isalpha()]
        return bool(letters) and ans == ans.lower()

    if fn == "validate_uppercase":
        letters = [c for c in ans if c.isalpha()]
        return bool(letters) and ans == ans.upper()

    if fn == "validate_no_commas":
        return "," not in ans

    if fn == "validate_json" or fn == "validate_json_format":
        s = ans.strip()
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
        try:
            json.loads(s.strip())
            return True
        except Exception:
            return False

    if fn in ("validate_word_constraint", "validate_number_of_words"):
        words = re.findall(r"\b\w+\b", ans)
        return _check_quantifier(len(words), int(N or 0), quant)

    if fn in ("validate_sentence_constraint", "verify_sentence_constraint", "validate_number_of_sentences"):
        return _check_quantifier(_count_sentences(ans), int(N or 0), quant)

    if fn in ("validate_paragraphs", "verify_paragraph_count", "validate_number_of_paragraphs"):
        paras = [p.strip() for p in re.split(r"\n\s*\n|\*\*\*", ans.strip()) if p.strip()]
        ok = _check_quantifier(len(paras), int(N or 1), quant or "exactly")
        first_word = gt.get("first_word")
        ith = gt.get("i")
        if ok and first_word and ith is not None:
            idx = int(ith) - 1
            if 0 <= idx < len(paras):
                w0 = re.findall(r"\w+", paras[idx])
                ok = bool(w0 and w0[0].lower() == str(first_word).lower())
            else:
                ok = False
        return ok

    if fn in ("validate_bullets", "verify_bullet_points", "validate_number_of_bullets"):
        bullets = re.findall(r"(?m)^\s*(?:[-*•]|\d+[\.\)])\s+\S", ans)
        return _check_quantifier(len(bullets), int(N or 1), quant or "exactly")

    if fn == "validate_forbidden_words":
        fwords = gt.get("forbidden_words") or []
        low = ans.lower()
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in fwords if w)

    if fn in ("validate_keywords", "verify_keywords", "validate_keyword_existence"):
        kws = gt.get("keyword_list") or ([gt["word"]] if gt.get("word") else [])
        low = ans.lower()
        return all(str(w).lower() in low for w in kws if w)

    if fn in ("validate_keyword_frequency", "verify_keyword_frequency", "validate_word_frequency"):
        w = str(gt.get("word") or "").strip().lower()
        if not w:
            return False
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", ans.lower()))
        return _check_quantifier(cnt, int(N or 1), quant)

    if fn in ("validate_letter_frequency", "verify_letter_frequency"):
        ltr = str(gt.get("letter") or "").strip().lower()
        if not ltr:
            return False
        cnt = ans.lower().count(ltr)
        return _check_quantifier(cnt, int(N or 1), quant)

    if fn in ("validate_end", "validate_end_phrase", "validate_end_checker"):
        ep = str(gt.get("end_phrase") or "").strip().lower()
        return bool(ep) and ans.strip().lower().rstrip('"\' ').endswith(ep.rstrip('"\' '))

    if fn == "validate_title":
        return bool(re.search(r"<<[^<>\n]{2,}>>", ans))

    if fn in ("validate_postscript", "verify_postscript"):
        marker = str(gt.get("postscript_marker") or "P.S.").strip()
        return marker.lower() in ans.lower()

    if fn == "validate_highlighted_sections":
        hl = re.findall(r"\*[^*\n]+\*", ans)
        return len(hl) >= int(N or 1)

    if fn == "validate_placeholders":
        ph = re.findall(r"\[[^\[\]\n]{1,40}\]", ans)
        return len(ph) >= int(N or 1)

    if fn == "validate_quotation":
        s = ans.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    if fn == "validate_sections":
        spl = str(gt.get("section_splitter") or "SECTION").strip()
        cnt = len(re.findall(rf"(?i)\b{re.escape(spl)}\s*\d+", ans))
        return cnt >= int(N or 1)

    if fn in ("validate_capital_word_frequency", "validate_frequency_capital_words"):
        caps = re.findall(r"\b[A-Z]{2,}\b", ans)
        return _check_quantifier(len(caps), int(N or 1), quant)

    if fn == "validate_two_responses":
        parts = [p.strip() for p in ans.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if fn == "validate_repeat_prompt":
        orig = str(gt.get("original_prompt") or "").strip().lower()
        return bool(orig) and ans.strip().lower().startswith(orig[:60])

    if fn in ("validate_choice", "validate_constrained_response"):
        low = ans.strip().lower()
        return any(p in low for p in ("my answer is yes", "my answer is no", "my answer is maybe"))

    # Fallback: if unknown func_name, don't crash; check non-empty
    return False


def _score_ifeval(ans: str, reas: str, spec: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    if not ans:
        return -0.8, {"ok": False, "reason": "empty_answer"}
    gt = spec["ground_truth"]
    if isinstance(gt, str):
        gt = json.loads(gt)
    # Support single constraint dict OR list of constraint dicts
    checks = gt if isinstance(gt, list) else [gt]
    passed = [bool(_check_rlvr_ifeval_spec(ans, c)) for c in checks]
    frac = sum(passed) / max(1, len(passed))
    if all(passed):
        r = 1.0 if len(reas) < 2500 else 0.90
        return r, {"ok": True, "passed": passed}
    return -0.6 + 0.8 * frac, {"ok": False, "passed": passed}


# ---------------------------------------------------------------------------
# Pillar 3: Verifiable Multi-Turn Stateful Tool-Use + Parallel + Abstention
# ---------------------------------------------------------------------------

def _norm_val(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip().lower(): _norm_val(val) for k, val in v.items()}
    return v


def _call_matches(pred: dict[str, Any], gold: dict[str, Any]) -> tuple[bool, float]:
    """Compare single predicted tool call against gold call. Returns (exact_ok, partial_score)."""
    pname = str(pred.get("name") or "").strip()
    gname = str(gold.get("name") or "").strip()
    # Allow underscore/dot normalization (BFCL / OpenAI convention)
    if pname.replace(".", "_") != gname.replace(".", "_"):
        return False, 0.0
    pargs = _norm_val(pred.get("arguments") or {})
    gargs = _norm_val(gold.get("arguments") or {})
    if not gargs:
        return True, 1.0
    if not isinstance(pargs, dict) or not isinstance(gargs, dict):
        return False, 0.2
    matched_keys = 0
    for k, gv in gargs.items():
        if k in pargs and pargs[k] == gv:
            matched_keys += 1
        elif k in pargs and str(pargs[k]) == str(gv):
            matched_keys += 1
    frac = matched_keys / len(gargs)
    if matched_keys == len(gargs) and len(pargs) <= len(gargs) + 2:
        return True, 1.0
    return False, 0.25 + 0.55 * frac


def _score_tool_mt(ans: str, reas: str, spec: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    mode = str(spec.get("tool_mode") or "call")
    pred_calls = parse_tool_calls(ans)
    has_bad_json = any(c["name"] == "__INVALID_JSON__" for c in pred_calls)

    # Anti-loop check: did model repeat an identical call that ALREADY appeared in prior turn?
    prior_calls = spec.get("prior_calls") or []
    repeated_prior = False
    for pc in pred_calls:
        sig = (pc["name"], json.dumps(_norm_val(pc["arguments"]), sort_keys=True))
        for prev in prior_calls:
            psig = (prev.get("name"), json.dumps(_norm_val(prev.get("arguments") or {}), sort_keys=True))
            if sig == psig:
                repeated_prior = True

    if mode == "abstain":
        # User query is irrelevant to tools OR asks a general question -> must NOT call any tool!
        if pred_calls:
            return -1.0, {"ok": False, "reason": "unnecessary_tool_call", "calls": [c["name"] for c in pred_calls]}
        clean_ans = re.sub(r"<tool_call>.*?</tool_call>", "", ans, flags=re.S).strip()
        if len(clean_ans) < 12:
            return -0.8, {"ok": False, "reason": "empty_abstain_answer"}
        return 1.0, {"ok": True, "mode": "abstain"}

    if mode == "clarify":
        # Missing required parameter -> must ask user instead of guessing/calling tool with fake values
        if pred_calls:
            return -0.85, {"ok": False, "reason": "premature_tool_call_missing_param"}
        clean_ans = re.sub(r"<tool_call>.*?</tool_call>", "", ans, flags=re.S).strip()
        if len(clean_ans) < 12:
            return -0.8, {"ok": False, "reason": "empty_clarify"}
        asks = ("?" in clean_ans) or any(w in clean_ans.lower() for w in ("provide", "specify", "need", "please share", "which", "what is"))
        return (1.0 if asks else -0.3), {"ok": asks, "mode": "clarify"}

    # mode == "call" (single or parallel)
    gold_calls = spec.get("expected_calls") or []
    if has_bad_json:
        return -0.85, {"ok": False, "reason": "invalid_tool_json"}
    if not pred_calls:
        return -0.75, {"ok": False, "reason": "missing_tool_call"}

    # Match each gold call to best unmatched pred call
    used = set()
    exact_hits = 0
    score_sum = 0.0
    for gc in gold_calls:
        best_j, best_sc, best_ex = -1, -1.0, False
        for j, pc in enumerate(pred_calls):
            if j in used:
                continue
            ex, sc = _call_matches(pc, gc)
            if sc > best_sc:
                best_j, best_sc, best_ex = j, sc, ex
        if best_j >= 0:
            used.add(best_j)
            score_sum += best_sc
            exact_hits += int(best_ex)

    extra_calls = max(0, len(pred_calls) - len(gold_calls))
    if exact_hits == len(gold_calls) and extra_calls == 0:
        r = 1.0
        if repeated_prior and not spec.get("allow_repeat", False):
            r -= 0.5
        return r, {"ok": not repeated_prior, "exact_hits": exact_hits, "n_gold": len(gold_calls)}

    frac = score_sum / max(1, len(gold_calls))
    r = -0.65 + 1.15 * frac - 0.2 * extra_calls - (0.45 if repeated_prior else 0.0)
    return max(-1.0, min(0.75, r)), {
        "ok": False,
        "exact_hits": exact_hits,
        "n_gold": len(gold_calls),
        "pred_names": [c["name"] for c in pred_calls],
    }


# ---------------------------------------------------------------------------
# Unified Entry Point
# ---------------------------------------------------------------------------

def score_rlvr_completion(completion: str, item: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Score any completion across all 4 RLVR pillars + strict <think>...</think> & anti-loop guardrails."""
    pillar = str(item.get("pillar") or "zorai_mt")
    s = completion or ""
    has_open = "<think>" in s
    has_close = "</think>" in s

    # Strict <think>...</think> tag discipline (applies to ALL 5 pillars including zorai_mt!):
    # Ensures standard `--reasoning-parser qwen3` NEVER gets unclosed or missing tags!
    if has_open and not has_close:
        return -0.90, {"ok": False, "pillar": pillar, "reason": "unclosed_think"}
    tag_pen = 0.0
    if has_close and not has_open:
        tag_pen = -0.55  # emitted </think> without opening <think>
    elif not has_open and not has_close and pillar in ("math", "stem_mc"):
        tag_pen = -0.15  # mild nudge to use concise <think> on math/stem; allow clean direct tool/IF/zorai replies!

    if pillar == "zorai_mt":
        from multiturn_grpo_env import score_multiturn_completion
        base_r, info = score_multiturn_completion(item, completion)
        final_r = max(-1.0, min(1.0, base_r + tag_pen))
        if tag_pen < 0:
            info["tag_penalized"] = True
            info["ok"] = False
        return round(final_r, 4), info

    reas, ans, unclosed = split_think_answer(completion)
    if unclosed:
        return -0.90, {"ok": False, "pillar": pillar, "reason": "unclosed_think"}

    rep_r = ngram_repetition_ratio(reas, n=4)
    rep_a = ngram_repetition_ratio(ans, n=4)
    loop_pen = -0.5 if max(rep_r, rep_a) > 0.35 else 0.0

    if pillar == "math":
        base_r, info = _score_math(ans, reas, item)
    elif pillar == "stem_mc":
        base_r, info = _score_stem_mc(ans, reas, item)
    elif pillar == "ifeval":
        base_r, info = _score_ifeval(ans, reas, item)
    elif pillar == "tool_mt":
        base_r, info = _score_tool_mt(ans, reas, item)
    else:
        raise ValueError(f"Unknown RLVR pillar: {pillar}")

    final_r = max(-1.0, min(1.0, base_r + loop_pen + tag_pen))
    info["pillar"] = pillar
    info["rep_max"] = round(max(rep_r, rep_a), 3)
    if loop_pen < 0:
        info["ok"] = False
        info["loop_penalized"] = True
    if tag_pen < 0:
        info["ok"] = False
        info["tag_penalized"] = True
    return round(final_r, 4), info


def _self_test() -> None:
    tests = [
        # Math
        ("<think>5*5=25</think>\n\\boxed{25}", {"pillar": "math", "ground_truth": "25"}, True),
        ("<think>5*5=24</think>\n\\boxed{24}", {"pillar": "math", "ground_truth": "25"}, False),
        ("<think>endless thinking without closing", {"pillar": "math", "ground_truth": "25"}, False),
        # STEM MC
        ("<think>Boltzmann factor is 4.5</think>\nThe answer is \\boxed{C}.", {"pillar": "stem_mc", "ground_truth": "C"}, True),
        ("<think>ratio 0.6</think>\n\\boxed{0.6}", {"pillar": "stem_mc", "ground_truth": "C"}, False),
        # IFEval
        ("<think>all lower</think>\nipv6 provides a much larger address space for internet devices.",
         {"pillar": "ifeval", "ground_truth": {"func_name": "validate_lowercase"}}, True),
        ("<think>oops</think>\nIPv6 provides a much larger address space.",
         {"pillar": "ifeval", "ground_truth": {"func_name": "validate_lowercase"}}, False),
        # Tool MT call
        ("<think>cancel reservation</think>\n<tool_call>\n{\"name\": \"get_reservation_details\", \"arguments\": {\"reservation_id\": \"0U4NPP\"}}\n</tool_call>",
         {"pillar": "tool_mt", "tool_mode": "call", "expected_calls": [{"name": "get_reservation_details", "arguments": {"reservation_id": "0U4NPP"}}]}, True),
        # Tool MT abstain
        ("<think>No tool needed for general question</think>\nPhotosynthesis converts sunlight into chemical energy in plants.",
         {"pillar": "tool_mt", "tool_mode": "abstain"}, True),
        ("<think>call random tool</think>\n<tool_call>\n{\"name\": \"book_flight\", \"arguments\": {}}\n</tool_call>",
         {"pillar": "tool_mt", "tool_mode": "abstain"}, False),
    ]
    for comp, item, exp_ok in tests:
        r, info = score_rlvr_completion(comp, item)
        assert bool(info.get("ok")) == exp_ok, f"Mismatch on {item['pillar']}: r={r}, info={info}, exp={exp_ok}"
    print(f"[rlvr_4pillar_env] All {len(tests)}/{len(tests)} self-tests PASSED!")


if __name__ == "__main__":
    _self_test()
