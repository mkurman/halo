#!/usr/bin/env python3
"""Official BFCL v3 Runner (Non-Live AST + Live + Stateful Multi-Turn Agentic)
against a local OpenAI-compatible vLLM endpoint using installed `bfcl-eval`.

Registers a dynamic OpenAI-FC ModelConfig pointing to `--base-url` (e.g.
http://127.0.0.1:8000/v1) so any custom model like `olmicro-2.7b-zorai-1m`
can be evaluated with 100% official BFCL datasets, Python mock environments
(GorillaFileSystem, TradingBot, TravelAPI, TicketAPI, MathAPI, MessageAPI,
PostingAPI, VehicleControlAPI), and official AST + Multi-Turn checkers.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _find_openai_fc_handler():
    """Locate BFCL's official OpenAI Chat Completions FC handler class."""
    candidates = [
        ("bfcl_eval.model_handler.api_inference.openai_completion", "OpenAICompletionsHandler"),
        ("bfcl_eval.model_handler.api_inference.openai", "OpenAIHandler"),
        ("bfcl_eval.model_handler.api_inference.qwen", "QwenAPIHandler"),
    ]
    for mod_name, cls_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            return cls
        except Exception:
            continue
    raise RuntimeError("Could not find OpenAI FC handler in bfcl_eval")


def _make_local_vllm_handler(base_cls, base_url: str, served_model: str):
    """Subclass BFCL's official OpenAI FC handler to route to local vLLM."""
    from openai import OpenAI

    class LocalVLLMOpenAIFCHandler(base_cls):
        def __init__(self, model_name: str, temperature: float, *args, **kwargs):
            # Ensure OPENAI_API_KEY / OPENAI_BASE_URL exist before parent __init__
            os.environ["OPENAI_API_KEY"] = "EMPTY"
            os.environ["OPENAI_BASE_URL"] = base_url
            super().__init__(model_name, temperature, *args, **kwargs)
            self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=180.0, max_retries=3)
            # Route API model name to exact vLLM served model name
            self._served_model = served_model
            self.model_name_orig = served_model

        def _query_FC(self, inference_data: dict):
            # Temporarily swap model_name if parent uses self.model_name for API call
            orig = self.model_name
            self.model_name = self._served_model
            try:
                return super()._query_FC(inference_data)
            finally:
                self.model_name = orig

        def generate_with_backoff(self, **kwargs):
            kwargs["model"] = self._served_model
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("store", None)
            if "max_completion_tokens" in kwargs and "max_tokens" not in kwargs:
                kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
            kwargs.setdefault("max_tokens", 2048)
            return super().generate_with_backoff(**kwargs)

    LocalVLLMOpenAIFCHandler.__name__ = "LocalVLLMOpenAIFCHandler"
    return LocalVLLMOpenAIFCHandler


def _register_model(registry_key: str, base_url: str, served_model: str):
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig

    base_cls = _find_openai_fc_handler()
    handler_cls = _make_local_vllm_handler(base_cls, base_url, served_model)

    # Pick an existing OpenAI FC config as template so all fields match exact 2026.x schema
    template = None
    for k, cfg in MODEL_CONFIG_MAPPING.items():
        if "gpt-4o" in k and getattr(cfg, "is_fc_model", False):
            template = cfg
            break
    if template is None:
        for k, cfg in MODEL_CONFIG_MAPPING.items():
            if getattr(cfg, "is_fc_model", False):
                template = cfg
                break

    if template is not None and dataclasses.is_dataclass(template):
        repl: dict[str, Any] = {}
        fnames = {f.name for f in dataclasses.fields(template)}
        for k, v in {
            "model_name": served_model,
            "display_name": f"{served_model} (FC)",
            "url": "local-vllm",
            "org": "Local",
            "license": "Apache-2.0",
            "model_handler": handler_cls,
            "input_price": 0.0,
            "output_price": 0.0,
            "is_fc_model": True,
            "underscore_to_dot": True,
        }.items():
            if k in fnames:
                repl[k] = v
        new_cfg = dataclasses.replace(template, **repl)
    else:
        sig = inspect.signature(ModelConfig)
        kwargs = {}
        defaults = {
            "model_name": served_model,
            "display_name": f"{served_model} (FC)",
            "url": "local-vllm",
            "org": "Local",
            "license": "Apache-2.0",
            "model_handler": handler_cls,
            "input_price": 0.0,
            "output_price": 0.0,
            "is_fc_model": True,
            "underscore_to_dot": True,
        }
        for pname in sig.parameters:
            if pname in defaults:
                kwargs[pname] = defaults[pname]
        new_cfg = ModelConfig(**kwargs)

    MODEL_CONFIG_MAPPING[registry_key] = new_cfg
    print(f"[bfcl] Registered {registry_key} -> handler={base_cls.__name__}, served={served_model}", flush=True)


def _resolve_categories(requested: list[str]) -> list[str]:
    import bfcl_eval.constants.category_mapping as cm

    avail = set(getattr(cm, "ALL_SCORING_CATEGORIES", []))
    if not avail:
        avail = set(getattr(cm, "TEST_COLLECTION_MAPPING", {}).get("all_scoring", []))
    resolved = []
    for cat in requested:
        if cat in avail:
            resolved.append(cat)
        elif cat == "simple" and "simple_python" in avail:
            resolved.append("simple_python")
        elif cat == "simple_python" and "simple" in avail:
            resolved.append("simple")
        else:
            print(f"[bfcl] WARNING: category '{cat}' not in ALL_SCORING_CATEGORIES; skipping", flush=True)
    print(f"[bfcl] Resolved {len(resolved)} categories: {resolved}", flush=True)
    return resolved


def _parse_scores(score_dir: Path, registry_key: str) -> dict[str, Any]:
    """Read BFCL score JSONs and summary CSVs."""
    per_cat: dict[str, Any] = {}
    model_score_dir = score_dir / registry_key.replace("/", "_")
    if not model_score_dir.exists():
        # Search for any subdir containing score jsons
        cands = [p for p in score_dir.iterdir() if p.is_dir()]
        if cands:
            model_score_dir = cands[0]

    if model_score_dir.exists():
        for jf in sorted(model_score_dir.rglob("*_score.json")):
            try:
                first_line = jf.read_text(encoding="utf-8").splitlines()[0]
                hdr = json.loads(first_line)
                cat = jf.stem.replace("BFCL_v4_", "").replace("BFCL_v3_", "").replace("_score", "")
                per_cat[cat] = {
                    "accuracy": round(100.0 * float(hdr.get("accuracy", 0.0)), 2),
                    "correct": int(hdr.get("correct_count", 0)),
                    "total": int(hdr.get("total_count", 0)),
                }
            except Exception as e:
                print(f"[bfcl] Failed reading {jf}: {e}", flush=True)

    csv_tables: dict[str, list[dict[str, str]]] = {}
    for cf in sorted(score_dir.glob("*.csv")):
        try:
            with cf.open("r", encoding="utf-8") as f:
                csv_tables[cf.name] = list(csv.DictReader(f))
        except Exception:
            pass

    def _group_mean(keys: list[str]) -> float | None:
        vals = [per_cat[k]["accuracy"] for k in keys if k in per_cat]
        return round(sum(vals) / len(vals), 2) if vals else None

    non_live_keys = [k for k in ("simple_python", "simple_java", "simple_javascript", "simple", "multiple", "parallel", "parallel_multiple", "irrelevance") if k in per_cat]
    live_keys = [k for k in ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance") if k in per_cat]
    mt_keys = [k for k in ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context") if k in per_cat]

    nl_mean = _group_mean(non_live_keys)
    live_mean = _group_mean(live_keys)
    mt_mean = _group_mean(mt_keys)
    group_vals = [v for v in (nl_mean, live_mean, mt_mean) if v is not None]
    overall = round(sum(group_vals) / len(group_vals), 2) if group_vals else None

    return {
        "benchmark": "BFCL-v3",
        "overall_macro": overall,
        "non_live_mean": nl_mean,
        "live_mean": live_mean,
        "multi_turn_mean": mt_mean,
        "per_category": per_cat,
        "csv_tables": csv_tables,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-threads", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=0.001)
    ap.add_argument("--eval-only", action="store_true", help="Skip generation and re-score existing result_dir on CPU")
    ap.add_argument(
        "--categories",
        default="simple_python,simple_java,simple_javascript,multiple,parallel,parallel_multiple,irrelevance,"
                "live_simple,live_multiple,live_parallel,live_parallel_multiple,live_irrelevance,live_relevance,"
                "multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    work_dir = out_dir / "bfcl_work"
    result_dir = work_dir / "result"
    score_dir = work_dir / "score"
    result_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    # Point BFCL's project root to work_dir so result/ and score/ stay isolated
    os.environ["BFCL_PROJECT_ROOT"] = str(work_dir)
    os.environ["OPENAI_API_KEY"] = "EMPTY"
    os.environ["OPENAI_BASE_URL"] = args.base_url

    registry_key = "olmicro-2.7b-zorai-1m-FC"
    _register_model(registry_key, args.base_url, args.model)
    cats = _resolve_categories([c.strip() for c in args.categories.split(",") if c.strip()])

    t0 = time.time()
    from bfcl_eval import _llm_response_generation
    from bfcl_eval.eval_checker import eval_runner

    # Build Namespace matching bfcl_eval._llm_response_generation.main(args)
    gen_args = argparse.Namespace(
        model=[registry_key],
        test_category=cats,
        temperature=args.temperature,
        include_input_log=False,
        exclude_state_log=True,
        num_gpus=1,
        num_threads=args.num_threads,
        gpu_memory_utilization=0.9,
        backend="vllm",
        skip_server_setup=True,
        local_model_path=None,
        result_dir=str(result_dir),
        allow_overwrite=True,
        run_ids=False,
    )
    if not args.eval_only:
        print(f"[bfcl] Starting BFCL generation ({len(cats)} categories, threads={args.num_threads})...", flush=True)
        _llm_response_generation.main(gen_args)
    else:
        print(f"[bfcl] --eval-only: re-scoring existing results in {result_dir}...", flush=True)
    t_gen = time.time() - t0
    print(f"[bfcl] Generation phase elapsed {t_gen:.1f}s. Starting official evaluation...", flush=True)

    # Call eval_runner.main with exact signature inspection
    sig = inspect.signature(eval_runner.main)
    eval_kwargs = {}
    cand = {
        "model": [registry_key],
        "test_categories": cats,
        "test_category": cats,
        "result_dir": result_dir,
        "score_dir": score_dir,
        "partial_eval": True,
    }
    for pname in sig.parameters:
        if pname in cand:
            eval_kwargs[pname] = cand[pname]
    eval_runner.main(**eval_kwargs)

    summary = _parse_scores(score_dir, registry_key)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["gen_elapsed_s"] = round(t_gen, 1)
    (out_dir / "bfcl_v3.json").write_text(json.dumps({"summary": summary}, indent=2))
    print("\n=== BFCL v3 SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
