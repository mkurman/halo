"""Modal 1x H100 Comprehensive Benchmark Runner for Olmicro-2.7B-Zorai-1M.

Runs a single warm patched vLLM 0.33.0 server (`--max-model-len 1048576 --kv-cache-dtype fp8
--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3`) and executes:
  1. IFEval         (google/IFEval, all 541 prompts — official Google verifier via lm_eval)
  2. HumanEval      (openai/openai_humaneval, all 164 problems — subprocess Pass@1)
  3. GPQA Diamond   (fingertap/GPQA-Diamond, all 198 expert STEM questions)
  4. MATH-500       (HuggingFaceH4/MATH-500, all 500 problems — official math_verify)
  5. MMLU-Pro       (TIGER-Lab/MMLU-Pro, 1,000 stratified across 14 disciplines)
  6. BFCL v3        (Official Non-Live AST + Live + Stateful Multi-Turn Agentic via bfcl-eval)
  7. Zorai Suite    (Gate 1 x3 + Gate 2 x2 + 5 Live Traps — apples-to-apples vs @1m_halo)
  8. RULER-4Task-1M (MK-NIAH, MV-NIAH, Variable Tracking, MT-Switch at 64k/256k/512k/960k)

Commits to Modal Volume after EACH benchmark (`--skip-existing` safe) and downloads all JSONs
back locally into `runs/benchmarks_<tag>/`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VOL_NAME = os.environ.get("MODAL_OLMO_VOLUME", "olmicro-halo-1m")
GPU_SPEC = os.environ.get("MODAL_GPU", "H100")
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _load_secrets() -> list[modal.Secret]:
    d: dict[str, str] = {}
    env_hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_hf and env_hf.strip():
        d["HF_TOKEN"] = env_hf.strip()
    env_or = os.environ.get("OPENROUTER_API_KEY")
    if env_or and env_or.strip():
        d["OPENROUTER_API_KEY"] = env_or.strip()
    return [modal.Secret.from_dict(d)] if d else []


SECRETS = _load_secrets()

PATCH_VLLM_CMD = r"""python - <<'PY'
import pathlib, shutil, vllm
vllm_dir = pathlib.Path(vllm.__file__).parent
dst = vllm_dir / "model_executor" / "models" / "olmicro.py"
shutil.copy("/tmp/vllm_olmicro.py", dst)
reg = vllm_dir / "model_executor" / "models" / "registry.py"
txt = reg.read_text(encoding="utf-8")
if '"OlmicroForCausalLM"' not in txt:
    anchor = '"OlmoHybridForCausalLM": ("olmo_hybrid", "OlmoHybridForCausalLM"),'
    assert anchor in txt, "OlmoHybridForCausalLM anchor not found in vllm registry.py"
    txt = txt.replace(
        anchor,
        anchor + '\n    "OlmicroForCausalLM": ("olmicro", "OlmicroForCausalLM"),',
        1,
    )
    reg.write_text(txt, encoding="utf-8")
from vllm.model_executor.models.olmicro import OlmicroForCausalLM  # noqa: F401
print("[patch] Successfully patched vLLM with OlmicroForCausalLM")
PY"""

BUILD_EVAL_VENV_CMD = (
    "apt-get update -qq && apt-get install -y -qq libsndfile1 && "
    "uv venv /opt/eval_venv --python 3.12 && "
    "uv pip install --python /opt/eval_venv/bin/python "
    "bfcl-eval==2026.3.23 soundfile lm-eval==0.4.13 math-verify==0.9.0 "
    "'pyarrow<20' datasets openai httpx nltk langdetect immutabledict sympy transformers==5.20.2 && "
    "/opt/eval_venv/bin/python -c \""
    "import bfcl_eval, math_verify, datasets, openai, nltk, soundfile; "
    "from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING; "
    "from bfcl_eval import _llm_response_generation; "
    "from bfcl_eval.eval_checker import eval_runner; "
    "from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict; "
    "nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); "
    "print('[eval_venv] All official evaluators verified! BFCL models:', len(MODEL_CONFIG_MAPPING))\""
)

bench_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "gcc", "g++")
    .uv_pip_install(
        "vllm==0.33.0",
        "transformers==5.20.2",
        "flash-linear-attention==0.6.0",
        "datasets",
        "openai",
    )
    .add_local_file(f"{ROOT}/serving/vllm_olmicro.py", "/tmp/vllm_olmicro.py", copy=True)
    .run_commands(PATCH_VLLM_CMD, BUILD_EVAL_VENV_CMD)
    .env({
        "HF_HOME": "/vol/cache/hf",
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "true",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/app:/app/halo_olmicro",
    })
    .add_local_file(f"{ROOT}/serving/vllm_olmicro_reasoning.py", "/app/vllm_olmicro_reasoning.py")
    .add_local_file(f"{ROOT}/eval/run_public_benchmarks.py", "/app/halo_olmicro/run_public_benchmarks.py")
    .add_local_file(f"{ROOT}/eval/run_bfcl_v3.py", "/app/halo_olmicro/run_bfcl_v3.py")
    .add_local_file(f"{ROOT}/eval/eval_olmicro_1m_niah.py", "/app/halo_olmicro/eval_olmicro_1m_niah.py")
    .add_local_file(f"{ROOT}/environments/rlvr_4pillar_env.py", "/app/halo_olmicro/rlvr_4pillar_env.py")
    .add_local_file(f"{ROOT}/environments/multiturn_grpo_env.py", "/app/halo_olmicro/multiturn_grpo_env.py")
)

app = modal.App("olmicro-27b-benchmarks")


def _wait_for_vllm(base_url: str, proc: subprocess.Popen, timeout_s: int = 360) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited prematurely with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=5) as r:
                if r.status == 200:
                    print(f"[vllm] Ready in {time.time() - t0:.1f}s: {r.read().decode()[:200]}", flush=True)
                    return
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"vLLM server did not become ready within {timeout_s}s")


def _smoke_test(base_url: str, served_model: str) -> None:
    # 1. Plain QA check
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps({
            "model": served_model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            "temperature": 0.0,
            "max_tokens": 256,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
    msg = resp["choices"][0]["message"]
    print(f"[smoke-qa] content={msg.get('content')!r} reasoning_len={len(msg.get('reasoning_content') or '')}", flush=True)

    # 2. Native tool call check
    req2 = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps({
            "model": served_model,
            "messages": [{"role": "user", "content": "Get the current weather in Tokyo."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "temperature": 0.0,
            "max_tokens": 256,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    resp2 = json.loads(urllib.request.urlopen(req2, timeout=60).read())
    msg2 = resp2["choices"][0]["message"]
    print(f"[smoke-fc] tool_calls={msg2.get('tool_calls')} content={msg2.get('content')!r}", flush=True)


@app.function(
    image=bench_image,
    gpu=GPU_SPEC,
    cpu=8.0,
    memory=65536,
    secrets=SECRETS,
    volumes={"/vol": VOL},
    timeout=7200,
)
def run_full_benchmark_suite(
    model_path: str = "/vol/runs/olmicro_27b_1m_halo_grpo1/best",
    tag: str = "olmicro_27b_1m_halo_grpo1",
    suites: str = "ifeval,humaneval,gpqa,math500,mmlu_pro,bfcl,zorai,ruler_1m",
    mmlu_samples: int = 1000,
    ruler_lengths: str = "65536,262144,524288,960000",
    ruler_samples: int = 3,
    skip_existing: bool = True,
    server_seed: int = 0,
    fresh: bool = False,
) -> dict:
    VOL.reload()
    out_dir = Path(f"/vol/runs/{tag}/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=not fresh)
    served_model = "olmicro" if fresh else tag
    base_url = "http://127.0.0.1:8000/v1"
    eval_py = "/opt/eval_venv/bin/python"

    suite_list = [s.strip() for s in suites.split(",") if s.strip()]
    need_1m = any(task in suite_list for task in ("ruler_1m", "niah_1m"))
    max_len = 1048576 if need_1m else 65536

    vllm_log = out_dir / "vllm_server.log"
    vllm_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--served-model-name", served_model,
        "--seed", str(server_seed),
        "--host", "127.0.0.1",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--kv-cache-dtype", "fp8",
        "--max-model-len", str(max_len),
        "--gpu-memory-utilization", "0.90",
        "--trust-remote-code",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes",
        "--reasoning-parser-plugin", "/app/vllm_olmicro_reasoning.py",
        "--reasoning-parser", "olmicro_think",
        "--disable-log-requests",
    ]
    print("[vllm] Launching:", " ".join(vllm_cmd), flush=True)
    log_f = open(vllm_log, "w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=log_f, stderr=subprocess.STDOUT)

    results: dict = {
        "tag": tag, "model_path": model_path, "gpu": GPU_SPEC, "server_seed": server_seed,
        "server_args": vllm_cmd[3:], "benchmarks": {}, "errors": {},
    }
    prev_summary = out_dir / "all_benchmarks_summary.json"
    if prev_summary.exists():
        try:
            prev = json.loads(prev_summary.read_text(encoding="utf-8"))
            results["benchmarks"].update(prev.get("benchmarks") or {})
        except Exception:
            pass
    t_suite = time.time()

    try:
        _wait_for_vllm(base_url, proc, timeout_s=420)
        _smoke_test(base_url, served_model)

        # 1. Public short/med-context benchmarks (ifeval, humaneval, gpqa, gpqa_diag, math500, mmlu_pro, mine_rlvr)
        pub_tasks = [s for s in suite_list if s in ("ifeval", "humaneval", "gpqa", "gpqa_diag", "math500", "mmlu_pro", "mine_rlvr")]
        for task in pub_tasks:
            t0 = time.time()
            cmd = [
                eval_py, "-u", "/app/halo_olmicro/run_public_benchmarks.py",
                "--base-url", base_url,
                "--model", served_model,
                "--out-dir", str(out_dir),
                "--tasks", task,
                "--mmlu-samples", str(mmlu_samples),
                "--concurrency", "64",
            ]
            if skip_existing:
                cmd.append("--skip-existing")
            print(f"\n================ RUNNING {task.upper()} ================", flush=True)
            r = subprocess.run(cmd, cwd="/app")
            if r.returncode != 0:
                results["errors"][task] = f"rc={r.returncode}"
                print(f"[ERROR] {task} failed with rc={r.returncode}", flush=True)
            else:
                fname = "gpqa_diamond.json" if task == "gpqa" else f"{task}.json"
                if (out_dir / fname).exists():
                    results["benchmarks"][task] = json.loads((out_dir / fname).read_text())["summary"]
            VOL.commit()
            print(f"[commit] {task} finished in {time.time() - t0:.1f}s", flush=True)

        # 2. BFCL v3 (Official Non-Live AST + Live + Stateful Multi-Turn Agentic)
        if "bfcl" in suite_list:
            bfcl_json = out_dir / "bfcl_v3.json"
            if skip_existing and bfcl_json.exists():
                print("[skip] bfcl already exists", flush=True)
                results["benchmarks"]["bfcl"] = json.loads(bfcl_json.read_text())["summary"]
            else:
                t0 = time.time()
                print("\n================ RUNNING BFCL v3 (NON-LIVE + LIVE + MULTI-TURN) ================", flush=True)
                cmd = [
                    eval_py, "-u", "/app/halo_olmicro/run_bfcl_v3.py",
                    "--base-url", base_url,
                    "--model", served_model,
                    "--out-dir", str(out_dir),
                    "--num-threads", "48",
                ]
                r = subprocess.run(cmd, cwd="/app")
                if r.returncode != 0:
                    results["errors"]["bfcl"] = f"rc={r.returncode}"
                    print(f"[ERROR] bfcl failed with rc={r.returncode}", flush=True)
                elif bfcl_json.exists():
                    results["benchmarks"]["bfcl"] = json.loads(bfcl_json.read_text())["summary"]
                VOL.commit()
                print(f"[commit] bfcl finished in {time.time() - t0:.1f}s", flush=True)

        # 3. Zorai Full Product Eval Suite (Gate 1 x3 + Gate 2 x2 + 5 Live Traps)
        if "zorai" in suite_list:
            zorai_json = out_dir / "zorai_suite_summary.json"
            if skip_existing and zorai_json.exists():
                print("[skip] zorai suite already exists", flush=True)
                results["benchmarks"]["zorai"] = json.loads(zorai_json.read_text())
            else:
                t0 = time.time()
                print("\n================ RUNNING ZORAI FULL SUITE (GATE 1 + GATE 2 + 5 LIVE TRAPS) ================", flush=True)
                cmd = [
                    eval_py, "-u", "/app/run_zorai_eval_suite.py",
                    "--tag", tag,
                    "--student-url", base_url,
                    "--student-model", served_model,
                    "--gate1-runs", "3",
                    "--gate2-runs", "2",
                ]
                r = subprocess.run(cmd, cwd="/app")
                src_rep = Path(f"/app/runs/zorai_suite_{tag}/suite_summary.json")
                if r.returncode != 0:
                    results["errors"]["zorai"] = f"rc={r.returncode}"
                    print(f"[ERROR] zorai suite failed with rc={r.returncode}", flush=True)
                elif src_rep.exists():
                    rep = json.loads(src_rep.read_text())
                    zorai_json.write_text(json.dumps(rep, indent=2))
                    # Also archive full gate1/gate2 artifacts on volume
                    subprocess.run(["cp", "-r", f"/app/runs/zorai_suite_{tag}", str(out_dir / "zorai_suite")], check=False)
                    results["benchmarks"]["zorai"] = rep
                VOL.commit()
                print(f"[commit] zorai suite finished in {time.time() - t0:.1f}s", flush=True)

        # 4. RULER-4Task-1M Long-Context Reasoning Stress Test (64k / 256k / 512k / 960k)
        if "ruler_1m" in suite_list:
            t0 = time.time()
            print("\n================ RUNNING RULER-4TASK-1M (64K -> 960K) ================", flush=True)
            cmd = [
                eval_py, "-u", "/app/halo_olmicro/run_public_benchmarks.py",
                "--base-url", base_url,
                "--model", served_model,
                "--out-dir", str(out_dir),
                "--tasks", "ruler_1m",
                "--ruler-lengths", ruler_lengths,
                "--ruler-samples", str(ruler_samples),
            ]
            if skip_existing:
                cmd.append("--skip-existing")
            r = subprocess.run(cmd, cwd="/app")
            if r.returncode != 0:
                results["errors"]["ruler_1m"] = f"rc={r.returncode}"
                print(f"[ERROR] ruler_1m failed with rc={r.returncode}", flush=True)
            elif (out_dir / "ruler_1m.json").exists():
                results["benchmarks"]["ruler_1m"] = json.loads((out_dir / "ruler_1m.json").read_text())["summary"]
            VOL.commit()
            print(f"[commit] ruler_1m finished in {time.time() - t0:.1f}s", flush=True)

        if "niah_1m" in suite_list:
            cmd = [eval_py, "-u", "/app/halo_olmicro/eval_olmicro_1m_niah.py",
                   "--model", model_path, "--endpoint", base_url, "--served-model", served_model,
                   "--lens", "65536,131072,262144,524288,1000000", "--out", str(out_dir / "niah_1m.json")]
            result = subprocess.run(cmd, cwd="/app")
            if result.returncode:
                results["errors"]["niah_1m"] = f"rc={result.returncode}"
            else:
                results["benchmarks"]["niah_1m"] = json.loads((out_dir / "niah_1m.json").read_text())["summary"]
            VOL.commit()

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()

    results["total_elapsed_s"] = round(time.time() - t_suite, 1)
    (out_dir / "all_benchmarks_summary.json").write_text(json.dumps(results, indent=2))
    VOL.commit()
    print("\n================ ALL BENCHMARKS COMPLETE ================")
    print(json.dumps(results, indent=2), flush=True)
    return results


@app.function(image=bench_image, cpu=2.0, memory=4096, timeout=300)
def inspect_bfcl_api() -> str:
    cmd = [
        "/opt/eval_venv/bin/python", "-c",
        "import inspect, bfcl_eval.constants.category_mapping as cm, "
        "bfcl_eval._llm_response_generation as gen, "
        "bfcl_eval.eval_checker.eval_runner as er, "
        "bfcl_eval.model_handler.api_inference.openai_completion as oai; "
        "print('cm:', [x for x in dir(cm) if not x.startswith('_')]); "
        "print('TEST_COLLECTION_MAPPING:', getattr(cm, 'TEST_COLLECTION_MAPPING', None)); "
        "print('TEST_FILE_MAPPING:', getattr(cm, 'TEST_FILE_MAPPING', None)); "
        "print('gen.main sig:', inspect.signature(gen.main)); "
        "print('gen.main src:', inspect.getsource(gen.main)[:1800]); "
        "print('er.main sig:', inspect.signature(er.main)); "
        "print('oai._query_FC src:', inspect.getsource(oai.OpenAICompletionsHandler._query_FC)[:1200]); "
    ]
    out = subprocess.check_output(cmd, text=True)
    print(out, flush=True)
    return out


@app.function(image=bench_image, cpu=4.0, memory=8192, volumes={"/vol": VOL}, timeout=600)
def rescore_bfcl_cpu(tag: str = "olmicro_27b_1m_halo_grpo1") -> dict:
    VOL.reload()
    out_dir = Path(f"/vol/runs/{tag}/benchmarks")
    cmd = [
        "/opt/eval_venv/bin/python", "-u", "/app/halo_olmicro/run_bfcl_v3.py",
        "--base-url", "http://127.0.0.1:8000/v1",
        "--model", tag,
        "--out-dir", str(out_dir),
        "--eval-only",
    ]
    subprocess.run(cmd, cwd="/app", check=True)
    bfcl_sum = json.loads((out_dir / "bfcl_v3.json").read_text())["summary"]
    all_p = out_dir / "all_benchmarks_summary.json"
    all_res = json.loads(all_p.read_text()) if all_p.exists() else {"tag": tag, "benchmarks": {}}
    all_res.setdefault("benchmarks", {})["bfcl"] = bfcl_sum
    all_p.write_text(json.dumps(all_res, indent=2))
    VOL.commit()
    return all_res


@app.local_entrypoint()
def main(
    model_path: str = "/vol/runs/olmicro_27b_1m_halo_grpo1/best",
    tag: str = "olmicro_27b_1m_halo_grpo1",
    suites: str = "ifeval,humaneval,gpqa,math500,mmlu_pro,bfcl,zorai,ruler_1m",
    mmlu_samples: int = 1000,
    ruler_lengths: str = "65536,262144,524288,960000",
    ruler_samples: int = 3,
    no_skip: bool = False,
    inspect_bfcl: bool = False,
    rescore_bfcl: bool = False,
):
    if inspect_bfcl:
        inspect_bfcl_api.remote()
        return
    if rescore_bfcl:
        res = rescore_bfcl_cpu.remote(tag=tag)
        local_dir = Path(ROOT) / "runs" / f"benchmarks_{tag}"
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "all_benchmarks_summary.json").write_text(json.dumps(res, indent=2))
        print(f"[modal] Updated BFCL scores -> {local_dir / 'all_benchmarks_summary.json'}")
        return
    res = run_full_benchmark_suite.remote(
        model_path=model_path,
        tag=tag,
        suites=suites,
        mmlu_samples=mmlu_samples,
        ruler_lengths=ruler_lengths,
        ruler_samples=ruler_samples,
        skip_existing=not no_skip,
    )
    local_dir = Path(ROOT) / "runs" / f"benchmarks_{tag}"
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "all_benchmarks_summary.json").write_text(json.dumps(res, indent=2))
    print(f"[modal] Saved full summary -> {local_dir / 'all_benchmarks_summary.json'}")


@app.local_entrypoint()
def matched_repeats(campaign: str, out_dir: str, suites: str = "ifeval,bfcl,ruler_1m,niah_1m,gpqa,math500,mmlu_pro"):
    """Launch each of three paired repeats in a fresh benchmark container."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", campaign):
        raise ValueError("Invalid campaign tag")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    submitted = []
    for repeat, seed in enumerate((2026, 2027, 2028), 1):
        for stage in ("grpo1", "rlvr1"):
            tag = f"{campaign}_{stage}_r{repeat}"
            model = f"/vol/runs/olmicro_27b_1m_halo_{stage}/best"
            call = run_full_benchmark_suite.spawn(model_path=model, tag=tag, suites=suites,
                                                  skip_existing=False, server_seed=seed, fresh=True)
            submitted.append((tag, call))
            print(f"[matched] {tag} {call.object_id}", flush=True)
            (out / "calls.json").write_text(json.dumps({tag: c.object_id for tag, c in submitted}, indent=2))
    failed = []
    expected = set(suites.split(","))
    for tag, call in submitted:
        try:
            result = call.get()
        except Exception as exc:
            failed.append(tag)
            print(f"[matched] {tag} failed: {exc}", flush=True)
            continue
        (out / f"{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
        if result["errors"] or set(result["benchmarks"]) != expected:
            failed.append(tag)
    if failed:
        raise RuntimeError(f"Incomplete paired suite runs: {failed}; see {out}")
