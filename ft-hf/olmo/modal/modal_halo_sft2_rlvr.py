"""Modal White Circle Halo Orchestrator for Budget-Capped ($20) Mid-SFT2 + 4-Pillar Online RLVR!

All training runs strictly inside Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on 1x B200:
  1. CPU ($0 GPU)  : Build curated ~32M-tok SFT2 (STEM + Math + Code + IF + APIGen-MT + Nemotron-Tool +
                     Abstention + Zorai Replay + 262k NIAH Anchors) + 4-Pillar RLVR prompt banks
  2. B200 (Halo)   : Halo Varlen-Packed BF16 Mid-SFT2 (`olmicro_27b_1m_halo_sft2`) -> CPU push `@1m_halo_sft2`
  3. B200 (Halo)   : Halo Online 4-Pillar RLVR/GRPO (`olmicro_27b_1m_halo_rlvr1`) -> CPU push `@1m_halo_rlvr1` & `@main`
  4. H100 (Halo)   : Verify 15/15 (100%) 64k -> 1,000,000 NIAH preservation!

All HF pushes run on CPU-only workers (`0` GPU) with `private=True`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VOL_NAME = os.environ.get("MODAL_OLMO_VOLUME", "olmicro-halo-1m")
GPU_SPEC = os.environ.get("MODAL_GPU", "B200")
DEFAULT_HF_REPO = os.environ.get("MODAL_OLMICRO_1M_HF_REPO", "mkurman/olmicro-2.7b-zorai-1m")
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _load_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return env_tok.strip() if env_tok and env_tok.strip() else None


HF_SECRETS = [modal.Secret.from_dict({"HF_TOKEN": _load_hf_token()})] if _load_hf_token() else []
HALO_BASE_IMAGE = (
    "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    if GPU_SPEC.upper().startswith("H100")
    else "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
)

halo_image = (
    modal.Image.from_registry(HALO_BASE_IMAGE, add_python=None)
    .run_commands("/usr/bin/python -m pip install -q math-verify==0.9.0 sympy")
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/vol/cache/hf",
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "true",
        "PYTHONPATH": "/app:/app/halo_olmicro:/workspace",
    })
    .add_local_file(f"{ROOT}/trainers/dpo_local.py", "/app/dpo_local.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_sft.py", "/app/train_olmicro_sft.py")
    .add_local_file(f"{ROOT}/eval/eval_olmicro_1m_niah.py", "/app/eval_olmicro_1m_niah.py")
    .add_local_file(f"{ROOT}/eval/eval_olmicro_1m_hf.py", "/app/eval_olmicro_1m_hf.py")
    .add_local_file(f"{ROOT}/model/configuration_olmicro.py", "/app/halo_olmicro/configuration_olmicro.py")
    .add_local_file(f"{ROOT}/model/modeling_olmicro.py", "/app/halo_olmicro/modeling_olmicro.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_1m_halo.py", "/app/halo_olmicro/train_olmicro_1m_halo.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_rpo_halo.py", "/app/halo_olmicro/train_olmicro_rpo_halo.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_grpo_halo.py", "/app/halo_olmicro/train_olmicro_grpo_halo.py")
    .add_local_file(f"{ROOT}/environments/multiturn_grpo_env.py", "/app/halo_olmicro/multiturn_grpo_env.py")
    .add_local_file(f"{ROOT}/environments/rlvr_4pillar_env.py", "/app/halo_olmicro/rlvr_4pillar_env.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_sft2_halo.py", "/app/halo_olmicro/train_olmicro_sft2_halo.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_rlvr_halo.py", "/app/halo_olmicro/train_olmicro_rlvr_halo.py")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({
        "HF_HOME": "/vol/cache/hf",
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "true",
        "PYTHONPATH": "/app:/app/halo_olmicro",
    })
    .uv_pip_install("torch", "transformers==5.20.2", "datasets", "huggingface_hub", "numpy", "safetensors")
    .add_local_file(f"{ROOT}/data/build_sft2_rlvr_data.py", "/app/halo_olmicro/build_sft2_rlvr_data.py")
    .add_local_file(f"{ROOT}/data/build_long2short_data.py", "/app/halo_olmicro/build_long2short_data.py")
    .add_local_file(f"{ROOT}/environments/rlvr_4pillar_env.py", "/app/halo_olmicro/rlvr_4pillar_env.py")
)

app = modal.App("olmicro-27b-halo-sft2-rlvr")


def _run_with_heartbeat(cmd: list[str], commit_every_min: int = 3) -> None:
    stop = threading.Event()

    def _hb():
        while not stop.wait(commit_every_min * 60):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                    text=True,
                ).strip()
                print(f"[gpu] {out}", flush=True)
            except Exception:
                pass
            try:
                VOL.commit()
            except Exception:
                pass

    t = threading.Thread(target=_hb, daemon=True)
    t.start()
    try:
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd="/app", check=True)
    finally:
        stop.set()
        t.join(timeout=5)


@app.function(image=cpu_image, cpu=8.0, memory=32768, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def build_data(model_dir: str = "/vol/runs/olmicro_27b_1m_halo_grpo1/best") -> dict:
    VOL.reload()
    cmd = [
        sys.executable, "-u", "/app/halo_olmicro/build_sft2_rlvr_data.py",
        "--model-dir", model_dir,
        "--out-sft2-dir", "/vol/data/sft2_halo",
        "--out-rlvr-dir", "/vol/data/rlvr_halo",
    ]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/app", check=True)
    VOL.commit()
    return json.loads(Path("/vol/data/sft2_halo/sft2_stats.json").read_text(encoding="utf-8"))


@app.function(image=cpu_image, cpu=8.0, memory=32768, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def build_l2s_data(model_dir: str = "/vol/runs/olmicro_27b_1m_halo_sft2/final") -> dict:
    VOL.reload()
    cmd = [
        sys.executable, "-u", "/app/halo_olmicro/build_long2short_data.py",
        "--model-dir", model_dir,
        "--out-dir", "/vol/data/sft2_halo",
    ]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/app", check=True)
    VOL.commit()
    return json.loads(Path("/vol/data/sft2_halo/long2short_stats.json").read_text(encoding="utf-8"))


@app.function(image=cpu_image, cpu=4.0, memory=16384, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=1800)
def push_to_hf(local_dir: str, repo_id: str, branch: str, also_main: bool = False) -> str:
    """CPU-only private HuggingFace push ($0 GPU)."""
    VOL.reload()
    from huggingface_hub import HfApi

    tok = os.environ.get("HF_TOKEN")
    assert tok, "HF_TOKEN missing in Modal secrets"
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    try:
        api.create_branch(repo_id=repo_id, branch=branch, repo_type="model", exist_ok=True)
    except Exception:
        pass
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        revision=branch,
        repo_type="model",
        commit_message=f"Upload {Path(local_dir).parent.name}/{Path(local_dir).name} -> @{branch}",
    )
    print(f"[hf-cpu] Pushed {local_dir} -> {repo_id}@{branch} (private=True)", flush=True)
    if also_main and branch != "main":
        api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            revision="main",
            repo_type="model",
            commit_message=f"Promote @{branch} -> @main",
        )
        print(f"[hf-cpu] Promoted {local_dir} -> {repo_id}@main", flush=True)
    return f"{repo_id}@{branch}"


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=8.0, memory=65536, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=7200)
def run_halo_sft2(
    model_dir: str = "/vol/runs/olmicro_27b_1m_halo_grpo1/best",
    run_name: str = "olmicro_27b_1m_halo_sft2",
    epochs: float = 0.55,
    max_steps: int = 75,
    lr: float = 2.0e-5,
    grad_accum: int = 8,
) -> dict:
    VOL.reload()
    out_dir = f"/vol/runs/{run_name}"
    cmd = [
        "/usr/bin/python", "-u", "/app/halo_olmicro/train_olmicro_sft2_halo.py",
        "--model-dir", model_dir,
        "--data-dir", "/vol/data/sft2_halo",
        "--out-dir", out_dir,
        "--epochs", str(epochs),
        "--max-steps", str(max_steps),
        "--lr", str(lr),
        "--grad-accum", str(grad_accum),
    ]
    _run_with_heartbeat(cmd, commit_every_min=3)
    VOL.commit()
    return json.loads(Path(f"{out_dir}/sft2_summary.json").read_text(encoding="utf-8"))


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=8.0, memory=65536, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=7200)
def run_halo_rlvr(
    model_dir: str = "/vol/runs/olmicro_27b_1m_halo_sft2/final",
    run_name: str = "olmicro_27b_1m_halo_rlvr1",
    steps: int = 120,
    group_size: int = 8,
    prompts_per_step: int = 2,
    lr: float = 2.0e-6,
    beta_kl: float = 0.03,
    eval_every: int = 30,
) -> dict:
    VOL.reload()
    out_dir = f"/vol/runs/{run_name}"
    cmd = [
        "/usr/bin/python", "-u", "/app/halo_olmicro/train_olmicro_rlvr_halo.py",
        "--model-dir", model_dir,
        "--train-prompts", "/vol/data/rlvr_halo/rlvr_train.jsonl",
        "--eval-prompts", "/vol/data/rlvr_halo/rlvr_eval.jsonl",
        "--out-dir", out_dir,
        "--steps", str(steps),
        "--group-size", str(group_size),
        "--prompts-per-step", str(prompts_per_step),
        "--lr", str(lr),
        "--beta-kl", str(beta_kl),
        "--eval-every", str(eval_every),
    ]
    _run_with_heartbeat(cmd, commit_every_min=3)
    VOL.commit()
    eval_log = Path(f"{out_dir}/eval_log.jsonl")
    evals = [json.loads(l) for l in eval_log.read_text().splitlines() if l.strip()] if eval_log.exists() else []
    return {"run_name": run_name, "evals": evals}


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=8.0, memory=65536, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=7200)
def run_halo_l2s_rlvr(
    base_dir: str = "/vol/runs/olmicro_27b_1m_halo_sft2/final",
    l2s_steps: int = 25,
    l2s_lr: float = 1.5e-5,
    rlvr_steps: int = 50,
    rlvr_lr: float = 2.0e-6,
) -> dict:
    """Single-container 2-phase Halo B200 run:
      Phase A: 25-step Long2Short + Code Calibration (~10m) -> /vol/runs/olmicro_27b_1m_halo_l2s/final
      Phase B: 50-step Online 5-Pillar Verifiable RLVR (~22m) -> /vol/runs/olmicro_27b_1m_halo_rlvr1/{best,final}
    """
    VOL.reload()
    l2s_dir = "/vol/runs/olmicro_27b_1m_halo_l2s"
    rlvr_dir = "/vol/runs/olmicro_27b_1m_halo_rlvr1"

    print("\n================ PHASE A: HALO LONG2SHORT + CODE CALIBRATION ================", flush=True)
    cmd_a = [
        "/usr/bin/python", "-u", "/app/halo_olmicro/train_olmicro_sft2_halo.py",
        "--model-dir", base_dir,
        "--data-dir", "/vol/data/sft2_halo",
        "--blocks-file", "long2short_32k.pt",
        "--out-dir", l2s_dir,
        "--epochs", "1.0",
        "--max-steps", str(l2s_steps),
        "--lr", str(l2s_lr),
        "--grad-accum", "8",
    ]
    _run_with_heartbeat(cmd_a, commit_every_min=3)
    VOL.commit()

    print("\n================ PHASE B: HALO ONLINE 5-PILLAR LONG2SHORT RLVR ================", flush=True)
    cmd_b = [
        "/usr/bin/python", "-u", "/app/halo_olmicro/train_olmicro_rlvr_halo.py",
        "--model-dir", f"{l2s_dir}/final",
        "--train-prompts", "/vol/data/rlvr_halo/rlvr_train.jsonl",
        "--eval-prompts", "/vol/data/rlvr_halo/rlvr_eval.jsonl",
        "--out-dir", rlvr_dir,
        "--steps", str(rlvr_steps),
        "--group-size", "8",
        "--prompts-per-step", "2",
        "--lr", str(rlvr_lr),
        "--beta-kl", "0.03",
        "--eval-every", str(rlvr_steps),
    ]
    _run_with_heartbeat(cmd_b, commit_every_min=3)
    VOL.commit()

    l2s_sum = json.loads(Path(f"{l2s_dir}/sft2_summary.json").read_text(encoding="utf-8")) if Path(f"{l2s_dir}/sft2_summary.json").exists() else {}
    eval_log = Path(f"{rlvr_dir}/eval_log.jsonl")
    evals = [json.loads(l) for l in eval_log.read_text().splitlines() if l.strip()] if eval_log.exists() else []
    return {"l2s": l2s_sum, "rlvr_evals": evals}


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=8.0, memory=65536, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def eval_1m_niah(run_name: str = "olmicro_27b_1m_halo_rlvr1", subdir: str = "best") -> dict:
    VOL.reload()
    model_dir = f"/vol/runs/{run_name}/{subdir}"
    out_json = f"/vol/runs/{run_name}/eval_1m_niah.json"
    cmd = [
        "/usr/bin/python", "-u", "/app/eval_olmicro_1m_hf.py",
        "--model", model_dir,
        "--lens", "65536,131072,262144,524288,1000000",
        "--depths", "0.25,0.50,0.75",
        "--attn-scales", "0.0",
        "--out", out_json,
    ]
    _run_with_heartbeat(cmd, commit_every_min=3)
    VOL.commit()
    return json.loads(Path(out_json).read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    mode: str = "data",
    sft2_epochs: float = 0.55,
    sft2_max_steps: int = 75,
    sft2_lr: float = 2.0e-5,
    rlvr_steps: int = 100,
    rlvr_lr: float = 2.0e-6,
    hf_repo: str = DEFAULT_HF_REPO,
):
    if mode in ("data", "all"):
        stats = build_data.remote()
        p = Path(ROOT) / "runs" / "sft2_rlvr_data_stats.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"[modal] Data stats saved -> {p}")
        print(json.dumps(stats, indent=2))

    if mode in ("sft2", "all"):
        s2 = run_halo_sft2.remote(epochs=sft2_epochs, max_steps=sft2_max_steps, lr=sft2_lr)
        print("[modal] Halo SFT2 summary:", json.dumps(s2, indent=2))
        try:
            push_to_hf.remote("/vol/runs/olmicro_27b_1m_halo_sft2/final", hf_repo, "1m_halo_sft2", also_main=False)
        except Exception as e:
            print(f"[modal] WARNING: HF push skipped ({e}); checkpoint is safely on Modal Volume.", flush=True)

    if mode in ("rlvr", "all"):
        rl = run_halo_rlvr.remote(steps=rlvr_steps, lr=rlvr_lr, eval_every=40)
        p = Path(ROOT) / "runs" / "halo_rlvr1_eval_summary.json"
        p.write_text(json.dumps(rl, indent=2), encoding="utf-8")
        print("[modal] Halo RLVR summary:", json.dumps(rl, indent=2))
        try:
            push_to_hf.remote("/vol/runs/olmicro_27b_1m_halo_rlvr1/best", hf_repo, "1m_halo_rlvr1", also_main=True)
        except Exception as e:
            print(f"[modal] WARNING: HF push skipped ({e}); checkpoint is safely on Modal Volume.", flush=True)

    if mode == "l2s-data":
        stats = build_l2s_data.remote()
        p = Path(ROOT) / "runs" / "long2short_data_stats.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"[modal] Long2Short stats saved -> {p}")
        print(json.dumps(stats, indent=2))

    if mode == "l2s-rlvr":
        res = run_halo_l2s_rlvr.remote(l2s_steps=25, l2s_lr=1.5e-5, rlvr_steps=rlvr_steps, rlvr_lr=rlvr_lr)
        p = Path(ROOT) / "runs" / "halo_l2s_rlvr_summary.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("[modal] Halo L2S + RLVR summary:", json.dumps(res, indent=2))

    if mode == "eval-1m":
        rep = eval_1m_niah.remote()
        p = Path(ROOT) / "runs" / "eval_olmicro_27b_1m_halo_rlvr1_niah.json"
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[modal] Saved 1M NIAH -> {p}")
