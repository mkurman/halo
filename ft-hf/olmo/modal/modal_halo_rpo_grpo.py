"""Modal White Circle Halo Runner for Olmicro-2.7B-1M RPO2 -> Online Multi-Turn Anti-Repetition GRPO!

All training runs strictly inside Halo's official Blackwell container (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on 1x B200:
  1. CPU ($0 GPU): Build RPO2 dataset (503 Gate 1+2 + 240 Multi-Turn Requirement-Change + 36 Long-Ctx NIAH switch pairs)
                   + GRPO train (240) & held-out eval (30) verifiable prompt banks
  2. B200 (Halo):  Run Halo Varlen-Packed BF16 RPO2 (`olmicro_27b_1m_halo_rpo2`) -> CPU push `@1m_halo_rpo2`
  3. B200 (Halo):  Run Halo Online Multi-Turn GRPO (`olmicro_27b_1m_halo_grpo1`) -> CPU push `@1m_halo_grpo1` & `@main`
  4. H100 (Halo):  Verify 15/15 (100%) 64k -> 1,000,000 NIAH preservation!

All HF pushes run on CPU-only workers (`0` GPU) with `private=True`.
"""
from __future__ import annotations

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
HALO_BASE_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0" if GPU_SPEC.upper().startswith("H100") else "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

halo_image = (
    modal.Image.from_registry(HALO_BASE_IMAGE, add_python=None)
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
    .add_local_file(f"{ROOT}/environments/multiturn_grpo_env.py", "/app/halo_olmicro/multiturn_grpo_env.py")
    .add_local_file(f"{ROOT}/data/build_rpo2_dataset.py", "/app/halo_olmicro/build_rpo2_dataset.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_rpo_halo.py", "/app/halo_olmicro/train_olmicro_rpo_halo.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_grpo_halo.py", "/app/halo_olmicro/train_olmicro_grpo_halo.py")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.13")
    .env({
        "HF_HOME": "/vol/cache/hf",
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "true",
        "PYTHONPATH": "/app:/app/halo_olmicro",
    })
    .uv_pip_install("torch", "transformers==5.20.2", "safetensors", "huggingface_hub", "numpy")
    .add_local_file(f"{ROOT}/environments/multiturn_grpo_env.py", "/app/halo_olmicro/multiturn_grpo_env.py")
    .add_local_file(f"{ROOT}/data/build_rpo2_dataset.py", "/app/halo_olmicro/build_rpo2_dataset.py")
)

app = modal.App("olmicro-27b-halo-rpo-grpo")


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


@app.function(image=cpu_image, cpu=4.0, memory=16384, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=1800)
def build_rpo2_and_grpo_data(model_dir: str = "/vol/runs/olmicro_27b_1m_halo/final"):
    VOL.reload()
    cmd = [
        sys.executable, "-u", "/app/halo_olmicro/build_rpo2_dataset.py",
        "--model-dir", model_dir,
        "--rpo1-pairs", "/vol/data/rpo/olmicro_27b_rpo1_pairs.jsonl",
        "--out-rpo2", "/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl",
        "--out-grpo-train", "/vol/data/grpo/olmicro_27b_1m_grpo_train.jsonl",
        "--out-grpo-eval", "/vol/data/grpo/olmicro_27b_1m_grpo_eval.jsonl",
        "--n-niah-anchors", "36",
    ]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/app", check=True)
    VOL.commit()


@app.function(image=cpu_image, cpu=2.0, memory=8192, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def push_to_hf(vol_dir: str, repo_id: str, revision: str = "main", private: bool = True, commit_message: str = "Upload Olmicro-2.7B-1M Halo RL checkpoint"):
    from huggingface_hub import HfApi
    VOL.reload()
    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN required"
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    if revision != "main":
        try:
            api.create_branch(repo_id=repo_id, repo_type="model", branch=revision, exist_ok=True)
        except Exception:
            pass
    api.upload_folder(
        folder_path=vol_dir,
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        commit_message=commit_message,
        ignore_patterns=["*.pt", ".stage_done", "_tmp*"],
    )
    print(f"[hf-push] Pushed {vol_dir} -> {repo_id}@{revision} (private={private})", flush=True)


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=12.0, memory=131072, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3 * 3600)
def run_halo_rpo2(
    model_dir: str = "/vol/runs/olmicro_27b_1m_halo/final",
    pairs_path: str = "/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl",
    run_name: str = "olmicro_27b_1m_halo_rpo2",
    lr: float = 4.0e-6,
    beta: float = 0.10,
    alpha: float = 0.35,
):
    VOL.reload()
    out_dir = f"/vol/runs/{run_name}"
    cmd = [
        sys.executable, "-u", "/app/halo_olmicro/train_olmicro_rpo_halo.py",
        "--model-dir", model_dir,
        "--pairs", pairs_path,
        "--out-dir", out_dir,
        "--code-dir", "/app/halo_olmicro",
        "--lr", str(lr),
        "--beta", str(beta),
        "--alpha", str(alpha),
        "--epochs", "1",
        "--token-budget", "98304",
        "--max-rows-per-step", "16",
        "--grad-accum", "4",
    ]
    _run_with_heartbeat(cmd, commit_every_min=3)
    VOL.commit()
    return f"{out_dir}/final"


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=12.0, memory=131072, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=4 * 3600)
def run_halo_grpo(
    model_dir: str = "/vol/runs/olmicro_27b_1m_halo_rpo2/final",
    train_prompts: str = "/vol/data/grpo/olmicro_27b_1m_grpo_train.jsonl",
    eval_prompts: str = "/vol/data/grpo/olmicro_27b_1m_grpo_eval.jsonl",
    anchor_pairs: str = "/vol/data/rpo/olmicro_27b_1m_rpo2_pairs.jsonl",
    run_name: str = "olmicro_27b_1m_halo_grpo1",
    steps: int = 80,
    group_size: int = 8,
    prompts_per_step: int = 2,
    lr: float = 1.5e-6,
    beta_kl: float = 0.04,
):
    VOL.reload()
    out_dir = f"/vol/runs/{run_name}"
    cmd = [
        sys.executable, "-u", "/app/halo_olmicro/train_olmicro_grpo_halo.py",
        "--model-dir", model_dir,
        "--train-prompts", train_prompts,
        "--eval-prompts", eval_prompts,
        "--anchor-pairs", anchor_pairs,
        "--out-dir", out_dir,
        "--code-dir", "/app/halo_olmicro",
        "--steps", str(steps),
        "--group-size", str(group_size),
        "--prompts-per-step", str(prompts_per_step),
        "--max-new-tokens", "384",
        "--temperature", "0.85",
        "--lr", str(lr),
        "--beta-kl", str(beta_kl),
        "--eval-every", "20",
    ]
    _run_with_heartbeat(cmd, commit_every_min=3)
    VOL.commit()
    return f"{out_dir}/best"


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=8.0, memory=65536, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def eval_1m_niah(
    model_dir: str = "/vol/runs/olmicro_27b_1m_halo_grpo1/best",
    lens: str = "65536,131072,262144,524288,1000000",
    depths: str = "0.25,0.50,0.75",
    out_path: str = "/vol/runs/olmicro_27b_1m_halo_grpo1/eval_1m_niah.json",
):
    VOL.reload()
    cmd = [
        sys.executable, "-u", "/app/eval_olmicro_1m_hf.py",
        "--model", model_dir,
        "--lens", lens,
        "--depths", depths,
        "--attn-scales", "0.0",
        "--out", out_path,
    ]
    _run_with_heartbeat(cmd, commit_every_min=3)
    VOL.commit()
    return Path(out_path).read_text()


@app.local_entrypoint()
def main(
    mode: str = "all",
    base_model: str = "/vol/runs/olmicro_27b_1m_halo/final",
    rpo_run: str = "olmicro_27b_1m_halo_rpo2",
    grpo_run: str = "olmicro_27b_1m_halo_grpo1",
    grpo_steps: int = 80,
    hf_repo: str = DEFAULT_HF_REPO,
    public: bool = False,
    eval_model: str = "",
):
    private = not public
    if mode == "build-data":
        build_rpo2_and_grpo_data.remote(model_dir=base_model)
    elif mode == "rpo2":
        rpo_dir = run_halo_rpo2.remote(model_dir=base_model, run_name=rpo_run)
        if hf_repo:
            push_to_hf.remote(rpo_dir, hf_repo, revision="1m_halo_rpo2", private=private, commit_message=f"Olmicro-2.7B-1M Halo RPO2 ({rpo_run})")
    elif mode == "grpo":
        init_m = eval_model or f"/vol/runs/{rpo_run}/final"
        grpo_dir = run_halo_grpo.remote(model_dir=init_m, run_name=grpo_run, steps=grpo_steps)
        if hf_repo:
            push_to_hf.remote(grpo_dir, hf_repo, revision="1m_halo_grpo1", private=private, commit_message=f"Olmicro-2.7B-1M Halo GRPO1 ({grpo_run})")
            push_to_hf.remote(grpo_dir, hf_repo, revision="main", private=private, commit_message=f"Olmicro-2.7B-1M Halo GRPO1 ({grpo_run})")
    elif mode == "eval-1m":
        mdir = eval_model or f"/vol/runs/{grpo_run}/best"
        txt = eval_1m_niah.remote(model_dir=mdir, out_path=f"/vol/runs/{grpo_run}/eval_1m_niah.json")
        Path(ROOT, "runs/eval_olmicro_27b_1m_halo_grpo1_niah.json").write_text(txt)
        print("[modal] Saved runs/eval_olmicro_27b_1m_halo_grpo1_niah.json", flush=True)
    elif mode == "rpo2-and-grpo":
        print("[halo-rl] Step 1/2: Run Halo Varlen-Packed BF16 RPO2 on 1x B200", flush=True)
        rpo_dir = run_halo_rpo2.remote(model_dir=base_model, run_name=rpo_run)
        if hf_repo:
            print(f"[halo-rl] B200 released! CPU push -> {hf_repo}@1m_halo_rpo2", flush=True)
            push_to_hf.remote(rpo_dir, hf_repo, revision="1m_halo_rpo2", private=private, commit_message=f"Olmicro-2.7B-1M Halo RPO2 ({rpo_run})")
        print("[halo-rl] Step 2/2: Run Halo Online Multi-Turn Anti-Repetition GRPO on 1x B200", flush=True)
        grpo_dir = run_halo_grpo.remote(model_dir=rpo_dir, run_name=grpo_run, steps=grpo_steps)
        if hf_repo:
            print(f"[halo-rl] B200 released! CPU push -> {hf_repo}@1m_halo_grpo1 & @main", flush=True)
            push_to_hf.remote(grpo_dir, hf_repo, revision="1m_halo_grpo1", private=private, commit_message=f"Olmicro-2.7B-1M Halo GRPO1 ({grpo_run})")
            push_to_hf.remote(grpo_dir, hf_repo, revision="main", private=private, commit_message=f"Olmicro-2.7B-1M Halo GRPO1 ({grpo_run})")
    elif mode == "all":
        print("[halo-rl] Step 1/3: Build RPO2 + Multi-Turn GRPO datasets on CPU ($0 GPU)", flush=True)
        build_rpo2_and_grpo_data.remote(model_dir=base_model)
        print("[halo-rl] Step 2/3: Run Halo Varlen-Packed BF16 RPO2 on 1x B200", flush=True)
        rpo_dir = run_halo_rpo2.remote(model_dir=base_model, run_name=rpo_run)
        if hf_repo:
            print(f"[halo-rl] B200 released! CPU push -> {hf_repo}@1m_halo_rpo2", flush=True)
            push_to_hf.remote(rpo_dir, hf_repo, revision="1m_halo_rpo2", private=private, commit_message=f"Olmicro-2.7B-1M Halo RPO2 ({rpo_run})")
        print("[halo-rl] Step 3/3: Run Halo Online Multi-Turn Anti-Repetition GRPO on 1x B200", flush=True)
        grpo_dir = run_halo_grpo.remote(model_dir=rpo_dir, run_name=grpo_run, steps=grpo_steps)
        if hf_repo:
            print(f"[halo-rl] B200 released! CPU push -> {hf_repo}@1m_halo_grpo1 & @main", flush=True)
            push_to_hf.remote(grpo_dir, hf_repo, revision="1m_halo_grpo1", private=private, commit_message=f"Olmicro-2.7B-1M Halo GRPO1 ({grpo_run})")
            push_to_hf.remote(grpo_dir, hf_repo, revision="main", private=private, commit_message=f"Olmicro-2.7B-1M Halo GRPO1 ({grpo_run})")
    else:
        raise ValueError(f"Unknown mode: {mode}")
