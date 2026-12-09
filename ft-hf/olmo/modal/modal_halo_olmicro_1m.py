"""Modal runner for Olmicro-2.7B 1M-Context Extension using White Circle Halo (`blackwell-1.3.0`) on 1x B200!

Architecture:
  - Corpus build: 16-core CPU ($0 GPU!) -> `/vol/data/corpus_olmicro_1m_v2`
  - 256k -> 512k -> 1M SFT: official `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image on 1x B200
    running Halo's `DistributedSFTTrainer` with config-driven NoPE temperature scaling (`s=0.15, floor=65536`)
  - HF push: 2-core CPU ($0 GPU!), `private=True` -> `mkurman/olmicro-2.7b-zorai-1m@1m_halo` & `@main`
  - 64k -> 1M multi-depth NIAH eval (both repeated-entry & diverse-prose!): 1x H100 (`hopper-1.3.0`)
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

HALO_TAG = "hopper-1.3.0" if GPU_SPEC.startswith("H") else "blackwell-1.3.0"

halo_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{HALO_TAG}")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace:/app:/app/halo_olmicro",
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/vol/cache/hf",
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "true",
    })
    .add_local_file(f"{ROOT}/trainers/train_olmicro_sft.py", "/app/train_olmicro_sft.py")
    .add_local_file(f"{ROOT}/eval/eval_olmicro_1m_niah.py", "/app/eval_olmicro_1m_niah.py")
    .add_local_file(f"{ROOT}/eval/eval_olmicro_1m_hf.py", "/app/eval_olmicro_1m_hf.py")
    .add_local_file(f"{ROOT}/model/configuration_olmicro.py", "/app/halo_olmicro/configuration_olmicro.py")
    .add_local_file(f"{ROOT}/model/modeling_olmicro.py", "/app/halo_olmicro/modeling_olmicro.py")
    .add_local_file(f"{ROOT}/trainers/train_olmicro_1m_halo.py", "/app/halo_olmicro/train_olmicro_1m_halo.py")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.13")
    .env({
        "PYTHONPATH": "/app:/app/halo_olmicro",
        "HF_HOME": "/vol/cache/hf",
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "true",
    })
    .uv_pip_install("torch", "transformers==5.20.2", "safetensors", "datasets", "huggingface_hub", "numpy")
    .add_local_file(f"{ROOT}/data/build_olmicro_1m_v2_corpus.py", "/app/halo_olmicro/build_olmicro_1m_v2_corpus.py")
    .add_local_file(f"{ROOT}/data/build_v41_sft_corpus.py", "/app/halo_olmicro/build_v41_sft_corpus.py")
    .add_local_file(f"{ROOT}/data/build_olmicro_1m_corpus.py", "/app/halo_olmicro/build_olmicro_1m_corpus.py")
)

app = modal.App("olmicro-27b-halo-1m")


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


@app.function(image=cpu_image, cpu=16.0, memory=131072, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def build_v2_corpus(
    init_model: str = "/vol/runs/olmicro_27b_1m_sft/stage5_256k",
    corpus_name: str = "corpus_olmicro_1m_v2",
):
    VOL.reload()
    out_dir = f"/vol/data/{corpus_name}"
    cmd = [
        "python", "-u", "/app/halo_olmicro/build_olmicro_1m_v2_corpus.py",
        "--model-dir", init_model,
        "--out-dir", out_dir,
        "--zorai-demos", "/vol/data/zorai_all_train_gold_demos.jsonl",
        "--rpo-pairs", "/vol/data/rpo/olmicro_27b_rpo1_pairs.jsonl",
        "--workers", "7",
        "--seed", "2026",
    ]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/app", check=True)
    VOL.commit()
    print(f"[halo-corpus] Committed {out_dir}", flush=True)


@app.function(image=cpu_image, cpu=2.0, memory=8192, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def push_to_hf(vol_dir: str, repo_id: str, revision: str = "main", private: bool = True, commit_message: str = "Upload Olmicro-2.7B 1M Halo checkpoint"):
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
        ignore_patterns=["*.pt", ".stage_done", "_tmp_*"],
    )
    print(f"[hf-push] Pushed {vol_dir} -> {repo_id}@{revision} (private={private})", flush=True)


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=16.0, memory=196608, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=5 * 3600)
def train_halo_1m(
    init_model: str = "/vol/runs/olmicro_27b_1m_sft/stage5_256k",
    corpus_name: str = "corpus_olmicro_1m_v2",
    run_name: str = "olmicro_27b_1m_halo",
    attn_scale: float = 0.15,
    floor_scale: float = 65536.0,
):
    VOL.reload()
    out_dir = f"/vol/runs/{run_name}"
    cmd = [
        sys.executable, "-u", "/app/halo_olmicro/train_olmicro_1m_halo.py",
        "--model-dir", init_model,
        "--corpus-dir", f"/vol/data/{corpus_name}",
        "--out-dir", out_dir,
        "--code-dir", "/app/halo_olmicro",
        "--attn-scale", str(attn_scale),
        "--floor-scale", str(floor_scale),
        "--max-grad-norm", "5.0",
        "--ce-chunk", "8192",
        "--mlp-chunk", "65536",
        "--gdn-seq-chunk", "131072",
        "--resume",
    ]
    _run_with_heartbeat(cmd, commit_every_min=3)
    VOL.commit()
    return f"{out_dir}/final"


@app.function(image=halo_image, gpu=GPU_SPEC, cpu=8.0, memory=65536, secrets=HF_SECRETS, volumes={"/vol": VOL}, timeout=3600)
def eval_halo_1m(
    model_dir: str = "/vol/runs/olmicro_27b_1m_halo/final",
    lens: str = "65536,131072,262144,524288,1000000",
    depths: str = "0.25,0.50,0.75",
    out_path: str = "/vol/runs/olmicro_27b_1m_halo/eval_1m_niah.json",
):
    VOL.reload()
    # attn_scales=0.0 uses the model's NATIVE baked-in config attn_temperature_tuning (no double-scaling!)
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
    mode: str = "corpus-and-train",
    init_model: str = "/vol/runs/olmicro_27b_1m_sft/stage5_256k",
    corpus: str = "corpus_olmicro_1m_v2",
    run: str = "olmicro_27b_1m_halo",
    attn_scale: float = 0.15,
    floor_scale: float = 65536.0,
    hf_repo: str = DEFAULT_HF_REPO,
    public: bool = False,
    eval_model: str = "",
    lens: str = "65536,131072,262144,524288,1000000",
    depths: str = "0.25,0.50,0.75",
):
    private = not public
    if mode == "build-corpus":
        build_v2_corpus.remote(init_model=init_model, corpus_name=corpus)
    elif mode == "train":
        final_dir = train_halo_1m.remote(
            init_model=init_model, corpus_name=corpus, run_name=run,
            attn_scale=attn_scale, floor_scale=floor_scale,
        )
        if hf_repo:
            print(f"[modal] B200 released! Pushing {final_dir} -> {hf_repo}@1m_halo & @main on CPU", flush=True)
            push_to_hf.remote(final_dir, hf_repo, revision="1m_halo", private=private, commit_message=f"Olmicro-2.7B 1M Halo ({run})")
            push_to_hf.remote(final_dir, hf_repo, revision="main", private=private, commit_message=f"Olmicro-2.7B 1M Halo ({run})")
    elif mode == "corpus-and-train":
        print("[halo-1m] Step 1/2: Build calibrated 48.2M-tok v2 corpus (256k->512k->1M) on 16-core CPU ($0 GPU)", flush=True)
        build_v2_corpus.remote(init_model=init_model, corpus_name=corpus)
        print("[halo-1m] Step 2/2: Train 256k->512k->1M inside Halo blackwell-1.3.0 on 1x B200", flush=True)
        final_dir = train_halo_1m.remote(
            init_model=init_model, corpus_name=corpus, run_name=run,
            attn_scale=attn_scale, floor_scale=floor_scale,
        )
        if hf_repo:
            print(f"[modal] B200 released! Pushing {final_dir} -> {hf_repo}@1m_halo & @main on CPU", flush=True)
            push_to_hf.remote(final_dir, hf_repo, revision="1m_halo", private=private, commit_message=f"Olmicro-2.7B 1M Halo ({run})")
            push_to_hf.remote(final_dir, hf_repo, revision="main", private=private, commit_message=f"Olmicro-2.7B 1M Halo ({run})")
    elif mode == "eval-1m":
        mdir = eval_model or f"/vol/runs/{run}/final"
        txt = eval_halo_1m.remote(model_dir=mdir, lens=lens, depths=depths, out_path=f"/vol/runs/{run}/eval_1m_niah.json")
        Path(ROOT, "runs/eval_olmicro_27b_1m_halo_niah.json").write_text(txt)
        print("[modal] Saved runs/eval_olmicro_27b_1m_halo_niah.json", flush=True)
    elif mode == "push":
        final_dir = eval_model or f"/vol/runs/{run}/final"
        push_to_hf.remote(final_dir, hf_repo, revision="1m_halo", private=private, commit_message=f"Olmicro-2.7B 1M Halo ({run})")
        push_to_hf.remote(final_dir, hf_repo, revision="main", private=private, commit_message=f"Olmicro-2.7B 1M Halo ({run})")
    else:
        raise ValueError(f"Unknown mode: {mode}")
