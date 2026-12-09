"""Run the matched evaluation and packed-GDN GPU tests in the public Halo image."""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]


def validation_image(arch: str) -> modal.Image:
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{arch}-1.3.0")
        .entrypoint([])
        .env({"PYTHONPATH": "/opt/olmicro:/opt/olmicro/trainers", "HF_HOME": "/tmp/olmicro-hf", "HF_HUB_DISABLE_XET": "1"})
        .add_local_dir(ROOT / "eval", "/opt/olmicro/eval")
        .add_local_dir(ROOT / "model", "/opt/olmicro/model")
        .add_local_dir(ROOT / "trainers", "/opt/olmicro/trainers")
        .add_local_dir(ROOT / "tests", "/opt/olmicro/tests")
    )


app = modal.App("olmicro-halo-matched-validation")


@app.function(image=validation_image("hopper"), gpu="H100", cpu=6, memory=24576, timeout=1800)
def evaluate():
    import json
    import subprocess
    import sys

    cwd = "/opt/olmicro"
    out = Path("/tmp/olmicro-matched-retrieval.json")
    subprocess.run([sys.executable, "-u", "eval/eval_matched_retrieval.py", "--out", str(out)], check=True, cwd=cwd)
    return json.loads(out.read_text())


@app.function(image=validation_image("blackwell"), gpu="B200", cpu=6, memory=24576, timeout=600)
def validate_packing():
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "pytest", "-v", "-s", "-p", "no:cacheprovider", "tests/test_packed_gdn_gpu.py"]
    result = subprocess.run(cmd, check=False, cwd="/opt/olmicro", text=True, capture_output=True)
    print(result.stdout, result.stderr, flush=True)
    result.check_returncode()
    return {"stdout": result.stdout, "stderr": result.stderr, "command": cmd}


@app.local_entrypoint()
def main(out: str, mode: str = "eval"):
    import json

    if mode not in ("eval", "packing"):
        raise ValueError("mode must be eval or packing")
    payload = evaluate.remote() if mode == "eval" else validate_packing.remote()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {path}")
