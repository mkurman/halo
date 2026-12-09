"""Validate and aggregate six matched Olmicro suite summaries."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

STAGES = ("grpo1", "rlvr1")
SEEDS = (2026, 2027, 2028)
CSV_FIELDS = ("Non-Live AST Acc", "Live Acc", "Irrelevance Detection", "Multi Turn Acc", "Overall Acc")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(bench):
    bfcl = bench["bfcl"]
    require(len(bfcl["per_category"]) == 17, "Expected all 17 BFCL categories")
    require(sum(v["total"] for v in bfcl["per_category"].values()) == 4441, "Expected 4,441 BFCL cases")
    require(bench["ifeval"]["n"] == 541, "Expected 541 IFEval prompts")
    require(bench["ruler_1m"]["total"] == 48, "Expected 48 RULER cases")
    require(bench["niah_1m"]["total"] == 15, "Expected 15 NIAH cases")
    csv, = bfcl["csv_tables"]["data_overall.csv"]
    return {
        "ruler_1m": 100 * bench["ruler_1m"]["hits"] / 48,
        "niah_1m": 100 * bench["niah_1m"]["hits"] / 15,
        "ifeval_prompt_strict": bench["ifeval"]["prompt_level_strict"],
        "ifeval_instruction_strict": bench["ifeval"]["inst_level_strict"],
        "ifeval_prompt_loose": bench["ifeval"]["prompt_level_loose"],
        "ifeval_instruction_loose": bench["ifeval"]["inst_level_loose"],
        "bfcl_wrapper_macro": bfcl["overall_macro"],
        **{f"bfcl_csv_{k}": float(csv[k].removesuffix("%")) for k in CSV_FIELDS},
        **{task: bench[task]["accuracy"] for task in ("gpqa", "math500", "mmlu_pro")},
    }


def aggregate(run_dir, campaign):
    pairs = []
    counts = {"ifeval": 541, "gpqa": 198, "math500": 500, "mmlu_pro": 1000}
    common_server = None
    for repeat, seed in enumerate(SEEDS, 1):
        pair = {}
        for stage in STAGES:
            tag = f"{campaign}_{stage}_r{repeat}"
            source = run_dir / f"{tag}.json"
            record = json.loads(source.read_text())
            model = f"/vol/runs/olmicro_27b_1m_halo_{stage}/best"
            require(not record["errors"], f"{tag}: errors {record['errors']}")
            require(record["tag"] == tag and record["model_path"] == model, f"{tag}: checkpoint/tag mismatch")
            require(record["server_seed"] == seed and record["gpu"] == "H100", f"{tag}: seed/GPU mismatch")
            args = record["server_args"].copy()
            require(args[args.index("--model") + 1] == model, f"{tag}: model argument mismatch")
            require(args[args.index("--seed") + 1] == str(seed), f"{tag}: seed argument mismatch")
            args[args.index("--model") + 1] = "<checkpoint>"
            args[args.index("--seed") + 1] = "<paired seed>"
            if common_server is None:
                common_server = args
            require(args == common_server, f"{tag}: serving configuration mismatch")
            bench = record["benchmarks"]
            for task, count in counts.items():
                require(bench[task]["n"] == count, f"{tag}: {task} case count mismatch")
            pair[stage] = {"tag": tag, "source": source.name, "scores": metrics(bench)}
        pairs.append({"seed": seed, **pair})
    report = {}
    for key in pairs[0]["grpo1"]["scores"]:
        a, b = ([p[stage]["scores"][key] for p in pairs] for stage in STAGES)
        report[key] = {
            "grpo1_mean": mean(a), "rlvr1_mean": mean(b), "delta_points": mean(b) - mean(a),
            "grpo1_sample_sd": stdev(a), "rlvr1_sample_sd": stdev(b),
        }
    return {"campaign": campaign, "server_args": common_server, "pairs": pairs, "metrics": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate(args.run_dir, args.campaign)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
