from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


DEFAULT_DATASETS = ["cifar10", "stl10", "gtsrb"]
DEFAULT_ATTACKS = ["badnets", "checkerboard", "blended"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate existing baseline/defended checkpoints and save a summary CSV."
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--attacks", nargs="+", default=DEFAULT_ATTACKS)
    parser.add_argument(
        "--summary-csv",
        type=str,
        default="checkpoints/existing_results_summary.csv",
    )
    parser.add_argument(
        "--python-exe",
        type=str,
        default=sys.executable,
        help="Python interpreter used to run src.evaluate",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_and_capture(cmd: list[str]) -> str:
    print("\n>>>", " ".join(cmd))
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n")
    return result.stdout


def parse_metrics(output: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        try:
            metrics[key] = float(value)
        except ValueError:
            continue
    return metrics


def evaluate_checkpoint(
    python_exe: str,
    checkpoint_path: Path,
    cfg: dict,
) -> dict[str, float]:
    cmd = [
        python_exe,
        "-m",
        "src.evaluate",
        "--checkpoint",
        str(checkpoint_path),
        "--dataset-name",
        str(cfg["dataset_name"]),
        "--attack-name",
        str(cfg["attack_name"]),
        "--poison-rate",
        str(cfg["poison_rate"]),
        "--target-label",
        str(cfg["target_label"]),
        "--trigger-size",
        str(cfg["trigger_size"]),
        "--trigger-value",
        str(cfg["trigger_value"]),
        "--subset-size",
        str(cfg.get("subset_size", 0)),
    ]
    return parse_metrics(run_and_capture(cmd))


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    ckpt_dir = root / "checkpoints"
    summary_path = root / args.summary_csv
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []

    for dataset_name in args.datasets:
        for attack_name in args.attacks:
            baseline_prefix = f"{dataset_name}_{attack_name}_baseline"
            defended_prefix = f"pact_tl_{dataset_name}_{attack_name}"

            baseline_ckpt = ckpt_dir / f"{baseline_prefix}_best.pth"
            baseline_cfg_path = ckpt_dir / f"{baseline_prefix}_config.json"
            defended_ckpt = ckpt_dir / f"{defended_prefix}_defended_best.pth"
            defended_cfg_path = ckpt_dir / f"{defended_prefix}_config.json"

            if not baseline_ckpt.exists() or not baseline_cfg_path.exists():
                print(f"Skip missing baseline: {baseline_prefix}")
                continue

            print(f"\n===== Summarizing dataset={dataset_name} | attack={attack_name} =====")
            baseline_cfg = read_json(baseline_cfg_path)
            baseline_metrics = evaluate_checkpoint(args.python_exe, baseline_ckpt, baseline_cfg)

            row: dict[str, object] = {
                "dataset": dataset_name,
                "attack": attack_name,
                "poison_rate": baseline_cfg["poison_rate"],
                "target_label": baseline_cfg["target_label"],
                "trigger_size": baseline_cfg["trigger_size"],
                "trigger_value": baseline_cfg["trigger_value"],
                "baseline_checkpoint": str(baseline_ckpt),
                "baseline_clean_acc": baseline_metrics.get("clean acc", float("nan")),
                "baseline_asr": baseline_metrics.get("asr", float("nan")),
                "baseline_target_rate": baseline_metrics.get("triggered target-rate", float("nan")),
                "defended_checkpoint": "",
                "defended_clean_acc": float("nan"),
                "defended_asr": float("nan"),
                "defended_target_rate": float("nan"),
                "clean_acc_delta": float("nan"),
                "asr_delta": float("nan"),
                "target_rate_delta": float("nan"),
            }

            if defended_ckpt.exists() and defended_cfg_path.exists():
                defended_cfg = read_json(defended_cfg_path)
                defended_metrics = evaluate_checkpoint(args.python_exe, defended_ckpt, defended_cfg)
                row["defended_checkpoint"] = str(defended_ckpt)
                row["defended_clean_acc"] = defended_metrics.get("clean acc", float("nan"))
                row["defended_asr"] = defended_metrics.get("asr", float("nan"))
                row["defended_target_rate"] = defended_metrics.get("triggered target-rate", float("nan"))
                row["clean_acc_delta"] = float(row["defended_clean_acc"]) - float(row["baseline_clean_acc"])
                row["asr_delta"] = float(row["defended_asr"]) - float(row["baseline_asr"])
                row["target_rate_delta"] = float(row["defended_target_rate"]) - float(row["baseline_target_rate"])
            else:
                print(f"Defended checkpoint missing for {defended_prefix}, baseline-only summary will be written.")

            rows.append(row)

    fieldnames = [
        "dataset",
        "attack",
        "poison_rate",
        "target_label",
        "trigger_size",
        "trigger_value",
        "baseline_checkpoint",
        "baseline_clean_acc",
        "baseline_asr",
        "baseline_target_rate",
        "defended_checkpoint",
        "defended_clean_acc",
        "defended_asr",
        "defended_target_rate",
        "clean_acc_delta",
        "asr_delta",
        "target_rate_delta",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
