from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


DEFAULT_DATASETS = ["cifar10", "stl10", "gtsrb"]
DEFAULT_ATTACKS = ["badnets", "checkerboard", "blended"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all dataset x attack combinations and save a summary CSV."
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--attacks", nargs="+", default=DEFAULT_ATTACKS)
    parser.add_argument("--poison-rate", type=float, default=0.05)
    parser.add_argument("--target-label", type=int, default=0)
    parser.add_argument("--trigger-size", type=int, default=4)
    parser.add_argument("--trigger-value", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--defense-epochs", type=int, default=12)
    parser.add_argument("--subset-size", type=int, default=0)
    parser.add_argument(
        "--summary-csv",
        type=str,
        default="checkpoints/generalization_suite_results.csv",
    )
    return parser.parse_args()


def run_and_capture(cmd: list[str]) -> str:
    print("\n>>>", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd, output="".join(lines))
    return "".join(lines)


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


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    ckpt_dir = root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_path = root / args.summary_csv
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    rows: list[dict[str, object]] = []

    for dataset_name in args.datasets:
        for attack_name in args.attacks:
            print(f"\n===== Running dataset={dataset_name} | attack={attack_name} =====")
            suffix = f"{dataset_name}_{attack_name}"
            attack_exp = f"{suffix}_baseline"
            defense_exp = f"pact_tl_{suffix}"
            attack_ckpt = ckpt_dir / f"{attack_exp}_best.pth"
            defended_ckpt = ckpt_dir / f"{defense_exp}_defended_best.pth"

            run_cmd = [
                py, "-m", "src.run_experiments",
                "--dataset-name", dataset_name,
                "--attack-name", attack_name,
                "--poison-rate", str(args.poison_rate),
                "--target-label", str(args.target_label),
                "--trigger-size", str(args.trigger_size),
                "--trigger-value", str(args.trigger_value),
                "--epochs", str(args.epochs),
                "--defense-epochs", str(args.defense_epochs),
                "--subset-size", str(args.subset_size),
            ]
            run_and_capture(run_cmd)

            attack_eval_output = run_and_capture([
                py, "-m", "src.evaluate",
                "--checkpoint", str(attack_ckpt),
                "--dataset-name", dataset_name,
                "--attack-name", attack_name,
                "--poison-rate", str(args.poison_rate),
                "--target-label", str(args.target_label),
                "--trigger-size", str(args.trigger_size),
                "--trigger-value", str(args.trigger_value),
                "--subset-size", str(args.subset_size),
            ])
            defend_eval_output = run_and_capture([
                py, "-m", "src.evaluate",
                "--checkpoint", str(defended_ckpt),
                "--dataset-name", dataset_name,
                "--attack-name", attack_name,
                "--poison-rate", str(args.poison_rate),
                "--target-label", str(args.target_label),
                "--trigger-size", str(args.trigger_size),
                "--trigger-value", str(args.trigger_value),
                "--subset-size", str(args.subset_size),
            ])

            attack_metrics = parse_metrics(attack_eval_output)
            defend_metrics = parse_metrics(defend_eval_output)

            rows.append({
                "dataset": dataset_name,
                "attack": attack_name,
                "poison_rate": args.poison_rate,
                "target_label": args.target_label,
                "trigger_size": args.trigger_size,
                "trigger_value": args.trigger_value,
                "attack_clean_acc": attack_metrics.get("clean acc", float("nan")),
                "attack_asr": attack_metrics.get("asr", float("nan")),
                "attack_target_rate": attack_metrics.get("triggered target-rate", float("nan")),
                "defense_clean_acc": defend_metrics.get("clean acc", float("nan")),
                "defense_asr": defend_metrics.get("asr", float("nan")),
                "defense_target_rate": defend_metrics.get("triggered target-rate", float("nan")),
                "clean_acc_delta": defend_metrics.get("clean acc", float("nan")) - attack_metrics.get("clean acc", float("nan")),
                "asr_delta": defend_metrics.get("asr", float("nan")) - attack_metrics.get("asr", float("nan")),
                "attack_checkpoint": str(attack_ckpt),
                "defended_checkpoint": str(defended_ckpt),
            })

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "dataset", "attack", "poison_rate", "target_label", "trigger_size", "trigger_value",
            "attack_clean_acc", "attack_asr", "attack_target_rate",
            "defense_clean_acc", "defense_asr", "defense_target_rate",
            "clean_acc_delta", "asr_delta", "attack_checkpoint", "defended_checkpoint",
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
