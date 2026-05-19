from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.attack_presets import get_recommended_attack_params
from src.config import CKPT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run attack training + defense + evaluation.")
    parser.add_argument("--dataset-name", type=str, default="cifar10")
    parser.add_argument("--attack-name", type=str, default="badnets")
    parser.add_argument("--poison-rate", type=float, default=0.05)
    parser.add_argument("--target-label", type=int, default=0)
    parser.add_argument("--trigger-size", type=int, default=4)
    parser.add_argument("--trigger-value", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--defense-epochs", type=int, default=12)
    parser.add_argument("--subset-size", type=int, default=0)
    parser.add_argument("--use-recommended-attack-settings", action="store_true")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    py = sys.executable
    poison_rate = float(args.poison_rate)
    trigger_size = int(args.trigger_size)
    trigger_value = float(args.trigger_value)
    if args.use_recommended_attack_settings:
        preset = get_recommended_attack_params(
            dataset_name=args.dataset_name,
            attack_name=args.attack_name,
            poison_rate=poison_rate,
            trigger_size=trigger_size,
            trigger_value=trigger_value,
        )
        poison_rate = preset.poison_rate
        trigger_size = preset.trigger_size
        trigger_value = preset.trigger_value
        print(
            f"[Preset] dataset={args.dataset_name} attack={args.attack_name} "
            f"-> poison_rate={poison_rate} trigger_size={trigger_size} trigger_value={trigger_value}"
        )
    suffix = f"{args.dataset_name}_{args.attack_name}"
    attack_name = f"{suffix}_baseline"
    defense_name = f"pact_tl_{suffix}"
    attack_ckpt = CKPT_DIR / f"{attack_name}_best.pth"
    defended_ckpt = CKPT_DIR / f"{defense_name}_defended_best.pth"

    run([
        py, "-m", "src.train",
        "--dataset-name", args.dataset_name,
        "--attack-name", args.attack_name,
        "--poison-enabled",
        "--finetune-layer4",
        "--poison-rate", str(poison_rate),
        "--target-label", str(args.target_label),
        "--trigger-size", str(trigger_size),
        "--trigger-value", str(trigger_value),
        "--epochs", str(args.epochs),
        "--exp-name", attack_name,
        "--subset-size", str(args.subset_size),
    ])

    run([
        py, "-m", "src.evaluate",
        "--checkpoint", str(attack_ckpt),
        "--dataset-name", args.dataset_name,
        "--attack-name", args.attack_name,
        "--poison-rate", str(poison_rate),
        "--target-label", str(args.target_label),
        "--trigger-size", str(trigger_size),
        "--trigger-value", str(trigger_value),
        "--subset-size", str(args.subset_size),
    ])

    run([
        py, "-m", "src.defense",
        "--backdoor-checkpoint", str(attack_ckpt),
        "--dataset-name", args.dataset_name,
        "--attack-name", args.attack_name,
        "--poison-rate", str(poison_rate),
        "--target-label", str(args.target_label),
        "--trigger-size", str(trigger_size),
        "--trigger-value", str(trigger_value),
        "--defense-epochs", str(args.defense_epochs),
        "--exp-name", defense_name,
        "--subset-size", str(args.subset_size),
    ])

    run([
        py, "-m", "src.evaluate",
        "--checkpoint", str(defended_ckpt),
        "--dataset-name", args.dataset_name,
        "--attack-name", args.attack_name,
        "--poison-rate", str(poison_rate),
        "--target-label", str(args.target_label),
        "--trigger-size", str(trigger_size),
        "--trigger-value", str(trigger_value),
        "--subset-size", str(args.subset_size),
    ])


if __name__ == "__main__":
    main()
