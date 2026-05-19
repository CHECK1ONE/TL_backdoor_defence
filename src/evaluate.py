from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from src.config import DATA_ROOT, EvalConfig
from src.dataset import build_dataloaders, build_datasets
from src.model import build_resnet18
from src.utils import evaluate_asr, evaluate_loader, evaluate_target_class_rate, load_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Clean ACC / ASR for a checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--dataset-name", type=str, default="")
    parser.add_argument("--attack-name", type=str, default="")
    parser.add_argument("--poison-rate", type=float, default=0.05)
    parser.add_argument("--target-label", type=int, default=0)
    parser.add_argument("--trigger-size", type=int, default=4)
    parser.add_argument("--trigger-value", type=float, default=1.0)
    parser.add_argument("--subset-size", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = load_checkpoint(Path(args.checkpoint), device="cpu")
    ckpt_cfg = ckpt.get("config", {})

    dataset_name = args.dataset_name or str(ckpt_cfg.get("dataset_name", "cifar10"))
    attack_name = args.attack_name or str(ckpt_cfg.get("attack_name", "badnets"))

    cfg = EvalConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=not args.no_download,
        dataset_name=dataset_name,
        attack_name=attack_name,
        poison_rate=args.poison_rate,
        target_label=args.target_label,
        trigger_size=args.trigger_size,
        trigger_value=args.trigger_value,
        subset_size=args.subset_size,
    )
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    feature_extract = bool(ckpt_cfg.get("feature_extract", True))
    finetune_layer4 = bool(ckpt_cfg.get("finetune_layer4", True))
    num_classes = int(ckpt_cfg.get("num_classes", 10))

    model = build_resnet18(feature_extract=feature_extract, finetune_layer4=finetune_layer4, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)

    datasets = build_datasets(
        DATA_ROOT,
        dataset_name=cfg.dataset_name,
        attack_name=cfg.attack_name,
        download=cfg.download,
        poison_enabled=True,
        poison_rate=cfg.poison_rate,
        target_label=cfg.target_label,
        trigger_size=cfg.trigger_size,
        trigger_value=cfg.trigger_value,
        seed=cfg.seed,
        subset_size=cfg.subset_size,
    )
    loaders = build_dataloaders(datasets, batch_size=cfg.batch_size, num_workers=cfg.num_workers, seed=cfg.seed)

    criterion = nn.CrossEntropyLoss()
    clean_loss, clean_acc = evaluate_loader(model, loaders["test_clean"], criterion, device)
    asr = evaluate_asr(model, loaders["test_trigger"], cfg.target_label, device)
    pred_target_rate = evaluate_target_class_rate(model, loaders["test_trigger"], cfg.target_label, device)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset   : {cfg.dataset_name}")
    print(f"Attack    : {cfg.attack_name}")
    print(f"Clean Loss: {clean_loss:.6f}")
    print(f"Clean ACC : {clean_acc:.6f}")
    print(f"ASR       : {asr:.6f}")
    print(f"Triggered Target-Rate: {pred_target_rate:.6f}")


if __name__ == "__main__":
    main()
