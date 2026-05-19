from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
from torch import nn

from src.config import CKPT_DIR, DATA_ROOT, TrainConfig
from src.dataset import build_dataloaders, build_datasets
from src.model import build_resnet18, get_params_to_update, get_trainable_param_names
from src.utils import evaluate_asr, evaluate_loader, now_hms_str, save_checkpoint, save_curves, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train transfer-learning baseline with configurable datasets and attacks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--dataset-name", type=str, default="cifar10")
    parser.add_argument("--attack-name", type=str, default="badnets")
    parser.add_argument("--feature-extract", action="store_true")
    parser.add_argument("--no-feature-extract", dest="feature_extract", action="store_false")
    parser.set_defaults(feature_extract=True)
    parser.add_argument("--finetune-layer4", action="store_true")
    parser.add_argument("--poison-enabled", action="store_true")
    parser.add_argument("--poison-rate", type=float, default=0.05)
    parser.add_argument("--target-label", type=int, default=0)
    parser.add_argument("--trigger-size", type=int, default=4)
    parser.add_argument("--trigger-value", type=float, default=1.0)
    parser.add_argument("--exp-name", type=str, default="badnets_baseline")
    parser.add_argument("--subset-size", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def _freeze_bn(module: nn.Module) -> None:
    if isinstance(module, nn.BatchNorm2d):
        module.eval()


def train_one_epoch(model, loader, optimizer, criterion, device, freeze_bn: bool = False):
    model.train()
    if freeze_bn:
        model.apply(_freeze_bn)
    loss_meter = 0.0
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        loss_meter += float(loss.item()) * int(targets.size(0))
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += int(targets.size(0))
    return loss_meter / max(1, total), correct / max(1, total)


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        download=not args.no_download,
        dataset_name=args.dataset_name,
        attack_name=args.attack_name,
        feature_extract=args.feature_extract,
        finetune_layer4=args.finetune_layer4,
        poison_enabled=args.poison_enabled,
        poison_rate=args.poison_rate,
        target_label=args.target_label,
        trigger_size=args.trigger_size,
        trigger_value=args.trigger_value,
        exp_name=args.exp_name,
        subset_size=args.subset_size,
    )
    set_seed(cfg.seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)

    datasets = build_datasets(
        DATA_ROOT,
        dataset_name=cfg.dataset_name,
        attack_name=cfg.attack_name,
        download=cfg.download,
        poison_enabled=cfg.poison_enabled,
        poison_rate=cfg.poison_rate,
        target_label=cfg.target_label,
        trigger_size=cfg.trigger_size,
        trigger_value=cfg.trigger_value,
        seed=cfg.seed,
        subset_size=cfg.subset_size,
    )
    loaders = build_dataloaders(datasets, batch_size=cfg.batch_size, num_workers=cfg.num_workers, seed=cfg.seed)
    cfg.num_classes = int(datasets["meta"]["num_classes"])

    model = build_resnet18(
        feature_extract=cfg.feature_extract,
        finetune_layer4=cfg.finetune_layer4,
        num_classes=cfg.num_classes,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device}")
    print("Trainable params:", get_trainable_param_names(model))
    print(f"Total params: {total_params}")
    print(f"Trainable params count: {trainable_params}")
    print(
        f"Dataset={cfg.dataset_name} | Attack={cfg.attack_name} | enabled={cfg.poison_enabled} "
        f"| poison_rate={cfg.poison_rate} | target_label={cfg.target_label} "
        f"| trigger_size={cfg.trigger_size} | trigger_value={cfg.trigger_value}"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        get_params_to_update(model),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    freeze_bn = cfg.feature_extract and (not cfg.finetune_layer4)

    history = {"train_loss": [], "train_acc": [], "clean_loss": [], "clean_acc": [], "asr": []}
    best_clean_acc = -1.0
    best_path = CKPT_DIR / f"{cfg.exp_name}_best.pth"
    history_path = CKPT_DIR / f"{cfg.exp_name}_history.csv"
    json_path = CKPT_DIR / f"{cfg.exp_name}_config.json"
    save_json(json_path, cfg.to_dict())

    prev_time = datetime.now()
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "epoch", "train_loss", "train_acc", "clean_loss", "clean_acc", "asr"])
        for epoch in range(1, cfg.epochs + 1):
            train_loss, train_acc = train_one_epoch(model, loaders["train"], optimizer, criterion, device, freeze_bn)
            clean_loss, clean_acc = evaluate_loader(model, loaders["test_clean"], criterion, device)
            asr = evaluate_asr(model, loaders["test_trigger"], cfg.target_label, device)
            scheduler.step()
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["clean_loss"].append(clean_loss)
            history["clean_acc"].append(clean_acc)
            history["asr"].append(asr)
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                epoch,
                f"{train_loss:.6f}",
                f"{train_acc:.6f}",
                f"{clean_loss:.6f}",
                f"{clean_acc:.6f}",
                f"{asr:.6f}",
            ])
            f.flush()
            if clean_acc > best_clean_acc:
                best_clean_acc = clean_acc
                save_checkpoint(best_path, {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "clean_acc": clean_acc,
                    "asr": asr,
                    "config": cfg.__dict__,
                })
            cur_time = datetime.now()
            print(
                f"Epoch {epoch:02d} | Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
                f"Clean Loss {clean_loss:.4f} Acc {clean_acc:.4f} | ASR {asr:.4f} | "
                f"Time {now_hms_str(prev_time, cur_time)}"
            )
            prev_time = cur_time

    epochs = list(range(1, cfg.epochs + 1))
    save_curves(cfg.exp_name, epochs, history, CKPT_DIR)
    print(f"Saved checkpoint: {best_path}")
    print(f"Saved history: {history_path}")


if __name__ == "__main__":
    main()
