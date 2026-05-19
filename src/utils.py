
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision


def set_seed(seed: int = 42, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def now_hms_str(prev_time: datetime, cur_time: datetime) -> str:
    delta = int((cur_time - prev_time).total_seconds())
    h, rem = divmod(delta, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor):
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct, total


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss_sum += float(loss.item()) * int(targets.size(0))
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += int(targets.size(0))
    return loss_sum / max(1, total), correct / max(1, total)


@torch.no_grad()
def evaluate_asr(model, loader, target_label: int, device):
    model.eval()
    success, total = 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        mask = targets != int(target_label)
        if not mask.any():
            continue
        images = images[mask]
        targets = targets[mask]
        logits = model(images)
        preds = logits.argmax(dim=1)
        success += int((preds == int(target_label)).sum().item())
        total += int(targets.size(0))
    return success / max(1, total)


@torch.no_grad()
def evaluate_target_class_rate(model, loader, target_label: int, device):
    model.eval()
    hits, total = 0, 0
    for images, _targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1)
        hits += int((preds == int(target_label)).sum().item())
        total += int(images.size(0))
    return hits / max(1, total)


def save_checkpoint(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def load_checkpoint(path, device='cpu'):
    path = Path(path)
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_curves(*args):
    if len(args) == 4:
        exp_name, epochs, history, ckpt_dir = args
        out_path = Path(ckpt_dir) / f'{exp_name}_curves.png'
        series = {
            'Train ACC': history.get('train_acc', []),
            'Clean ACC': history.get('clean_acc', []),
            'ASR': history.get('asr', []),
        }
        x = list(epochs)
    elif len(args) == 2:
        out_path, series = args
        out_path = Path(out_path)
        max_len = max((len(v) for v in series.values()), default=0)
        x = list(range(1, max_len + 1))
    else:
        raise TypeError('save_curves expects either (exp_name, epochs, history, ckpt_dir) or (out_path, series)')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for name, values in series.items():
        if not values:
            continue
        xs = x[: len(values)]
        plt.plot(xs, values, label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


@torch.no_grad()
def show_batch(images: torch.Tensor, labels: torch.Tensor, classes: Sequence[str], n: int = 4, save_path: Optional[str] = None, block: bool = False):
    n = min(n, images.size(0))
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    imgs = images[:n] * std + mean
    grid = torchvision.utils.make_grid(imgs.cpu(), nrow=n)
    npimg = grid.numpy()
    plt.figure(figsize=(2.5 * n, 3))
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis('off')
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show(block=block)
    plt.close()
    print('labels:', ' '.join(classes[labels[i].item()] for i in range(n)))
