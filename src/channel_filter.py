from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import torch
import torch.nn as nn


def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    cur = model
    for part in name.split('.'):
        cur = getattr(cur, part)
    return cur


@dataclass
class ChannelTrustResult:
    trusted_masks: Dict[str, torch.Tensor]
    suspicious_masks: Dict[str, torch.Tensor]
    trust_scores: Dict[str, torch.Tensor]


def _weight_importance(module: nn.Module) -> torch.Tensor:
    grad = module.weight.grad
    if grad is None:
        raise RuntimeError(f'Gradient missing for {module.__class__.__name__}.')
    imp = grad.detach().abs()
    if imp.ndim == 4:
        return imp.mean(dim=(1, 2, 3)).cpu()
    if imp.ndim == 2:
        return imp.mean(dim=1).cpu()
    return imp.view(imp.size(0), -1).mean(dim=1).cpu()


def estimate_channel_trust(model: nn.Module, seed_loader, full_loader, device: torch.device, module_names: Sequence[str], num_batches: int = 6, retain_ratio: float = 0.85, beta: float = 1.25) -> ChannelTrustResult:
    criterion = nn.CrossEntropyLoss()
    model.eval()
    seed_acc: Dict[str, torch.Tensor] = {}
    full_acc: Dict[str, torch.Tensor] = {}

    def accumulate(loader, acc):
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= num_batches:
                break
            images, labels = batch[:2]
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            model.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            for name in module_names:
                mod = get_module_by_name(model, name)
                imp = _weight_importance(mod)
                acc[name] = acc.get(name, torch.zeros_like(imp)) + imp

    accumulate(seed_loader, seed_acc)
    accumulate(full_loader, full_acc)
    trusted_masks: Dict[str, torch.Tensor] = {}
    suspicious_masks: Dict[str, torch.Tensor] = {}
    trust_scores: Dict[str, torch.Tensor] = {}
    for name in module_names:
        seed_imp = seed_acc[name]
        full_imp = full_acc[name]
        seed_imp = seed_imp / (seed_imp.sum() + 1e-12)
        full_imp = full_imp / (full_imp.sum() + 1e-12)
        suspicious = torch.relu(full_imp - seed_imp)
        trust = seed_imp - beta * suspicious
        trust = (trust - trust.min()) / (trust.max() - trust.min() + 1e-12)
        keep = max(1, int(round(len(trust) * retain_ratio)))
        order = torch.argsort(trust, descending=True)
        trusted = torch.zeros_like(trust, dtype=torch.bool)
        trusted[order[:keep]] = True
        trusted_masks[name] = trusted
        suspicious_masks[name] = ~trusted
        trust_scores[name] = trust
    return ChannelTrustResult(trusted_masks=trusted_masks, suspicious_masks=suspicious_masks, trust_scores=trust_scores)


def reinitialize_suspicious_channels(model: nn.Module, suspicious_masks: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, mask in suspicious_masks.items():
            mod = get_module_by_name(model, name)
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight[mask], mode='fan_out', nonlinearity='relu')
                if mod.bias is not None:
                    mod.bias[mask] = 0.0
            elif isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight[mask], a=5 ** 0.5)
                if mod.bias is not None:
                    mod.bias[mask] = 0.0


def apply_channel_gradient_mask(model: nn.Module, suspicious_masks: Dict[str, torch.Tensor]) -> None:
    for name, mask in suspicious_masks.items():
        mod = get_module_by_name(model, name)
        if mod.weight.grad is not None:
            view_shape = [mask.numel()] + [1] * (mod.weight.grad.ndim - 1)
            mod.weight.grad.mul_(mask.to(mod.weight.grad.device).view(*view_shape))
        if getattr(mod, 'bias', None) is not None and mod.bias.grad is not None:
            mod.bias.grad.mul_(mask.to(mod.bias.grad.device))
