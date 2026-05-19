from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence, Set

import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_normalize() -> transforms.Normalize:
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def denormalize_batch(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    return images * std + mean


def normalize_batch(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    return (images - mean) / std


class TriggerBase(ABC):
    def apply_batch(self, images: torch.Tensor) -> torch.Tensor:
        return torch.stack([self(img) for img in images], dim=0)

    @abstractmethod
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class AddSquareTrigger(TriggerBase):
    def __init__(self, size: int = 4, value: float = 1.0):
        self.size = int(size)
        self.value = float(value)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        _, h, w = x.shape
        s = int(max(1, min(self.size, h, w)))
        x[:, h - s:h, w - s:w] = self.value
        return x


class AddCheckerboardTrigger(TriggerBase):
    def __init__(self, size: int = 4, value: float = 1.0):
        self.size = int(size)
        self.value = float(value)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        _, h, w = x.shape
        s = int(max(2, min(self.size, h, w)))
        r0 = h - s
        c0 = w - s
        rows = torch.arange(s, device=x.device).view(-1, 1)
        cols = torch.arange(s, device=x.device).view(1, -1)
        pattern = ((rows + cols) % 2).to(dtype=x.dtype)
        patch = x[:, r0:h, c0:w]
        x[:, r0:h, c0:w] = torch.where(pattern.unsqueeze(0) > 0, torch.full_like(patch, self.value), patch)
        return x


class AddBlendedTrigger(TriggerBase):
    def __init__(self, alpha: float = 0.2):
        self.alpha = float(alpha)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        _, h, w = x.shape
        yy = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, w)
        pattern = torch.cat([
            yy.expand(1, h, w),
            xx.expand(1, h, w),
            0.5 * (yy + xx),
        ], dim=0)
        alpha = max(0.0, min(self.alpha, 1.0))
        return (1.0 - alpha) * x + alpha * pattern


def build_trigger(attack_name: str, trigger_size: int = 4, trigger_value: float = 1.0) -> TriggerBase:
    attack_name = str(attack_name).lower()
    if attack_name == "badnets":
        return AddSquareTrigger(size=trigger_size, value=trigger_value)
    if attack_name == "checkerboard":
        return AddCheckerboardTrigger(size=trigger_size, value=trigger_value)
    if attack_name == "blended":
        return AddBlendedTrigger(alpha=trigger_value)
    raise ValueError(f"Unsupported attack_name: {attack_name}")


def get_dataset_targets(base: Dataset) -> Optional[Sequence[int]]:
    if hasattr(base, "targets"):
        return getattr(base, "targets")
    if hasattr(base, "labels"):
        return getattr(base, "labels")
    return None


class NormalizedDataset(Dataset):
    def __init__(self, base: Dataset):
        self.base = base
        self.normalize = get_normalize()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        x = self.normalize(x)
        return x, y


class PoisonedClassificationDataset(Dataset):
    def __init__(
        self,
        base: Dataset,
        poison_rate: float,
        target_label: int,
        trigger: TriggerBase,
        seed: int = 42,
        exclude_target_class: bool = True,
    ):
        self.base = base
        self.target_label = int(target_label)
        self.trigger = trigger
        self.normalize = get_normalize()

        n = len(base)
        poison_rate = float(poison_rate)
        candidates = np.arange(n)
        targets = get_dataset_targets(base)
        if exclude_target_class and targets is not None:
            candidates = np.array([i for i, y in enumerate(targets) if int(y) != self.target_label], dtype=np.int64)

        k = int(round(poison_rate * len(candidates)))
        k = max(0, min(k, len(candidates)))
        rng = np.random.default_rng(int(seed))
        chosen = rng.choice(candidates, size=k, replace=False) if k > 0 else np.array([], dtype=np.int64)
        self.poison_set: Set[int] = set(map(int, chosen.tolist()))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        if idx in self.poison_set:
            x = self.trigger(x)
            y = self.target_label
        x = self.normalize(x)
        return x, y

    def is_poisoned(self, idx: int) -> bool:
        return int(idx) in self.poison_set


class TriggeredTestDataset(Dataset):
    def __init__(self, base: Dataset, trigger: TriggerBase):
        self.base = base
        self.trigger = trigger
        self.normalize = get_normalize()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        x = self.trigger(x)
        x = self.normalize(x)
        return x, y
