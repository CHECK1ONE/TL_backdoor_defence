from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset

from src.badnets import (
    NormalizedDataset,
    PoisonedClassificationDataset,
    TriggeredTestDataset,
    build_trigger,
)
from src.utils import seed_worker


DATASET_SPECS = {
    "cifar10": {"num_classes": 10},
    "stl10": {"num_classes": 10},
    "gtsrb": {"num_classes": 43},
}


class IndexedDataset(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, y, int(idx)


def get_num_classes(dataset_name: str) -> int:
    dataset_name = str(dataset_name).lower()
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")
    return int(DATASET_SPECS[dataset_name]["num_classes"])


def _build_transforms(deterministic_train: bool = False):
    if deterministic_train:
        trans_train = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])
    else:
        trans_train = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
    trans_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    return trans_train, trans_test


def _make_base_datasets(
    dataset_name: str,
    data_root: str,
    download: bool,
    deterministic_train: bool = False,
):
    dataset_name = str(dataset_name).lower()
    trans_train, trans_test = _build_transforms(deterministic_train=deterministic_train)

    if dataset_name == "cifar10":
        train_base = torchvision.datasets.CIFAR10(root=data_root, train=True, download=download, transform=trans_train)
        test_base = torchvision.datasets.CIFAR10(root=data_root, train=False, download=download, transform=trans_test)
        return train_base, test_base

    if dataset_name == "stl10":
        train_base = torchvision.datasets.STL10(root=data_root, split="train", download=download, transform=trans_train)
        test_base = torchvision.datasets.STL10(root=data_root, split="test", download=download, transform=trans_test)
        return train_base, test_base

    if dataset_name == "gtsrb":
        train_base = torchvision.datasets.GTSRB(root=data_root, split="train", download=download, transform=trans_train)
        test_base = torchvision.datasets.GTSRB(root=data_root, split="test", download=download, transform=trans_test)
        return train_base, test_base

    raise ValueError(f"Unsupported dataset_name: {dataset_name}")


def build_datasets(
    data_root: Union[str, Path],
    dataset_name: str = "cifar10",
    attack_name: str = "badnets",
    download: bool = True,
    poison_enabled: bool = False,
    poison_rate: float = 0.0,
    target_label: int = 0,
    trigger_size: int = 4,
    trigger_value: float = 1.0,
    seed: int = 42,
    subset_size: int = 0,
    deterministic_train: bool = False,
) -> Dict[str, Dataset]:
    data_root = str(data_root)
    dataset_name = str(dataset_name).lower()
    attack_name = str(attack_name).lower()
    train_base, test_base = _make_base_datasets(
        dataset_name=dataset_name,
        data_root=data_root,
        download=download,
        deterministic_train=deterministic_train,
    )
    trigger = build_trigger(attack_name=attack_name, trigger_size=trigger_size, trigger_value=trigger_value)

    if poison_enabled and poison_rate > 0:
        train_poisoned = PoisonedClassificationDataset(
            base=train_base,
            poison_rate=poison_rate,
            target_label=target_label,
            trigger=trigger,
            seed=seed,
            exclude_target_class=True,
        )
    else:
        train_poisoned = NormalizedDataset(train_base)

    train_clean = NormalizedDataset(train_base)
    test_clean = NormalizedDataset(test_base)
    test_trigger = TriggeredTestDataset(test_base, trigger=trigger)

    if subset_size and subset_size > 0:
        keep = min(int(subset_size), len(train_poisoned))
        idx = list(range(keep))
        train_poisoned = Subset(train_poisoned, idx)
        train_clean = Subset(train_clean, idx)
        test_keep = min(max(1000, keep // 5), len(test_clean))
        test_idx = list(range(test_keep))
        test_clean = Subset(test_clean, test_idx)
        test_trigger = Subset(test_trigger, test_idx)

    return {
        "train_poisoned": train_poisoned,
        "train_clean": train_clean,
        "train_indexed": IndexedDataset(train_poisoned),
        "test_clean": test_clean,
        "test_trigger": test_trigger,
        "meta": {
            "dataset_name": dataset_name,
            "attack_name": attack_name,
            "num_classes": get_num_classes(dataset_name),
        },
    }


def build_dataloaders(
    datasets: Dict[str, Dataset],
    batch_size: int,
    num_workers: int,
    seed: Optional[int] = None,
    shuffle_train: bool = True,
) -> Dict[str, DataLoader]:
    pin = torch.cuda.is_available()
    g = None
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(int(seed))
    persistent = num_workers > 0

    def make(ds, shuffle: bool = False):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=persistent,
            worker_init_fn=seed_worker,
            generator=g,
        )

    return {
        "train": make(datasets["train_poisoned"], shuffle=shuffle_train),
        "train_clean": make(datasets["train_clean"], shuffle=False),
        "train_indexed": make(datasets["train_indexed"], shuffle=False),
        "test_clean": make(datasets["test_clean"], shuffle=False),
        "test_trigger": make(datasets["test_trigger"], shuffle=False),
    }
