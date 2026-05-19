from __future__ import annotations

from typing import Dict, Iterable, List
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


def build_resnet18(feature_extract: bool = True, finetune_layer4: bool = False, num_classes: int = 10):
    try:
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    except Exception:
        model = models.resnet18(pretrained=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    if feature_extract:
        freeze_all(model)
        unfreeze_head(model)
        if finetune_layer4:
            unfreeze_layer4(model)
    else:
        for p in model.parameters():
            p.requires_grad = True
    return model


def build_resnet18_cifar10(feature_extract: bool = True, finetune_layer4: bool = False, num_classes: int = 10):
    return build_resnet18(
        feature_extract=feature_extract,
        finetune_layer4=finetune_layer4,
        num_classes=num_classes,
    )


def freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def unfreeze_head(model: nn.Module) -> None:
    for p in model.fc.parameters():
        p.requires_grad = True


def unfreeze_layer4(model: nn.Module) -> None:
    for p in model.layer4.parameters():
        p.requires_grad = True


def set_trainable_by_name_prefix(model: nn.Module, prefixes: Iterable[str]) -> None:
    prefixes = tuple(prefixes)
    for name, p in model.named_parameters():
        if name.startswith(prefixes):
            p.requires_grad = True


def get_params_to_update(model) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def get_trainable_param_names(model) -> List[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def _compress_feature_map(x: torch.Tensor, out_hw: int) -> torch.Tensor:
    # Greatly reduce memory footprint for topology banking.
    # layer2: 4x4, layer3: 2x2, layer4: 1x1 preserves hierarchy while avoiding huge host RAM use.
    if out_hw <= 1:
        x = F.adaptive_avg_pool2d(x, (1, 1))
    else:
        x = F.adaptive_avg_pool2d(x, (out_hw, out_hw))
    return torch.flatten(x, 1)


def extract_resnet18_layer_features(model: nn.Module, x: torch.Tensor, layers) -> Dict[str, torch.Tensor]:
    out = {}
    m = model
    x = m.conv1(x)
    x = m.bn1(x)
    x = m.relu(x)
    x = m.maxpool(x)
    x = m.layer1(x)
    x = m.layer2(x)
    if 'layer2' in layers:
        out['layer2'] = _compress_feature_map(x, 4)   # 128*4*4 = 2048 dims
    x = m.layer3(x)
    if 'layer3' in layers:
        out['layer3'] = _compress_feature_map(x, 2)   # 256*2*2 = 1024 dims
    x = m.layer4(x)
    if 'layer4' in layers:
        out['layer4'] = _compress_feature_map(x, 1)   # 512 dims
    x = m.avgpool(x)
    x = torch.flatten(x, 1)
    if 'avgpool' in layers:
        out['avgpool'] = x
    return out
