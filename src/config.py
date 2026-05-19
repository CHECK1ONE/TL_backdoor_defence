
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import torch

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
CKPT_DIR = PROJECT_ROOT / "checkpoints"

BATCH_SIZE = 256
NUM_WORKERS = 2
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9
DOWNLOAD = True
FEATURE_EXTRACT = True
FINETUNE_LAYER4 = True
NUM_CLASSES = 10
DATASET_NAME = "cifar10"
ATTACK_NAME = "badnets"
BADNETS_ENABLED = True
POISON_RATE = 0.05
TARGET_LABEL = 0
TRIGGER_SIZE = 4
TRIGGER_VALUE = 1.0

@dataclass
class TrainConfig:
    seed: int = SEED
    batch_size: int = BATCH_SIZE
    num_workers: int = NUM_WORKERS
    epochs: int = EPOCHS
    lr: float = LR
    momentum: float = MOMENTUM
    weight_decay: float = WEIGHT_DECAY
    download: bool = DOWNLOAD
    dataset_name: str = DATASET_NAME
    attack_name: str = ATTACK_NAME
    feature_extract: bool = FEATURE_EXTRACT
    finetune_layer4: bool = FINETUNE_LAYER4
    poison_enabled: bool = BADNETS_ENABLED
    poison_rate: float = POISON_RATE
    target_label: int = TARGET_LABEL
    trigger_size: int = TRIGGER_SIZE
    trigger_value: float = TRIGGER_VALUE
    exp_name: str = 'badnets_baseline'
    subset_size: int = 0
    num_classes: int = NUM_CLASSES
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    def to_dict(self):
        return asdict(self)

@dataclass
class EvalConfig:
    seed: int = SEED
    batch_size: int = BATCH_SIZE
    num_workers: int = NUM_WORKERS
    download: bool = DOWNLOAD
    dataset_name: str = DATASET_NAME
    attack_name: str = ATTACK_NAME
    poison_rate: float = POISON_RATE
    target_label: int = TARGET_LABEL
    trigger_size: int = TRIGGER_SIZE
    trigger_value: float = TRIGGER_VALUE
    subset_size: int = 0
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    def to_dict(self):
        return asdict(self)

@dataclass
class DefenseArgs:
    backdoor_checkpoint: str = ""
    seed: int = 42
    batch_size: int = 64
    defense_num_workers: int = 0
    dataset_name: str = DATASET_NAME
    attack_name: str = ATTACK_NAME
    warmup_epochs: int = 0
    defense_epochs: int = 10
    lr: float = 2e-4
    weight_decay: float = 5e-4
    seed_ratio: float = 0.008
    seed_neighbor_k: int = 12
    max_clean_pool_ratio: float = 0.08
    expand_every: int = 4
    expand_per_class: float = 0.006
    retain_ratio: float = 0.90
    channel_score_batches: int = 6
    channel_beta: float = 1.20
    poison_rate: float = 0.05
    target_label: int = 0
    trigger_size: int = 4
    trigger_value: float = 1.0
    exp_name: str = "pact_tl_badnets_v6"
    subset_size: int = 0
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    feature_extract: bool = True
    finetune_layer4: bool = True
    num_classes: int = 10
    topology_layers: tuple[str, ...] = ("layer2", "layer3", "layer4", "avgpool")
    channel_modules: tuple[str, ...] = (
        "layer4.0.conv1", "layer4.0.conv2", "layer4.1.conv1", "layer4.1.conv2"
    )
    label_smoothing: float = 0.03
    consistency_weight: float = 0.15
    corner_mask_size: int = 4
    anti_trigger_weight: float = 0.90
    target_suppression_weight: float = 0.60
    trigger_jitter: int = 1
    global_view_mix_ratio: float = 0.35
    blended_expand_every: int = 2
    blended_expand_per_class: float = 0.012
    blended_min_candidate_conf: float = 0.58
    blended_min_candidate_margin: float = 0.40
    blended_min_topology_local: float = 0.08
    blended_min_topology_guard: float = 0.58
    blended_min_expand_score: float = 0.54
    blended_asr_gate: float = 1.01
    blended_expansion_tolerance: float = 0.03
    blended_guard_weight: float = 0.40
    blended_local_weight: float = 0.20
    blended_conf_weight: float = 0.25
    blended_margin_weight: float = 0.15
    blended_pool_prune_quantile: float = 0.10
    blended_pool_prune_min_score: float = 0.50
    blended_pool_prune_delay_epochs: int = 10
    blended_late_expand_per_class: float = 0.006
    blended_late_phase_start_epoch: int = 10
    blended_late_pool_prune_quantile: float = 0.18
    blended_late_pool_prune_min_score: float = 0.54
    blended_global_consistency_weight: float = 0.28
    blended_late_global_consistency_weight: float = 0.36
    blended_anti_trigger_weight: float = 1.00
    blended_late_anti_trigger_weight: float = 1.20
    blended_target_suppression_weight: float = 0.75
    blended_late_target_suppression_weight: float = 0.95
    blended_model_select_asr_weight: float = 0.90
    blended_strong_trigger_scale: float = 1.50
    blended_strong_trigger_aux_weight: float = 0.60
    gtsrb_badnets_seed_ratio: float = 0.012
    gtsrb_badnets_max_clean_pool_ratio: float = 0.12
    gtsrb_badnets_expand_every: int = 2
    gtsrb_badnets_expand_per_class: float = 0.018
    gtsrb_badnets_expansion_tolerance: float = 0.03
    gtsrb_badnets_asr_gate: float = 0.75
    gtsrb_badnets_corner_mask_size: int = 8
    gtsrb_badnets_anti_trigger_weight: float = 1.25
    gtsrb_badnets_target_suppression_weight: float = 0.95
    gtsrb_badnets_consistency_weight: float = 0.24
    gtsrb_badnets_strong_trigger_scale: float = 1.50
    gtsrb_badnets_strong_trigger_aux_weight: float = 0.50
    gtsrb_badnets_jitter: int = 2
    gtsrb_badnets_jitter_aux_weight: float = 0.35
    gtsrb_badnets_pool_prune_delay_epochs: int = 8
    gtsrb_badnets_pool_prune_quantile: float = 0.18
    gtsrb_badnets_pool_prune_min_score: float = 0.55
    gtsrb_badnets_guard_weight: float = 0.42
    gtsrb_badnets_local_weight: float = 0.08
    gtsrb_badnets_conf_weight: float = 0.28
    gtsrb_badnets_margin_weight: float = 0.22
    gtsrb_badnets_min_candidate_conf: float = 0.56
    gtsrb_badnets_min_candidate_margin: float = 0.40
    gtsrb_badnets_min_topology_local: float = 0.06
    gtsrb_badnets_min_topology_guard: float = 0.56
    gtsrb_badnets_min_expand_score: float = 0.52
    min_candidate_conf: float = 0.78
    min_candidate_margin: float = 0.66
    min_topology_local: float = 0.12
    min_topology_guard: float = 0.76
    min_expand_score: float = 0.68
    expansion_tolerance: float = 0.010
    asr_gate: float = 0.42
    pool_prune_quantile: float = 0.25
    pool_prune_min_score: float = 0.62

    def to_dict(self):
        return asdict(self)
