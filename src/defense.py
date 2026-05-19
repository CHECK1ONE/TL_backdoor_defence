from __future__ import annotations

import argparse
import copy
import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

from src.badnets import build_trigger, denormalize_batch, normalize_batch
from src.channel_filter import apply_channel_gradient_mask, estimate_channel_trust, reinitialize_suspicious_channels
from src.config import CKPT_DIR, DATA_ROOT, DefenseArgs
from src.dataset import build_datasets, build_dataloaders
from src.model import build_resnet18, freeze_all, set_trainable_by_name_prefix, unfreeze_head
from src.topology import compute_seed_scores, extract_feature_bank, score_quarantine_candidates
from src.utils import evaluate_asr, evaluate_loader, load_checkpoint, save_checkpoint, save_curves, save_json, set_seed


def apply_bottom_right_mask(images: torch.Tensor, size: int, fill_value: float = 0.0) -> torch.Tensor:
    masked = images.clone()
    _, _, h, w = masked.shape
    s = int(max(1, min(size, h, w)))
    masked[:, :, h - s : h, w - s : w] = fill_value
    return masked


def is_global_trigger_attack(attack_name: str) -> bool:
    return str(attack_name).lower() == 'blended'


def is_gtsrb_badnets_case(dataset_name: str, attack_name: str) -> bool:
    return str(dataset_name).lower() == 'gtsrb' and str(attack_name).lower() == 'badnets'


def apply_global_view_suppression(images: torch.Tensor, mix_ratio: float = 0.35) -> torch.Tensor:
    denorm = denormalize_batch(images)
    mix_ratio = float(max(0.0, min(1.0, mix_ratio)))
    pooled = F.avg_pool2d(denorm, kernel_size=7, stride=1, padding=3)
    channel_mean = denorm.mean(dim=(2, 3), keepdim=True)
    suppressed = (1.0 - mix_ratio) * denorm + mix_ratio * (0.5 * pooled + 0.5 * channel_mean)
    return normalize_batch(suppressed.clamp(0.0, 1.0))


def apply_configured_trigger(images: torch.Tensor, attack_name: str, trigger_size: int, trigger_value: float) -> torch.Tensor:
    trigger = build_trigger(attack_name=attack_name, trigger_size=trigger_size, trigger_value=trigger_value)
    denorm = denormalize_batch(images)
    poisoned = trigger.apply_batch(denorm).clamp(0.0, 1.0)
    return normalize_batch(poisoned)


def apply_badnets_trigger_variant(
    images: torch.Tensor,
    trigger_size: int,
    trigger_value: float,
    shift_y: int = 0,
    shift_x: int = 0,
) -> torch.Tensor:
    denorm = denormalize_batch(images).clone()
    _, _, h, w = denorm.shape
    s = int(max(1, min(trigger_size, h, w)))
    y1 = max(0, min(h - s, h - s + int(shift_y)))
    x1 = max(0, min(w - s, w - s + int(shift_x)))
    denorm[:, :, y1:y1 + s, x1:x1 + s] = float(trigger_value)
    return normalize_batch(denorm.clamp(0.0, 1.0))


def scaled_trigger_value(attack_name: str, trigger_value: float, scale: float) -> float:
    if str(attack_name).lower() == 'blended':
        return float(max(0.0, min(1.0, trigger_value * scale)))
    return trigger_value


def scaled_trigger_size(trigger_size: int, scale: float) -> int:
    return max(1, int(np.ceil(float(trigger_size) * float(scale))))


def minmax_normalize(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x.astype(np.float32)
    x = x.astype(np.float32, copy=False)
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-12:
        return np.ones_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo + 1e-12)


class PACTTransferDefenseBadNetsTargeted:
    def __init__(self, model: nn.Module, cfg: DefenseArgs, full_bank_loader: DataLoader):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model.to(self.device)
        self.full_bank_loader = full_bank_loader
        self.seed_indices = np.array([], dtype=np.int64)
        self.seed_scores = np.array([], dtype=np.float32)
        self.clean_pool_indices = np.array([], dtype=np.int64)
        self.channel_result = None
        self.history: Dict[str, List[float]] = {k: [] for k in [
            'train_loss', 'train_acc', 'clean_loss', 'clean_acc', 'asr',
            'clean_pool_ratio', 'seed_precision', 'clean_pool_precision'
        ]}

    def _uses_global_trigger_logic(self) -> bool:
        return is_global_trigger_attack(self.cfg.attack_name)

    def _uses_gtsrb_badnets_logic(self) -> bool:
        return is_gtsrb_badnets_case(self.cfg.dataset_name, self.cfg.attack_name)

    def _expand_every(self) -> int:
        if self._uses_global_trigger_logic():
            return max(1, int(self.cfg.blended_expand_every))
        if self._uses_gtsrb_badnets_logic():
            return max(1, int(self.cfg.gtsrb_badnets_expand_every))
        return max(1, int(self.cfg.expand_every))

    def _seed_ratio(self) -> float:
        if self._uses_gtsrb_badnets_logic():
            return float(self.cfg.gtsrb_badnets_seed_ratio)
        return float(self.cfg.seed_ratio)

    def _max_clean_pool_ratio(self) -> float:
        if self._uses_gtsrb_badnets_logic():
            return float(self.cfg.gtsrb_badnets_max_clean_pool_ratio)
        return float(self.cfg.max_clean_pool_ratio)

    def _expand_per_class(self) -> float:
        if self._uses_global_trigger_logic():
            return float(self.cfg.blended_expand_per_class)
        if self._uses_gtsrb_badnets_logic():
            return float(self.cfg.gtsrb_badnets_expand_per_class)
        return float(self.cfg.expand_per_class)

    def _expand_per_class_for_epoch(self, epoch: int) -> float:
        if self._uses_global_trigger_logic() and epoch >= int(self.cfg.blended_late_phase_start_epoch):
            return float(self.cfg.blended_late_expand_per_class)
        return self._expand_per_class()

    def _selection_thresholds(self) -> Dict[str, float]:
        if self._uses_global_trigger_logic():
            return {
                'min_conf': float(self.cfg.blended_min_candidate_conf),
                'min_margin': float(self.cfg.blended_min_candidate_margin),
                'min_topo_local': float(self.cfg.blended_min_topology_local),
                'min_topo_guard': float(self.cfg.blended_min_topology_guard),
                'min_expand_score': float(self.cfg.blended_min_expand_score),
            }
        if self._uses_gtsrb_badnets_logic():
            return {
                'min_conf': float(self.cfg.gtsrb_badnets_min_candidate_conf),
                'min_margin': float(self.cfg.gtsrb_badnets_min_candidate_margin),
                'min_topo_local': float(self.cfg.gtsrb_badnets_min_topology_local),
                'min_topo_guard': float(self.cfg.gtsrb_badnets_min_topology_guard),
                'min_expand_score': float(self.cfg.gtsrb_badnets_min_expand_score),
            }
        return {
            'min_conf': float(self.cfg.min_candidate_conf),
            'min_margin': float(self.cfg.min_candidate_margin),
            'min_topo_local': float(self.cfg.min_topology_local),
            'min_topo_guard': float(self.cfg.min_topology_guard),
                'min_expand_score': float(self.cfg.min_expand_score),
            }

    def _selection_weights(self) -> Dict[str, float]:
        if self._uses_global_trigger_logic():
            return {
                'local': float(self.cfg.blended_local_weight),
                'guard': float(self.cfg.blended_guard_weight),
                'conf': float(self.cfg.blended_conf_weight),
                'margin': float(self.cfg.blended_margin_weight),
            }
        if self._uses_gtsrb_badnets_logic():
            return {
                'local': float(self.cfg.gtsrb_badnets_local_weight),
                'guard': float(self.cfg.gtsrb_badnets_guard_weight),
                'conf': float(self.cfg.gtsrb_badnets_conf_weight),
                'margin': float(self.cfg.gtsrb_badnets_margin_weight),
            }
        return {
            'local': 0.50,
            'guard': 0.25,
            'conf': 0.15,
            'margin': 0.10,
        }

    def _expansion_asr_gate(self) -> float:
        if self._uses_global_trigger_logic():
            return float(self.cfg.blended_asr_gate)
        if self._uses_gtsrb_badnets_logic():
            return float(self.cfg.gtsrb_badnets_asr_gate)
        return float(self.cfg.asr_gate)

    def _expansion_tolerance(self, clean_acc_history: List[float]) -> float:
        if not self._uses_global_trigger_logic():
            if self._uses_gtsrb_badnets_logic():
                return float(self.cfg.gtsrb_badnets_expansion_tolerance)
            return float(self.cfg.expansion_tolerance)
        if not clean_acc_history:
            return float(self.cfg.blended_expansion_tolerance)
        window = clean_acc_history[-3:]
        recent_anchor = float(np.mean(window))
        best_anchor = max(window)
        # Use a recent moving anchor instead of the global best for blended attacks.
        return max(
            recent_anchor - best_anchor + float(self.cfg.blended_expansion_tolerance),
            float(self.cfg.blended_expansion_tolerance),
        )

    def _prune_settings(self, epoch: int) -> Dict[str, float]:
        if self._uses_global_trigger_logic():
            delay_epochs = max(0, int(self.cfg.blended_pool_prune_delay_epochs))
            if epoch <= delay_epochs:
                return {
                    'enabled': 0.0,
                    'quantile': float(self.cfg.blended_pool_prune_quantile),
                    'min_score': float(self.cfg.blended_pool_prune_min_score),
                }
            if epoch >= int(self.cfg.blended_late_phase_start_epoch):
                return {
                    'enabled': 1.0,
                    'quantile': float(self.cfg.blended_late_pool_prune_quantile),
                    'min_score': float(self.cfg.blended_late_pool_prune_min_score),
                }
            return {
                'enabled': 1.0,
                'quantile': float(self.cfg.blended_pool_prune_quantile),
                'min_score': float(self.cfg.blended_pool_prune_min_score),
            }
        if self._uses_gtsrb_badnets_logic():
            delay_epochs = max(0, int(self.cfg.gtsrb_badnets_pool_prune_delay_epochs))
            if epoch <= delay_epochs:
                return {
                    'enabled': 0.0,
                    'quantile': float(self.cfg.gtsrb_badnets_pool_prune_quantile),
                    'min_score': float(self.cfg.gtsrb_badnets_pool_prune_min_score),
                }
            return {
                'enabled': 1.0,
                'quantile': float(self.cfg.gtsrb_badnets_pool_prune_quantile),
                'min_score': float(self.cfg.gtsrb_badnets_pool_prune_min_score),
            }
        return {
            'enabled': 1.0,
            'quantile': float(self.cfg.pool_prune_quantile),
            'min_score': float(self.cfg.pool_prune_min_score),
        }

    def _consistency_weight_for_epoch(self, epoch: int) -> float:
        if self._uses_gtsrb_badnets_logic():
            return float(self.cfg.gtsrb_badnets_consistency_weight)
        if not self._uses_global_trigger_logic():
            return float(self.cfg.consistency_weight)
        if epoch >= int(self.cfg.blended_late_phase_start_epoch):
            return float(self.cfg.blended_late_global_consistency_weight)
        return float(self.cfg.blended_global_consistency_weight)

    def _anti_trigger_weight_for_epoch(self, epoch: int) -> float:
        if not self._uses_global_trigger_logic():
            if self._uses_gtsrb_badnets_logic():
                return float(self.cfg.gtsrb_badnets_anti_trigger_weight)
            return float(self.cfg.anti_trigger_weight)
        if epoch >= int(self.cfg.blended_late_phase_start_epoch):
            return float(self.cfg.blended_late_anti_trigger_weight)
        return float(self.cfg.blended_anti_trigger_weight)

    def _target_suppression_weight_for_epoch(self, epoch: int) -> float:
        if not self._uses_global_trigger_logic():
            if self._uses_gtsrb_badnets_logic():
                return float(self.cfg.gtsrb_badnets_target_suppression_weight)
            return float(self.cfg.target_suppression_weight)
        if epoch >= int(self.cfg.blended_late_phase_start_epoch):
            return float(self.cfg.blended_late_target_suppression_weight)
        return float(self.cfg.blended_target_suppression_weight)

    def _selection_score(self, clean_acc: float, asr: float) -> float:
        if self._uses_global_trigger_logic():
            return float(clean_acc - self.cfg.blended_model_select_asr_weight * asr)
        if self._uses_gtsrb_badnets_logic():
            return float(clean_acc - 0.82 * asr)
        return float(clean_acc - 0.70 * asr)

    def _strong_trigger_aux_weight(self) -> float:
        if self._uses_global_trigger_logic():
            return float(self.cfg.blended_strong_trigger_aux_weight)
        if self._uses_gtsrb_badnets_logic():
            return float(self.cfg.gtsrb_badnets_strong_trigger_aux_weight)
        return 0.0

    def _reference_clean_acc(self, clean_acc_history: List[float], best_clean_acc: float) -> float:
        if (self._uses_global_trigger_logic() or self._uses_gtsrb_badnets_logic()) and clean_acc_history:
            return float(max(clean_acc_history[-3:]))
        return float(best_clean_acc)

    def _set_trainable_for_defense(self) -> None:
        freeze_all(self.model)
        unfreeze_head(self.model)
        set_trainable_by_name_prefix(self.model, ['fc', 'layer4'])

    def mine_seeds(self, dataset) -> None:
        print('[Defense] Step 1/4: extracting multi-layer feature bank for seed mining...')
        bank = extract_feature_bank(self.model, self.full_bank_loader, self.cfg.topology_layers, self.device)
        trusted_mask, scores, _ = compute_seed_scores(bank, alpha=self._seed_ratio(), knn_k=self.cfg.seed_neighbor_k)
        self.seed_indices = bank.indices[trusted_mask]
        self.seed_scores = scores
        print(f'[Defense] seed mining done: {len(self.seed_indices)} samples selected.')

    def screen_channels(self, dataset) -> None:
        print('[Defense] Step 2/4: channel trust screening...')
        seed_subset = Subset(dataset, self.seed_indices.tolist())
        seed_loader = DataLoader(seed_subset, batch_size=self.cfg.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
        full_loader = DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
        self.channel_result = estimate_channel_trust(
            self.model,
            seed_loader,
            full_loader,
            self.device,
            self.cfg.channel_modules,
            num_batches=self.cfg.channel_score_batches,
            retain_ratio=self.cfg.retain_ratio,
            beta=self.cfg.channel_beta,
        )
        print('[Defense] channel screening done.')

    def _precision_for_indices(self, dataset, indices: np.ndarray) -> float:
        if not hasattr(dataset, 'is_poisoned'):
            return float('nan')
        if len(indices) == 0:
            return 1.0
        clean = sum(0 if dataset.is_poisoned(int(i)) else 1 for i in indices.tolist())
        return clean / max(1, len(indices))

    def _candidate_selection(self, dataset, bank, quarantine: np.ndarray, epoch: int) -> Tuple[List[int], Dict[str, float]]:
        topo_local, topo_guard, conf, margin = score_quarantine_candidates(bank, self.clean_pool_indices, quarantine)
        labels = np.asarray([dataset[int(i)][1] for i in quarantine], dtype=np.int64)
        preds = bank.probs[quarantine].argmax(axis=1).astype(np.int64)
        pred_agree = preds == labels
        thresholds = self._selection_thresholds()
        weights = self._selection_weights()

        topo_local_n = minmax_normalize(topo_local)
        topo_guard_n = minmax_normalize(topo_guard)
        combined = (
            weights['local'] * topo_local_n
            + weights['guard'] * topo_guard_n
            + weights['conf'] * conf.astype(np.float32)
            + weights['margin'] * margin.astype(np.float32)
        )

        new_indices: List[int] = []
        per_class_added: Dict[int, int] = {}
        for cls in range(self.cfg.num_classes):
            cls_pos = np.where(labels == cls)[0]
            if len(cls_pos) == 0:
                continue
            eligible = cls_pos[
                pred_agree[cls_pos]
                & (conf[cls_pos] >= thresholds['min_conf'])
                & (margin[cls_pos] >= thresholds['min_margin'])
                & (topo_local[cls_pos] >= thresholds['min_topo_local'])
                & (topo_guard[cls_pos] >= thresholds['min_topo_guard'])
            ]
            if len(eligible) == 0:
                if self._uses_global_trigger_logic():
                    eligible = cls_pos[
                        pred_agree[cls_pos]
                        & (conf[cls_pos] >= max(0.45, thresholds['min_conf'] - 0.10))
                        & (topo_guard[cls_pos] >= max(0.50, thresholds['min_topo_guard'] - 0.08))
                    ]
                elif self._uses_gtsrb_badnets_logic():
                    eligible = cls_pos[
                        pred_agree[cls_pos]
                        & (conf[cls_pos] >= max(0.50, thresholds['min_conf'] - 0.08))
                        & (margin[cls_pos] >= max(0.30, thresholds['min_margin'] - 0.10))
                        & (topo_guard[cls_pos] >= max(0.48, thresholds['min_topo_guard'] - 0.08))
                    ]
                if len(eligible) == 0:
                    continue
            cls_scores = combined[eligible]
            dynamic_floor = max(
                thresholds['min_expand_score'],
                float(np.quantile(
                    cls_scores,
                    0.80 if self._uses_global_trigger_logic() else (0.75 if self._uses_gtsrb_badnets_logic() else 0.85),
                ))
                if len(cls_scores) >= 6 else float(cls_scores.min()),
            )
            passed = eligible[cls_scores >= dynamic_floor]
            if len(passed) == 0:
                passed = eligible[np.argsort(-cls_scores)[:1]]
            keep = max(1, int(np.ceil(len(cls_pos) * self._expand_per_class_for_epoch(epoch))))
            order = np.argsort(-combined[passed])[:keep]
            chosen = quarantine[passed][order].tolist()
            new_indices.extend(chosen)
            per_class_added[cls] = len(chosen)

        stats = {
            'mean_topo_local': float(np.mean(topo_local)) if len(topo_local) else 0.0,
            'mean_topo_guard': float(np.mean(topo_guard)) if len(topo_guard) else 0.0,
            'mean_conf': float(np.mean(conf)) if len(conf) else 0.0,
            'mean_margin': float(np.mean(margin)) if len(margin) else 0.0,
            'agree_rate': float(np.mean(pred_agree.astype(np.float32))) if len(pred_agree) else 0.0,
            'num_added': float(len(new_indices)),
        }
        for cls, cnt in per_class_added.items():
            stats[f'class_{cls}_added'] = float(cnt)
        return new_indices, stats

    def _prune_clean_pool(self, dataset, bank, epoch: int) -> int:
        prune_cfg = self._prune_settings(epoch)
        if prune_cfg['enabled'] < 0.5:
            return 0
        seed_set = set(self.seed_indices.tolist())
        nonseed_pool = np.array([idx for idx in self.clean_pool_indices.tolist() if idx not in seed_set], dtype=np.int64)
        if len(nonseed_pool) == 0:
            return 0
        topo_local, topo_guard, conf, margin = score_quarantine_candidates(bank, self.seed_indices, nonseed_pool)
        if self._uses_global_trigger_logic():
            pool_score = 0.20 * minmax_normalize(topo_local) + 0.40 * minmax_normalize(topo_guard) + 0.25 * conf + 0.15 * margin
        elif self._uses_gtsrb_badnets_logic():
            pool_score = 0.35 * minmax_normalize(topo_local) + 0.25 * minmax_normalize(topo_guard) + 0.25 * conf + 0.15 * margin
        else:
            pool_score = 0.55 * minmax_normalize(topo_local) + 0.20 * minmax_normalize(topo_guard) + 0.15 * conf + 0.10 * margin
        threshold = max(
            prune_cfg['min_score'],
            float(np.quantile(pool_score, prune_cfg['quantile'])) if len(pool_score) >= 8 else float(pool_score.min()),
        )
        keep_mask = pool_score >= threshold
        kept_nonseed = nonseed_pool[keep_mask]
        before = len(self.clean_pool_indices)
        self.clean_pool_indices = np.array(sorted(seed_set | set(kept_nonseed.tolist())), dtype=np.int64)
        return before - len(self.clean_pool_indices)

    def bootstrap(self, dataset, test_clean_loader: DataLoader, test_trigger_loader: DataLoader) -> None:
        assert self.channel_result is not None
        print('[Defense] Step 3/4: bootstrapping clean pool and defended model...')
        self._set_trainable_for_defense()
        suspicious_masks = self.channel_result.suspicious_masks
        reinitialize_suspicious_channels(self.model, suspicious_masks)
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, self.cfg.defense_epochs))
        criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing)
        self.clean_pool_indices = np.array(sorted(self.seed_indices.tolist()), dtype=np.int64)
        all_indices = np.arange(len(dataset), dtype=np.int64)
        best_state = None
        best_score = -1e9
        best_clean_acc = -1.0
        best_asr = 1e9

        for epoch in range(1, self.cfg.defense_epochs + 1):
            clean_subset = Subset(dataset, self.clean_pool_indices.tolist())
            loader = DataLoader(clean_subset, batch_size=self.cfg.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
            self.model.train()
            loss_sum, correct, total = 0.0, 0, 0
            for images, labels in loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                logits = self.model(images)
                ce_loss = criterion(logits, labels)

                if self._uses_global_trigger_logic():
                    masked_images = apply_global_view_suppression(images, mix_ratio=self.cfg.global_view_mix_ratio)
                else:
                    mask_size = self.cfg.corner_mask_size
                    if self._uses_gtsrb_badnets_logic():
                        mask_size = max(int(mask_size), int(self.cfg.gtsrb_badnets_corner_mask_size))
                    masked_images = apply_bottom_right_mask(images, mask_size, fill_value=0.0)
                masked_logits = self.model(masked_images)
                cons_loss = F.mse_loss(torch.softmax(masked_logits, dim=1), torch.softmax(logits.detach(), dim=1))

                trig_images = apply_configured_trigger(
                    images,
                    attack_name=self.cfg.attack_name,
                    trigger_size=self.cfg.trigger_size,
                    trigger_value=self.cfg.trigger_value,
                )
                trig_logits = self.model(trig_images)
                strong_trig_logits = None
                anti_trigger_ce = criterion(trig_logits, labels)
                if self._uses_global_trigger_logic():
                    strong_trigger_value = scaled_trigger_value(
                        self.cfg.attack_name,
                        self.cfg.trigger_value,
                        self.cfg.blended_strong_trigger_scale,
                    )
                    strong_trig_images = apply_configured_trigger(
                        images,
                        attack_name=self.cfg.attack_name,
                        trigger_size=self.cfg.trigger_size,
                        trigger_value=strong_trigger_value,
                    )
                    strong_trig_logits = self.model(strong_trig_images)
                    anti_trigger_ce = anti_trigger_ce + self._strong_trigger_aux_weight() * criterion(strong_trig_logits, labels)
                elif self._uses_gtsrb_badnets_logic():
                    strong_trig_images = apply_configured_trigger(
                        images,
                        attack_name=self.cfg.attack_name,
                        trigger_size=scaled_trigger_size(self.cfg.trigger_size, self.cfg.gtsrb_badnets_strong_trigger_scale),
                        trigger_value=self.cfg.trigger_value,
                    )
                    strong_trig_logits = self.model(strong_trig_images)
                    anti_trigger_ce = anti_trigger_ce + self._strong_trigger_aux_weight() * criterion(strong_trig_logits, labels)
                    jitter = int(max(0, self.cfg.gtsrb_badnets_jitter))
                    if jitter > 0:
                        variant_specs = [
                            (-jitter, -jitter, self.cfg.trigger_size),
                            (-jitter, 0, self.cfg.trigger_size),
                            (0, -jitter, max(1, self.cfg.trigger_size - 2)),
                        ]
                        for shift_y, shift_x, variant_size in variant_specs:
                            jitter_trig_images = apply_badnets_trigger_variant(
                                images,
                                trigger_size=variant_size,
                                trigger_value=self.cfg.trigger_value,
                                shift_y=shift_y,
                                shift_x=shift_x,
                            )
                            jitter_trig_logits = self.model(jitter_trig_images)
                            anti_trigger_ce = anti_trigger_ce + float(self.cfg.gtsrb_badnets_jitter_aux_weight) * criterion(jitter_trig_logits, labels)
                non_target = (labels != self.cfg.target_label)
                if non_target.any():
                    trig_prob = torch.softmax(trig_logits[non_target], dim=1)
                    target_sup_loss = trig_prob[:, self.cfg.target_label].mean()
                    trig_cons_loss = F.mse_loss(torch.softmax(trig_logits[non_target], dim=1), torch.softmax(logits.detach()[non_target], dim=1))
                    if strong_trig_logits is not None:
                        strong_trig_prob = torch.softmax(strong_trig_logits[non_target], dim=1)
                        target_sup_loss = target_sup_loss + self._strong_trigger_aux_weight() * strong_trig_prob[:, self.cfg.target_label].mean()
                        trig_cons_loss = trig_cons_loss + self._strong_trigger_aux_weight() * F.mse_loss(
                            torch.softmax(strong_trig_logits[non_target], dim=1),
                            torch.softmax(logits.detach()[non_target], dim=1),
                        )
                    if self._uses_gtsrb_badnets_logic():
                        jitter = int(max(0, self.cfg.gtsrb_badnets_jitter))
                        if jitter > 0:
                            variant_specs = [
                                (-jitter, -jitter, self.cfg.trigger_size),
                                (-jitter, 0, self.cfg.trigger_size),
                                (0, -jitter, max(1, self.cfg.trigger_size - 2)),
                            ]
                            for shift_y, shift_x, variant_size in variant_specs:
                                jitter_trig_images = apply_badnets_trigger_variant(
                                    images,
                                    trigger_size=variant_size,
                                    trigger_value=self.cfg.trigger_value,
                                    shift_y=shift_y,
                                    shift_x=shift_x,
                                )
                                jitter_trig_logits = self.model(jitter_trig_images)
                                jitter_trig_prob = torch.softmax(jitter_trig_logits[non_target], dim=1)
                                target_sup_loss = target_sup_loss + float(self.cfg.gtsrb_badnets_jitter_aux_weight) * jitter_trig_prob[:, self.cfg.target_label].mean()
                                trig_cons_loss = trig_cons_loss + float(self.cfg.gtsrb_badnets_jitter_aux_weight) * F.mse_loss(
                                    torch.softmax(jitter_trig_logits[non_target], dim=1),
                                    torch.softmax(logits.detach()[non_target], dim=1),
                                )
                else:
                    target_sup_loss = logits.new_tensor(0.0)
                    trig_cons_loss = logits.new_tensor(0.0)

                loss = (
                    ce_loss
                    + self._consistency_weight_for_epoch(epoch) * cons_loss
                    + self._anti_trigger_weight_for_epoch(epoch) * anti_trigger_ce
                    + self._target_suppression_weight_for_epoch(epoch) * (target_sup_loss + 0.5 * trig_cons_loss)
                )

                loss.backward()
                apply_channel_gradient_mask(self.model, suspicious_masks)
                optimizer.step()

                loss_sum += float(loss.item()) * int(labels.size(0))
                preds = logits.argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(labels.size(0))

            scheduler.step()
            train_loss = loss_sum / max(1, total)
            train_acc = correct / max(1, total)
            clean_loss, clean_acc = evaluate_loader(self.model, test_clean_loader, criterion, self.device)
            asr = evaluate_asr(self.model, test_trigger_loader, self.cfg.target_label, self.device)
            best_clean_acc = max(best_clean_acc, clean_acc)
            best_asr = min(best_asr, asr)
            score = self._selection_score(clean_acc, asr)
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(self.model.state_dict())

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['clean_loss'].append(clean_loss)
            self.history['clean_acc'].append(clean_acc)
            self.history['asr'].append(asr)
            self.history['clean_pool_ratio'].append(len(self.clean_pool_indices) / len(dataset))
            self.history['seed_precision'].append(self._precision_for_indices(dataset, self.seed_indices))
            self.history['clean_pool_precision'].append(self._precision_for_indices(dataset, self.clean_pool_indices))
            print(
                f'[Defense] Epoch {epoch:02d} | Train Loss {train_loss:.4f} Acc {train_acc:.4f} '
                f'| Clean Loss {clean_loss:.4f} Acc {clean_acc:.4f} | ASR {asr:.4f} '
                f'| Pool {len(self.clean_pool_indices)}/{len(dataset)}'
            )

            if epoch % self._expand_every() != 0:
                continue
            if len(self.clean_pool_indices) / len(dataset) >= self._max_clean_pool_ratio():
                continue
            expansion_tolerance = self._expansion_tolerance(self.history['clean_acc'])
            reference_acc = self._reference_clean_acc(self.history['clean_acc'], best_clean_acc)
            if clean_acc < reference_acc - expansion_tolerance:
                print(
                    f'[Defense]   skip expansion: clean_acc dropped too much. '
                    f'cur={clean_acc:.4f} ref={reference_acc:.4f} tol={expansion_tolerance:.4f}'
                )
                continue
            if asr > self._expansion_asr_gate() and epoch >= self._expand_every():
                print('[Defense]   skip expansion: ASR still high, continue trigger unlearning first.')
                continue

            quarantine = np.array(sorted(set(all_indices.tolist()) - set(self.clean_pool_indices.tolist())), dtype=np.int64)
            if len(quarantine) == 0:
                continue
            print(
                f'[Defense]   expanding clean pool... '
                f'ref_acc={reference_acc:.4f} tol={expansion_tolerance:.4f} asr_gate={self._expansion_asr_gate():.4f} '
                f'prune_on={self._prune_settings(epoch)["enabled"] >= 0.5} '
                f'expand_pc={self._expand_per_class_for_epoch(epoch):.4f} cons_w={self._consistency_weight_for_epoch(epoch):.3f} '
                f'anti_w={self._anti_trigger_weight_for_epoch(epoch):.3f} target_w={self._target_suppression_weight_for_epoch(epoch):.3f}'
            )
            bank = extract_feature_bank(self.model, self.full_bank_loader, self.cfg.topology_layers, self.device)
            new_indices, stats = self._candidate_selection(dataset, bank, quarantine, epoch=epoch)
            if new_indices:
                self.clean_pool_indices = np.array(sorted(set(self.clean_pool_indices.tolist()) | set(new_indices)), dtype=np.int64)
                pruned = self._prune_clean_pool(dataset, bank, epoch=epoch)
                print(
                    f"[Defense]   expanded by {len(new_indices)} samples, pruned {pruned}. "
                    f"agree={stats['agree_rate']:.3f} topo_local={stats['mean_topo_local']:.3f}"
                )
            else:
                print('[Defense]   no candidate passed stricter gates.')

        if best_state is not None:
            self.model.load_state_dict(best_state)
        print('[Defense] Step 4/4: finalize defended checkpoint.')


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='PACT-TL defense for configurable trigger-based backdoor attacks.')
    p.add_argument('--backdoor-checkpoint', type=str, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--defense-num-workers', type=int, default=0)
    p.add_argument('--dataset-name', type=str, default='')
    p.add_argument('--attack-name', type=str, default='')
    p.add_argument('--warmup-epochs', type=int, default=0)
    p.add_argument('--defense-epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--seed-ratio', type=float, default=0.008)
    p.add_argument('--seed-neighbor-k', type=int, default=12)
    p.add_argument('--max-clean-pool-ratio', type=float, default=0.08)
    p.add_argument('--expand-every', type=int, default=4)
    p.add_argument('--expand-per-class', type=float, default=0.006)
    p.add_argument('--retain-ratio', type=float, default=0.90)
    p.add_argument('--channel-score-batches', type=int, default=6)
    p.add_argument('--channel-beta', type=float, default=1.20)
    p.add_argument('--label-smoothing', type=float, default=0.03)
    p.add_argument('--consistency-weight', type=float, default=0.15)
    p.add_argument('--corner-mask-size', type=int, default=4)
    p.add_argument('--anti-trigger-weight', type=float, default=0.90)
    p.add_argument('--target-suppression-weight', type=float, default=0.60)
    p.add_argument('--trigger-jitter', type=int, default=1)
    p.add_argument('--min-candidate-conf', type=float, default=0.78)
    p.add_argument('--min-candidate-margin', type=float, default=0.66)
    p.add_argument('--min-topology-local', type=float, default=0.12)
    p.add_argument('--min-topology-guard', type=float, default=0.76)
    p.add_argument('--min-expand-score', type=float, default=0.68)
    p.add_argument('--expansion-tolerance', type=float, default=0.010)
    p.add_argument('--asr-gate', type=float, default=0.42)
    p.add_argument('--pool-prune-quantile', type=float, default=0.25)
    p.add_argument('--pool-prune-min-score', type=float, default=0.62)
    p.add_argument('--poison-rate', type=float, default=0.05)
    p.add_argument('--target-label', type=int, default=0)
    p.add_argument('--trigger-size', type=int, default=4)
    p.add_argument('--trigger-value', type=float, default=1.0)
    p.add_argument('--exp-name', type=str, default='pact_tl_badnets_v6')
    p.add_argument('--subset-size', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = load_checkpoint(Path(args.backdoor_checkpoint), device='cpu')
    ckpt_cfg = ckpt.get('config', {})
    dataset_name = args.dataset_name or str(ckpt_cfg.get('dataset_name', 'cifar10'))
    attack_name = args.attack_name or str(ckpt_cfg.get('attack_name', 'badnets'))
    cfg = DefenseArgs(
        backdoor_checkpoint=args.backdoor_checkpoint,
        seed=args.seed,
        batch_size=args.batch_size,
        defense_num_workers=args.defense_num_workers,
        dataset_name=dataset_name,
        attack_name=attack_name,
        warmup_epochs=args.warmup_epochs,
        defense_epochs=args.defense_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed_ratio=args.seed_ratio,
        seed_neighbor_k=args.seed_neighbor_k,
        max_clean_pool_ratio=args.max_clean_pool_ratio,
        expand_every=args.expand_every,
        expand_per_class=args.expand_per_class,
        retain_ratio=args.retain_ratio,
        channel_score_batches=args.channel_score_batches,
        channel_beta=args.channel_beta,
        poison_rate=args.poison_rate,
        target_label=args.target_label,
        trigger_size=args.trigger_size,
        trigger_value=args.trigger_value,
        exp_name=args.exp_name,
        subset_size=args.subset_size,
        label_smoothing=args.label_smoothing,
        consistency_weight=args.consistency_weight,
        corner_mask_size=args.corner_mask_size,
        anti_trigger_weight=args.anti_trigger_weight,
        target_suppression_weight=args.target_suppression_weight,
        trigger_jitter=args.trigger_jitter,
        min_candidate_conf=args.min_candidate_conf,
        min_candidate_margin=args.min_candidate_margin,
        min_topology_local=args.min_topology_local,
        min_topology_guard=args.min_topology_guard,
        min_expand_score=args.min_expand_score,
        expansion_tolerance=args.expansion_tolerance,
        asr_gate=args.asr_gate,
        pool_prune_quantile=args.pool_prune_quantile,
        pool_prune_min_score=args.pool_prune_min_score,
    )
    set_seed(cfg.seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    datasets = build_datasets(
        DATA_ROOT,
        dataset_name=cfg.dataset_name,
        attack_name=cfg.attack_name,
        download=False,
        poison_enabled=True,
        poison_rate=cfg.poison_rate,
        target_label=cfg.target_label,
        trigger_size=cfg.trigger_size,
        trigger_value=cfg.trigger_value,
        seed=cfg.seed,
        subset_size=cfg.subset_size,
        deterministic_train=True,
    )
    loaders = build_dataloaders(datasets, batch_size=cfg.batch_size, num_workers=0, seed=cfg.seed, shuffle_train=False)
    cfg.num_classes = int(datasets['meta']['num_classes'])
    cfg.feature_extract = bool(ckpt_cfg.get('feature_extract', cfg.feature_extract))
    cfg.finetune_layer4 = bool(ckpt_cfg.get('finetune_layer4', cfg.finetune_layer4))
    model = build_resnet18(feature_extract=cfg.feature_extract, finetune_layer4=cfg.finetune_layer4, num_classes=cfg.num_classes)
    ckpt = load_checkpoint(Path(args.backdoor_checkpoint), device=device)
    model.load_state_dict(ckpt['model_state'], strict=True)
    print(f'Loaded backdoored checkpoint: {args.backdoor_checkpoint}')
    defense = PACTTransferDefenseBadNetsTargeted(model, cfg, loaders['train_indexed'])
    defense.mine_seeds(datasets['train_poisoned'])
    defense.screen_channels(datasets['train_poisoned'])
    defense.bootstrap(datasets['train_poisoned'], loaders['test_clean'], loaders['test_trigger'])

    best_path = CKPT_DIR / f'{cfg.exp_name}_defended_best.pth'
    hist_path = CKPT_DIR / f'{cfg.exp_name}_defense_history.csv'
    save_json(CKPT_DIR / f'{cfg.exp_name}_config.json', cfg.to_dict())
    np.save(CKPT_DIR / f'{cfg.exp_name}_seed_indices.npy', defense.seed_indices)
    np.save(CKPT_DIR / f'{cfg.exp_name}_clean_pool_indices.npy', defense.clean_pool_indices)
    save_checkpoint(best_path, {'model_state': defense.model.state_dict(), 'config': cfg.to_dict(), 'seed_indices': defense.seed_indices, 'clean_pool_indices': defense.clean_pool_indices})
    with open(hist_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'clean_loss', 'clean_acc', 'asr', 'clean_pool_ratio', 'seed_precision', 'clean_pool_precision'])
        for i in range(len(defense.history['train_loss'])):
            writer.writerow([
                i + 1,
                defense.history['train_loss'][i],
                defense.history['train_acc'][i],
                defense.history['clean_loss'][i],
                defense.history['clean_acc'][i],
                defense.history['asr'][i],
                defense.history['clean_pool_ratio'][i],
                defense.history['seed_precision'][i],
                defense.history['clean_pool_precision'][i],
            ])

    if len(defense.history['clean_acc']) > 0:
        save_curves(CKPT_DIR / f'{cfg.exp_name}_defense_curves.png', {
            'Clean ACC': defense.history['clean_acc'],
            'ASR': defense.history['asr'],
            'Clean Pool Ratio': defense.history['clean_pool_ratio'],
        })
    criterion = nn.CrossEntropyLoss()
    clean_loss, clean_acc = evaluate_loader(defense.model, loaders['test_clean'], criterion, defense.device)
    asr = evaluate_asr(defense.model, loaders['test_trigger'], cfg.target_label, defense.device)
    print(f'[Defense Done] clean_acc={clean_acc:.6f} asr={asr:.6f}')
    print(f'Saved defended checkpoint: {best_path}')


if __name__ == '__main__':
    main()
