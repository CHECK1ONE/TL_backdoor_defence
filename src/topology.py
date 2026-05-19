from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.model import extract_resnet18_layer_features


@dataclass
class FeatureBank:
    indices: np.ndarray
    labels: np.ndarray
    logits: np.ndarray
    probs: np.ndarray
    features_by_layer: Dict[str, np.ndarray]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


def _batched_cosine_topk(
    query_feats: np.ndarray,
    ref_feats: np.ndarray,
    k: int,
    batch_size: int = 256,
) -> np.ndarray:
    """Return top-k reference indices for each query without materializing a full QxR sort matrix."""
    if len(query_feats) == 0 or len(ref_feats) == 0:
        return np.zeros((0, 0), dtype=np.int32)
    q = _l2_normalize(query_feats)
    r = _l2_normalize(ref_feats)
    kk = max(1, min(int(k), len(r)))
    out = np.empty((len(q), kk), dtype=np.int32)
    for start in range(0, len(q), batch_size):
        end = min(start + batch_size, len(q))
        sims = q[start:end] @ r.T  # [b, R]
        if kk >= sims.shape[1]:
            idx = np.argsort(-sims, axis=1)[:, :kk]
        else:
            idx = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
            row = np.arange(end - start)[:, None]
            idx = idx[row, np.argsort(-sims[row, idx], axis=1)]
        out[start:end] = idx.astype(np.int32, copy=False)
    return out


def _first_same_class_rank_batched(
    feats: np.ndarray,
    labels: np.ndarray,
    query_indices: np.ndarray,
    query_k: int,
    batch_size: int = 128,
) -> np.ndarray:
    """Approximate TED-style global rank of first same-class neighbor using batched top-k search."""
    if len(query_indices) == 0:
        return np.zeros((0,), dtype=np.float32)
    feats_norm = _l2_normalize(feats)
    k = max(2, min(int(query_k), len(feats)))
    ranks = np.full((len(query_indices),), float(k + 1), dtype=np.float32)
    for start in range(0, len(query_indices), batch_size):
        end = min(start + batch_size, len(query_indices))
        q_idx = query_indices[start:end]
        sims = feats_norm[q_idx] @ feats_norm.T
        # pull only top-k candidates for each query row
        if k >= sims.shape[1]:
            idx = np.argsort(-sims, axis=1)[:, :k]
        else:
            idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
            row = np.arange(end - start)[:, None]
            idx = idx[row, np.argsort(-sims[row, idx], axis=1)]
        for i, gidx in enumerate(q_idx):
            y = labels[int(gidx)]
            rank = float(k + 1)
            for pos, nb in enumerate(idx[i]):
                nb = int(nb)
                if nb == int(gidx):
                    continue
                if labels[nb] == y:
                    rank = float(pos)
                    break
            ranks[start + i] = rank
    return ranks


def pairwise_jaccard_mean(sets) -> float:
    if len(sets) <= 1:
        return 1.0
    vals = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a, b = sets[i], sets[j]
            union = len(a | b)
            vals.append(0.0 if union == 0 else len(a & b) / union)
    return float(np.mean(vals)) if vals else 1.0


def extract_feature_bank(model, loader_indexed: DataLoader, topology_layers, device: torch.device) -> FeatureBank:
    model.eval()
    all_indices, all_labels, all_logits = [], [], []
    by_layer = {layer: [] for layer in topology_layers}
    with torch.no_grad():
        for images, labels, indices in loader_indexed:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            feats = extract_resnet18_layer_features(model, images, topology_layers)
            all_indices.append(indices.numpy())
            all_labels.append(labels.numpy())
            all_logits.append(logits.detach().cpu().numpy())
            for layer in topology_layers:
                by_layer[layer].append(feats[layer].detach().cpu().to(torch.float16).numpy())
    logits = np.concatenate(all_logits, axis=0).astype(np.float32, copy=False)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy().astype(np.float32, copy=False)
    return FeatureBank(
        indices=np.concatenate(all_indices, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        logits=logits,
        probs=probs,
        features_by_layer={k: np.concatenate(v, axis=0) for k, v in by_layer.items()},
    )


def build_rank_sequence(
    all_features: Dict[str, np.ndarray],
    all_labels: np.ndarray,
    sample_indices: np.ndarray,
    query_k: int = 128,
) -> np.ndarray:
    layers = list(all_features.keys())
    n = len(sample_indices)
    seq = np.zeros((n, len(layers)), dtype=np.float32)
    for li, layer in enumerate(layers):
        feats = all_features[layer]
        seq[:, li] = _first_same_class_rank_batched(
            feats, all_labels, sample_indices, query_k=min(query_k, len(feats)), batch_size=128
        )
    return seq


def compute_seed_scores(bank: FeatureBank, alpha: float = 0.01, knn_k: int = 12):
    labels = bank.labels
    logits = bank.logits
    probs = bank.probs
    layers = list(bank.features_by_layer.keys())
    num_classes = int(labels.max()) + 1
    n = len(labels)
    score = np.full((n,), -np.inf, dtype=np.float32)
    trusted_mask = np.zeros((n,), dtype=bool)
    debug = {}
    rank_seq_all = build_rank_sequence(bank.features_by_layer, labels, np.arange(n), query_k=min(128, n))

    for cls in range(num_classes):
        cls_idx = np.where(labels == cls)[0]
        if len(cls_idx) == 0:
            continue
        consistency_scores = []
        per_layer_neighbor_sets = {layer: {} for layer in layers}
        per_layer_centroid_sim = []
        for layer in layers:
            feats = bank.features_by_layer[layer][cls_idx]
            feats_norm = _l2_normalize(feats)
            centroid = _l2_normalize(feats_norm.mean(axis=0, keepdims=True))[0]
            sim = feats_norm @ centroid
            per_layer_centroid_sim.append(sim)

            local_order = _batched_cosine_topk(feats, feats, k=min(knn_k + 1, len(feats)), batch_size=256)
            for local_pos in range(len(cls_idx)):
                gidx = int(cls_idx[local_pos])
                nbrs = []
                for j in local_order[local_pos]:
                    if int(j) == local_pos:
                        continue
                    nbrs.append(int(cls_idx[int(j)]))
                    if len(nbrs) >= knn_k:
                        break
                per_layer_neighbor_sets[layer][gidx] = set(nbrs)

        centroid_scores = np.mean(np.stack(per_layer_centroid_sim, axis=1), axis=1)
        cls_rank_seq = rank_seq_all[cls_idx]
        mean_rank = cls_rank_seq.mean(axis=1)
        rank_tv = np.abs(np.diff(cls_rank_seq, axis=1)).mean(axis=1) if cls_rank_seq.shape[1] > 1 else np.zeros((len(cls_idx),), dtype=np.float32)
        rank_stability = 1.0 / (1.0 + mean_rank + rank_tv)
        for gidx in cls_idx:
            sets = [per_layer_neighbor_sets[layer][int(gidx)] for layer in layers]
            consistency_scores.append(pairwise_jaccard_mean(sets))
        consistency_scores = np.asarray(consistency_scores, dtype=np.float32)
        conf = probs[cls_idx].max(axis=1)
        part = np.partition(logits[cls_idx], -2, axis=1)
        margin = 1.0 / (1.0 + np.exp(-(part[:, -1] - part[:, -2])))
        cls_score = 0.35 * consistency_scores + 0.30 * rank_stability + 0.20 * centroid_scores + 0.10 * conf + 0.05 * margin
        score[cls_idx] = cls_score
        k = max(1, int(np.ceil(alpha * len(cls_idx))))
        order = np.argsort(-cls_score)[:k]
        trusted_mask[cls_idx[order]] = True
        debug[cls] = {'score': cls_score, 'candidate_idx': cls_idx}
    return trusted_mask, score, debug


def score_quarantine_candidates(
    bank: FeatureBank,
    clean_indices: np.ndarray,
    candidate_indices: np.ndarray,
    query_k: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(candidate_indices) == 0:
        z = np.zeros((0,), dtype=np.float32)
        return z, z, z, z

    layers = list(bank.features_by_layer.keys())
    labels = bank.labels
    clean_set = set(int(i) for i in clean_indices.tolist())
    topo_local = np.zeros((len(candidate_indices),), dtype=np.float32)
    topo_guard = np.zeros((len(candidate_indices),), dtype=np.float32)

    # score candidates class-by-class to keep memory bounded
    for cls in range(int(labels.max()) + 1):
        cand_pos = np.where(labels[candidate_indices] == cls)[0]
        if len(cand_pos) == 0:
            continue
        cand_idx = candidate_indices[cand_pos]
        cls_ref_idx = np.where(labels == cls)[0]
        clean_cls_idx = np.array([i for i in clean_indices.tolist() if labels[int(i)] == cls], dtype=np.int64)
        if len(cls_ref_idx) == 0:
            continue

        local_score = np.zeros((len(cand_idx),), dtype=np.float32)
        guard_score = np.zeros((len(cand_idx),), dtype=np.float32)

        for layer in layers:
            feats_all = bank.features_by_layer[layer]
            ref_feats = feats_all[cls_ref_idx]
            q_feats = feats_all[cand_idx]
            local_order = _batched_cosine_topk(q_feats, ref_feats, k=min(query_k + 1, len(ref_feats)), batch_size=256)

            ref_pos_map = {int(g): p for p, g in enumerate(cls_ref_idx.tolist())}
            clean_centroid = None
            if len(clean_cls_idx) > 0:
                clean_centroid = _l2_normalize(feats_all[clean_cls_idx].mean(axis=0, keepdims=True))[0]
            ref_feats_norm = _l2_normalize(ref_feats)
            q_feats_norm = _l2_normalize(q_feats)

            for qi, gidx in enumerate(cand_idx):
                nbr_global = []
                for j in local_order[qi]:
                    nb_g = int(cls_ref_idx[int(j)])
                    if nb_g == int(gidx):
                        continue
                    nbr_global.append(nb_g)
                    if len(nbr_global) >= query_k:
                        break
                if len(nbr_global) == 0:
                    continue
                clean_hits = 0
                first_clean = query_k + 1
                for rank, nb_g in enumerate(nbr_global):
                    if nb_g in clean_set:
                        clean_hits += 1
                        if first_clean == query_k + 1:
                            first_clean = rank
                local_score[qi] += (clean_hits / max(1, len(nbr_global))) * (1.0 / (1.0 + first_clean))

                if clean_centroid is not None:
                    guard_score[qi] += float(np.clip(q_feats_norm[qi] @ clean_centroid, -1.0, 1.0))
                else:
                    self_pos = ref_pos_map.get(int(gidx), None)
                    if self_pos is not None:
                        nn = local_order[qi][0]
                        if int(nn) == self_pos and len(local_order[qi]) > 1:
                            nn = local_order[qi][1]
                        guard_score[qi] += float(np.clip(q_feats_norm[qi] @ ref_feats_norm[int(nn)], -1.0, 1.0))
                    else:
                        guard_score[qi] += float(np.clip(q_feats_norm[qi] @ ref_feats_norm[int(local_order[qi][0])], -1.0, 1.0))

        topo_local[cand_pos] = local_score / max(1, len(layers))
        topo_guard[cand_pos] = (guard_score / max(1, len(layers)) + 1.0) * 0.5

    conf = bank.probs[candidate_indices].max(axis=1).astype(np.float32)
    sorted_logits = np.sort(bank.logits[candidate_indices], axis=1)
    margin = (sorted_logits[:, -1] - sorted_logits[:, -2]).astype(np.float32)
    margin = 1.0 / (1.0 + np.exp(-margin))
    return topo_local, topo_guard, conf, margin
