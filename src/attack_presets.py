from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AttackParams:
    poison_rate: float
    trigger_size: int
    trigger_value: float


def get_recommended_attack_params(
    dataset_name: str,
    attack_name: str,
    poison_rate: float,
    trigger_size: int,
    trigger_value: float,
) -> AttackParams:
    dataset_name = str(dataset_name).lower()
    attack_name = str(attack_name).lower()

    if dataset_name == "stl10" and attack_name == "blended":
        return AttackParams(
            poison_rate=max(float(poison_rate), 0.10),
            trigger_size=int(trigger_size),
            trigger_value=max(float(trigger_value), 0.35),
        )

    if dataset_name == "gtsrb" and attack_name == "badnets":
        return AttackParams(
            poison_rate=max(float(poison_rate), 0.10),
            trigger_size=max(int(trigger_size), 8),
            trigger_value=float(trigger_value),
        )

    return AttackParams(
        poison_rate=float(poison_rate),
        trigger_size=int(trigger_size),
        trigger_value=float(trigger_value),
    )
