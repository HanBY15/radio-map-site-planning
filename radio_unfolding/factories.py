from __future__ import annotations

from typing import Iterable

import torch

from radio_unfolding.registry import REGISTRY


@REGISTRY.register("optimizer", "adamw")
def build_adamw(
    parameters: Iterable[torch.nn.Parameter],
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    betas: list[float] | tuple[float, float] = (0.9, 0.999),
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, betas=tuple(betas))


@REGISTRY.register("optimizer", "adam")
def build_adam(
    parameters: Iterable[torch.nn.Parameter],
    lr: float = 1e-4,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)


@REGISTRY.register("scheduler", "cosine")
def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    t_max: int,
    eta_min: float = 1e-6,
) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)


@REGISTRY.register("scheduler", "step")
def build_step_scheduler(
    optimizer: torch.optim.Optimizer,
    step_size: int,
    gamma: float = 0.1,
) -> torch.optim.lr_scheduler.LRScheduler:
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

