from __future__ import annotations

from typing import Mapping

import torch

from radio_unfolding.interfaces import ObservationSampler, SamplingContext, SamplingResult
from radio_unfolding.registry import REGISTRY


def _valid_candidates(context: SamplingContext, valid_only: bool) -> torch.Tensor:
    if valid_only and "valid_mask" in context.batch:
        return context.batch["valid_mask"] > 0.5
    return torch.ones_like(context.target, dtype=torch.bool)


def _result(
    context: SamplingContext,
    mask: torch.Tensor,
    diagnostics: Mapping[str, float] | None = None,
) -> SamplingResult:
    return SamplingResult(
        mask=mask,
        sparse_observation=context.target * mask,
        auxiliary_losses={},
        diagnostics=diagnostics or {},
    )


def _select_from_scores(scores: torch.Tensor, candidates: torch.Tensor, count: int) -> torch.Tensor:
    """Return a hard [B, N] mask with at most ``count`` valid points per sample."""
    selected = torch.zeros_like(scores)
    for batch_index in range(scores.shape[0]):
        valid_indices = torch.nonzero(candidates[batch_index], as_tuple=False).flatten()
        k = min(count, valid_indices.numel())
        if k:
            local = scores[batch_index, valid_indices].topk(k).indices
            selected[batch_index, valid_indices[local]] = 1.0
    return selected


@REGISTRY.register("sampler", "bernoulli")
class BernoulliSampler(ObservationSampler):
    """Independent Bernoulli sampling at a fixed rate (parameter-free)."""

    def __init__(self, rate: float = 0.001, valid_only: bool = False) -> None:
        super().__init__()
        if not 0 <= rate <= 1:
            raise ValueError("rate must be between 0 and 1")
        self.rate = rate
        self.valid_only = valid_only

    def sample(self, context: SamplingContext) -> SamplingResult:
        mask = (torch.rand_like(context.target) < self.rate).to(context.target.dtype)
        mask = mask * _valid_candidates(context, self.valid_only).to(mask.dtype)
        return _result(
            context, mask, diagnostics={"selected": float(mask.sum(dim=(1, 2, 3, 4)).mean())}
        )


@REGISTRY.register("sampler", "fixed_count")
class FixedCountSampler(ObservationSampler):
    """Uniformly random selection of an exact number of voxels (parameter-free)."""

    def __init__(self, count: int, valid_only: bool = False) -> None:
        super().__init__()
        if count < 0:
            raise ValueError("count must be non-negative")
        self.count = count
        self.valid_only = valid_only

    def sample(self, context: SamplingContext) -> SamplingResult:
        candidates = _valid_candidates(context, self.valid_only).flatten(start_dim=1)
        random_scores = torch.rand(candidates.shape, device=context.target.device)
        mask = _select_from_scores(random_scores, candidates, self.count).view_as(context.target)
        return _result(
            context, mask, diagnostics={"selected": float(mask.sum(dim=(1, 2, 3, 4)).mean())}
        )
