from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F

from radio_unfolding.interfaces import ModelOutput, Objective, ObjectiveOutput
from radio_unfolding.registry import REGISTRY


def masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


@REGISTRY.register("objective", "radio_map")
class RadioMapObjective(Objective):
    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        observed_weight: float = 0.0,
        consistency_weight: float = 0.0,
        sampling_regularization_weight: float = 0.0,
        use_valid_mask: bool = True,
    ) -> None:
        self.reconstruction_weight = reconstruction_weight
        self.observed_weight = observed_weight
        self.consistency_weight = consistency_weight
        self.sampling_regularization_weight = sampling_regularization_weight
        self.use_valid_mask = use_valid_mask

    def __call__(
        self,
        output: ModelOutput,
        batch: Mapping[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> ObjectiveOutput:
        prediction, target = output.prediction, batch["rm"]
        valid = batch.get("valid_mask") if self.use_valid_mask else None
        reconstruction = masked_mean((prediction - target) ** 2, valid)
        observed_mask = mask if valid is None else mask * valid
        observed = masked_mean((prediction - target) ** 2, observed_mask)
        consistency = output.auxiliary_losses.get("consistency", prediction.new_zeros(()))
        sampling_terms = [
            value
            for name, value in output.auxiliary_losses.items()
            if name.startswith("sampling/")
        ]
        sampling_regularization = (
            torch.stack([value.reshape(()) for value in sampling_terms]).sum()
            if sampling_terms
            else prediction.new_zeros(())
        )
        total = (
            self.reconstruction_weight * reconstruction
            + self.observed_weight * observed
            + self.consistency_weight * consistency
            + self.sampling_regularization_weight * sampling_regularization
        )
        # Keep terms as GPU tensors so the runner can accumulate them without a
        # per-batch device-to-host sync; they are materialised once per epoch.
        return ObjectiveOutput(
            loss=total,
            terms={
                "loss": total.detach(),
                "reconstruction": reconstruction.detach(),
                "observed": observed.detach(),
                "consistency": consistency.detach(),
                "sampling_regularization": sampling_regularization.detach(),
            },
        )
