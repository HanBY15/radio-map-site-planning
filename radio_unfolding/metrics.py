from __future__ import annotations

import math

import torch

from radio_unfolding.interfaces import Metric
from radio_unfolding.registry import REGISTRY


@REGISTRY.register("metric", "radio_map")
class RadioMapMetrics(Metric):
    def __init__(self, layerwise: bool = True, data_range: float = 1.0) -> None:
        self.layerwise = layerwise
        self.data_range = data_range
        self.reset()

    def reset(self) -> None:
        self.sum_squared_error: float | torch.Tensor = 0.0
        self.sum_absolute_error: float | torch.Tensor = 0.0
        self.count: float | torch.Tensor = 0.0
        self.layers: list[dict[str, float | torch.Tensor]] = []

    @staticmethod
    def _accumulate(
        prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accumulate on-device; materialising to float happens once in compute()."""
        error = prediction - target
        if valid is None:
            return (error**2).sum(), error.abs().sum(), torch.tensor(
                float(error.numel()), device=error.device
            )
        weights = valid.to(error.dtype)
        return (
            ((error**2) * weights).sum(),
            (error.abs() * weights).sum(),
            weights.sum(),
        )

    def update(
        self, prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> None:
        squared, absolute, count = self._accumulate(prediction, target, valid_mask)
        self.sum_squared_error += squared
        self.sum_absolute_error += absolute
        self.count += count
        if self.layerwise:
            while len(self.layers) < prediction.shape[2]:
                self.layers.append({"squared": 0.0, "absolute": 0.0, "count": 0.0})
            for layer in range(prediction.shape[2]):
                valid = valid_mask[:, :, layer] if valid_mask is not None else None
                values = self._accumulate(prediction[:, :, layer], target[:, :, layer], valid)
                self.layers[layer]["squared"] += values[0]
                self.layers[layer]["absolute"] += values[1]
                self.layers[layer]["count"] += values[2]

    def _format(
        self,
        squared: float | torch.Tensor,
        absolute: float | torch.Tensor,
        count: float | torch.Tensor,
    ) -> dict[str, float]:
        # Single device-to-host sync per call, reached only at epoch end.
        squared_f = float(squared)
        absolute_f = float(absolute)
        count_f = float(count)
        if count_f == 0:
            return {"RMSE": float("nan"), "MAE": float("nan"), "PSNR": float("nan")}
        mse = squared_f / count_f
        return {
            "RMSE": math.sqrt(max(mse, 0.0)),
            "MAE": absolute_f / count_f,
            "PSNR": 10 * math.log10(self.data_range**2 / max(mse, 1e-12)),
        }

    def compute(self) -> dict[str, float]:
        result = self._format(self.sum_squared_error, self.sum_absolute_error, self.count)
        for index, layer in enumerate(self.layers):
            for name, value in self._format(
                layer["squared"], layer["absolute"], layer["count"]
            ).items():
                result[f"layer_{index}/{name}"] = value
        return result

