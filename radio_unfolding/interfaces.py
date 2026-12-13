from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping

from torch import nn


@dataclass
class ModelOutput:
    prediction: Any
    auxiliary_losses: Mapping[str, Any]


@dataclass
class ObjectiveOutput:
    loss: Any
    # Terms may be tensors or floats; the runner accumulates them on-device and
    # materialises to float once per epoch.
    terms: Mapping[str, Any]


@dataclass
class SamplingContext:
    """Information available to a sampling policy.

    ``target`` is only the measurement simulator: policies must choose locations
    from ``batch``/current observations before reading values from ``target``.
    """

    target: Any
    batch: Mapping[str, Any]
    model: Any
    training: bool
    epoch: int
    total_epochs: int


@dataclass
class SamplingResult:
    mask: Any
    sparse_observation: Any
    auxiliary_losses: Mapping[str, Any]
    diagnostics: Mapping[str, float]


class DataModule(ABC):
    @abstractmethod
    def train_dataloader(self) -> Any:
        raise NotImplementedError

    @abstractmethod
    def val_dataloader(self) -> Any:
        raise NotImplementedError


class ObservationSampler(nn.Module, ABC):
    """Parameter-free observation-mask generator (bernoulli / fixed_count)."""

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def sample(self, context: SamplingContext) -> SamplingResult:
        raise NotImplementedError

    def set_epoch(self, epoch: int, total_epochs: int) -> None:
        """Hook for schedules; parameter-free samplers ignore it."""


class Objective(ABC):
    @abstractmethod
    def __call__(self, output: ModelOutput, batch: Mapping[str, Any], mask: Any) -> ObjectiveOutput:
        raise NotImplementedError


class Metric(ABC):
    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def update(self, prediction: Any, target: Any, valid_mask: Any | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def compute(self) -> Mapping[str, float]:
        raise NotImplementedError
