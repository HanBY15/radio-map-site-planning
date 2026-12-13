from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from radio_unfolding.interfaces import DataModule
from radio_unfolding.registry import REGISTRY
from radio_unfolding.urbanradio import UrbanRadioDataset
from radio_unfolding.three_sector import ThreeSectorRSSDataset


@REGISTRY.register("data", "spectrum_preprocessed")
class PreprocessedSpectrumDataModule(DataModule):
    """Adapter around the existing preprocessed SpectrumNet loader."""

    def __init__(
        self,
        root: str,
        batch_size: int = 8,
        num_workers: int = 4,
        pin_memory: bool = True,
        preload: bool = False,
        geographic_type: str = "all",
        train_split: str = "train",
        val_split: str = "test",
        drop_last: bool = True,
    ) -> None:
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.preload = preload
        self.geographic_type = geographic_type
        self.train_split = train_split
        self.val_split = val_split
        self.drop_last = drop_last

    def _loader(self, split: str, train: bool) -> Any:
        from code_for_spectrum.fast_loader import FastDataLoader

        return FastDataLoader(
            data_dir=str(Path(self.root) / split),
            batch_size=self.batch_size,
            shuffle=train,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last and train,
            preload=self.preload,
            geographic_type=self.geographic_type,
        )

    def train_dataloader(self) -> Any:
        return self._loader(self.train_split, True)

    def val_dataloader(self) -> Any:
        return self._loader(self.val_split, False)


@REGISTRY.register("data", "spectrum_raw")
class RawSpectrumDataModule(DataModule):
    """Adapter around the existing on-the-fly SpectrumNet loader."""

    def __init__(
        self,
        root: str,
        batch_size: int = 4,
        train_split: str = "train",
        val_split: str = "test",
        loader_params: dict[str, Any] | None = None,
    ) -> None:
        self.root = root
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.loader_params = loader_params or {}

    def _loader(self, split: str) -> Any:
        from code_for_spectrum.loader import get_dataloader

        return get_dataloader(
            dataset_path=self.root,
            batch_size=self.batch_size,
            split=split,
            **self.loader_params,
        )

    def train_dataloader(self) -> Any:
        return self._loader(self.train_split)

    def val_dataloader(self) -> Any:
        return self._loader(self.val_split)


@REGISTRY.register("data", "urban_radio")
class UrbanRadioDataModule(DataModule):
    def __init__(
        self,
        root: str,
        batch_size: int = 4,
        num_workers: int = 4,
        pin_memory: bool = True,
        height_range: list[int] | tuple[int, int, int] = (1, 16, 5),
        frequency_mhz: float = 5800.0,
        tx_height_m: float = 1.5,
        pixel_size_m: float = 1.0,
        split_ratios: list[float] | tuple[float, float, float] = (0.8, 0.1, 0.1),
        split_seed: int = 42,
        valid_mask_mode: str = "all",
        preprocessing_mode: str = "aligned",
        split_strategy: str = "grouped",
        los_mode: str = "raytrace",
    ) -> None:
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.dataset_params = {
            "root": root,
            "height_range": height_range,
            "frequency_mhz": frequency_mhz,
            "tx_height_m": tx_height_m,
            "pixel_size_m": pixel_size_m,
            "split_ratios": split_ratios,
            "split_seed": split_seed,
            "valid_mask_mode": valid_mask_mode,
            "preprocessing_mode": preprocessing_mode,
            "split_strategy": split_strategy,
            "los_mode": los_mode,
        }

    def _loader(self, split: str) -> DataLoader:
        dataset = UrbanRadioDataset(split=split, **self.dataset_params)
        generator = torch.Generator().manual_seed(
            int(self.dataset_params["split_seed"]) + {"train": 0, "val": 1}[split]
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=split == "train",
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=split == "train" and len(dataset) >= self.batch_size,
            generator=generator,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("val")


@REGISTRY.register("data", "three_sector_rss")
class ThreeSectorRSSDataModule(DataModule):
    def __init__(self, root: str, batch_size: int = 2, num_workers: int = 4,
                 pin_memory: bool = True, split_ratios=(0.8, 0.1, 0.1),
                 split_seed: int = 42, rss_range_dbm=(-160.0, -30.0),
                 building_height_scale_m: float = 50.0, los_mode: str = "raytrace",
                 min_samples_per_tx: int = 0, validity_mode: str = "ray_hit",
                 antenna_gain_enabled: bool = True,
                 split_manifest_path: str | None = None) -> None:
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.params = dict(root=root, split_ratios=split_ratios, split_seed=split_seed,
                           rss_range_dbm=rss_range_dbm,
                           building_height_scale_m=building_height_scale_m, los_mode=los_mode,
                           min_samples_per_tx=min_samples_per_tx, validity_mode=validity_mode,
                           antenna_gain_enabled=antenna_gain_enabled,
                           split_manifest_path=split_manifest_path)

    def _loader(self, split: str) -> DataLoader:
        dataset = ThreeSectorRSSDataset(split=split, **self.params)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=split == "train",
                          num_workers=self.num_workers, pin_memory=self.pin_memory,
                          drop_last=split == "train" and len(dataset) >= self.batch_size,
                          generator=torch.Generator().manual_seed(int(self.params["split_seed"]) +
                                                            {"train": 0, "val": 1}[split]))

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("val")



class _SyntheticRadioDataset(Dataset):
    def __init__(self, samples: int, shape: tuple[int, int, int], env_channels: int, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        depth, height, width = shape
        self.env = torch.rand(samples, env_channels, depth, height, width, generator=generator)
        self.rm = torch.rand(samples, 1, depth, height, width, generator=generator)
        self.los = torch.randint(0, 2, (samples, 1, depth, height, width), generator=generator).float()
        self.dist = torch.rand(samples, 1, depth, height, width, generator=generator)
        self.freq = torch.full((samples,), 3500.0)

    def __len__(self) -> int:
        return self.rm.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        target = self.rm[index]
        return {
            "env": self.env[index],
            "rm": target,
            "los": self.los[index],
            "dist": self.dist[index],
            "freq": self.freq[index],
            "valid_mask": torch.ones_like(target),
            "sample_id": f"synthetic_{index:04d}",
        }


@REGISTRY.register("data", "synthetic")
@dataclass
class SyntheticDataModule(DataModule):
    samples: int = 8
    val_samples: int = 4
    batch_size: int = 2
    shape: list[int] = field(default_factory=lambda: [3, 16, 16])
    env_channels: int = 3
    seed: int = 42

    def train_dataloader(self) -> DataLoader:
        dataset = _SyntheticRadioDataset(
            self.samples, tuple(self.shape), self.env_channels, self.seed
        )
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        dataset = _SyntheticRadioDataset(
            self.val_samples, tuple(self.shape), self.env_channels, self.seed + 1
        )
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
