from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class UrbanRadioDataset(Dataset):
    """Canonical UrbanRadio adapter with aligned coordinates and physical distances."""

    MAP_SIZE = 256
    BUILDING_HEIGHT_MIN = 6.6
    BUILDING_HEIGHT_MAX = 19.8

    def __init__(
        self,
        root: str,
        split: str,
        height_range: Sequence[int] = (1, 16, 5),
        frequency_mhz: float = 5800.0,
        tx_height_m: float = 1.5,
        pixel_size_m: float = 1.0,
        split_ratios: Sequence[float] = (0.8, 0.1, 0.1),
        split_seed: int = 42,
        valid_mask_mode: str = "all",
        preprocessing_mode: str = "aligned",
        split_strategy: str = "grouped",
        los_mode: str = "raytrace",
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if len(height_range) != 3:
            raise ValueError("height_range must be [start, stop, step]")
        if len(split_ratios) != 3 or not np.isclose(sum(split_ratios), 1.0):
            raise ValueError("split_ratios must contain three values summing to 1")
        if valid_mask_mode not in {"all", "nonzero"}:
            raise ValueError("valid_mask_mode must be all or nonzero")
        if preprocessing_mode not in {"aligned", "legacy"}:
            raise ValueError("preprocessing_mode must be aligned or legacy")
        if split_strategy not in {"grouped", "legacy_sorted"}:
            raise ValueError("split_strategy must be grouped or legacy_sorted")
        if los_mode not in {"raytrace", "local"}:
            raise ValueError("los_mode must be raytrace or local")
        self.root = Path(root)
        self.split = split
        self.heights = list(range(height_range[0], height_range[1] + 1, height_range[2]))
        self.frequency_mhz = float(frequency_mhz)
        self.tx_height_m = float(tx_height_m)
        self.pixel_size_m = float(pixel_size_m)
        self.valid_mask_mode = valid_mask_mode
        self.preprocessing_mode = preprocessing_mode
        self.los_mode = los_mode

        first_height_dir = self.root / "Pathloss" / f"h{self.heights[0]}"
        if not first_height_dir.is_dir():
            raise FileNotFoundError(f"UrbanRadio Pathloss directory not found: {first_height_dir}")
        all_ids = sorted(path.stem for path in first_height_dir.glob("*.png"))
        if not all_ids:
            raise ValueError(f"No PNG samples found in {first_height_dir}")

        if split_strategy == "legacy_sorted":
            split_index = int(len(all_ids) * 0.9)
            self.sample_ids = (
                all_ids[:split_index] if split == "train" else all_ids[split_index:]
            )
        else:
            groups: dict[str, list[str]] = {}
            for sample_id in all_ids:
                groups.setdefault(sample_id.split("_")[0], []).append(sample_id)
            group_ids = sorted(groups)
            rng = np.random.default_rng(split_seed)
            rng.shuffle(group_ids)
            total_groups = len(group_ids)
            train_end = int(total_groups * split_ratios[0])
            val_end = train_end + int(total_groups * split_ratios[1])
            if total_groups >= 3:
                train_end = min(max(train_end, 1), total_groups - 2)
                val_end = min(max(val_end, train_end + 1), total_groups - 1)
            partitions = {
                "train": group_ids[:train_end],
                "val": group_ids[train_end:val_end],
                "test": group_ids[val_end:],
            }
            self.sample_ids = sorted(
                sample_id for group_id in partitions[split] for sample_id in groups[group_id]
            )
        if not self.sample_ids:
            raise ValueError(f"UrbanRadio {split} split is empty; adjust split_ratios")

    def __len__(self) -> int:
        return len(self.sample_ids)

    @staticmethod
    def _aligned(image: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.flip(image.T, axis=(0, 1)))

    def _transmitter_position(self, sample_id: str) -> tuple[int, int]:
        try:
            coordinates = sample_id.split("_X", 1)[1]
            x_value = int(coordinates.split("_Y", 1)[0])
            y_value = int(coordinates.split("_Y", 1)[1])
        except (IndexError, ValueError) as error:
            raise ValueError(f"Cannot parse transmitter coordinates from {sample_id!r}") from error
        return (self.MAP_SIZE - 1) - y_value, x_value

    @staticmethod
    def _raytrace_obstruction_slope(
        building_height: np.ndarray, tx_row: int, tx_col: int, tx_height: float,
        chunk_size: int = 512,
    ) -> np.ndarray:
        """Maximum building slope along each transmitter-to-pixel segment.

        Pixel centers are sampled at one-pixel intervals, excluding the endpoint;
        endpoint occupancy is checked separately for each receiver height.
        """
        height, width = building_height.shape
        rows, cols = np.indices((height, width))
        dr = (rows.ravel() - tx_row).astype(np.int32)
        dc = (cols.ravel() - tx_col).astype(np.int32)
        steps = np.maximum(np.abs(dr), np.abs(dc))
        maximum = np.full(steps.size, -np.inf, dtype=np.float32)
        for start in range(0, steps.size, chunk_size):
            stop = min(start + chunk_size, steps.size)
            n = steps[start:stop]
            longest = int(n.max())
            if longest <= 1:
                continue
            positions = np.arange(1, longest, dtype=np.float32)[None, :]
            fractions = positions / np.maximum(n[:, None], 1)
            interior = positions < n[:, None]
            ray_rows = np.clip(np.rint(tx_row + dr[start:stop, None] * fractions).astype(np.int32), 0, height - 1)
            ray_cols = np.clip(np.rint(tx_col + dc[start:stop, None] * fractions).astype(np.int32), 0, width - 1)
            slope = (building_height[ray_rows, ray_cols] - tx_height) / np.maximum(fractions, 1e-6)
            maximum[start:stop] = np.where(interior, slope, -np.inf).max(axis=1)
        return maximum.reshape(height, width)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample_id = self.sample_ids[index]
        tx_row, tx_col = self._transmitter_position(sample_id)
        building_id = sample_id.split("_")[0]
        height_path = self.root / "buildingsWHeight" / f"{building_id}.png"
        height_pixels = np.asarray(Image.open(height_path).convert("L"), dtype=np.float32) / 255.0
        height_normalized = self._aligned(height_pixels)
        height_physical = np.where(
            height_normalized > 0,
            height_normalized * (self.BUILDING_HEIGHT_MAX - self.BUILDING_HEIGHT_MIN)
            + self.BUILDING_HEIGHT_MIN,
            0.0,
        )
        rows, columns = np.indices((self.MAP_SIZE, self.MAP_SIZE))
        environment_height = (
            height_pixels if self.preprocessing_mode == "legacy" else height_normalized
        )

        environment, radio_maps, los_maps, distances, valid_masks = [], [], [], [], []
        obstruction_slope = (
            self._raytrace_obstruction_slope(height_physical, tx_row, tx_col, self.tx_height_m)
            if self.los_mode == "raytrace" else None
        )
        for receiver_height in self.heights:
            horizontal_distance_sq = (
                ((rows - tx_row) * self.pixel_size_m) ** 2
                + ((columns - tx_col) * self.pixel_size_m) ** 2
            )
            distance = np.sqrt(
                horizontal_distance_sq + (receiver_height - self.tx_height_m) ** 2
            ).clip(min=1.0)
            blocked = height_physical >= receiver_height
            los_blocked = blocked if obstruction_slope is None else (
                blocked | (obstruction_slope >= receiver_height - self.tx_height_m)
            )
            los = (~los_blocked).astype(np.float32)
            map_path = self.root / "Pathloss" / f"h{receiver_height}" / f"{sample_id}.png"
            radio_map = self._aligned(
                np.asarray(Image.open(map_path).convert("L"), dtype=np.float32) / 255.0
            )
            valid = (
                np.ones_like(radio_map, dtype=np.float32)
                if self.valid_mask_mode == "all"
                else (radio_map > 1e-6).astype(np.float32)
            )
            environment.append(
                np.stack([blocked.astype(np.float32), environment_height], axis=0)
            )
            radio_maps.append(radio_map)
            los_maps.append(los)
            distances.append(distance.astype(np.float32))
            valid_masks.append(valid)

        return {
            "env": torch.from_numpy(np.stack(environment, axis=1)).float(),
            "rm": torch.from_numpy(np.stack(radio_maps)).unsqueeze(0).float(),
            "los": torch.from_numpy(np.stack(los_maps)).unsqueeze(0).float(),
            "dist": torch.from_numpy(np.stack(distances)).unsqueeze(0).float(),
            "valid_mask": torch.from_numpy(np.stack(valid_masks)).unsqueeze(0).float(),
            "freq": torch.tensor(self.frequency_mhz, dtype=torch.float32),
            "height": torch.tensor(self.heights, dtype=torch.float32),
            "tx_position": torch.tensor([tx_row, tx_col], dtype=torch.long),
            "sample_id": sample_id,
        }
