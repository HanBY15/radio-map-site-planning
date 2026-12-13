"""Training adapter for per-site, three-sector Sionna RSS volumes."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from radio_unfolding.urbanradio import UrbanRadioDataset


def radio_map_region_split(root: str | Path, split_ratios=(0.8, 0.1, 0.1),
                           split_seed: int = 42, min_samples_per_tx: int = 0
                           ) -> dict[str, list[str]]:
    """Reproduce the RadioMap dataset's region-level train/val/test assignment."""
    root = Path(root)
    if len(split_ratios) != 3 or not np.isclose(sum(split_ratios), 1):
        raise ValueError("split_ratios must have three values summing to one")
    regions = sorted(p for p in root.iterdir() if p.is_dir() and (p / "rss").is_dir())
    available = []
    for region in regions:
        manifest = region / "scene_manifest.json"
        if not manifest.is_file():
            continue
        sites = json.loads(manifest.read_text(encoding="utf-8"))["sites"]
        if not sites:
            continue
        files = [region / "rss" / f"{site['site_id']}.npz" for site in sites]
        if not all(p.is_file() and p.with_suffix(".json").is_file() for p in files):
            continue
        if any(json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
               .get("samples_per_tx", 0) < min_samples_per_tx for p in files):
            continue
        available.append(region.name)
    if not available:
        raise ValueError(f"No complete RSS regions found under {root}")
    rng = np.random.default_rng(split_seed)
    rng.shuffle(available)
    n = len(available)
    train_end = int(n * split_ratios[0])
    val_end = train_end + int(n * split_ratios[1])
    if n >= 3:
        train_end = min(max(train_end, 1), n - 2)
        val_end = min(max(val_end, train_end + 1), n - 1)
    return {"train": available[:train_end], "val": available[train_end:val_end],
            "test": available[val_end:]}


class ThreeSectorRSSDataset(Dataset):
    def __init__(self, root: str, split: str, split_ratios=(0.8, 0.1, 0.1),
                 split_seed: int = 42, rss_range_dbm=(-160.0, -30.0),
                 building_height_scale_m: float = 50.0, los_mode: str = "raytrace",
                 min_samples_per_tx: int = 0, validity_mode: str = "ray_hit",
                 antenna_gain_enabled: bool = True,
                 split_manifest_path: str | None = None,
                 selected_regions: list[str] | None = None,
                 inference_only: bool = False) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if len(split_ratios) != 3 or not np.isclose(sum(split_ratios), 1):
            raise ValueError("split_ratios must have three values summing to one")
        if rss_range_dbm[0] >= rss_range_dbm[1] or building_height_scale_m <= 0:
            raise ValueError("Invalid RSS range or building height scale")
        if los_mode not in {"raytrace", "local"}:
            raise ValueError("los_mode must be raytrace or local")
        if validity_mode not in {"ray_hit", "geometry"}:
            raise ValueError("validity_mode must be ray_hit or geometry")
        self.root = Path(root)
        self.rss_min, self.rss_max = map(float, rss_range_dbm)
        self.height_scale = float(building_height_scale_m)
        self.los_mode = los_mode
        self.validity_mode = validity_mode
        self.antenna_gain_enabled = antenna_gain_enabled
        self.inference_only = inference_only
        self._slope_cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        if inference_only and not split_manifest_path:
            raise ValueError("Input-only inference requires a frozen RadioMap split")
        current = (None if inference_only else radio_map_region_split(
            self.root, split_ratios, split_seed, min_samples_per_tx))
        if split_manifest_path:
            frozen = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
            groups = frozen.get("regions", frozen)
            sets = [set(groups[name]) for name in ("train", "val", "test")]
            if any(len(sets[i] & sets[j]) for i, j in ((0, 1), (0, 2), (1, 2))):
                raise ValueError("Frozen RadioMap split has overlapping regions")
            if inference_only:
                selected = list(selected_regions if selected_regions is not None else groups[split])
                if len(selected) != len(set(selected)) or not set(selected) <= sets[("train", "val", "test").index(split)]:
                    raise ValueError("Inference regions are outside the frozen RadioMap split")
                for region in selected:
                    if not (self.root / region / "rss").is_dir():
                        raise ValueError(f"Missing RSS directory for inference region: {region}")
            else:
                available = set().union(*current.values())
                missing = sorted(sets[("train", "val", "test").index(split)]-available)
                if missing:
                    raise ValueError(f"Frozen RadioMap {split} split refers to incomplete RSS regions: {missing}")
                selected = groups[split]
        else:
            if selected_regions is not None:
                raise ValueError("selected_regions requires a frozen RadioMap split")
            selected = current[split]
        self.samples = [(self.root / region / "rss" / f"{site}.npz", sector)
                        for region in selected
                        for site in sorted(p.stem for p in (self.root / region / "rss").glob("*.npz"))
                        for sector in range(3)]
        if not self.samples:
            raise ValueError(f"Three-sector {split} split is empty; need more completed regions")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        if self.inference_only:
            raise ValueError("Inference-only dataset does not read RT RSS targets")
        return self._sample(index, include_target=True)

    def input_only(self, index: int) -> dict[str, torch.Tensor | str]:
        """Build inference features without reading RT RSS or ray-hit labels."""
        if self.validity_mode != "geometry":
            raise ValueError("Input-only inference requires geometry validity")
        return self._sample(index, include_target=False)

    def _sample(self, index: int, include_target: bool) -> dict[str, torch.Tensor | str]:
        path, sector = self.samples[index]
        meta_path = path.with_suffix(".json")
        if not meta_path.is_file():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        site = meta["site"]
        with np.load(path) as data:
            rss = (np.asarray(data["rss_dbm"][sector], dtype=np.float32)
                   if include_target else None)
            valid = np.asarray(data["valid_mask"], dtype=np.float32)
            ray_hit = (np.asarray(data["ray_hit_mask"][sector], dtype=bool)
                       if include_target and "ray_hit_mask" in data else None)
            building = np.asarray(data["building_height_m"], dtype=np.float32)
            heights = np.asarray(data["receiver_heights_m"], dtype=np.float32)
        depth, rows, cols = valid.shape
        if (depth != 4 or (rss is not None and rss.shape != valid.shape)
                or building.shape != (rows, cols) or heights.shape != (depth,)):
            raise ValueError(f"Invalid RSS arrays in {path}")
        if (rss is not None and not np.isfinite(rss).all()) or not np.isin(valid, (0, 1)).all():
            raise ValueError(f"Non-finite RSS or invalid mask in {path}")
        if self.validity_mode == "ray_hit":
            if ray_hit is not None and ray_hit.shape != valid.shape:
                raise ValueError(f"Invalid ray_hit_mask shape in {path}")
            if ray_hit is None:
                floor = float(meta.get("rss_floor_dbm", -160.0))
                ray_hit = rss > floor + 1e-4
            valid *= ray_hit.astype(np.float32)
        cell_m = float(meta.get("cell_size_m", 5.0))
        yy, xx = np.mgrid[:rows, :cols].astype(np.float32)
        x = (xx + 0.5 - cols / 2) * cell_m
        y = (yy + 0.5 - rows / 2) * cell_m
        dx = x - float(site["x_m"])
        dy = y - float(site["y_m"])
        horizontal = np.hypot(dx, dy)
        tx_height = float(site["height_agl_m"])
        dist = np.sqrt(horizontal[None] ** 2 + (heights[:, None, None] - tx_height) ** 2).clip(1.0)
        blocked = building[None] >= heights[:, None, None]
        if self.los_mode == "raytrace":
            tx_row = int(np.clip(np.rint(site["y_m"] / cell_m + rows / 2 - 0.5), 0, rows - 1))
            tx_col = int(np.clip(np.rint(site["x_m"] / cell_m + cols / 2 - 0.5), 0, cols - 1))
            slope = self._slope_cache.get(path)
            if slope is None:
                slope = UrbanRadioDataset._raytrace_obstruction_slope(building, tx_row, tx_col, tx_height)
                self._slope_cache[path] = slope
                if len(self._slope_cache) > 16:
                    self._slope_cache.popitem(last=False)
            else:
                self._slope_cache.move_to_end(path)
            los = ~(blocked | (slope[None] >= heights[:, None, None] - tx_height))
        else:
            los = ~blocked
        azimuth = float(meta["sector_azimuth_deg"][sector])
        delta = (np.degrees(np.arctan2(dy, dx)) - azimuth + 180) % 360 - 180
        horizontal_loss = np.minimum(12 * (delta / 65) ** 2, 30)
        elevation = np.degrees(np.arctan2(heights[:, None, None] - tx_height, horizontal[None].clip(1)))
        vertical_loss = np.minimum(12 * ((elevation + float(meta["tilt_deg"])) / 65) ** 2, 30)
        gain_db = (8 - np.minimum(horizontal_loss[None] + vertical_loss, 30)).astype(np.float32)
        if not self.antenna_gain_enabled:
            gain_db = np.zeros_like(gain_db)
        height_map = np.broadcast_to(building[None], valid.shape)
        env = np.stack((blocked.astype(np.float32),
                        np.clip(height_map / self.height_scale, 0, 1),
                        (gain_db + 22) / 30 if self.antenna_gain_enabled else np.zeros_like(gain_db),
                        np.broadcast_to(tx_height / 50, valid.shape)), axis=0)
        result = {
            "env": torch.from_numpy(np.ascontiguousarray(env)).float(),
            "los": torch.from_numpy(np.ascontiguousarray(los[None])).float(),
            "dist": torch.from_numpy(np.ascontiguousarray(dist[None])).float(),
            "gain_db": torch.from_numpy(np.ascontiguousarray(gain_db[None])).float(),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(valid[None])).float(),
            "freq": torch.tensor(float(meta["frequency_hz"]) / 1e6),
            "tx_power_dbm": torch.tensor(float(meta["tx_power_dbm"])),
            "sample_id": f"{path.parent.parent.name}/{path.stem}/sector_{sector}",
        }
        if include_target:
            target = np.clip((rss - self.rss_min) / (self.rss_max - self.rss_min), 0, 1)
            target *= valid
            result["rm"] = torch.from_numpy(np.ascontiguousarray(target[None])).float()
        return result
