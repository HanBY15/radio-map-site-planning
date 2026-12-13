"""Shared RSS loading, coverage evaluation, and replaceable planning baselines."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Iterator
import json
import re
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class SiteMaps:
    site_id: str
    rss_w: np.ndarray  # [sector, height, row, col]
    ray_hit: np.ndarray


@dataclass(frozen=True)
class Choice:
    site_id: str
    channel: int | tuple[int, int, int]

    def channels(self) -> tuple[int, int, int]:
        if isinstance(self.channel, int):
            return (self.channel,) * 3  # legacy manifest: one frequency per site
        return tuple(self.channel)


def sector_combinations(channel_count: int) -> list[tuple[int, int, int]]:
    return [(a, b, c) for a in range(channel_count)
            for b in range(channel_count) for c in range(channel_count)]


class MapProvider(Protocol):
    def load(self) -> tuple[dict[str, SiteMaps], np.ndarray, np.ndarray]:
        """Return maps, geometry-valid mask, and receiver heights."""


class NpzMapProvider:
    """Load the generated per-site RT maps on one aligned region grid."""

    def __init__(self, region_dir: str | Path):
        self.region_dir = Path(region_dir)

    def load(self) -> tuple[dict[str, SiteMaps], np.ndarray, np.ndarray]:
        paths = sorted((self.region_dir / "rss").glob("*.npz"))
        if not paths:
            raise ValueError(f"No site RSS maps under {self.region_dir / 'rss'}")
        maps: dict[str, SiteMaps] = {}
        geometry = heights = None
        for path in paths:
            with np.load(path) as data:
                dbm = np.asarray(data["rss_dbm"], dtype=np.float32)
                valid = np.asarray(data["valid_mask"], dtype=bool)
                z = np.asarray(data["receiver_heights_m"], dtype=np.float32)
                hit = (np.asarray(data["ray_hit_mask"], dtype=bool)
                       if "ray_hit_mask" in data else dbm > -159.999)
            if dbm.ndim != 4 or dbm.shape[0] != 3 or valid.shape != dbm.shape[1:]:
                raise ValueError(f"Invalid map shape: {path}")
            if hit.shape != dbm.shape or z.shape != (dbm.shape[1],):
                raise ValueError(f"Invalid hit mask or receiver heights: {path}")
            if not np.isfinite(dbm).all():
                raise ValueError(f"Non-finite RSS: {path}")
            if geometry is None:
                geometry, heights = valid, z
            elif not np.array_equal(geometry, valid) or not np.array_equal(heights, z):
                raise ValueError(f"Site maps use different grids or masks: {path}")
            # The -160 dBm floor is a storage convention, not received power.
            watts = np.where(hit & valid[None], 10 ** ((dbm - 30.0) / 10.0), 0.0)
            maps[path.stem] = SiteMaps(path.stem, watts.astype(np.float32), hit)
        return maps, geometry, heights


class OnDemandSionnaMapProvider(Mapping[str, SiteMaps]):
    """Generate a site's RT map at first access, then reuse its NPZ on disk."""

    lazy_maps = True

    def __init__(self, region_dir: str | Path, dataset_code: str | Path,
                 samples_per_tx: int = 1000000, config_path: str | Path | None = None):
        self.region_dir = Path(region_dir)
        self.dataset_code = Path(dataset_code)
        self.config_path = Path(config_path) if config_path else self.dataset_code / "configs/generation_baseline.yaml"
        self.samples_per_tx = int(samples_per_tx)
        if self.samples_per_tx < 1:
            raise ValueError("samples_per_tx must be positive")
        manifest = json.loads((self.region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
        self.sites = {site["site_id"]: site for site in manifest["sites"]}
        self.original_ids = set(self.sites)
        self.proposals: dict[str, Path] = {}
        self.extent_m = float(manifest["extent_m"])
        if not self.sites:
            raise ValueError("No candidate sites in scene manifest")
        import yaml
        self.settings = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256()
        for path in (self.config_path, self.dataset_code / "generate_rss.py",
                     self.dataset_code / "configs/grid_1280.yaml",
                     self.region_dir / "buildings.obj", self.region_dir / "ground.obj",
                     self.region_dir / "building_height_m.npy"):
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
        self.rt_cache_key = digest.hexdigest()
        grid = yaml.safe_load((self.dataset_code / "configs/grid_1280.yaml").read_text(encoding="utf-8"))["grid"]
        self.heights = np.asarray(grid["receiver_heights_m"], dtype=np.float32)
        building = np.load(self.region_dir / "building_height_m.npy")
        self.geometry = building[None] < self.heights[:, None, None]
        self._memory: dict[str, SiteMaps] = {}
        self.disk_hits = 0
        self.rt_generations = 0

    def register_site(self, site: dict) -> None:
        """Register a legally proposed road/roof site without changing dataset files."""
        site_id = site["site_id"]
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", site_id) or site_id in self.sites:
            raise ValueError(f"Invalid or duplicate proposed site ID: {site_id}")
        if site.get("type") not in {"roadside", "rooftop"}:
            raise ValueError("Proposed site type must be roadside or rooftop")
        scenario = self.settings["sites"]["scenarios"][site["type"]]
        if float(site["height_agl_m"]) != float(scenario["nominal_antenna_height_agl_m"]):
            raise ValueError("Proposed site height does not match the RT scenario")
        if any(abs(float(site[axis])) >= self.extent_m / 2 for axis in ("x_m", "y_m")):
            raise ValueError("Proposed site is outside the region")
        cache_dir = self.region_dir / "site_planning_rt_cache"
        cache_dir.mkdir(exist_ok=True)
        spec = cache_dir / f"{site_id}.site.json"
        spec.write_text(json.dumps(site, sort_keys=True), encoding="utf-8")
        self.sites[site_id] = site
        self.proposals[site_id] = spec

    def __iter__(self) -> Iterator[str]:
        return iter(self.sites)

    def __len__(self) -> int:
        return len(self.sites)

    def __contains__(self, key: object) -> bool:
        return key in self.sites

    def _cache_valid(self, site_id: str, path: Path) -> bool:
        meta_path = path.with_suffix(".json")
        if not path.is_file() or not meta_path.is_file():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        site = self.sites[site_id]
        scenario = self.settings["sites"]["scenarios"][site["type"]]
        return (meta.get("site") == site
                and meta.get("samples_per_tx") == self.samples_per_tx
                and meta.get("max_depth") == int(self.settings["ray_tracing"]["max_depth"])
                and meta.get("frequency_hz") == float(self.settings["radio"]["pilot_frequency_hz"])
                and meta.get("tilt_deg") == float(scenario["downtilt_deg"])
                and meta.get("tx_power_dbm") == float(scenario["tx_power_dbm"])
                and meta.get("rt_cache_key", self.rt_cache_key) == self.rt_cache_key)

    def __getitem__(self, site_id: str) -> SiteMaps:
        if site_id not in self.sites:
            raise KeyError(site_id)
        if site_id in self._memory:
            return self._memory[site_id]
        output_dir = self.region_dir / "site_planning_rt_cache"
        original = self.region_dir / "rss" / f"{site_id}.npz"
        cached = output_dir / f"{site_id}.npz"
        if site_id in self.original_ids and self._cache_valid(site_id, original):
            path = original
            self.disk_hits += 1
        elif self._cache_valid(site_id, cached):
            path = cached
            self.disk_hits += 1
        else:
            path = cached
            command = [sys.executable, str(self.dataset_code / "generate_rss.py"),
                       str(self.region_dir), "--config", str(self.config_path),
                       "--samples-per-tx", str(self.samples_per_tx),
                       "--site-id", site_id, "--output-dir", str(output_dir)]
            if site_id in self.proposals:
                command.extend(("--site-spec-json", str(self.proposals[site_id])))
            subprocess.run(command, check=True)
            self.rt_generations += 1
        with np.load(path) as data:
            dbm = np.asarray(data["rss_dbm"], dtype=np.float32)
            valid = np.asarray(data["valid_mask"], dtype=bool)
            hit = (np.asarray(data["ray_hit_mask"], dtype=bool)
                   if "ray_hit_mask" in data else dbm > -159.999)
            heights = np.asarray(data["receiver_heights_m"], dtype=np.float32)
        if (dbm.shape != (3,) + self.geometry.shape or not np.array_equal(valid, self.geometry)
                or not np.array_equal(heights, self.heights) or hit.shape != dbm.shape):
            raise ValueError(f"Generated RT map does not match scene grid: {path}")
        watts = np.where(hit & valid[None], 10 ** ((dbm - 30.0) / 10.0), 0.0)
        result = SiteMaps(site_id, watts.astype(np.float32), hit)
        self._memory[site_id] = result
        return result

    def load(self):
        return self, self.geometry, self.heights


@dataclass(frozen=True)
class EvaluationConfig:
    bandwidth_hz: float = 20e6
    noise_figure_db: float = 7.0
    temperature_k: float = 290.0
    rss_threshold_dbm: float = -100.0
    sinr_threshold_db: float = 0.0
    same_site_interference: bool = True
    min_site_spacing_m: float = 100.0
    rss_weight: float = 0.05
    rooftop_bonus: float = 0.001


class CoverageEvaluator:
    def __init__(self, maps: dict[str, SiteMaps], geometry: np.ndarray,
                 config: EvaluationConfig, channel_count: int = 3,
                 site_info: dict[str, dict] | None = None):
        if channel_count < 1 or config.bandwidth_hz <= 0 or config.temperature_k <= 0:
            raise ValueError("Invalid channel count, bandwidth, or temperature")
        if config.noise_figure_db < 0 or not np.any(geometry):
            raise ValueError("Invalid noise figure or empty evaluation area")
        if config.min_site_spacing_m < 0 or config.rss_weight < 0 or config.rooftop_bonus < 0:
            raise ValueError("Invalid spacing or objective weights")
        self.maps, self.geometry, self.config = maps, geometry.astype(bool), config
        self.site_info = site_info or {}
        self.channel_count = channel_count
        self._cache: dict[tuple[tuple[str, tuple[int, int, int]], ...], dict[str, object]] = {}
        self.noise_w = (1.380649e-23 * config.temperature_k * config.bandwidth_hz
                        * 10 ** (config.noise_figure_db / 10))

    def evaluate(self, choices: list[Choice]) -> dict[str, object]:
        if len({c.site_id for c in choices}) != len(choices):
            raise ValueError("A site can only be selected once")
        for choice in choices:
            channels = choice.channels()
            if (choice.site_id not in self.maps or len(channels) != 3
                    or any(not isinstance(ch, int) or not 0 <= ch < self.channel_count
                           for ch in channels)):
                raise ValueError(f"Unknown site or channel: {choice}")
        if not self.valid_plan(choices):
            raise ValueError("Selected sites violate minimum spacing")
        key = tuple(sorted((c.site_id, c.channels()) for c in choices))
        if key in self._cache:
            return self._cache[key]
        shape = self.geometry.shape
        if not choices:
            zeros = [0.0] * shape[0]
            result = {"rss_coverage": 0.0, "sinr_coverage": 0.0,
                    "joint_coverage": 0.0, "joint_by_height": zeros}
            self._cache[key] = result
            return result
        powers = np.stack([self.maps[c.site_id].rss_w for c in choices], axis=0)
        flat = powers.reshape((-1,) + shape)
        channels = np.asarray([ch for c in choices for ch in c.channels()])
        site_indices = np.repeat(np.arange(len(choices)), 3)
        # Association uses the strongest received sector across all channels.
        serving = flat.argmax(axis=0)
        signal = np.take_along_axis(flat, serving[None], axis=0)[0]
        per_channel = np.stack([flat[channels == ch].sum(axis=0, dtype=np.float64)
                                for ch in range(self.channel_count)])
        interference = np.take_along_axis(per_channel, channels[serving][None], axis=0)[0] - signal
        if not self.config.same_site_interference:
            # Only same-frequency sectors from the serving site are removed.
            same_site_channel = np.stack([
                np.stack([powers[i, channels[i*3:(i+1)*3] == ch].sum(axis=0, dtype=np.float64)
                          for ch in range(self.channel_count)])
                for i in range(len(choices))])
            same_site_total = same_site_channel[site_indices[serving], channels[serving],
                                                np.arange(shape[0])[:, None, None],
                                                np.arange(shape[1])[None, :, None],
                                                np.arange(shape[2])[None, None, :]]
            interference -= same_site_total - signal
        interference = np.maximum(interference, 0.0)
        sinr = signal / (interference + self.noise_w)
        rss_ok = signal >= 10 ** ((self.config.rss_threshold_dbm - 30) / 10)
        sinr_ok = sinr >= 10 ** (self.config.sinr_threshold_db / 10)
        valid = self.geometry
        joint = rss_ok & sinr_ok
        result = {
            "rss_coverage": float(np.count_nonzero(valid & rss_ok) / valid.sum()),
            "sinr_coverage": float(np.count_nonzero(valid & sinr_ok) / valid.sum()),
            "joint_coverage": float(np.count_nonzero(valid & joint) / valid.sum()),
            "joint_by_height": [float(np.count_nonzero(valid[z] & joint[z]) / valid[z].sum())
                                if valid[z].any() else None for z in range(shape[0])],
        }
        self._cache[key] = result
        return result

    def valid_plan(self, choices: list[Choice]) -> bool:
        if not self.site_info:
            return True
        for i, first in enumerate(choices):
            for second in choices[i + 1:]:
                a, b = self.site_info.get(first.site_id), self.site_info.get(second.site_id)
                if a is None or b is None:
                    continue
                if np.hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"]) < self.config.min_site_spacing_m:
                    return False
        return True

    def planning_score(self, choices: list[Choice]) -> float:
        metrics = self.evaluate(choices)
        rooftops = sum(self.site_info.get(c.site_id, {}).get("type") == "rooftop"
                       for c in choices)
        return (float(metrics["joint_coverage"])
                + self.config.rss_weight * float(metrics["rss_coverage"])
                + self.config.rooftop_bonus * rooftops / max(1, len(choices)))


class Planner(Protocol):
    def plan(self, evaluator: CoverageEvaluator, existing: list[Choice],
             candidates: list[str], budget: int) -> list[Choice]: ...


class GreedyPlanner:
    def plan(self, evaluator: CoverageEvaluator, existing: list[Choice],
             candidates: list[str], budget: int) -> list[Choice]:
        selected = list(existing)
        available = sorted(set(candidates) - {c.site_id for c in selected})
        for _ in range(min(budget, len(available))):
            baseline = evaluator.planning_score(selected)
            options = [(evaluator.planning_score(selected + [Choice(site, channel)]),
                        site, channel)
                       for site in available for channel in sector_combinations(evaluator.channel_count)
                       if evaluator.valid_plan(selected + [Choice(site, channel)])]
            if not options:
                break
            score, site, channel = max(options, key=lambda item: (item[0], -available.index(item[1]),
                                                        tuple(-x for x in item[2])))
            if score <= baseline:
                break
            selected.append(Choice(site, channel))
            available.remove(site)
        return selected


class RandomPlanner:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def plan(self, evaluator: CoverageEvaluator, existing: list[Choice],
             candidates: list[str], budget: int) -> list[Choice]:
        selected = list(existing)
        available = sorted(set(candidates) - {c.site_id for c in selected})
        for site in self.rng.choice(available, size=min(budget, len(available)), replace=False):
            channels = tuple(int(x) for x in self.rng.integers(evaluator.channel_count, size=3))
            selected.append(Choice(str(site), channels))
        return selected
