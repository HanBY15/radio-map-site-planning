"""Freeze RadioMap's region split and build a leakage-checked v4 manifest.

Only RadioMap train regions enter PPO training; RadioMap val regions are used
for v4 evaluation. RadioMap test regions stay held out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml


def _radio_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "radio_unfolding" / "three_sector.py").is_file():
        return path
    if path.name == "radio_unfolding" and (path / "three_sector.py").is_file():
        return path.parent
    raise ValueError(f"Expected radio_unfolding/three_sector.py under {path}")


def _radio_map_groups(root: Path, code_root: Path, ratios, seed, minimum):
    """Ask the existing RadioMap dataset for its exact region assignment."""
    sys.path.insert(0, str(code_root))
    from radio_unfolding.three_sector import ThreeSectorRSSDataset

    result = {}
    for group in ("train", "val", "test"):
        dataset = ThreeSectorRSSDataset(str(root), group,
                                        split_ratios=ratios, split_seed=seed,
                                        min_samples_per_tx=minimum)
        result[group] = list(dict.fromkeys(path.parent.parent.name for path, _ in dataset.samples))
    return result


_REGION_SUFFIXES = ("outer_nw", "outer_ne", "outer_sw", "outer_se",
                    "north", "south", "east", "west", "nw", "ne", "sw", "se")


def _city_id(region_id: str) -> str:
    for suffix in _REGION_SUFFIXES:
        if region_id.endswith("_"+suffix):
            return region_id[:-(len(suffix)+1)]
    return region_id


def _diverse_subset(regions: list[str], limit: int) -> list[str]:
    """Round-robin across cities while preserving each city's frozen order."""
    if not limit or limit >= len(regions):
        return list(regions)
    by_city: dict[str, list[str]] = {}
    for region in regions:
        by_city.setdefault(_city_id(region), []).append(region)
    selected = []
    while len(selected) < limit:
        for group in by_city.values():
            if group:
                selected.append(group.pop(0))
                if len(selected) == limit:
                    break
    return selected


def validate_v4_split_manifest(manifest: dict, split: dict) -> None:
    groups = {name: set(split[name]) for name in ("train", "val", "test")}
    if any(groups[a] & groups[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("RadioMap split contains overlapping regions")
    train = [row["region"] for row in manifest["train"]]
    validation = [row["region"] for row in manifest["test"]]
    if len(train) != len(set(train)) or len(validation) != len(set(validation)):
        raise ValueError("Duplicate v4 region")
    if not train or not validation:
        raise ValueError("v4 needs nonempty train and RadioMap val regions")
    if not set(train) <= groups["train"]:
        raise ValueError("v4 training region is outside RadioMap train split")
    if not set(validation) <= groups["val"]:
        raise ValueError("v4 validation region is outside RadioMap val split")
    if set(train) & set(validation):
        raise ValueError("v4 train/validation region overlap")
    if set(train+validation) & groups["test"]:
        raise ValueError("RadioMap test region leaked into v4")


def _existing_site(region: Path) -> dict:
    scene = json.loads((region / "scene_manifest.json").read_text(encoding="utf-8"))
    sites = scene["sites"]
    if not sites:
        raise ValueError(f"No sites in {region}")
    roads = sorted((s for s in sites if s["type"] == "roadside"),
                   key=lambda s: s["site_id"])
    chosen = roads[0] if roads else min(sites, key=lambda s: s["site_id"])
    return {"site_id": chosen["site_id"], "channel": [0, 1, 2]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--radio-unfolding-code", type=Path,
                        default=Path(__file__).resolve().parents[1],
                        help="RadioMap project root or its radio_unfolding package directory")
    parser.add_argument("--radiomap-config", type=Path,
                        help="RadioMap training config; defaults to CODE_ROOT/configs/three_sector_rss.yaml")
    parser.add_argument("--split-output", type=Path,
                        default=Path("outputs/site_planning/v4_radiomap_split.json"))
    parser.add_argument("--manifest-output", type=Path,
                        default=Path("outputs/site_planning/v4_radiomap_regions.json"))
    parser.add_argument("--max-train-regions", type=int, default=0,
                        help="0 uses every frozen RadioMap train region")
    parser.add_argument("--max-val-regions", type=int, default=0,
                        help="0 uses every frozen RadioMap val region")
    args = parser.parse_args()
    if args.max_train_regions < 0 or args.max_val_regions < 0:
        parser.error("Region limits must be nonnegative")
    try:
        code_root = _radio_root(args.radio_unfolding_code)
    except ValueError as error:
        parser.error(str(error) + "; pass --radio-unfolding-code")
    config_path = args.radiomap_config or code_root / "configs/three_sector_rss.yaml"
    if not config_path.is_file():
        parser.error(f"RadioMap config missing: {config_path}; pass --radiomap-config")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    params = config["data"]["params"]
    ratios = params["split_ratios"]
    seed = int(params["split_seed"])
    minimum = int(params["min_samples_per_tx"])
    args.split_output.parent.mkdir(parents=True, exist_ok=True)
    if args.split_output.is_file():
        frozen = json.loads(args.split_output.read_text(encoding="utf-8"))
        if (frozen.get("split_seed") != seed or frozen.get("split_ratios") != ratios or
                frozen.get("min_samples_per_tx") != minimum):
            parser.error("Existing frozen split differs from RadioMap config")
        split = frozen["regions"]
        print(f"Reusing frozen RadioMap split: {args.split_output}", flush=True)
    else:
        split = _radio_map_groups(args.data_root, code_root, ratios, seed, minimum)
        frozen = {"split_seed": seed, "split_ratios": ratios,
                  "min_samples_per_tx": minimum, "regions": split}
        args.split_output.write_text(json.dumps(frozen, ensure_ascii=False, indent=2)+"\n",
                                     encoding="utf-8")
        print(f"Frozen RadioMap split: {args.split_output}", flush=True)
    for group in ("train", "val", "test"):
        if not split[group]:
            parser.error(f"Frozen RadioMap {group} split is empty")
        for region_id in split[group]:
            if Path(region_id).name != region_id:
                parser.error(f"Invalid region ID: {region_id}")
            if not (args.data_root / region_id / "scene_manifest.json").is_file():
                parser.error(f"Frozen region absent from data root: {region_id}")
    digest = hashlib.sha256(args.split_output.read_bytes()).hexdigest()
    selected_train = _diverse_subset(split["train"], args.max_train_regions)
    selected_val = _diverse_subset(split["val"], args.max_val_regions)
    manifest = {
        "train": [{"region": region, "existing": [_existing_site(args.data_root / region)]}
                  for region in selected_train],
        "test": [{"region": region, "existing": [_existing_site(args.data_root / region)]}
                 for region in selected_val],
        "radio_map_split": {"path": str(args.split_output.resolve()),
                            "sha256": digest, "evaluation_group": "val",
                            "heldout_test_regions": split["test"]},
    }
    validate_v4_split_manifest(manifest, split)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n",
                                    encoding="utf-8")
    print(f"Saved {args.manifest_output}: train={len(selected_train)}/{len(split['train'])}, "
          f"val={len(selected_val)}/{len(split['val'])}, "
          f"heldout_test={len(split['test'])}", flush=True)


if __name__ == "__main__":
    main()
