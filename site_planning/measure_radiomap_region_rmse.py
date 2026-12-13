"""Measure zero-observation Radio Unfolding RSS RMSE on frozen validation regions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import radio_unfolding.bootstrap  # noqa: F401
from radio_unfolding.registry import REGISTRY
from radio_unfolding.three_sector import ThreeSectorRSSDataset


ROOT = Path(__file__).resolve().parents[1]
REGIONS = ("amsterdam_west", "barcelona_nw", "berlin_east")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "site_planning/outputs/three_sector_planning_finetune/best.pt")
    parser.add_argument("--data-root", type=Path, default=ROOT / "three_sector_dataset/artifacts")
    parser.add_argument("--split", type=Path, default=ROOT / "site_planning/outputs/site_planning/v4_radiomap_split.json")
    parser.add_argument("--output", type=Path, default=ROOT / "site_planning/outputs/site_planning/radiomap_three_region_rmse.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    params = cfg["data"]["params"]
    if cfg["data"]["name"] != "three_sector_rss":
        raise ValueError("Expected a three-sector RSS checkpoint")
    validity_mode = params.get("validity_mode", "geometry")
    frozen = json.loads(args.split.read_text(encoding="utf-8"))["regions"]
    if not set(REGIONS) <= set(frozen["val"]) or set(REGIONS) & set(frozen["train"]):
        raise ValueError("Requested region is not validation-only")
    model = REGISTRY.build("model", cfg["model"]).cpu()
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    lo, hi = map(float, params.get("rss_range_dbm", (-160., -30.)))
    output = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": int(payload.get("epoch", -1)),
              "split": str(args.split), "validity_mode": validity_mode,
              "observation_mode": "zero", "rss_range_dbm": [lo, hi], "regions": {}}
    if args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous["checkpoint"] != output["checkpoint"] or previous["split"] != output["split"]:
            raise ValueError("Cannot combine results from different checkpoints or splits")
        output["regions"].update(previous["regions"])
    for region in args.regions:
        dataset = ThreeSectorRSSDataset(
            root=str(args.data_root), split="val", split_manifest_path=str(args.split),
            selected_regions=[region], rss_range_dbm=(lo, hi),
            building_height_scale_m=float(params.get("building_height_scale_m", 50.)),
            los_mode=params.get("los_mode", "raytrace"),
            min_samples_per_tx=int(params.get("min_samples_per_tx", 0)),
            validity_mode=validity_mode,
            antenna_gain_enabled=bool(params.get("antenna_gain_enabled", True)),
            split_seed=int(params.get("split_seed", 42)),
            split_ratios=params.get("split_ratios", (0.8, 0.1, 0.1)))
        # selected_regions applies only to inference_only=True in this dataset API.
        # Keep target loading enabled, then explicitly restrict the sample list.
        dataset.samples = [(path, sector) for path, sector in dataset.samples
                           if path.parent.parent.name == region]
        if len(dataset.samples) != 48 * 3:
            raise ValueError(f"Expected 144 sector maps for {region}, got {len(dataset.samples)}")
        squared_error = 0.0
        valid_count = 0.0
        site_ids = set()
        with torch.inference_mode():
            for begin in range(0, len(dataset), args.batch_size):
                batch = [dataset[i] for i in range(begin, min(begin + args.batch_size, len(dataset)))]
                features = {key: torch.stack([sample[key] for sample in batch])
                            for key in batch[0] if isinstance(batch[0][key], torch.Tensor) and key != "rm"}
                # The checkpoint was trained without samples; provide no observed RSS.
                pred = model(features).prediction.float()
                target = torch.stack([sample["rm"] for sample in batch]).float()
                mask = features["valid_mask"].float()
                if pred.shape != target.shape or mask.shape != target.shape:
                    raise ValueError(f"Unexpected tensor shapes: {pred.shape}, {target.shape}, {mask.shape}")
                squared_error += float((((pred.clamp(0, 1) - target) * mask) ** 2).sum())
                valid_count += float(mask.sum())
                site_ids.update(sample["sample_id"].split("/")[1] for sample in batch)
        normalized = float(np.sqrt(squared_error / valid_count))
        output["regions"][region] = {"sites": len(site_ids), "sector_maps": len(dataset),
                                     "valid_cells": int(valid_count),
                                     "rmse_normalized": normalized,
                                     "rmse_dbm": normalized * (hi - lo)}
        print(f"{region}: {normalized:.5f} normalized, {normalized * (hi-lo):.3f} dB; "
              f"{len(site_ids)} sites, {len(dataset)} sector maps", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
