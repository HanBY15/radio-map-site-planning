"""Export RT-audited SINR maps for RadioMap- and Sionna-selected plans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from site_planning.core import Choice, NpzMapProvider
from site_planning.plot_radiomap_process import render_sinr_single, sinr_db


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="amsterdam_west")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--data-root", type=Path, default=Path("three_sector_dataset/artifacts"))
    parser.add_argument("--manifest", type=Path, default=Path("site_planning/outputs/site_planning/v4_radiomap_regions.json"))
    parser.add_argument("--result", type=Path, default=Path("site_planning/outputs/site_planning/radiomap_beam_rt.json"))
    parser.add_argument("--evaluation", type=Path, default=Path("site_planning/evaluation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("site_planning/outputs/site_planning"))
    args = parser.parse_args()

    scene_dir = args.data_root / args.region
    scene = json.loads((scene_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    maps, geometry, heights = NpzMapProvider(scene_dir).load()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    case = next(row for row in manifest["test"] if row["region"] == args.region)
    existing = [Choice(item["site_id"], tuple(item["channel"])) for item in case["existing"]]
    results = json.loads(args.result.read_text(encoding="utf-8"))
    result = next(row for row in results["rows"]
                  if row["region"] == args.region and row["k"] == args.k)
    config = json.loads(args.evaluation.read_text(encoding="utf-8"))["evaluation"]
    noise = (1.380649e-23 * config["temperature_k"] * config["bandwidth_hz"]
             * 10 ** (config["noise_figure_db"] / 10))
    half = float(scene["extent_m"]) / 2
    extent = (-half, half, -half, half)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for key, short, label in (
        ("radiomap_rt_audit", "radiomap", "RadioMap-selected · RT SINR"),
        ("rt_direct", "sionna_rt", "Sionna-RT-selected · RT SINR"),
    ):
        added = [Choice(item["site_id"], tuple(item["channel"]))
                 for item in result[key]["added"]]
        if len(added) != args.k:
            raise ValueError(f"{key} contains {len(added)} rather than {args.k} added sites")
        choices = existing + added
        field = sinr_db(maps, choices, geometry, noise)
        measured = float(np.count_nonzero((field >= config["sinr_threshold_db"]) & geometry)
                         / geometry.sum())
        reported = float(result[key]["metrics"]["sinr_coverage"])
        if abs(measured - reported) > 1e-9:
            raise ValueError(f"RT SINR mismatch for {key}: {measured} vs {reported}")
        output = args.output_dir / f"{args.region}_k{args.k}_{short}_selected_rt_sinr.png"
        render_sinr_single(scene, field[0], choices, extent,
                           f"{label} · {heights[0]:g} m", output)
        print(f"{short}: four-height SINR coverage {measured * 100:.4f}%")


if __name__ == "__main__":
    main()
