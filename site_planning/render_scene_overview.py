"""Render coverage-free top-down maps for the validation scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from pyproj import Transformer


def road_segments(path: Path, local_crs: str) -> list[np.ndarray]:
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    project = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
    segments: list[np.ndarray] = []
    for feature in features:
        geometry = feature.get("geometry") or {}
        kind = geometry.get("type")
        coordinates = geometry.get("coordinates", [])
        lines = [coordinates] if kind == "LineString" else coordinates if kind == "MultiLineString" else []
        for line in lines:
            if len(line) < 2:
                continue
            points = np.asarray(line, dtype=np.float64)
            x, y = project.transform(points[:, 0], points[:, 1])
            segments.append(np.column_stack((x, y)))
    return segments


def render(region_dir: Path, output_dir: Path, existing_ids: list[str]) -> list[Path]:
    scene = json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    buildings = np.load(region_dir / "building_height_m.npy")
    sites = scene["sites"]
    extent = float(scene["extent_m"])
    half = extent / 2
    lines = road_segments(region_dir / "roads.geojson", scene["local_crs"])
    cmap = LinearSegmentedColormap.from_list("building", ["#d6dce0", "#89939e", "#3d4853"])
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for with_sites in (False, True):
        fig, ax = plt.subplots(figsize=(8, 8), dpi=220)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f8f9f7")
        ax.add_collection(LineCollection(lines, colors="#c5cac8", linewidths=0.65,
                                         alpha=0.9, zorder=1))
        visible = np.ma.masked_where(buildings <= 0, buildings)
        ax.imshow(visible, origin="lower", extent=(-half, half, -half, half),
                  cmap=cmap, vmin=0, vmax=max(35, float(np.percentile(buildings[buildings > 0], 95))),
                  interpolation="nearest", zorder=2)
        if with_sites:
            existing = set(existing_ids)
            for site_type, marker, color, size in (
                ("roadside", "o", "#159e87", 31),
                ("rooftop", "^", "#d99b31", 39),
            ):
                selected = [s for s in sites if s["type"] == site_type and s["site_id"] not in existing]
                ax.scatter([s["x_m"] for s in selected], [s["y_m"] for s in selected],
                           marker=marker, s=size, c=color, edgecolors="white",
                           linewidths=0.65, zorder=4)
            for site in sites:
                if site["site_id"] not in existing:
                    continue
                x, y = site["x_m"], site["y_m"]
                ax.scatter([x], [y], marker="X", s=130, c="#e7433b",
                           edgecolors="white", linewidths=1.0, zorder=6)
                ax.annotate(f"P₀  {site['site_id']}", (x, y), xytext=(8, 8),
                            textcoords="offset points", fontsize=10, weight="bold",
                            color="#b32120", zorder=7,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.83,
                                  "boxstyle": "round,pad=0.2"})
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1)
        suffix = "_sites" if with_sites else ""
        path = output_dir / f"scene_overview_{scene['region_id']}{suffix}.png"
        fig.savefig(path, dpi=220, facecolor="white", pad_inches=0)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("site_planning/outputs/site_planning/v4_radiomap_regions.json"))
    parser.add_argument("--data-root", type=Path, default=Path("three_sector_dataset/artifacts"))
    parser.add_argument("--output-dir", type=Path, default=Path("site_planning/outputs/site_planning"))
    parser.add_argument("--regions", nargs="*", help="Defaults to all validation regions in the manifest")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = {item["region"]: item for item in manifest["test"]}
    regions = args.regions or list(cases)
    for region in regions:
        if region not in cases:
            parser.error(f"{region} is not a validation region in {args.manifest}")
        existing = [item["site_id"] for item in cases[region]["existing"]]
        for path in render(args.data_root / region, args.output_dir, existing):
            print(path)


if __name__ == "__main__":
    main()
