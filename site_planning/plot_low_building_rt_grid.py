"""Render a clean 3-sector by 4-height Sionna-RT RSS grid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np

from site_planning.render_scene_overview import road_segments


ROOT = Path(__file__).resolve().parents[1]


def render(region: str, site: str, output: Path) -> None:
    region_dir = ROOT / "three_sector_dataset/artifacts" / region
    source = region_dir / "rss" / f"{site}.npz"
    with np.load(source) as data:
        rss = np.asarray(data["rss_dbm"], dtype=np.float32)
        valid = np.asarray(data["valid_mask"], dtype=bool)
        heights = np.asarray(data["receiver_heights_m"], dtype=float)
        hit = (np.asarray(data["ray_hit_mask"], dtype=bool)
               if "ray_hit_mask" in data.files else rss > -159.999)
        buildings = np.asarray(data["building_height_m"])
    if rss.shape != (3, 4, 256, 256) or valid.shape != (4, 256, 256):
        raise ValueError(f"Unexpected map shape: {rss.shape}, {valid.shape}")
    image = np.where(valid[None] & hit, rss, np.nan)
    norm = Normalize(vmin=-110, vmax=-30)
    scene = json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    chosen = next(item for item in scene["sites"] if item["site_id"] == site)
    half = float(scene["extent_m"]) / 2
    extent = (-half, half, -half, half)
    roads = road_segments(region_dir / "roads.geojson", scene["local_crs"])
    fig, axes = plt.subplots(3, 4, figsize=(13.6, 10.2), dpi=200, facecolor="white")
    for sector in range(3):
        for layer in range(4):
            ax = axes[sector, layer]
            ax.set_facecolor("#f8f9f7")
            ax.add_collection(LineCollection(roads, colors="#d4d9d7",
                                                 linewidths=.35, zorder=1))
            rss_artist = ax.imshow(image[sector, layer], origin="lower", cmap="turbo",
                                   norm=norm, extent=extent,
                                   interpolation="nearest", zorder=2)
            height_slice = np.ma.masked_where(
                buildings < heights[layer], np.ones_like(buildings))
            ax.imshow(height_slice, origin="lower", extent=extent,
                      cmap="Greys", vmin=0, vmax=1, interpolation="nearest",
                      zorder=3)
            ax.scatter([chosen["x_m"]], [chosen["y_m"]], marker="^", s=22,
                       facecolor="#e1433c", edgecolors="white",
                       linewidths=.35, zorder=4)
            ax.set(xlim=extent[:2], ylim=extent[2:])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            for spine in ax.spines.values():
                spine.set_color("#cbd0d3")
                spine.set_linewidth(.7)
            if sector == 0:
                ax.set_title(f"{heights[layer]:g} m", fontsize=15, pad=10)
            if layer == 0:
                ax.set_ylabel(f"Sector {sector + 1}", fontsize=15, labelpad=13)
    fig.subplots_adjust(left=.085, right=.89, top=.94, bottom=.02,
                        wspace=.065, hspace=.07)
    bar_ax = fig.add_axes((.925, .17, .022, .68))
    fig.colorbar(rss_artist, cax=bar_ax).set_label("RSS (dBm)", fontsize=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=.06)
    fig.savefig(output.with_suffix(".pdf"), facecolor="white",
                bbox_inches="tight", pad_inches=.06)
    plt.close(fig)
    print(f"Saved {output}; building fraction={(buildings > 0).mean():.3%}; "
          f"RT RSS shared display range=[-110, -30] dBm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="rotterdam_outer_ne")
    parser.add_argument("--site", default="road_2")
    parser.add_argument("--output", type=Path, default=ROOT /
                        "site_planning/outputs/site_planning/low_building_rt_maps/"
                        "rotterdam_outer_ne_road_2_rt_rss_3x4_layout_overlay.png")
    args = parser.parse_args()
    render(args.region, args.site, args.output)


if __name__ == "__main__":
    main()
