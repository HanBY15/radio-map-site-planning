"""Render an oblique 3D Amsterdam West scene for the Radio Unfolding figure."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REGION = ROOT / "three_sector_dataset/artifacts/amsterdam_west"
OUTPUT = ROOT / "site_planning/outputs/site_planning/radio_unfolding_amsterdam_west_assets"


def render(output: Path, crop_m: float = 760) -> None:
    scene = json.loads((REGION / "scene_manifest.json").read_text(encoding="utf-8"))
    raw = np.load(REGION / "building_height_m.npy")
    meta = json.loads((REGION / "rss/roof_20.json").read_text(encoding="utf-8"))
    site = meta["site"]
    tx_x, tx_y = float(site["x_m"]), float(site["y_m"])
    tx_height = float(site["height_agl_m"])
    cell_m = float(scene["extent_m"]) / raw.shape[0]
    factor = 2
    grid = raw.reshape(128, factor, 128, factor).max(axis=(1, 3))
    block_m = cell_m * factor
    x_centers = (np.arange(grid.shape[1]) + .5) * block_m - scene["extent_m"] / 2
    y_centers = (np.arange(grid.shape[0]) + .5) * block_m - scene["extent_m"] / 2
    half = crop_m / 2
    x_keep = (x_centers >= tx_x - half) & (x_centers <= tx_x + half)
    y_keep = (y_centers >= tx_y - half) & (y_centers <= tx_y + half)
    heights = grid[np.ix_(y_keep, x_keep)]
    xs, ys = x_centers[x_keep], y_centers[y_keep]
    d = block_m / 2

    roofs = []
    walls = []
    roof_heights = []
    wall_heights = []
    for row, cy in enumerate(ys):
        for col, cx in enumerate(xs):
            h = float(heights[row, col])
            if h <= 0:
                continue
            x0, x1, y0, y1 = cx - d, cx + d, cy - d, cy + d
            roofs.append([(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)])
            roof_heights.append(h)
            neighbors = (
                (row - 1, col, [(x0, y0), (x1, y0)]),
                (row + 1, col, [(x1, y1), (x0, y1)]),
                (row, col - 1, [(x0, y1), (x0, y0)]),
                (row, col + 1, [(x1, y0), (x1, y1)]),
            )
            for nr, nc, ((ax, ay), (bx, by)) in neighbors:
                adjacent = (float(heights[nr, nc])
                            if 0 <= nr < heights.shape[0] and 0 <= nc < heights.shape[1]
                            else 0.0)
                if adjacent < h:
                    walls.append([(ax, ay, adjacent), (bx, by, adjacent),
                                  (bx, by, h), (ax, ay, h)])
                    wall_heights.append(h)

    fig = plt.figure(figsize=(10, 8.2), dpi=200, facecolor="white")
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.set_facecolor("white")
    ground = [[(tx_x-half, tx_y-half, 0), (tx_x+half, tx_y-half, 0),
               (tx_x+half, tx_y+half, 0), (tx_x-half, tx_y+half, 0)]]
    ax.add_collection3d(Poly3DCollection(ground, facecolors="#f3f5f4",
                                          edgecolors="none", zorder=0))
    height_norm = Normalize(0, 45)
    roof_cmap = LinearSegmentedColormap.from_list(
        "roof_height", ["#c8d1d7", "#8293a0", "#263d50"])
    wall_cmap = LinearSegmentedColormap.from_list(
        "wall_height", ["#e3e7e9", "#b8c4cb", "#748896"])
    ax.add_collection3d(Poly3DCollection(walls,
                                          facecolors=wall_cmap(height_norm(wall_heights)),
                                          edgecolors="#596168", linewidths=.04,
                                          zorder=2))
    ax.add_collection3d(Poly3DCollection(roofs,
                                          facecolors=roof_cmap(height_norm(roof_heights)),
                                          edgecolors="#15191c", linewidths=.10,
                                          zorder=3))
    colors = ["#da3e3c", "#2ca363", "#377fce"]
    for index, (azimuth, color) in enumerate(zip(meta["sector_azimuth_deg"], colors)):
        angles = np.deg2rad(np.linspace(azimuth - 35, azimuth + 35, 17))
        radius = 175
        wedge = [(tx_x, tx_y, 1)] + [
            (tx_x + radius * np.cos(a), tx_y + radius * np.sin(a), 1)
            for a in angles]
        ax.add_collection3d(Poly3DCollection([wedge], facecolors=color,
                                              edgecolors=color, alpha=.24,
                                              linewidths=1.3, zorder=1))
        a = np.deg2rad(azimuth)
        ex, ey = tx_x + 155 * np.cos(a), tx_y + 155 * np.sin(a)
        ax.plot([tx_x, ex], [tx_y, ey], [tx_height + 21, tx_height + 21],
                color=color, linewidth=3, zorder=8)
        ax.text(ex, ey, tx_height + 25, f"S{index}", color=color,
                fontsize=11, weight="bold", zorder=9)
    ax.plot([tx_x, tx_x], [tx_y, tx_y], [tx_height, tx_height + 21],
            color="#c72328", linewidth=3, zorder=9)
    ax.scatter([tx_x], [tx_y], [tx_height + 21], marker="^", s=180,
               color="#e23b36", edgecolors="white", linewidths=1.2,
               depthshade=False, zorder=10)
    ax.text(tx_x, tx_y, tx_height + 33, "roof_20 · Tx", fontsize=12,
            weight="bold", color="#20242a", zorder=10)
    ax.set(xlim=(tx_x-half, tx_x+half), ylim=(tx_y-half, tx_y+half), zlim=(0, 70))
    ax.set_box_aspect((1, 1, .50), zoom=1.04)
    ax.view_init(elev=30, azim=-115)
    ax.set_axis_off()
    bar_ax = fig.add_axes((.36, .055, .28, .018))
    scalar = plt.cm.ScalarMappable(norm=height_norm, cmap=roof_cmap)
    colorbar = fig.colorbar(scalar, cax=bar_ax, orientation="horizontal")
    colorbar.set_ticks([0, 10, 20, 30, 40])
    colorbar.set_label("Building height (m)", fontsize=10)
    fig.subplots_adjust(0, 0, 1, 1)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"01_scene_3d_roof20.{ext}", dpi=200,
                    facecolor="white", bbox_inches="tight", pad_inches=.05)
    plt.close(fig)
    readme = output / "README.md"
    if readme.exists():
        content = readme.read_text(encoding="utf-8")
        if "01_scene_3d_roof20" not in content:
            content += ("\n`01_scene_3d_roof20` shows a 760 m crop of the Amsterdam West "
                        "building-height raster as 3D blocks, with `roof_20` and its "
                        "three sector directions. Geometry is downsampled to 10 m "
                        "blocks for rendering only.\n")
        if "vertical scale is exaggerated" not in content:
            content += ("Roof color encodes building height (0–45 m). The vertical scale "
                        "is exaggerated for visibility; read height from the colorbar.\n")
        readme.write_text(content, encoding="utf-8")
    print(output / "01_scene_3d_roof20.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--crop-m", type=float, default=760)
    args = parser.parse_args()
    render(args.output, args.crop_m)


if __name__ == "__main__":
    main()
