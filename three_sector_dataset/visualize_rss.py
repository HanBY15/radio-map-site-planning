"""Save RSS and geometry overview PNGs for one region."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def render(npz: Path, destination: Path, vmin: float, vmax: float, dpi: int) -> None:
    with np.load(npz) as data:
        rss = data["rss_dbm"]
        valid = data["valid_mask"].astype(bool)
        buildings = data["building_height_m"]
        heights = data["receiver_heights_m"]
    if rss.ndim != 4 or rss.shape[:2] != (3, 4) or valid.shape != rss.shape[1:]:
        raise ValueError(f"Unexpected RSS/mask shapes: {rss.shape}, {valid.shape}")
    if buildings.shape != rss.shape[2:] or len(heights) != 4 or not np.isfinite(rss).all():
        raise ValueError("Invalid building grid, heights, or RSS values")
    meta_file = npz.with_suffix(".json")
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    destination.mkdir(parents=True, exist_ok=True)
    half = rss.shape[-1] * 0.005 / 2
    extent = (-half, half, -half, half)
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("#d1d5db")

    fig, axes = plt.subplots(4, 4, figsize=(17, 16), sharex=True, sharey=True,
                             constrained_layout=True)
    azimuths = meta.get("sector_azimuth_deg", [0, 120, 240])
    for height in range(4):
        for sector in range(4):
            values = rss[sector, height] if sector < 3 else rss[:, height].max(axis=0)
            image = axes[height, sector].imshow(
                np.ma.masked_where(~valid[height], values), origin="lower", extent=extent,
                cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            label = f"Sector {sector + 1} ({azimuths[sector]:g}°)" if sector < 3 else "Best sector"
            axes[height, sector].set_title(f"{label} · {heights[height]:g} m")
            if sector == 0:
                axes[height, sector].set_ylabel("Y (km)")
            if height == 3:
                axes[height, sector].set_xlabel("X (km)")
    fig.colorbar(image, ax=axes, label="RSS (dBm)", shrink=0.72)
    fig.suptitle(f"{npz.parent.parent.name} / {npz.stem} · grey = invalid receiver")
    out = destination / f"{npz.stem}_rss.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    image = axes[0, 0].imshow(buildings, origin="lower", extent=extent,
                              cmap="magma", interpolation="nearest")
    axes[0, 0].set_title("Building height (m)")
    fig.colorbar(image, ax=axes[0, 0], shrink=0.8)
    mask_cmap = ListedColormap(["#a37b52", "#75ad83"])
    for height, ax in enumerate([axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]):
        ax.imshow(valid[height].astype(np.uint8), origin="lower", extent=extent,
                  cmap=mask_cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"Valid at {heights[height]:g} m: {valid[height].mean():.1%}")
    axes[1, 2].axis("off")
    lines = [f"Region: {npz.parent.parent.name}", f"Site: {npz.stem}",
             f"Shape: {list(rss.shape)}", f"Frequency: {meta.get('frequency_hz', '?')} Hz",
             f"TX power: {meta.get('tx_power_dbm', '?')} dBm",
             f"Samples/TX: {meta.get('samples_per_tx', '?')}"]
    for height in range(4):
        values = rss[:, height, valid[height]]
        fraction = float(np.mean(values <= -159.9)) if values.size else float("nan")
        lines.append(f"{heights[height]:g} m: {fraction:.1%} at RSS floor")
    axes[1, 2].text(0.03, 0.97, "\n".join(lines), va="top", family="monospace",
                    transform=axes[1, 2].transAxes)
    fig.suptitle("Geometry and receiver mask · brown = invalid, green = valid")
    diagnostics = destination / f"{npz.stem}_diagnostics.png"
    fig.savefig(diagnostics, dpi=dpi)
    plt.close(fig)
    print(f"Saved {out} and {diagnostics}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region_dir", type=Path)
    parser.add_argument("--site", help="Site ID; default: every NPZ in this region")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--vmin", type=float, default=-160.0)
    parser.add_argument("--vmax", type=float, default=-30.0)
    parser.add_argument("--dpi", type=int, default=130)
    args = parser.parse_args()
    if args.vmin >= args.vmax or args.dpi <= 0:
        parser.error("Require --vmin < --vmax and positive --dpi")
    rss_dir = args.region_dir / "rss"
    files = [rss_dir / f"{args.site}.npz"] if args.site else sorted(rss_dir.glob("*.npz"))
    if not files or any(not path.is_file() for path in files):
        parser.error(f"No RSS NPZ found in {rss_dir}")
    destination = args.output_dir or args.region_dir / "visualizations"
    for path in files:
        render(path, destination, args.vmin, args.vmax, args.dpi)


if __name__ == "__main__":
    main()
