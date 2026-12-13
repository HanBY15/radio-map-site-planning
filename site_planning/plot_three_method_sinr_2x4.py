"""Plot two receiver heights with the same four-column three-method layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

from site_planning.build_three_method_comparison import ROOT, RESULTS, METHODS, choices, load_rows
from site_planning.core import Choice, NpzMapProvider
from site_planning.plot_radiomap_process import sinr_db


STYLES = {
    frozenset(("greedy", "rt_direct", "radiomap_rt_audit")): ("#343a40", "o", "All three"),
    frozenset(("greedy", "rt_direct")): ("#e69f00", "D", "Greedy + RT"),
    frozenset(("rt_direct", "radiomap_rt_audit")): ("#188b91", "s", "RT + RadioMap"),
    frozenset(("greedy", "radiomap_rt_audit")): ("#8a6e31", "p", "Greedy + RadioMap"),
    frozenset(("greedy",)): ("#d45528", "^", "Greedy only"),
    frozenset(("rt_direct",)): ("#3273bd", "v", "RT only"),
    frozenset(("radiomap_rt_audit",)): ("#b949ab", "*", "RadioMap only"),
}


def plot(region: str, k: int, requested_heights: tuple[float, float], output: Path) -> None:
    region_dir = ROOT / "three_sector_dataset/artifacts" / region
    scene = json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    maps, geometry, heights = NpzMapProvider(region_dir).load()
    indices = []
    for height in requested_heights:
        match = np.flatnonzero(np.isclose(heights, height))
        if len(match) != 1:
            raise ValueError(f"Receiver height {height:g} m unavailable; choices: {heights.tolist()}")
        indices.append(int(match[0]))
    if indices[0] == indices[1]:
        raise ValueError("Choose two different receiver heights")

    partition = json.loads((RESULTS / "v4_radiomap_regions.json").read_text(encoding="utf-8"))
    case = next(item for item in partition["test"] if item["region"] == region)
    existing = [Choice(item["site_id"], tuple(item["channel"])) for item in case["existing"]]
    cfg = json.loads((ROOT / "site_planning/evaluation.json").read_text(encoding="utf-8"))["evaluation"]
    noise = (1.380649e-23 * cfg["temperature_k"] * cfg["bandwidth_hz"]
             * 10 ** (cfg["noise_figure_db"] / 10))
    records = load_rows()[region, k]
    site_info = {site["site_id"]: site for site in scene["sites"]}
    half = scene["extent_m"] / 2
    extent = (-half, half, -half, half)
    buildings = np.load(region_dir / "building_height_m.npy")
    sets = {key: {c.site_id for c in choices(records[key])} for key, _ in METHODS}
    all_sites = sorted(set.union(*sets.values()))
    site_styles = {site_id: STYLES[frozenset(key for key in sets if site_id in sets[key])]
                   for site_id in all_sites}

    fields = {}
    for key, _ in METHODS:
        field = sinr_db(maps, existing + choices(records[key]), geometry, noise)
        overall = np.count_nonzero((field >= cfg["sinr_threshold_db"]) & geometry) / geometry.sum()
        reported = records[key]["metrics"]["sinr_coverage"]
        if abs(overall - reported) > 1e-9:
            raise ValueError(f"RT audit mismatch for {key}: {overall} vs {reported}")
        fields[key] = field

    fig, axes = plt.subplots(2, 4, figsize=(20, 11.3), dpi=190, facecolor="white")
    titles = ("Site-set differences", "RT greedy", "RT Beam + Swap + refine",
              "RadioMap Beam + Swap + refine · RT audit")
    norm = Normalize(-15, 30)
    im = None
    for row, (height_index, height) in enumerate(zip(indices, requested_heights)):
        for col, ax in enumerate(axes[row]):
            ax.set(xlim=extent[:2], ylim=extent[2:])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c8cdd0")
            if row == 0:
                ax.set_title(titles[col], fontsize=11, pad=8)
        site_ax = axes[row, 0]
        site_ax.imshow(np.ma.masked_where(buildings <= 0, buildings), origin="lower",
                       extent=extent, cmap="Greys", vmin=0, vmax=45, interpolation="nearest")
        for site_id in all_sites:
            site = site_info[site_id]
            color, marker, _ = site_styles[site_id]
            members = frozenset(key for key in sets if site_id in sets[key])
            site_ax.scatter(site["x_m"], site["y_m"], s=82 if len(members) == 3 else 115,
                            c=color, marker=marker, edgecolor="white", linewidth=1, zorder=5)
            if len(members) < 3:
                x, y = site["x_m"], site["y_m"]
                site_ax.annotate(site_id, (x, y),
                                 xytext=(-6 if x > .55 * half else 6, -7 if y > .55 * half else 7),
                                 textcoords="offset points", fontsize=7.5,
                                 ha="right" if x > .55 * half else "left",
                                 va="top" if y > .55 * half else "bottom",
                                 color="#1d2328", weight="bold", zorder=6,
                                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8,
                                       "boxstyle": "round,pad=.12"})
        for choice in existing:
            site = site_info[choice.site_id]
            site_ax.scatter(site["x_m"], site["y_m"], marker="X", c="#7a2aca",
                            s=115, edgecolor="white", linewidth=1, zorder=7)
        site_ax.set_xlabel(f"Receiver height: {height:g} m", fontsize=10, labelpad=7)

        for col, (key, _) in enumerate(METHODS, start=1):
            ax = axes[row, col]
            field = fields[key]
            im = ax.imshow(field[height_index], origin="lower", extent=extent,
                           cmap="RdYlBu_r", norm=norm, interpolation="nearest")
            for choice in existing:
                site = site_info[choice.site_id]
                ax.scatter(site["x_m"], site["y_m"], marker="X", c="#7a2aca",
                           s=115, edgecolor="white", linewidth=1, zorder=7)
                ax.annotate("P₀", (site["x_m"], site["y_m"]), xytext=(5, 5),
                            textcoords="offset points", fontsize=9, weight="bold",
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .75},
                            zorder=8)
            for order, choice in enumerate(choices(records[key]), start=1):
                site = site_info[choice.site_id]
                color, marker, _ = site_styles[choice.site_id]
                ax.scatter(site["x_m"], site["y_m"], c=color, marker=marker,
                           s=95, edgecolor="white", linewidth=1, zorder=7)
                ax.annotate(str(order), (site["x_m"], site["y_m"]), xytext=(4, 5),
                            textcoords="offset points", fontsize=9, weight="bold",
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .75},
                            zorder=8)
            valid = geometry[height_index]
            coverage = np.count_nonzero((field[height_index] >= cfg["sinr_threshold_db"]) & valid) / valid.sum()
            ax.set_xlabel(f"{height:g} m SINR coverage: {100 * coverage:.3f}%",
                          fontsize=10, labelpad=7)

    present = {frozenset(key for key in sets if site_id in sets[key]) for site_id in all_sites}
    handles = [Line2D([0], [0], marker="X", linestyle="None", color="none",
                      markerfacecolor="#7a2aca", markeredgecolor="white",
                      markersize=12, label="Existing site")]
    handles += [Line2D([0], [0], marker=marker, linestyle="None", color="none",
                       markerfacecolor=color, markeredgecolor="white",
                       markersize=12, label=label)
                for members, (color, marker, label) in STYLES.items() if members in present]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
               ncol=len(handles), frameon=False, fontsize=11,
               columnspacing=1.7, handletextpad=.35)
    fig.subplots_adjust(left=.015, right=.94, top=.88, bottom=.11, hspace=.13, wspace=.055)
    bar = fig.add_axes((.30, .035, .42, .015))
    fig.colorbar(im, cax=bar, orientation="horizontal").set_label("SINR (dB)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", pad_inches=.08)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="amsterdam_west")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--heights", nargs=2, type=float, default=(5.0, 20.0), metavar=("TOP_M", "BOTTOM_M"))
    parser.add_argument("--output", type=Path, default=RESULTS / "three_method_comparison"
                        / "amsterdam_west_k5_close" / "three_method_site_sinr_2x4.png")
    args = parser.parse_args()
    plot(args.region, args.k, tuple(args.heights), args.output)
    print(args.output)
    print(args.output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
