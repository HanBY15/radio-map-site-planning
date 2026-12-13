"""Plot representative site-set differences on the three validation city layouts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from site_planning.build_three_method_comparison import ROOT, RESULTS, load_rows, choices


CASES = (("amsterdam_west", 5, "Amsterdam West"),
         ("barcelona_nw", 7, "Barcelona NW"),
         ("berlin_east", 4, "Berlin East"))
METHODS = ("greedy", "rt_direct", "radiomap_rt_audit")
STYLES = {
    frozenset(METHODS): ("#343a40", "o", "All three"),
    frozenset(("greedy", "rt_direct")): ("#e69f00", "D", "Greedy + RT"),
    frozenset(("rt_direct", "radiomap_rt_audit")): ("#188b91", "s", "RT + RadioMap"),
    frozenset(("greedy", "radiomap_rt_audit")): ("#8a6e31", "p", "Greedy + RadioMap"),
    frozenset(("greedy",)): ("#d45528", "^", "Greedy only"),
    frozenset(("rt_direct",)): ("#3273bd", "v", "RT only"),
    frozenset(("radiomap_rt_audit",)): ("#b949ab", "*", "RadioMap only"),
}


def main() -> None:
    rows = load_rows()
    partition = json.loads((RESULTS / "v4_radiomap_regions.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), dpi=200, facecolor="white")
    used = set()
    for ax, (region, k, display) in zip(axes, CASES):
        folder = ROOT / "three_sector_dataset/artifacts" / region
        scene = json.loads((folder / "scene_manifest.json").read_text(encoding="utf-8"))
        sites = {s["site_id"]: s for s in scene["sites"]}
        half = scene["extent_m"] / 2
        building = np.load(folder / "building_height_m.npy")
        ax.imshow(np.ma.masked_where(building <= 0, building), origin="lower",
                  extent=(-half, half, -half, half), cmap="Greys", vmin=0, vmax=45,
                  interpolation="nearest")
        sets = {name: {c.site_id for c in choices(rows[region, k][name])} for name in METHODS}
        for site_id in sorted(set.union(*sets.values())):
            members = frozenset(name for name in METHODS if site_id in sets[name])
            color, marker, _ = STYLES[members]
            used.add(members)
            site = sites[site_id]
            x, y = site["x_m"], site["y_m"]
            ax.scatter(x, y, s=95 if len(members) == 3 else 135,
                       c=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=5)
            if len(members) < 3:
                right, top = x > .52 * half, y > .52 * half
                ax.annotate(site_id, (x, y),
                            xytext=(-5 if right else 5, -6 if top else 6),
                            textcoords="offset points", ha="right" if right else "left",
                            va="top" if top else "bottom", fontsize=8, weight="bold",
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .78,
                                  "boxstyle": "round,pad=.12"}, zorder=6)
        existing_case = next(c for c in partition["test"] if c["region"] == region)
        for entry in existing_case["existing"]:
            site = sites[entry["site_id"]]
            ax.scatter(site["x_m"], site["y_m"], marker="X", c="#7a2aca",
                       s=140, edgecolor="white", linewidth=1, zorder=7)
        ax.set(xlim=(-half, half), ylim=(-half, half))
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"{display}, $K={k}$", fontsize=12, labelpad=7)
        for spine in ax.spines.values():
            spine.set_color("#c8cdd0")
    handles = [Line2D([0], [0], marker="X", linestyle="None", color="none",
                      markerfacecolor="#7a2aca", markeredgecolor="white",
                      markersize=12, label="Existing site")]
    handles += [Line2D([0], [0], marker=marker, linestyle="None", color="none",
                       markerfacecolor=color, markeredgecolor="white",
                       markersize=12, label=label)
                for members, (color, marker, label) in STYLES.items() if members in used]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
               ncol=4, frameon=False, fontsize=10.5, columnspacing=1.6)
    fig.subplots_adjust(left=.025, right=.98, top=.82, bottom=.10, wspace=.06)
    out = RESULTS / "three_method_comparison/amsterdam_west_k5_close/three_city_site_layouts"
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=.08)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
