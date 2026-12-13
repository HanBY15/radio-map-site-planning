"""Build RT-audited greedy/RT-search/RadioMap-search tables and a 1x4 figure."""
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

from site_planning.core import Choice, NpzMapProvider
from site_planning.plot_radiomap_process import sinr_db


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "site_planning/outputs/site_planning"
METHODS = (
    ("greedy", "Sionna-RT greedy"),
    ("rt_direct", "Sionna-RT Beam + 1-Swap + refine"),
    ("radiomap_rt_audit", "RadioMap Beam + 1-Swap + refine (RT audit)"),
)


def load_rows() -> dict[tuple[str, int], dict]:
    greedy = json.loads((RESULTS / "v4_radiomap_random_p0.json").read_text(encoding="utf-8"))
    search = json.loads((RESULTS / "radiomap_beam_rt.json").read_text(encoding="utf-8"))
    g = {(row["region"], row["k"]): row for row in greedy["rows"]}
    output = {}
    for row in search["rows"]:
        key = (row["region"], row["k"])
        output[key] = {
            "greedy": g[key]["greedy"],
            "rt_direct": row["rt_direct"],
            "radiomap_rt_audit": row["radiomap_rt_audit"],
        }
    return output


def choices(record: dict) -> list[Choice]:
    return [Choice(item["site_id"], tuple(item["channel"])) for item in record["added"]]


def latex_tables(rows: dict, region: str, k: int, output: Path) -> None:
    order = ("amsterdam_west", "barcelona_nw", "berlin_east")
    display = {"amsterdam_west": "Amsterdam West", "barcelona_nw": "Barcelona NW",
               "berlin_east": "Berlin East"}
    lines = [
        "% Requires graphicx and booktabs; figure file is in the same directory.",
        "% All table values are final four-height RT-audited SINR coverage percentages.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{SINR coverage under three site-planning methods. All final plans are evaluated with the same Sionna-RT maps over four receiver heights.}",
        "\\label{tab:three-method-k}",
        "\\small",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Region & $K$ & Greedy (RT) & Beam (RT) & Beam (RadioMap; RT audit) \\\\",
        "\\midrule",
    ]
    all_values = []
    for region_name in order:
        for budget in range(2, 8):
            record = rows[region_name, budget]
            values = [100 * record[key]["metrics"]["sinr_coverage"] for key, _ in METHODS]
            all_values.append(values)
            lines.append(f"{display[region_name]} & {budget} & " +
                         " & ".join(f"{value:.3f}" for value in values) + " \\\\")
        if region_name != order[-1]:
            lines.append("\\midrule")
    means = np.mean(all_values, axis=0)
    lines.extend([
        "\\midrule",
        "Mean over 18 cases & -- & " + " & ".join(f"{value:.3f}" for value in means) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    selected = rows[region, k]
    lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{New-site selections and sector-frequency tuples for {display[region]}, $K={k}$. A tuple $(f_0,f_1,f_2)$ lists the three sector channel labels.}}",
        "\\label{tab:three-method-sites}",
        "\\small",
        "\\begin{tabular}{p{0.19\\textwidth}p{0.75\\textwidth}}",
        "\\toprule",
        "Method & Added sites (sector-frequency tuples) \\\\",
        "\\midrule",
    ])
    tex_site = lambda site_id: site_id.replace("_", r"\_")
    short_labels = {"greedy": "RT greedy", "rt_direct": "RT Beam+Swap+Refine",
                    "radiomap_rt_audit": "RadioMap Beam+Swap+Refine"}
    for key, _ in METHODS:
        entries = [f"\\texttt{{{tex_site(item.site_id)}}}"
                   f"$({','.join(str(v) for v in item.channels())})$"
                   for item in choices(selected[key])]
        lines.append(short_labels[key] + " & " + ", ".join(entries) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    sets = {key: {c.site_id for c in choices(selected[key])} for key, _ in METHODS}
    common = set.intersection(*sets.values())
    memberships = [
        ("All three", common),
        ("Greedy and direct RT", (sets["greedy"] & sets["rt_direct"]) - common),
        ("Direct RT and RadioMap", (sets["rt_direct"] & sets["radiomap_rt_audit"]) - common),
        ("Greedy only", sets["greedy"] - sets["rt_direct"] - sets["radiomap_rt_audit"]),
        ("Direct RT only", sets["rt_direct"] - sets["greedy"] - sets["radiomap_rt_audit"]),
        ("RadioMap only", sets["radiomap_rt_audit"] - sets["greedy"] - sets["rt_direct"]),
    ]
    lines.extend([
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Site-set membership in {display[region]}, $K={k}$.}}",
        "\\label{tab:site-set-differences}",
        "\\small",
        "\\begin{tabular}{lp{0.48\\columnwidth}}",
        "\\toprule",
        "Selected by & Site IDs \\\\",
        "\\midrule",
    ])
    for label, site_ids in memberships:
        if site_ids:
            lines.append(label + " & " + ", ".join(
                f"\\texttt{{{tex_site(site_id)}}}" for site_id in sorted(site_ids)) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Different-site choices and full-plan RT SINR coverage in {display[region]}, $K={k}$. Sites common to all three plans are omitted from the middle column.}}",
        "\\label{tab:different-site-coverage}",
        "\\small",
        "\\begin{tabular}{p{0.32\\textwidth}p{0.50\\textwidth}r}",
        "\\toprule",
        "Method & Differing sites & Coverage (\\%) \\\\",
        "\\midrule",
    ])
    for key, _ in METHODS:
        differing = sorted(sets[key] - common)
        coverage = 100 * selected[key]["metrics"]["sinr_coverage"]
        lines.append(short_labels[key] + " & " + ", ".join(
            f"\\texttt{{{tex_site(site_id)}}}" for site_id in differing)
            + f" & {coverage:.3f} \\\\")
    lines.extend([
        "\\bottomrule", "\\end{tabular}", "\\end{table*}", "",
        "\\begin{figure*}[t]",
        "\\centering",
        "\\includegraphics[width=\\textwidth]{three_method_site_sinr_1x4.pdf}",
        f"\\caption{{Site-selection differences and Sionna-RT SINR maps for {display[region]}, $K={k}$. "
        "The first panel shows the distinct site sets; the following panels show the 5-m receiver-height SINR field of each complete plan on an identical color scale. "
        "The coverage percentages below the maps and in Table~\\ref{tab:three-method-k} aggregate all four receiver heights.}",
        "\\label{fig:three-method-site-sinr}",
        "\\end{figure*}",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_case(rows: dict, region: str, k: int, output: Path) -> None:
    region_dir = ROOT / "three_sector_dataset/artifacts" / region
    scene = json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    maps, geometry, heights = NpzMapProvider(region_dir).load()
    manifest = json.loads((RESULTS / "v4_radiomap_regions.json").read_text(encoding="utf-8"))
    case = next(item for item in manifest["test"] if item["region"] == region)
    existing = [Choice(item["site_id"], tuple(item["channel"])) for item in case["existing"]]
    cfg = json.loads((ROOT / "site_planning/evaluation.json").read_text(encoding="utf-8"))["evaluation"]
    noise = 1.380649e-23 * cfg["temperature_k"] * cfg["bandwidth_hz"] * 10 ** (cfg["noise_figure_db"] / 10)
    records = rows[region, k]
    site_info = {site["site_id"]: site for site in scene["sites"]}
    half = scene["extent_m"] / 2
    extent = (-half, half, -half, half)
    buildings = np.load(region_dir / "building_height_m.npy")
    fig, axes = plt.subplots(1, 4, figsize=(20, 6.2), dpi=190, facecolor="white")
    for ax in axes:
        ax.set(xlim=extent[:2], ylim=extent[2:])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c8cdd0")
    ax = axes[0]
    ax.imshow(np.ma.masked_where(buildings <= 0, buildings), origin="lower",
              extent=extent, cmap="Greys", vmin=0, vmax=45, interpolation="nearest")
    sets = {key: {c.site_id for c in choices(records[key])} for key, _ in METHODS}
    all_sites = sorted(set.union(*sets.values()))
    styles = {
        frozenset(("greedy", "rt_direct", "radiomap_rt_audit")):
            ("#343a40", "o", "All three"),
        frozenset(("greedy", "rt_direct")):
            ("#e69f00", "D", "Greedy + RT"),
        frozenset(("rt_direct", "radiomap_rt_audit")):
            ("#188b91", "s", "RT + RadioMap"),
        frozenset(("greedy", "radiomap_rt_audit")):
            ("#8a6e31", "p", "Greedy + RadioMap"),
        frozenset(("greedy",)):
            ("#d45528", "^", "Greedy only"),
        frozenset(("rt_direct",)):
            ("#3273bd", "v", "RT only"),
        frozenset(("radiomap_rt_audit",)):
            ("#b949ab", "*", "RadioMap only"),
    }
    site_styles = {}
    for site_id in all_sites:
        site = site_info[site_id]
        members = frozenset(key for key in sets if site_id in sets[key])
        color, marker, code = styles[members]
        site_styles[site_id] = (color, marker, code)
        ax.scatter(site["x_m"], site["y_m"], s=82 if len(members) == 3 else 115,
                   c=color, marker=marker, edgecolor="white", linewidth=1, zorder=5)
        if len(members) < 3:
            x, y = site["x_m"], site["y_m"]
            near_right = x > .55 * half
            near_top = y > .55 * half
            ax.annotate(site_id, (x, y),
                        xytext=(-6 if near_right else 6, -7 if near_top else 7),
                        textcoords="offset points", fontsize=7.5,
                        ha="right" if near_right else "left",
                        va="top" if near_top else "bottom",
                        color="#1d2328", weight="bold", zorder=6,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8,
                              "boxstyle": "round,pad=.12"})
    for choice in existing:
        site = site_info[choice.site_id]
        ax.scatter(site["x_m"], site["y_m"], marker="X", c="#7a2aca", s=115,
                   edgecolor="white", linewidth=1, zorder=7)
    ax.set_xlabel("Site-set differences", fontsize=11, labelpad=8)
    im = None
    for index, (key, label) in enumerate(METHODS, start=1):
        plan = existing + choices(records[key])
        field = sinr_db(maps, plan, geometry, noise)
        measured = np.count_nonzero((field >= cfg["sinr_threshold_db"]) & geometry) / geometry.sum()
        reported = records[key]["metrics"]["sinr_coverage"]
        if abs(measured - reported) > 1e-9:
            raise ValueError(f"RT audit mismatch for {key}: {measured} vs {reported}")
        ax = axes[index]
        im = ax.imshow(field[0], origin="lower", extent=extent,
                       cmap="RdYlBu_r", norm=Normalize(-15, 30), interpolation="nearest")
        for choice in existing:
            site = site_info[choice.site_id]
            ax.scatter(site["x_m"], site["y_m"], marker="X", c="#7a2aca",
                       s=115, edgecolor="white", linewidth=1, zorder=7)
            ax.annotate("P₀", (site["x_m"], site["y_m"]), xytext=(5, 5),
                        textcoords="offset points", fontsize=9, weight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .75},
                        zorder=8)
        for order, choice in enumerate(plan[len(existing):], start=1):
            site = site_info[choice.site_id]
            color, marker, _ = site_styles[choice.site_id]
            ax.scatter(site["x_m"], site["y_m"], c=color, marker=marker,
                       s=95, edgecolor="white", linewidth=1, zorder=7)
            ax.annotate(str(order), (site["x_m"], site["y_m"]), xytext=(4, 5),
                        textcoords="offset points", fontsize=9, weight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .75},
                        zorder=8)
        method = ("RT greedy", "RT Beam + Swap + refine",
                  "RadioMap Beam + Swap + refine · RT audit")[index-1]
        ax.set_xlabel(f"{method}\nFour-height RT SINR coverage: {100 * reported:.3f}%",
                      fontsize=10, labelpad=8)
    present = {frozenset(key for key in sets if site_id in sets[key])
               for site_id in all_sites}
    handles = [Line2D([0], [0], marker="X", linestyle="None", color="none",
                      markerfacecolor="#7a2aca", markeredgecolor="white",
                      markersize=12, label="Existing site")]
    handles += [Line2D([0], [0], marker=marker, linestyle="None", color="none",
                       markerfacecolor=color, markeredgecolor="white",
                       markersize=12, label=label)
                for members, (color, marker, label) in styles.items() if members in present]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
               ncol=len(handles), frameon=False, fontsize=11,
               columnspacing=1.7, handletextpad=.35)
    fig.subplots_adjust(left=.015, right=.94, top=.87, bottom=.17, wspace=.055)
    bar = fig.add_axes((.30, .045, .42, .018))
    fig.colorbar(im, cax=bar, orientation="horizontal").set_label("SINR (dB)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", pad_inches=.08)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="barcelona_nw")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--output-dir", type=Path,
                        default=RESULTS / "three_method_comparison")
    parser.add_argument("--overwrite-tex", action="store_true",
                        help="Regenerate the LaTeX file even if it already exists")
    args = parser.parse_args()
    rows = load_rows()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_case(rows, args.region, args.k,
              args.output_dir / "three_method_site_sinr_1x4.png")
    tex_path = args.output_dir / "three_method_comparison.tex"
    if args.overwrite_tex or not tex_path.exists():
        latex_tables(rows, args.region, args.k, tex_path)
    print(args.output_dir)


if __name__ == "__main__":
    main()
