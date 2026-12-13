"""Plot real geometry, predicted sector RSS, and network SINR during planning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from site_planning.core import Choice, NpzMapProvider, SiteMaps


def predict_sites(checkpoint: Path, data_root: Path, split: Path, region: str,
                  site_ids: list[str], geometry: np.ndarray, threads: int) -> dict[str, SiteMaps]:
    import torch
    import radio_unfolding.bootstrap  # noqa: F401
    from radio_unfolding.registry import REGISTRY
    from radio_unfolding.three_sector import ThreeSectorRSSDataset

    torch.set_num_threads(threads)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = payload["config"]
    params = config["data"]["params"]
    dataset = ThreeSectorRSSDataset(
        root=str(data_root), split="val", split_manifest_path=str(split),
        selected_regions=[region], inference_only=True,
        rss_range_dbm=params.get("rss_range_dbm", (-160, -30)),
        building_height_scale_m=params.get("building_height_scale_m", 50),
        los_mode=params.get("los_mode", "raytrace"), validity_mode="geometry",
        antenna_gain_enabled=params.get("antenna_gain_enabled", True),
    )
    indices = {(path.stem, sector): i for i, (path, sector) in enumerate(dataset.samples)}
    model = REGISTRY.build("model", config["model"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    lo, hi = map(float, params.get("rss_range_dbm", (-160, -30)))
    output = {}
    with torch.inference_mode():
        for site in site_ids:
            power, hit = [], []
            for sector in range(3):
                sample = dataset.input_only(indices[site, sector])
                inputs = {key: value.unsqueeze(0) for key, value in sample.items()
                          if isinstance(value, torch.Tensor)}
                prediction = model(inputs).prediction[0, 0].float().numpy()
                dbm = lo + np.clip(prediction, 0, 1) * (hi - lo)
                visible = geometry & (dbm > lo + 1e-4)
                power.append(np.where(visible, 10 ** ((dbm - 30) / 10), 0).astype(np.float32))
                hit.append(visible)
            output[site] = SiteMaps(site, np.stack(power), np.stack(hit))
            print(f"Predicted {site}", flush=True)
    return output


def sinr_db(maps: dict[str, SiteMaps], choices: list[Choice], geometry: np.ndarray,
            noise_w: float) -> np.ndarray:
    power = np.concatenate([maps[c.site_id].rss_w for c in choices], axis=0)
    channels = np.array([f for c in choices for f in c.channels()])
    serving = power.argmax(0)
    signal = np.take_along_axis(power, serving[None], axis=0)[0]
    same_channel = np.stack([power[channels == f].sum(axis=0, dtype=np.float64)
                             for f in range(3)])
    total = np.take_along_axis(same_channel, channels[serving][None], axis=0)[0]
    ratio = signal / (np.maximum(total - signal, 0) + noise_w)
    result = 10 * np.log10(np.maximum(ratio, 1e-12))
    return np.where(geometry, result, np.nan)


def add_tx(ax, scene: dict, choices: list[Choice], start: int = 0) -> None:
    sites = {s["site_id"]: s for s in scene["sites"]}
    for index, choice in enumerate(choices, start):
        site = sites[choice.site_id]
        x, y = site["x_m"], site["y_m"]
        label = "P₀" if index == 0 else str(index)
        ax.scatter([x], [y], marker="X" if index == 0 else "o",
                   s=75 if index == 0 else 42, c="#d83d37" if index == 0 else "#f8dc59",
                   edgecolors="white" if index == 0 else "#252a32",
                   linewidths=0.9, zorder=6)
        ax.annotate(label, (x, y), xytext=(4, 5), textcoords="offset points",
                    fontsize=8, weight="bold", color="#15191e", zorder=7,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8,
                          "boxstyle": "round,pad=0.12"})


def add_azimuth(ax, site: dict, azimuth_deg: float) -> None:
    angle = np.deg2rad(azimuth_deg)
    x, y = site["x_m"], site["y_m"]
    dx, dy = 170 * np.cos(angle), 170 * np.sin(angle)
    ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                arrowprops={"arrowstyle": "-|>", "lw": 2.3, "color": "#11151c"}, zorder=8)
    ax.annotate(f"{azimuth_deg:g}°", (x + dx, y + dy), xytext=(4, 3),
                textcoords="offset points", fontsize=9, weight="bold", color="#11151c",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8}, zorder=9)


def render_sector_diagnostic(scene: dict, site: dict, azimuths: list[float],
                             predicted: SiteMaps, reference: SiteMaps,
                             extent: tuple[float, ...], output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    figure, axes = plt.subplots(2, 3, figsize=(14, 9.5), dpi=180)
    figure.patch.set_facecolor("white")
    rss_norm = Normalize(-140, -55)
    diff_norm = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=30)
    first = None
    last = None
    for row, source in enumerate((predicted, reference)):
        p = source.rss_w[:, 0]
        dbm = np.where(p > 0, 10 * np.log10(np.maximum(p, 1e-30)) + 30, np.nan)
        common = (p[0] > 0) & (p[2] > 0)
        diff = np.where(common, dbm[2] - dbm[0], np.nan)
        arrays = (dbm[0], dbm[2], diff)
        prefix = "Predicted" if row == 0 else "Sionna-RT"
        for col, arr in enumerate(arrays):
            ax = axes[row, col]
            im = ax.imshow(arr, origin="lower", extent=extent,
                           cmap="turbo" if col < 2 else "RdBu_r",
                           norm=rss_norm if col < 2 else diff_norm,
                           interpolation="nearest")
            if col < 2:
                add_tx(ax, scene, [Choice(site["site_id"], (0, 1, 2))], start=1)
                add_azimuth(ax, site, azimuths[0 if col == 0 else 2])
                first = im
            else:
                last = im
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"{prefix} · " + ("sector 0 RSS" if col == 0 else
                                         "sector 2 RSS" if col == 1 else
                                         "sector 2 − sector 0"), fontsize=10, labelpad=7)
    figure.subplots_adjust(left=.02, right=.98, top=.98, bottom=.13, wspace=.07, hspace=.18)
    rss_bar = figure.add_axes((.17, .035, .34, .017))
    diff_bar = figure.add_axes((.65, .035, .22, .017))
    figure.colorbar(first, cax=rss_bar, orientation="horizontal").set_label("RSS (dBm)")
    figure.colorbar(last, cax=diff_bar, orientation="horizontal").set_label("ΔRSS (dB)")
    figure.savefig(output, dpi=180, bbox_inches="tight", pad_inches=.1)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.1)
    plt.close(figure)
    print(f"Saved {output} and {output.with_suffix('.pdf')}")


def render_sector_stack(scene: dict, site: dict, azimuths: list[float],
                        predicted: SiteMaps, extent: tuple[float, ...],
                        height_m: float, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    power = predicted.rss_w[:, 0]
    dbm = np.where(power > 0, 10 * np.log10(np.maximum(power, 1e-30)) + 30, np.nan)
    figure, axes = plt.subplots(3, 1, figsize=(7.2, 18), dpi=190)
    figure.patch.set_facecolor("white")
    norm = Normalize(-135, -55)
    image = None
    for sector, ax in enumerate(axes):
        image = ax.imshow(dbm[sector], origin="lower", extent=extent,
                          cmap="turbo", norm=norm, interpolation="nearest")
        add_tx(ax, scene, [Choice(site["site_id"], (0, 1, 2))], start=1)
        add_azimuth(ax, site, azimuths[sector])
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"Sector {sector} · {height_m:g} m", fontsize=12, labelpad=6)
        for spine in ax.spines.values():
            spine.set_color("#c9ced3")
    figure.subplots_adjust(left=.035, right=.84, top=.99, bottom=.025, hspace=.14)
    bar = figure.add_axes((.88, .15, .035, .70))
    figure.colorbar(image, cax=bar, orientation="vertical").set_label("RSS (dBm)")
    figure.savefig(output, dpi=190, bbox_inches="tight", pad_inches=.1)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.1)
    plt.close(figure)
    print(f"Saved {output} and {output.with_suffix('.pdf')}")


def render_sinr_single(scene: dict, field: np.ndarray, choices: list[Choice],
                       extent: tuple[float, ...], label: str, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    figure, ax = plt.subplots(figsize=(8, 7.1), dpi=190)
    figure.patch.set_facecolor("white")
    image = ax.imshow(field, origin="lower", extent=extent,
                      cmap="RdYlBu_r", norm=Normalize(-15, 30), interpolation="nearest")
    add_tx(ax, scene, choices)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(label, fontsize=12, labelpad=8)
    for spine in ax.spines.values():
        spine.set_color("#c9ced3")
    figure.subplots_adjust(left=.025, right=.83, top=.985, bottom=.09)
    bar = figure.add_axes((.88, .16, .035, .70))
    figure.colorbar(image, cax=bar, orientation="vertical").set_label("SINR (dB)")
    figure.savefig(output, dpi=190, bbox_inches="tight", pad_inches=.1)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.1)
    plt.close(figure)
    print(f"Saved {output} and {output.with_suffix('.pdf')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="barcelona_nw")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--data-root", type=Path, default=Path("three_sector_dataset/artifacts"))
    parser.add_argument("--split", type=Path, default=Path("site_planning/outputs/site_planning/v4_radiomap_split.json"))
    parser.add_argument("--planning-result", type=Path, default=Path("site_planning/outputs/site_planning/radiomap_beam_rt.json"))
    parser.add_argument("--manifest", type=Path, default=Path("site_planning/outputs/site_planning/v4_radiomap_regions.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("site_planning/outputs/three_sector_planning_finetune/best.pt"))
    parser.add_argument("--evaluation", type=Path, default=Path("site_planning/evaluation.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.predict_only and args.render_only:
        parser.error("Choose only one stage")
    region_dir = args.data_root / args.region
    scene = json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    result = json.loads(args.planning_result.read_text(encoding="utf-8"))
    row = next(x for x in result["rows"] if x["region"] == args.region and x["k"] == args.k)
    item = next(x for x in json.loads(args.manifest.read_text(encoding="utf-8"))["test"]
                if x["region"] == args.region)
    existing = [Choice(c["site_id"], tuple(c["channel"])) for c in item["existing"]]
    added = [Choice(c["site_id"], tuple(c["channel"]))
             for c in row["radiomap_rt_audit"]["added"]]
    if len(added) != args.k:
        raise ValueError("Result does not contain K added sites")
    rt_maps, geometry, heights = NpzMapProvider(region_dir).load()
    cache = args.cache or Path(f"site_planning/outputs/site_planning/radiomap_process_{args.region}_k{args.k}_predicted.npz")
    if args.render_only:
        with np.load(cache) as data:
            predicted = {c.site_id: SiteMaps(c.site_id, data[f"{c.site_id}_power"],
                                             data[f"{c.site_id}_hit"]) for c in added}
    else:
        predicted = predict_sites(args.checkpoint, args.data_root, args.split, args.region,
                                  [c.site_id for c in added], geometry, args.threads)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{f"{site}_{kind}": value
                                      for site, maps in predicted.items()
                                      for kind, value in (("power", maps.rss_w), ("hit", maps.ray_hit))})
        print(f"Saved {cache}", flush=True)
    if args.predict_only:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    predicted.update({c.site_id: rt_maps[c.site_id] for c in existing})
    config = json.loads(args.evaluation.read_text(encoding="utf-8"))["evaluation"]
    noise_w = 1.380649e-23 * config["temperature_k"] * config["bandwidth_hz"] * 10 ** (config["noise_figure_db"] / 10)
    p0 = sinr_db(rt_maps, existing, geometry, noise_w)[0]
    step1 = sinr_db(predicted, existing + added[:1], geometry, noise_w)[0]
    final_pred = sinr_db(predicted, existing + added, geometry, noise_w)[0]
    final_rt = sinr_db(rt_maps, existing + added, geometry, noise_w)[0]
    first_site = predicted[added[0].site_id]
    sector_dbm = np.where(first_site.rss_w[:, 0] > 0,
                          10 * np.log10(np.maximum(first_site.rss_w[:, 0], 1e-30)) + 30, np.nan)

    half = scene["extent_m"] / 2
    extent = (-half, half, -half, half)
    buildings = np.load(region_dir / "building_height_m.npy")
    figure, axes = plt.subplots(2, 4, figsize=(18, 9.5), dpi=180)
    figure.patch.set_facecolor("white")
    for ax in axes.flat:
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c9ced3")
    axes[0, 0].imshow(buildings, origin="lower", extent=extent, cmap="Greys",
                      vmin=0, vmax=45, interpolation="nearest")
    all_sites = {s["site_id"]: s for s in scene["sites"]}
    sector_meta = json.loads((region_dir / "rss" / f"{added[0].site_id}.json").read_text(encoding="utf-8"))
    azimuths = list(map(float, sector_meta["sector_azimuth_deg"]))
    candidate = [s for s in scene["sites"] if s["site_id"] not in {c.site_id for c in existing}]
    for site_type, marker, color in (("roadside", "o", "#168c83"),
                                     ("rooftop", "^", "#d69327")):
        subset = [s for s in candidate if s["type"] == site_type]
        axes[0, 0].scatter([s["x_m"] for s in subset], [s["y_m"] for s in subset],
                           marker=marker, s=15, c=color, edgecolors="white", linewidths=0.4)
    add_tx(axes[0, 0], scene, existing)
    add_tx(axes[0, 0], scene, added[:1], start=1)
    axes[0, 0].set_xlabel("Input: buildings, existing and candidate sites", fontsize=10, labelpad=7)

    rss_norm = Normalize(-135, -55)
    rss_images = []
    for sector in range(3):
        ax = axes[0, sector + 1]
        image = ax.imshow(sector_dbm[sector], origin="lower", extent=extent,
                          cmap="turbo", norm=rss_norm, interpolation="nearest")
        add_tx(ax, scene, added[:1], start=1)
        add_azimuth(ax, all_sites[added[0].site_id], azimuths[sector])
        ax.set_xlabel(f"Predicted RSS · sector {sector} · {heights[0]:g} m", fontsize=10, labelpad=7)
        rss_images.append(image)

    sinr_norm = Normalize(-15, 30)
    sinr_arrays = (p0, step1, final_pred, final_rt)
    labels = ("Existing network SINR", "+1 site: predicted SINR",
              f"+{args.k} sites: predicted SINR", f"+{args.k} sites: RT-audited SINR")
    sinr_images = []
    for index, (ax, arr, label) in enumerate(zip(axes[1], sinr_arrays, labels)):
        image = ax.imshow(arr, origin="lower", extent=extent, cmap="RdYlBu_r",
                          norm=sinr_norm, interpolation="nearest")
        add_tx(ax, scene, existing + added[:(0 if index == 0 else 1 if index == 1 else args.k)])
        ax.set_xlabel(label, fontsize=10, labelpad=7)
        sinr_images.append(image)
    figure.subplots_adjust(left=0.018, right=0.982, top=0.97, bottom=0.12,
                           wspace=0.07, hspace=0.50)
    rss_bar = figure.add_axes((0.35, 0.525, 0.30, 0.017))
    sinr_bar = figure.add_axes((0.35, 0.035, 0.30, 0.017))
    figure.colorbar(rss_images[0], cax=rss_bar, orientation="horizontal").set_label("RSS (dBm)")
    figure.colorbar(sinr_images[0], cax=sinr_bar, orientation="horizontal").set_label("SINR (dB)")
    output = args.output or Path(f"site_planning/outputs/site_planning/radiomap_process_{args.region}_k{args.k}.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.12)
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)
    print(f"Saved {output} and {output.with_suffix('.pdf')}")
    detail = output.with_name(output.stem + "_sector_0_vs_2.png")
    render_sector_diagnostic(scene, all_sites[added[0].site_id], azimuths,
                             predicted[added[0].site_id], rt_maps[added[0].site_id],
                             extent, detail)
    stack = output.with_name(output.stem + "_sector_rss_3x1.png")
    render_sector_stack(scene, all_sites[added[0].site_id], azimuths,
                        predicted[added[0].site_id], extent, float(heights[0]), stack)
    for name, field, choices, label in (
        ("sinr_existing", p0, existing, "Existing network · 5 m"),
        ("sinr_added_1_predicted", step1, existing + added[:1], "+1 site · predicted · 5 m"),
        ("sinr_added_k_predicted", final_pred, existing + added, f"+{args.k} sites · predicted · 5 m"),
        ("sinr_added_k_rt", final_rt, existing + added, f"+{args.k} sites · Sionna-RT · 5 m"),
    ):
        single = output.with_name(output.stem + "_" + name + ".png")
        render_sinr_single(scene, field, choices, extent, label, single)


if __name__ == "__main__":
    main()
