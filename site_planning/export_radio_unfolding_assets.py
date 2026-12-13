"""Export Amsterdam West Radio Unfolding figure assets from local NPZ data.

Run ``--prepare`` and ``--render`` in separate processes to avoid a Windows
OpenMP conflict between PyTorch and Matplotlib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REGION = ROOT / "three_sector_dataset/artifacts/amsterdam_west"
OUTPUT = ROOT / "site_planning/outputs/site_planning/radio_unfolding_amsterdam_west_assets"
SITE_ID = "roof_20"


def prepare(output: Path) -> None:
    import torch
    from radio_unfolding.three_sector import ThreeSectorRSSDataset

    dataset = ThreeSectorRSSDataset(
        root=str(REGION.parent), split="val",
        split_manifest_path=str(ROOT / "site_planning/outputs/site_planning/v4_radiomap_split.json"),
        selected_regions=["amsterdam_west"], inference_only=True,
        validity_mode="geometry", los_mode="raytrace",
    )
    index = next(i for i, (path, sector) in enumerate(dataset.samples)
                 if path.stem == SITE_ID and sector == 0)
    sample = dataset.input_only(index)
    checkpoint = torch.load(ROOT / "site_planning/outputs/three_sector_planning_finetune/best.pt",
                            map_location="cpu", weights_only=False)
    nlos_penalty = checkpoint["model_state_dict"]["initializer.nlos_penalty_db"].numpy()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "geometry_features.npz",
                        nlos_penalty_db=nlos_penalty,
                        **{key: sample[key].numpy() for key in
                           ("env", "los", "dist", "gain_db", "valid_mask", "freq", "tx_power_dbm")})


def render(output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Wedge

    output.mkdir(parents=True, exist_ok=True)
    scene = json.loads((REGION / "scene_manifest.json").read_text(encoding="utf-8"))
    with np.load(REGION / "rss" / f"{SITE_ID}.npz") as data:
        buildings = data["building_height_m"].copy()
        heights = data["receiver_heights_m"].copy()
        rt = data["rss_dbm"].copy()
        valid = data["valid_mask"].astype(bool)
        ray_hit = data["ray_hit_mask"].astype(bool)
    with np.load(output / "geometry_features.npz") as data:
        env = data["env"].copy()
        los = data["los"][0].copy()
        dist = data["dist"][0].copy()
        gain = data["gain_db"][0].copy()
        freq_mhz = float(data["freq"])
        tx_power = float(data["tx_power_dbm"])
        nlos_penalty = max(float(data["nlos_penalty_db"]), 0)
    with np.load(ROOT / "site_planning/outputs/site_planning/radiomap_process_amsterdam_west_k7_predicted.npz") as data:
        watts = data[f"{SITE_ID}_power"].copy()
    pred = np.where(watts > 0, 10 * np.log10(np.maximum(watts, 1e-30)) + 30, np.nan)
    meta = json.loads((REGION / "rss" / f"{SITE_ID}.json").read_text(encoding="utf-8"))
    tx = meta["site"]
    half = scene["extent_m"] / 2
    extent = (-half, half, -half, half)
    rss_norm = Normalize(-140, -60)

    def save(name: str, array: np.ndarray, *, cmap: str = "turbo", norm=None,
             marker: bool = False, azimuth: float | None = None) -> None:
        fig, ax = plt.subplots(figsize=(4, 4), dpi=180)
        fig.patch.set_facecolor("white")
        ax.imshow(array, origin="lower", extent=extent, cmap=cmap,
                  norm=norm, interpolation="nearest")
        if marker:
            ax.scatter(tx["x_m"], tx["y_m"], marker="^", s=105,
                       facecolor="#ed443a", edgecolor="white", linewidth=1.1, zorder=5)
            ax.annotate(SITE_ID, (tx["x_m"], tx["y_m"]), xytext=(6, 7),
                        textcoords="offset points", fontsize=8, weight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85}, zorder=6)
        if azimuth is not None:
            a = np.deg2rad(azimuth)
            ax.annotate("", xy=(tx["x_m"] + 155 * np.cos(a),
                                tx["y_m"] + 155 * np.sin(a)),
                        xytext=(tx["x_m"], tx["y_m"]),
                        arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "#202631"}, zorder=6)
        ax.set(xlim=extent[:2], ylim=extent[2:])
        ax.set_aspect("equal")
        ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(output / f"{name}.png", dpi=180, facecolor="white", pad_inches=0)
        fig.savefig(output / f"{name}.pdf", facecolor="white", pad_inches=0)
        plt.close(fig)

    # Dark gray building fill and a two-pixel black outline are display-only.
    # The underlying height and geometry arrays are not modified.
    def bold_buildings(visible: np.ndarray) -> np.ndarray:
        core = (buildings > 0) & visible
        expanded = core.copy()
        for _ in range(2):
            padded = np.pad(expanded, 1)
            expanded = np.logical_or.reduce([
                padded[dy:dy + core.shape[0], dx:dx + core.shape[1]]
                for dy in range(3) for dx in range(3)
            ])
        display = np.zeros(buildings.shape, dtype=np.float32)
        display[expanded] = 1.0
        display[core] = .72 + .16 * np.clip(buildings[core] / 45, 0, 1)
        return display

    scene_buildings = bold_buildings(np.ones_like(buildings, dtype=bool))
    # Scene / receiver-height slices, all spatially aligned.
    save("01_scene_buildings", scene_buildings,
         cmap="Greys", norm=Normalize(0, 1), marker=True)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=180)
    ax.imshow(scene_buildings, origin="lower",
              extent=extent, cmap="Greys", vmin=0, vmax=1)
    colors = ("#e34542", "#32a763", "#3786d5")
    for angle, color in zip(meta["sector_azimuth_deg"], colors):
        ax.add_patch(Wedge((tx["x_m"], tx["y_m"]), 250, angle - 35,
                           angle + 35, facecolor=color, edgecolor=color,
                           alpha=.27, linewidth=1.7, zorder=4))
    ax.scatter(tx["x_m"], tx["y_m"], s=125, marker="^", color="#d12c2c",
               edgecolor="white", linewidth=1, zorder=6)
    ax.annotate(SITE_ID, (tx["x_m"], tx["y_m"]), xytext=(6, 7),
                textcoords="offset points", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
    ax.set(xlim=extent[:2], ylim=extent[2:])
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"01_scene_three_sectors.{suffix}",
                    dpi=180, facecolor="white", pad_inches=0)
    plt.close(fig)

    for h, height in enumerate(heights):
        slice_map = bold_buildings(buildings >= height)
        save(f"01_receiver_h{h+1}_{height:g}m", slice_map,
             cmap="Greys", norm=Normalize(0, 1), marker=True)

    # Match SectorRSSPhysicsInitializer exactly for the selected sector.
    fspl = 32.4 + 20 * np.log10(np.maximum(dist, 1) / 1000) + 20 * np.log10(freq_mhz)
    prior = tx_power + gain - fspl - (1 - los) * nlos_penalty
    prior = np.clip(prior, -160, -30)
    save("02_distance_m", np.where(valid[0], dist[0], np.nan), cmap="viridis", marker=True)
    save("02_antenna_gain_db", np.where(valid[0], gain[0], np.nan), cmap="viridis", marker=True)
    save("02_obstruction_los", np.where(valid[0], los[0], np.nan), cmap="cividis",
         norm=Normalize(0, 1), marker=True)
    save("02_physics_rss_initial_sector0_h1", np.where(valid[0], prior[0], np.nan),
         norm=rss_norm, marker=True, azimuth=float(meta["sector_azimuth_deg"][0]))
    save("02_geometry_feature_buildings", env[1, 0], cmap="Greys",
         norm=Normalize(0, 1), marker=True)
    save("02_geometry_feature_gain", env[2, 0], cmap="viridis",
         norm=Normalize(0, 1), marker=True)

    # A visible 5 m sparse-observation illustration. This is a projection
    # demonstration, not an inference result from a sparse-trained checkpoint.
    rng = np.random.default_rng(20261203)
    eligible = np.flatnonzero(valid[0] & np.isfinite(pred[0, 0]) & (rt[0, 0] > -150))
    indices = rng.choice(eligible, size=min(100, len(eligible)), replace=False)
    mask = np.zeros(buildings.shape, dtype=np.float32)
    mask.flat[indices] = 1
    observation = np.full(buildings.shape, np.nan, dtype=np.float32)
    observation.flat[indices] = rt[0, 0].flat[indices]
    projected = np.where(mask > 0, rt[0, 0], pred[0, 0])
    sparse_cmap = plt.get_cmap("turbo").copy()
    sparse_cmap.set_bad("#101522")
    save("03_sparse_mask_M", mask, cmap="gray", norm=Normalize(0, 1))
    save("03_sparse_observation_Y", observation, cmap=sparse_cmap, norm=rss_norm)
    save("03_zero_mask_M", np.zeros_like(mask), cmap="gray", norm=Normalize(0, 1))
    save("03_zero_observation_Y", np.zeros_like(mask), cmap="gray", norm=Normalize(0, 1))
    save("03_refinement_before_projection", pred[0, 0], norm=rss_norm, marker=True)
    save("03_sparse_projection_demo", projected, norm=rss_norm, marker=True)
    change = np.where(mask > 0, projected - pred[0, 0], np.nan)
    change_cmap = plt.get_cmap("coolwarm").copy()
    change_cmap.set_bad("#101522")
    save("03_sparse_projection_change_db", change, cmap=change_cmap,
         norm=Normalize(-30, 30))
    save("03_zero_projection_identity", pred[0, 0], norm=rss_norm, marker=True)

    for sector in range(3):
        save(f"04_predicted_sector{sector}_h1", pred[sector, 0], norm=rss_norm,
             marker=True, azimuth=float(meta["sector_azimuth_deg"][sector]))
        save(f"06_sionna_rt_sector{sector}_h1",
             np.where(valid[0] & ray_hit[sector, 0], rt[sector, 0], np.nan),
             norm=rss_norm, marker=True, azimuth=float(meta["sector_azimuth_deg"][sector]))
        for h, height in enumerate(heights):
            save(f"05_radiomap_sector{sector}_h{h+1}_{height:g}m",
                 pred[sector, h], norm=rss_norm, marker=True)
            save(f"06_sionna_rt_sector{sector}_h{h+1}_{height:g}m",
                 np.where(valid[h] & ray_hit[sector, h], rt[sector, h], np.nan),
                 norm=rss_norm, marker=True)

    figure, axes = plt.subplots(3, 4, figsize=(13.6, 10.4), dpi=180)
    reference_image = None
    for sector in range(3):
        for h, height in enumerate(heights):
            ax = axes[sector, h]
            reference_image = ax.imshow(
                np.where(valid[h] & ray_hit[sector, h], rt[sector, h], np.nan),
                origin="lower", extent=extent, cmap="turbo", norm=rss_norm,
                interpolation="nearest")
            ax.scatter(tx["x_m"], tx["y_m"], marker="^", s=40,
                       facecolor="#ed443a", edgecolor="white", linewidth=.6)
            ax.set(xlim=extent[:2], ylim=extent[2:])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"Sector {sector} · {height:g} m", fontsize=9, labelpad=5)
    figure.subplots_adjust(left=.02, right=.86, top=.98, bottom=.055,
                           wspace=.08, hspace=.15)
    bar = figure.add_axes((.89, .20, .018, .60))
    figure.colorbar(reference_image, cax=bar).set_label("RSS (dBm)")
    for extension in ("png", "pdf"):
        figure.savefig(output / f"06_sionna_rt_sector_height_grid.{extension}",
                       dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(figure)

    fig, ax = plt.subplots(figsize=(5.5, .7), dpi=180)
    sm = plt.cm.ScalarMappable(norm=rss_norm, cmap="turbo")
    cb = fig.colorbar(sm, cax=ax, orientation="horizontal")
    cb.set_label("RSS (dBm)")
    cb.set_ticks([-140, -120, -100, -80, -60])
    fig.savefig(output / "00_shared_rss_colorbar.png", dpi=180,
                bbox_inches="tight", pad_inches=.1)
    fig.savefig(output / "00_shared_rss_colorbar.pdf", bbox_inches="tight", pad_inches=.1)
    plt.close(fig)

    names = ["01_scene_three_sectors", "02_physics_rss_initial_sector0_h1",
             "03_sparse_mask_M", "03_sparse_observation_Y",
             "03_sparse_projection_demo", "04_predicted_sector0_h1",
             "04_predicted_sector1_h1", "04_predicted_sector2_h1",
             "05_radiomap_sector0_h4_20m", "06_sionna_rt_sector0_h1"]
    labels = ["Scene + Tx", "Physics RSS prior", "Sparse mask M",
              "Sampled RSS Y", "Projection example", "Predicted sector 0",
              "Predicted sector 1", "Predicted sector 2", "Sector 0 · 20 m",
              "Sionna-RT reference"]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.6), dpi=150)
    for ax, name, label in zip(axes.flat, names, labels):
        ax.imshow(plt.imread(output / f"{name}.png"))
        ax.axis("off")
        ax.set_xlabel(label, fontsize=10, labelpad=7)
    fig.subplots_adjust(left=.015, right=.985, top=.985, bottom=.06,
                        wspace=.07, hspace=.17)
    fig.savefig(output / "00_asset_contact_sheet.png", dpi=150,
                facecolor="white", bbox_inches="tight")
    fig.savefig(output / "00_asset_contact_sheet.pdf", facecolor="white",
                bbox_inches="tight")
    plt.close(fig)

    readme = f"""# Amsterdam West Radio Unfolding figure assets

All maps use the same 256×256 Amsterdam West coordinate frame. Example Tx: `{SITE_ID}`
({tx['x_m']:.1f}, {tx['y_m']:.1f}) m; receiver heights: {', '.join(map(str, heights))} m.

| Prefix | Figure stage | Data provenance |
| --- | --- | --- |
| 01 | Building scene, sector directions, receiver heights | Scene NPZ and manifest |
| 02 | Distance, gain, LOS, physics RSS prior, geometry features | Model input-only features; prior matches `SectorRSSPhysicsInitializer` |
| 03 | Sparse/zero masks and hard-projection illustration | 100 reproducible samples from Sionna-RT truth; projection shown on zero-observation model output |
| 04 | Three sector RSS, 5 m | Radio Unfolding zero-observation checkpoint prediction |
| 05 | Three sectors × four heights | Same predicted RSS cache |
| 06 | Sionna-RT reference RSS, three sectors × four heights | NPZ truth, masked by valid receivers and ray hits; training reference only |

`01_scene_3d_roof20` is a 760 m oblique building-height view with a 30°
elevation angle, three sector directions, height coloring, and an exaggerated
vertical display scale. It uses 10 m blocks for rendering only.

The `01` building views use darker fill and a two-pixel black outline for
legibility. Height slices show buildings reaching each receiver height; this
display treatment does not change the geometry or model input data.

Every asset has PNG and PDF versions. The shared RSS scale is −140 to −60 dBm.
`06_sionna_rt_sector_height_grid` presents all 12 reference maps on one grid.
The current planning checkpoint was trained and used with **zero observations**.
The `03_sparse_projection_demo` asset illustrates the hard-projection operator;
it is **not** a separately inferred sparse-observation checkpoint result.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(f"Saved {len(list(output.glob('*.png')))} PNG assets to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.output) if args.prepare else render(args.output)


if __name__ == "__main__":
    main()
