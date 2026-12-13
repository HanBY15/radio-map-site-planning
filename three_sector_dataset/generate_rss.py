"""Generate per-site, three-sector RSS volumes with Sionna RT 1.2.1."""

from __future__ import annotations

import argparse
import json
import hashlib
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml


def rt_cache_key(region_dir: Path, config_path: Path) -> str:
    digest = hashlib.sha256()
    for path in (config_path, Path(__file__), Path(__file__).parent / "configs/grid_1280.yaml",
                 region_dir / "buildings.obj", region_dir / "ground.obj",
                 region_dir / "building_height_m.npy"):
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def generate(region_dir: Path, config_path: Path, samples_override: int | None = None,
             skip_existing: bool = False, site_ids: set[str] | None = None,
             site_spec_path: Path | None = None, output_override: Path | None = None) -> None:
    try:
        from sionna.rt import load_scene, PlanarArray, RadioMapSolver, RadioMaterial, SceneObject, Transmitter
    except ImportError as error:
        raise SystemExit("Sionna RT is required on the remote GPU server") from error

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    grid = yaml.safe_load((Path(__file__).parent / "configs/grid_1280.yaml").read_text(encoding="utf-8"))["grid"]
    manifest = json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    extent = float(manifest["extent_m"])
    cell = float(grid["cell_size_m"])
    cells = round(extent / cell)
    if not math.isclose(cells * cell, extent):
        raise ValueError("Region extent must be divisible by cell size")
    building_height = np.load(region_dir / "building_height_m.npy")
    if building_height.shape != (cells, cells):
        raise ValueError("Building height grid does not match the scene extent")
    scene = load_scene()
    scene.frequency = float(config["radio"]["pilot_frequency_hz"])
    antenna = config["radio"]["antenna"]
    scene.tx_array = PlanarArray(
        num_rows=int(antenna["array_rows"]), num_cols=int(antenna["array_cols"]),
        vertical_spacing=float(antenna["vertical_spacing_wavelengths"]),
        horizontal_spacing=0.5, pattern=antenna["element_pattern"],
        polarization=antenna["polarization"],
    )
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    building_material = RadioMaterial("buildings-concrete-assumed", relative_permittivity=5.0,
                                      conductivity=0.02, thickness=0.2)
    ground_material = RadioMaterial("ground-assumed", relative_permittivity=4.0,
                                    conductivity=0.01, thickness=0.2)
    scene.edit(add=[
        SceneObject(fname=str(region_dir / "buildings.obj"), name="buildings",
                    radio_material=building_material),
        SceneObject(fname=str(region_dir / "ground.obj"), name="ground",
                    radio_material=ground_material),
    ])
    solver = RadioMapSolver()
    settings = config["ray_tracing"]
    samples = int(samples_override or settings["samples_per_tx"])
    cache_key = rt_cache_key(region_dir, config_path)
    output_dir = output_override or region_dir / "rss"
    output_dir.mkdir(parents=True, exist_ok=True)
    heights = [float(h) for h in grid["receiver_heights_m"]]

    sites = list(manifest["sites"])
    if site_spec_path is not None:
        extra = json.loads(site_spec_path.read_text(encoding="utf-8"))
        extra = extra if isinstance(extra, list) else [extra]
        if any(site["site_id"] in {s["site_id"] for s in sites} for site in extra):
            raise ValueError("Proposed site ID conflicts with the original scene manifest")
        sites.extend(extra)
    available = {site["site_id"] for site in sites}
    if site_ids is not None and not site_ids <= available:
        raise ValueError(f"Unknown site IDs: {sorted(site_ids - available)}")
    for site in sites:
        if site_ids is not None and site["site_id"] not in site_ids:
            continue
        scenario = config["sites"]["scenarios"][site["type"]]
        site_height = float(site["height_agl_m"])
        if not math.isclose(site_height, float(scenario["nominal_antenna_height_agl_m"])):
            raise ValueError(f"Site height does not match scenario: {site['site_id']}")
        tilt = float(scenario["downtilt_deg"])
        output = output_dir / f"{site['site_id']}.npz"
        meta_path = output.with_suffix(".json")
        if skip_existing and output.is_file() and meta_path.is_file():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if (old.get("site") == site and old.get("samples_per_tx") == samples
                    and old.get("max_depth") == int(settings["max_depth"])
                    and old.get("frequency_hz") == float(config["radio"]["pilot_frequency_hz"])
                    and old.get("tilt_deg") == tilt
                    and old.get("tx_power_dbm") == float(scenario["tx_power_dbm"])
                    and old.get("rt_cache_key", cache_key) == cache_key):
                print(f"Reusing {output}")
                continue
        names = []
        for sector, offset in enumerate((0.0, 120.0, 240.0)):
            azimuth = math.radians(offset)
            target_distance = 100.0
            look_at = [site["x_m"] + target_distance * math.cos(azimuth),
                       site["y_m"] + target_distance * math.sin(azimuth),
                       site_height - target_distance * math.tan(math.radians(tilt))]
            name = f"{site['site_id']}_sector_{sector}"
            scene.add(Transmitter(name=name, position=[site["x_m"], site["y_m"], site_height],
                                  look_at=look_at, power_dbm=float(scenario["tx_power_dbm"])))
            names.append(name)

        planes = []
        masks = []
        ray_masks = []
        for height in heights:
            radio_map = solver(
                scene, center=(0.0, 0.0, height), orientation=(0.0, 0.0, 0.0),
                size=(extent, extent), cell_size=(cell, cell), samples_per_tx=samples,
                max_depth=int(settings["max_depth"]), los=bool(settings["los_enabled"]),
                specular_reflection=bool(settings["specular_reflection_enabled"]),
                diffuse_reflection=bool(settings["diffuse_reflection_enabled"]),
                refraction=bool(settings["refraction_enabled"]),
                diffraction=bool(settings["diffraction_enabled"]), seed=42,
            )
            watts = np.asarray(radio_map.rss, dtype=np.float32)
            if watts.shape != (3, cells, cells):
                raise ValueError(f"Unexpected RSS shape: {watts.shape}")
            valid = building_height < height
            ray_hit = (watts > 1e-19) & valid[None]
            rss_dbm = 10.0 * np.log10(np.maximum(watts, 1e-19)) + 30.0
            rss_dbm[:, ~valid] = -160.0
            planes.append(rss_dbm.astype(np.float32))
            masks.append(valid)
            ray_masks.append(ray_hit)
        rss = np.stack(planes, axis=1)  # [sector, receiver_height, row, col]
        valid_mask = np.stack(masks, axis=0).astype(np.uint8)
        ray_hit_mask = np.stack(ray_masks, axis=1).astype(np.uint8)
        temporary = output.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, rss_dbm=rss, valid_mask=valid_mask,
                                ray_hit_mask=ray_hit_mask,
                                building_height_m=building_height,
                                receiver_heights_m=np.asarray(heights, dtype=np.float32))
        temporary.replace(output)
        info = {"region_id": manifest["region_id"], "site": site, "sector_names": names,
                "sector_azimuth_deg": [0.0, 120.0, 240.0], "tilt_deg": tilt,
                "tx_power_dbm": float(scenario["tx_power_dbm"]),
                "frequency_hz": float(config["radio"]["pilot_frequency_hz"]),
                "samples_per_tx": samples, "max_depth": int(settings["max_depth"]),
                "rt_cache_key": cache_key,
                "sionna_rt_version": version("sionna-rt"), "rss_floor_dbm": -160.0,
                "rss_shape": list(rss.shape), "valid_fraction": float(valid_mask.mean()),
                "ray_hit_fraction_by_sector": ray_hit_mask.mean(axis=(1, 2, 3)).tolist()}
        output.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        for name in names:
            scene.remove(name)
        print(f"Generated {output}: {rss.shape}, valid={valid_mask.mean():.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/generation_baseline.yaml")
    parser.add_argument("--samples-per-tx", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--site-id", action="append", help="Generate only this site (repeatable)")
    parser.add_argument("--site-spec-json", type=Path,
                        help="Additional proposed site, kept outside the original manifest")
    parser.add_argument("--output-dir", type=Path, help="Override RSS output directory")
    args = parser.parse_args()
    generate(args.region_dir, args.config, args.samples_per_tx, args.skip_existing,
             set(args.site_id) if args.site_id else None,
             args.site_spec_json, args.output_dir)


if __name__ == "__main__":
    main()
