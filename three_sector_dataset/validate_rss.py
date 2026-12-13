"""Check generated RSS volumes before training or bulk generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region_dir", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    expected_sites = {site["site_id"] for site in manifest["sites"]}
    files = {path.stem: path for path in (args.region_dir / "rss").glob("*.npz")}
    if files.keys() != expected_sites:
        raise ValueError(f"Missing or extra sites: expected={expected_sites}, found={set(files)}")
    cells = round(float(manifest["extent_m"]) / 5.0)
    for site_id, path in sorted(files.items()):
        with np.load(path) as arrays:
            rss = arrays["rss_dbm"]
            mask = arrays["valid_mask"]
            ray_hit = arrays["ray_hit_mask"] if "ray_hit_mask" in arrays else None
            heights = arrays["receiver_heights_m"]
            if rss.shape != (3, 4, cells, cells) or mask.shape != (4, cells, cells):
                raise ValueError(f"Invalid shape for {site_id}: rss={rss.shape}, mask={mask.shape}")
            if not np.isfinite(rss).all():
                raise ValueError(f"Non-finite RSS values for {site_id}")
            if not np.isin(mask, [0, 1]).all() or mask.mean() <= 0:
                raise ValueError(f"Invalid receiver mask for {site_id}")
            if heights.tolist() != [5.0, 10.0, 15.0, 20.0]:
                raise ValueError(f"Unexpected receiver heights for {site_id}")
            if (rss[:, mask == 0] != -160.0).any():
                raise ValueError(f"Invalid cells must use the configured RSS floor: {site_id}")
            if ray_hit is not None:
                if ray_hit.shape != rss.shape or not np.isin(ray_hit, [0, 1]).all():
                    raise ValueError(f"Invalid ray-hit mask for {site_id}")
                if (ray_hit[:, mask == 0] != 0).any():
                    raise ValueError(f"Ray-hit mask includes invalid geometry for {site_id}")
            print(f"{site_id}: rss={rss.shape}, valid={mask.mean():.3f}, range=[{rss.min():.1f}, {rss.max():.1f}] dBm")


if __name__ == "__main__":
    main()
