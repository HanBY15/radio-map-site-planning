"""Build 100, 200 and 300 non-overlapping city tile plans from one city list."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from pyproj import Geod


HERE = Path(__file__).parent
CORE = (("nw", -800, 800), ("ne", 800, 800),
        ("sw", -800, -800), ("se", 800, -800))
RING_200 = (("north", 0, 2400), ("south", 0, -2400),
            ("west", -2400, 0), ("east", 2400, 0))
RING_300 = (("outer_nw", -2400, 2400), ("outer_ne", 2400, 2400),
            ("outer_sw", -2400, -2400), ("outer_se", 2400, -2400))


def make_plan(cities: list[dict], output_root: Path) -> list[dict]:
    geod = Geod(ellps="WGS84")
    plans = []
    for city in cities:
        for suffix, east, north in CORE + RING_200 + RING_300:
            lon, lat, _ = geod.fwd(city["lon"], city["lat"],
                                   90 if east >= 0 else 270, abs(east))
            lon, lat, _ = geod.fwd(lon, lat, 0 if north >= 0 else 180, abs(north))
            plans.append({"region_id": f"{city['id']}_{suffix}",
                          "city_id": city["id"], "center_lat": lat, "center_lon": lon,
                          "offset_east_m": east, "offset_north_m": north,
                          "width_m": 1280, "height_m": 1280,
                          "receiver_heights_m": [5, 10, 15, 20],
                          "sector_azimuth_offsets_deg": [0, 120, 240],
                          "output_root": str(output_root)})
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=Path, default=HERE / "configs/cities_25.yaml")
    parser.add_argument("--output-root", type=Path, default=HERE / "artifacts")
    args = parser.parse_args()
    cities = yaml.safe_load(args.cities.read_text(encoding="utf-8"))["cities"]
    if len(cities) != 25 or len({city["id"] for city in cities}) != 25:
        raise ValueError("Expected 25 distinct source cities")
    plans = make_plan(cities, args.output_root)
    if len(plans) != 300 or len({plan["region_id"] for plan in plans}) != 300:
        raise ValueError("Expected 300 distinct regions")
    args.output_root.mkdir(parents=True, exist_ok=True)
    for count in (100, 200, 300):
        per_city = count // len(cities)
        selected = [plan for index, plan in enumerate(plans)
                    if index % 12 < per_city]
        destination = args.output_root / f"regions_{count}.jsonl"
        destination.write_text("\n".join(json.dumps(plan) for plan in selected) + "\n",
                               encoding="utf-8")
        print(destination, len(selected))


if __name__ == "__main__":
    main()
