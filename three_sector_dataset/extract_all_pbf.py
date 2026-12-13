"""Resume extraction of every available city PBF into a selected region plan."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "artifacts")
    parser.add_argument("--plan", type=Path, default=None,
                        help="Defaults to artifacts/regions_300.jsonl")
    args = parser.parse_args()
    plan = args.plan or args.root / "regions_300.jsonl"
    regions = [json.loads(line) for line in plan.read_text(encoding="utf-8").splitlines()]
    cities = sorted({region["city_id"] for region in regions})
    failures = []
    for index, city in enumerate(cities, 1):
        target = [region["region_id"] for region in regions if region["city_id"] == city]
        if all(all((args.root / region / name).is_file() for name in
                   ("metadata.json", "buildings.geojson", "roads.geojson")) for region in target):
            print(f"[{index}/{len(cities)}] cached {city}", flush=True)
            continue
        pbf = args.root / "pbf" / f"{city}.osm.pbf"
        if not pbf.is_file():
            print(f"[{index}/{len(cities)}] missing {pbf}", flush=True)
            failures.append(city)
            continue
        print(f"[{index}/{len(cities)}] extracting {city}", flush=True)
        result = subprocess.run([sys.executable, str(HERE / "extract_pbf.py"), str(pbf),
                                 "--city", city, "--root", str(args.root),
                                 "--plan", str(plan)])
        if result.returncode:
            failures.append(city)
    print(f"Extracted plan: {len(regions)} regions; failed cities: {failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
