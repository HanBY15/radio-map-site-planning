"""Audit extracted regions against the selected region plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "artifacts")
    parser.add_argument("--plan", type=Path, default=None,
                        help="Region plan; defaults to regions_300.jsonl")
    parser.add_argument("--min-buildings", type=int, default=100)
    parser.add_argument("--min-roads", type=int, default=20)
    args = parser.parse_args()
    plan_path = args.plan or args.root / "regions_300.jsonl"
    plan = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines()]
    complete = []
    low_quality = []
    missing = []
    for region in plan:
        path = args.root / region["region_id"]
        required = ("metadata.json", "buildings.geojson", "roads.geojson")
        if not all((path / name).is_file() for name in required):
            missing.append(region["region_id"])
            continue
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if metadata["building_count"] < args.min_buildings or metadata["road_count"] < args.min_roads:
            low_quality.append(region["region_id"])
        else:
            complete.append(region["region_id"])
    result = {"planned": len(plan), "accepted": len(complete), "accepted_ids": complete,
              "low_quality": low_quality, "missing": missing}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    (args.root / f"audit_{len(plan)}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
