"""Extract planned building/road GeoJSON tiles from an offline OSM PBF."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import osmium
import yaml
from pyproj import Geod
from shapely import wkb
from shapely.geometry import box, mapping


def bounds_for_region(plan: dict) -> tuple[float, float, float, float]:
    geod = Geod(ellps="WGS84")
    lon, lat = float(plan["center_lon"]), float(plan["center_lat"])
    half = float(plan["width_m"]) / 2
    west, _, _ = geod.fwd(lon, lat, 270, half)
    east, _, _ = geod.fwd(lon, lat, 90, half)
    _, south, _ = geod.fwd(lon, lat, 180, half)
    _, north, _ = geod.fwd(lon, lat, 0, half)
    return west, south, east, north


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path)
    parser.add_argument("--city", required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "artifacts")
    parser.add_argument("--plan", type=Path, default=None,
                        help="Region plan; defaults to regions_300.jsonl")
    args = parser.parse_args()
    if not args.pbf.is_file():
        raise FileNotFoundError(args.pbf)
    plan_path = args.plan or args.root / "regions_300.jsonl"
    plans = [json.loads(line) for line in plan_path.read_text(encoding="utf-8").splitlines()]
    plans = [plan for plan in plans if plan["region_id"].startswith(args.city + "_")]
    if len(plans) not in (4, 8, 12):
        raise ValueError(f"Expected 4, 8 or 12 planned tiles for {args.city}")
    tiles = {plan["region_id"]: {"plan": plan, "bbox": box(*bounds_for_region(plan)),
                                  "buildings": [], "roads": []} for plan in plans}
    factory = osmium.geom.WKBFactory()
    for item in osmium.FileProcessor(str(args.pbf)).with_areas():
        is_building = item.is_area() and "building" in item.tags
        is_road = item.is_way() and "highway" in item.tags
        if not is_building and not is_road:
            continue
        try:
            data = factory.create_multipolygon(item) if is_building else factory.create_linestring(item.nodes)
            geometry = wkb.loads(data, hex=True)
        except (RuntimeError, ValueError):
            continue
        if geometry.is_empty:
            continue
        matching = [tile for tile in tiles.values() if geometry.intersects(tile["bbox"])]
        if not matching:
            continue
        properties = ({key: str(item.tags[key]) for key in
                       ("building", "height", "building:levels", "min_height", "building:material")
                       if key in item.tags} if is_building else {"highway": str(item.tags["highway"])})
        identifier = ("way" if item.from_way() else "relation") + f":{item.orig_id()}" if is_building else f"way:{item.id}"
        feature = {"type": "Feature", "id": identifier,
                   "geometry": mapping(geometry), "properties": properties}
        for tile in matching:
            tile["buildings" if is_building else "roads"].append(feature)

    for region_id, tile in tiles.items():
        region = args.root / region_id
        required = ("metadata.json", "buildings.geojson", "roads.geojson")
        if all((region / name).is_file() for name in required):
            print(region_id, "cached")
            continue
        region.mkdir(parents=True, exist_ok=True)
        plan = tile["plan"]
        (region / "config.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
        for kind in ("buildings", "roads"):
            (region / f"{kind}.geojson").write_text(
                json.dumps({"type": "FeatureCollection", "features": tile[kind]}), encoding="utf-8")
        metadata = {"region_id": region_id, "source": f"OSM PBF extract: {args.pbf.name}",
                    "attribution": "© OpenStreetMap contributors",
                    "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    "bbox_lonlat": list(tile["bbox"].bounds),
                    "requested_width_m": float(plan["width_m"]),
                    "requested_height_m": float(plan["height_m"]),
                    "building_count": len(tile["buildings"]),
                    "road_count": len(tile["roads"]),
                    "height_tag_count": sum("height" in f["properties"] for f in tile["buildings"]),
                    "levels_tag_count": sum("building:levels" in f["properties"] for f in tile["buildings"])}
        (region / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(region_id, metadata["building_count"], metadata["road_count"])


if __name__ == "__main__":
    main()
