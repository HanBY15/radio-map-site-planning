"""Project OSM data, extrude buildings, and propose pilot station sites."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from shapely import contains_xy
from shapely.geometry import shape, box
from shapely.geometry.polygon import orient
from shapely.ops import transform, triangulate, unary_union
from shapely.prepared import prep


def height_m(properties: dict, default: float = 20.0) -> tuple[float, str]:
    raw = properties.get("height")
    if raw:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:m)?\s*", raw)
        if match and float(match.group(1)) > 0:
            return float(match.group(1)), "height"
    raw = properties.get("building:levels")
    if raw:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", raw)
        if match and float(match.group(1)) > 0:
            return float(match.group(1)) * 3.0, "levels_x_3m"
    return default, "default_20m"


def select_spread_sites(sites: list[dict], candidates: list[tuple[dict, float]],
                        width: float, max_per_type: int, spacing: float,
                        grid_size: int) -> tuple[list[dict], np.ndarray]:
    """Fill sparse spatial bins first, then maximize distance; prefer roofs on ties."""
    occupancy = np.zeros((grid_size, grid_size), dtype=np.int32)

    def cell(site: dict) -> tuple[int, int]:
        col = min(grid_size - 1, max(0, int((site["x_m"] / width + 0.5) * grid_size)))
        row = min(grid_size - 1, max(0, int((site["y_m"] / width + 0.5) * grid_size)))
        return row, col

    for site in sites:
        occupancy[cell(site)] += 1
    counts = {kind: sum(site["type"] == kind for site in sites)
              for kind in ("rooftop", "roadside")}
    remaining = list(candidates)
    while remaining and any(counts[kind] < max_per_type for kind in counts):
        best_index = None
        best_rank = None
        for index, (site, area) in enumerate(remaining):
            kind = site["type"]
            if counts[kind] >= max_per_type:
                continue
            nearest = min((math.hypot(site["x_m"] - chosen["x_m"],
                                      site["y_m"] - chosen["y_m"]) for chosen in sites),
                          default=width)
            if nearest < spacing:
                continue
            row, col = cell(site)
            rank = (-int(occupancy[row, col]), int(kind == "rooftop"),
                    nearest, area, -index)
            if best_rank is None or rank > best_rank:
                best_index, best_rank = index, rank
        if best_index is None:
            break
        chosen, _ = remaining.pop(best_index)
        chosen = dict(chosen)
        chosen["site_id"] = f"{'roof' if chosen['type'] == 'rooftop' else 'road'}_{len(sites)}"
        sites.append(chosen)
        counts[chosen["type"]] += 1
        occupancy[cell(chosen)] += 1
    return sites, occupancy


class ObjWriter:
    def __init__(self) -> None:
        self.vertices: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []

    def triangle(self, a, b, c) -> None:
        start = len(self.vertices) + 1
        self.vertices.extend((a, b, c))
        self.faces.append((start, start + 1, start + 2))

    def prism(self, polygon, top: float) -> None:
        polygon = orient(polygon, sign=1.0)
        for triangle in triangulate(polygon):
            if not polygon.covers(triangle):
                continue
            points = list(triangle.exterior.coords)[:3]
            signed = (points[1][0] - points[0][0]) * (points[2][1] - points[0][1]) - (points[1][1] - points[0][1]) * (points[2][0] - points[0][0])
            if signed < 0:
                points[1], points[2] = points[2], points[1]
            self.triangle(*[(x, y, top) for x, y in points])
        for ring in [polygon.exterior, *polygon.interiors]:
            points = list(ring.coords)
            for (ax, ay), (bx, by) in zip(points, points[1:]):
                if math.hypot(ax - bx, ay - by) < 0.01:
                    continue
                self.triangle((ax, ay, 0), (bx, by, 0), (bx, by, top))
                self.triangle((ax, ay, 0), (bx, by, top), (ax, ay, top))

    def save(self, path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for x, y, z in self.vertices:
                handle.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
            for a, b, c in self.faces:
                handle.write(f"f {a} {b} {c}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region_dir", type=Path)
    parser.add_argument("--max-sites-per-type", type=int, default=2)
    parser.add_argument("--min-site-spacing-m", type=float, default=100.0)
    parser.add_argument("--distribution-cells", type=int, default=6,
                        help="Spatial bins per axis for balanced candidate selection")
    parser.add_argument("--expand-sites", action="store_true",
                        help="Append candidates to an existing manifest without changing old site IDs")
    args = parser.parse_args()
    if args.max_sites_per_type < 1 or args.min_site_spacing_m < 0 or args.distribution_cells < 1:
        parser.error("Site count and distribution cells must be positive; spacing nonnegative")
    root = args.region_dir
    config = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    lon = (config["bbox_lonlat"][0] + config["bbox_lonlat"][2]) / 2
    lat = (config["bbox_lonlat"][1] + config["bbox_lonlat"][3]) / 2
    local_crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs")
    project = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True).transform
    buildings = json.loads((root / "buildings.geojson").read_text(encoding="utf-8"))["features"]
    roads = json.loads((root / "roads.geojson").read_text(encoding="utf-8"))["features"]
    width = float(config["requested_width_m"])
    extent = box(-width / 2, -width / 2, width / 2, width / 2)
    geometry = []
    height_sources = {}
    for feature in buildings:
        polygon = transform(project, shape(feature["geometry"])).intersection(extent)
        value, source = height_m(feature["properties"])
        height_sources[source] = height_sources.get(source, 0) + 1
        parts = [polygon] if polygon.geom_type == "Polygon" else list(getattr(polygon, "geoms", []))
        for part in parts:
            if part.geom_type == "Polygon" and part.area > 1:
                geometry.append((part, value, feature["id"]))
    if not geometry:
        raise ValueError("No usable building polygons in region")
    writer = ObjWriter()
    for polygon, value, _ in geometry:
        writer.prism(polygon, value)
    writer.save(root / "buildings.obj")
    ground = ObjWriter()
    half = width / 2
    ground.triangle((-half, -half, 0), (half, -half, 0), (half, half, 0))
    ground.triangle((-half, -half, 0), (half, half, 0), (-half, half, 0))
    ground.save(root / "ground.obj")
    cell_m = 5.0
    cells = round(width / cell_m)
    if not math.isclose(cells * cell_m, width):
        raise ValueError("Region width must be divisible by 5 m")
    coordinates = -half + (np.arange(cells) + 0.5) * cell_m
    xx, yy = np.meshgrid(coordinates, coordinates)
    building_grid = np.zeros((cells, cells), dtype=np.float32)
    for polygon, value, _ in geometry:
        building_grid[contains_xy(polygon, xx, yy)] = np.maximum(
            building_grid[contains_xy(polygon, xx, yy)], value
        )
    np.save(root / "building_height_m.npy", building_grid)
    footprints = unary_union([p for p, _, _ in geometry])
    old_manifest = root / "scene_manifest.json"
    sites = (json.loads(old_manifest.read_text(encoding="utf-8"))["sites"]
             if args.expand_sites and old_manifest.is_file() else [])

    candidates: list[tuple[dict, float]] = []
    for polygon, value, identifier in geometry:
        if value >= 25:
            continue
        point = polygon.representative_point()
        candidates.append(({"type": "rooftop", "x_m": point.x, "y_m": point.y,
                            "height_agl_m": 25.0, "building_id": identifier}, polygon.area))
    road_lines = []
    for feature in roads:
        line = transform(project, shape(feature["geometry"])).intersection(extent)
        road_lines.extend([line] if line.geom_type == "LineString" else [g for g in getattr(line, "geoms", []) if g.geom_type == "LineString"])
    prepared_footprints = prep(footprints)
    road_cells = set()
    for line in road_lines:
        if line.length < 20:
            continue
        samples = np.linspace(0.1 * line.length, 0.9 * line.length,
                              max(2, math.ceil(line.length / 50)))
        for distance in samples:
            center = line.interpolate(float(distance))
            before = line.interpolate(max(0, distance - 2))
            after = line.interpolate(min(line.length, distance + 2))
            dx, dy = after.x - before.x, after.y - before.y
            norm = math.hypot(dx, dy)
            if norm == 0:
                continue
            for sign in (1, -1):
                x, y = center.x + sign * 5 * (-dy / norm), center.y + sign * 5 * (dx / norm)
                point = box(x - 0.5, y - 0.5, x + 0.5, y + 0.5)
                key = (round(x / cell_m), round(y / cell_m))
                if (key not in road_cells and extent.contains(point)
                        and not prepared_footprints.intersects(point)):
                    road_cells.add(key)
                    candidates.append(({"type": "roadside", "x_m": x, "y_m": y,
                                        "height_agl_m": 10.0}, 0.0))
                    break
    sites, occupancy = select_spread_sites(sites, candidates, width,
                                            args.max_sites_per_type,
                                            args.min_site_spacing_m,
                                            args.distribution_cells)
    eligible_cells = set()
    for candidate, _ in candidates:
        col = min(args.distribution_cells - 1, max(0, int(
            (candidate["x_m"] / width + 0.5) * args.distribution_cells)))
        row = min(args.distribution_cells - 1, max(0, int(
            (candidate["y_m"] / width + 0.5) * args.distribution_cells)))
        eligible_cells.add((row, col))
    covered_eligible = sum(occupancy[row, col] > 0 for row, col in eligible_cells)
    output = {"region_id": config["region_id"], "local_crs": local_crs.to_string(), "extent_m": width,
              "height_sources": height_sources, "mesh_faces": len(writer.faces),
              "min_site_spacing_m": args.min_site_spacing_m,
              "distribution_cells": args.distribution_cells,
              "occupied_distribution_cells": int(np.count_nonzero(occupancy)),
              "eligible_distribution_cells": len(eligible_cells),
              "covered_eligible_cells": int(covered_eligible),
              "eligible_cell_coverage": (float(covered_eligible / len(eligible_cells))
                                         if eligible_cells else 0.0),
              "distribution_occupancy": occupancy.tolist(), "sites": sites}
    (root / "scene_manifest.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
