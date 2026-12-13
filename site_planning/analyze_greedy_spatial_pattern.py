"""Compare greedy site spacing and RSS footprint overlap with legal candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from site_planning.core import Choice, CoverageEvaluator, EvaluationConfig, NpzMapProvider
from site_planning.validate_spatial_mappo import viable_actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation_sinr20.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.diagnostic.read_text(encoding="utf-8"))["cases"]
    config = EvaluationConfig(**json.loads(args.config.read_text(encoding="utf-8"))["evaluation"])
    threshold = 10 ** ((config.rss_threshold_dbm - 30) / 10)
    rows = []
    for case in cases:
        region = case["region"]
        directory = args.data_root / region
        maps, geometry, _ = NpzMapProvider(directory).load()
        info = {s["site_id"]: s for s in json.loads(
            (directory / "scene_manifest.json").read_text(encoding="utf-8"))["sites"]}
        evaluator = CoverageEvaluator(maps, geometry, config, 3, info)
        existing = [Choice(c["site_id"], tuple(c["channels"])) for c in case["existing"]]
        candidates = sorted(set(maps) - {c.site_id for c in existing})
        footprints = {site: (maps[site].rss_w.max(0) >= threshold) & geometry
                      for site in candidates}
        plan, selected = list(existing), []
        greedy_rows = case["thresholds"][str(config.sinr_threshold_db)]
        for step, record in enumerate(greedy_rows, 1):
            legal = np.flatnonzero(viable_actions(
                evaluator, existing, candidates, selected, len(greedy_rows)).numpy())
            chosen = record["greedy_choice"]
            current_footprint = (np.maximum.reduce(
                [maps[c.site_id].rss_w.max(0) for c in plan]) >= threshold) & geometry
            prior_xy = np.asarray([[info[c.site_id]["x_m"], info[c.site_id]["y_m"]]
                                   for c in plan])
            new_xy = prior_xy[len(existing):]
            distances, overlaps, new_distances = [], [], []
            for index in legal:
                site = candidates[int(index)]
                xy = np.asarray([info[site]["x_m"], info[site]["y_m"]])
                distances.append(float(np.linalg.norm(prior_xy - xy, axis=1).min()))
                if len(new_xy):
                    new_distances.append(float(np.linalg.norm(new_xy - xy, axis=1).min()))
                footprint = footprints[site]
                overlaps.append(float(np.count_nonzero(footprint & current_footprint)
                                      / max(1, np.count_nonzero(footprint))))
            pos = int(np.flatnonzero(legal == chosen["index"])[0])
            rows.append({"region": region, "p0_count": len(existing), "step": step,
                         "site": chosen["site"], "is_roof": info[chosen["site"]].get("type") == "rooftop",
                         "legal_sites": len(legal),
                         "chosen_nearest_m": distances[pos],
                         "median_legal_nearest_m": float(np.median(distances)),
                         "distance_percentile": float(np.mean(np.asarray(distances) <= distances[pos])),
                         "chosen_rss_overlap": overlaps[pos],
                         "median_legal_rss_overlap": float(np.median(overlaps)),
                         "overlap_percentile": float(np.mean(np.asarray(overlaps) <= overlaps[pos])),
                         "chosen_nearest_new_m": new_distances[pos] if new_distances else None,
                         "median_legal_nearest_new_m": float(np.median(new_distances)) if new_distances else None,
                         "new_distance_percentile": (float(np.mean(np.asarray(new_distances) <=
                                                                  new_distances[pos]))
                                                     if new_distances else None),
                         "gained_pp": chosen["gained_pp"],
                         "destroyed_pp": chosen["destroyed_pp"],
                         "delta_score_pp": chosen["delta_score_pp"]})
            selected.append(chosen["index"])
            plan.append(Choice(chosen["site"], tuple(chosen["channels"])))
        print(f"{region} P0={len(existing)} complete", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
