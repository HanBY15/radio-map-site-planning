"""Sample legal dense starting networks and audit greedy candidate distributions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from site_planning.core import Choice, CoverageEvaluator, EvaluationConfig, NpzMapProvider
from site_planning.diagnose_greedy_competition import FREQUENCIES, diagnose
from site_planning.validate_spatial_mappo import viable_actions


def sample_existing(evaluator, sites, count, budget, rng):
    for _ in range(100):
        chosen = []
        for index in rng.permutation(len(sites)):
            site = sites[int(index)]
            choice = Choice(site, FREQUENCIES[int(rng.integers(len(FREQUENCIES)))])
            if evaluator.valid_plan(chosen + [choice]):
                chosen.append(choice)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            continue
        candidates = sorted(set(sites) - {c.site_id for c in chosen})
        if viable_actions(evaluator, chosen, candidates, [], budget).any():
            return chosen, candidates
    raise ValueError(f"Could not sample {count} existing sites with K={budget} feasible")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--existing-counts", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--sinr-thresholds", type=float, nargs="+", default=[0, 10])
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))["test"]
    settings = json.loads(args.config.read_text(encoding="utf-8"))["evaluation"]
    result = {"seed": args.seed, "budget": args.budget,
              "sinr_thresholds": args.sinr_thresholds, "cases": []}
    for item in entries:
        region = item["region"]
        directory = args.data_root / region
        maps, geometry, _ = NpzMapProvider(directory).load()
        info = {s["site_id"]: s for s in json.loads(
            (directory / "scene_manifest.json").read_text(encoding="utf-8"))["sites"]}
        sites = sorted(maps)
        initial_evaluator = CoverageEvaluator(maps, geometry, EvaluationConfig(**settings), 3, info)
        for count in args.existing_counts:
            existing, candidates = sample_existing(initial_evaluator, sites, count,
                                                   args.budget, rng)
            case = {"region": region, "existing_count": count,
                    "existing": [{"site_id": c.site_id, "channels": list(c.channels())}
                                 for c in existing], "thresholds": {}}
            for threshold in args.sinr_thresholds:
                config = EvaluationConfig(**dict(settings, sinr_threshold_db=threshold))
                evaluator = CoverageEvaluator(maps, geometry, config, 3, info)
                rows = diagnose(evaluator, existing, candidates, args.budget)
                case["thresholds"][str(threshold)] = rows
                print(f"{region} P0={count} SINR={threshold:g} dB "
                      f"step{args.budget} negative={100*rows[-1]['negative_fraction']:.1f}%",
                      flush=True)
            result["cases"].append(case)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
