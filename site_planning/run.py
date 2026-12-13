"""Run a reproducible incremental-site baseline on one completed RT region."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from site_planning.core import (Choice, CoverageEvaluator, EvaluationConfig,
                                GreedyPlanner, NpzMapProvider, RandomPlanner)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region_dir", type=Path)
    parser.add_argument("--existing", action="append", required=True,
                        help="Existing site and sector channels, e.g. road_2:0,1,2")
    parser.add_argument("--budget", type=int, default=1, help="Maximum added sites")
    parser.add_argument("--planner", choices=("greedy", "random"), default="greedy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be nonnegative")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    config = EvaluationConfig(**settings["evaluation"])
    maps, valid, heights = NpzMapProvider(args.region_dir).load()
    scene = json.loads((args.region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    site_info = {site["site_id"]: site for site in scene["sites"]}
    existing = []
    for value in args.existing:
        site, separator, channel = value.rpartition(":")
        if not separator:
            parser.error(f"Invalid --existing value: {value}")
        try:
            parts = channel.split(",")
            existing.append(Choice(site, tuple(map(int, parts)) if len(parts) == 3
                                   else int(channel)))
        except ValueError:
            parser.error(f"Invalid channel in --existing: {value}")
    evaluator = CoverageEvaluator(maps, valid, config, settings["channel_count"], site_info)
    baseline = evaluator.evaluate(existing)
    planner = GreedyPlanner() if args.planner == "greedy" else RandomPlanner(args.seed)
    selected = planner.plan(evaluator, existing, list(maps), args.budget)
    result = {
        "region": args.region_dir.name,
        "planner": args.planner,
        "existing": [vars(c) for c in existing],
        "added": [vars(c) for c in selected[len(existing):]],
        "receiver_heights_m": heights.tolist(),
        "baseline": baseline,
        "planned": evaluator.evaluate(selected),
        "config": settings,
    }
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
