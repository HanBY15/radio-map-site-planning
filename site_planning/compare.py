"""Compare exact, greedy, hierarchical PPO, and hierarchical MAPPO on one region."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from site_planning.core import (Choice, CoverageEvaluator, EvaluationConfig,
                                NpzMapProvider, OnDemandSionnaMapProvider)
from site_planning.ppo import plan_with_policy, train_policy
from site_planning.search import exhaustive, greedy_two_stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region_dir", type=Path)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="npz")
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path,
                        help="JSON list of additional legal site coordinates")
    parser.add_argument("--existing", action="append", required=True,
                        help="Site:sector0,sector1,sector2, e.g. roof_0:0,1,2")
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="PPO device, e.g. cuda:1")
    parser.add_argument("--max-exact-evaluations", type=int, default=5000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning"))
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be at least 1")
    if args.map_source == "sionna" and args.dataset_code is None:
        parser.error("--dataset-code is required for --map-source sionna")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    provider = (NpzMapProvider(args.region_dir) if args.map_source == "npz" else
                OnDemandSionnaMapProvider(args.region_dir, args.dataset_code,
                                         args.rt_samples_per_tx, args.rt_config))
    if args.proposals_file:
        if args.map_source != "sionna":
            parser.error("--proposals-file requires --map-source sionna")
        for site in json.loads(args.proposals_file.read_text(encoding="utf-8")):
            provider.register_site(site)
    maps, geometry, heights = provider.load()
    scene = json.loads((args.region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
    site_info = (provider.sites if args.map_source == "sionna" else
                 {site["site_id"]: site for site in scene["sites"]})
    evaluator = CoverageEvaluator(maps, geometry, EvaluationConfig(**settings["evaluation"]),
                                  settings["channel_count"], site_info)
    existing = []
    for value in args.existing:
        site, sep, channel = value.rpartition(":")
        if not sep:
            parser.error(f"Invalid --existing value: {value}")
        try:
            parts = channel.split(",")
            existing.append(Choice(site, tuple(map(int, parts)) if len(parts) == 3
                                   else int(channel)))
        except ValueError:
            parser.error(f"Invalid --existing value: {value}")
    evaluator.evaluate(existing)  # validate before training
    candidates = sorted(set(maps) - {c.site_id for c in existing})
    if not candidates:
        parser.error("No candidate sites remain after specifying the existing network")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "region": args.region_dir.name, "existing": [vars(c) for c in existing],
        "candidate_sites": candidates, "budget": args.budget,
        "receiver_heights_m": heights.tolist(), "config": settings,
        "map_source": args.map_source,
        "baseline": evaluator.evaluate(existing), "methods": {},
    }

    def record(name: str, plan: list[Choice], history=None):
        result["methods"][name] = {
            "added": [vars(c) for c in plan[len(existing):]],
            "metrics": evaluator.evaluate(plan),
        }
        if history is not None:
            result["methods"][name]["training_reward_last_10"] = sum(history[-10:]) / len(history[-10:])
        print(f"{name}: joint={result['methods'][name]['metrics']['joint_coverage']:.4f}", flush=True)

    record("greedy_two_stage", greedy_two_stage(evaluator, existing, candidates, args.budget))
    record("exhaustive", exhaustive(evaluator, existing, candidates, args.budget,
                                    args.max_exact_evaluations))
    for name, multi_agent in (("hierarchical_ppo", False), ("hierarchical_mappo", True)):
        policy, history = train_policy(evaluator, existing, candidates, args.budget,
                                       multi_agent=multi_agent, updates=args.updates,
                                       episodes_per_update=args.episodes_per_update,
                                       seed=args.seed, device=args.device)
        record(name, plan_with_policy(policy, evaluator, existing, candidates, args.budget), history)
        torch.save({"state_dict": policy.state_dict(), "candidates": candidates,
                    "existing": [vars(c) for c in existing], "config": settings},
                   args.output_dir / f"{args.region_dir.name}_{name}.pt")
    path = args.output_dir / f"{args.region_dir.name}_comparison.json"
    if args.map_source == "sionna":
        result["rt_cache"] = {"generated": maps.rt_generations, "disk_hits": maps.disk_hits}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
