"""Train on selected RT regions and compare seen versus unseen regions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.core import (Choice, CoverageEvaluator, EvaluationConfig,
                                NpzMapProvider, OnDemandSionnaMapProvider)
from site_planning.ppo import plan_with_policy, train_policy_multi
from site_planning.search import exhaustive, greedy_two_stage


def _load_cases(manifest: dict, data_root: Path, config: EvaluationConfig,
                channel_count: int, existing_policy: str = "manifest",
                map_source: str = "npz", dataset_code: Path | None = None,
                rt_config: Path | None = None, rt_samples_per_tx: int = 1000000,
                proposals: dict[str, list[dict]] | None = None):
    seen: set[str] = set()
    groups = {}
    for group in ("train", "test"):
        entries = manifest.get(group, [])
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Manifest needs a nonempty {group} list")
        cases = []
        for item in entries:
            region = item["region"]
            if region in seen or Path(region).name != region:
                raise ValueError(f"Duplicate or invalid region ID: {region}")
            seen.add(region)
            provider = (NpzMapProvider(data_root / region) if map_source == "npz" else
                        OnDemandSionnaMapProvider(data_root / region, dataset_code,
                                                 rt_samples_per_tx, rt_config))
            for site in (proposals or {}).get(region, []):
                if map_source != "sionna":
                    raise ValueError("Proposed new coordinates require --map-source sionna")
                provider.register_site(site)
            maps, geometry, heights = provider.load()
            scene_path = data_root / region / "scene_manifest.json"
            scene = json.loads(scene_path.read_text(encoding="utf-8"))
            site_info = (provider.sites if map_source == "sionna" else
                         {site["site_id"]: site for site in scene["sites"]})
            if existing_policy == "first":
                existing = [Choice(sorted(maps)[0], tuple(i % channel_count for i in range(3)))]
            else:
                existing = [Choice(c["site_id"],
                                   tuple(c["channel"]) if isinstance(c["channel"], list)
                                   else int(c["channel"]))
                            for c in item.get("existing", [])]
            if not existing:
                raise ValueError(f"Existing network is empty: {region}")
            missing = sorted({choice.site_id for choice in existing} - set(maps))
            if missing:
                raise ValueError(f"Unknown existing site(s) in {region}: {missing}. "
                                 f"Available RSS site IDs: {sorted(maps)}")
            evaluator = CoverageEvaluator(maps, geometry, config, channel_count, site_info)
            evaluator.evaluate(existing)
            candidates = sorted(set(maps) - {c.site_id for c in existing})
            if not candidates:
                raise ValueError(f"No remaining candidate sites: {region}")
            cases.append((region, evaluator, existing, candidates, heights))
        groups[group] = cases
    return groups


def _summary(rows: list[dict]) -> dict:
    result = {}
    for name in ("baseline", "greedy_two_stage", "hierarchical_ppo", "hierarchical_mappo", "exhaustive"):
        values = [row["baseline"]["joint_coverage"] if name == "baseline" else
                  row["methods"][name]["metrics"]["joint_coverage"]
                  for row in rows if name == "baseline" or name in row["methods"]]
        if values:
            result[name] = {"count": len(values), "mean_joint_coverage": float(np.mean(values)),
                            "std_joint_coverage": float(np.std(values))}
            if name != "baseline":
                gains = [row["methods"][name]["gain_over_baseline_pp"]
                         for row in rows if name in row["methods"]]
                result[name]["mean_gain_over_baseline_pp"] = float(np.mean(gains))
            if name not in {"baseline", "exhaustive"}:
                gaps = [row["methods"][name]["gap_to_exact_pp"] for row in rows
                        if "gap_to_exact_pp" in row["methods"].get(name, {})]
                if gaps:
                    result[name]["mean_gap_to_exact_pp"] = float(np.mean(gaps))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="npz")
    parser.add_argument("--dataset-code", type=Path,
                        help="Required for --map-source sionna: three_sector_dataset source")
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path,
                        help="JSON mapping region IDs to additional legal site coordinates")
    parser.add_argument("--existing-policy", choices=("manifest", "first"),
                        default="manifest", help="Use specified sites or the first manifest site per region")
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--min-candidate-ratio", type=float, default=5.0,
                        help="Warn when legal candidate count is below this multiple of budget")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="PPO device, e.g. cuda:1")
    parser.add_argument("--max-exact-evaluations", type=int, default=5000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning/multi_region"))
    args = parser.parse_args()
    if args.budget < 1 or args.min_candidate_ratio <= 0:
        parser.error("--budget and --min-candidate-ratio must be positive")
    if args.map_source == "sionna" and args.dataset_code is None:
        parser.error("--dataset-code is required for --map-source sionna")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**settings["evaluation"]),
                         int(settings["channel_count"]), args.existing_policy,
                         args.map_source, args.dataset_code, args.rt_config,
                         args.rt_samples_per_tx, proposals)
    train_cases = [(e, x, c, args.budget) for _, e, x, c, _ in groups["train"]]
    policies = {}
    history = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, multi_agent in (("hierarchical_ppo", False), ("hierarchical_mappo", True)):
        policy, history[name] = train_policy_multi(
            train_cases, multi_agent=multi_agent, updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            ppo_epochs=args.ppo_epochs, seed=args.seed, device=args.device)
        policy.eval()
        policies[name] = policy
        torch.save({"state_dict": policy.state_dict(), "channel_count": policy.channel_count,
                    "multi_agent": multi_agent, "train_regions": [x[0] for x in groups["train"]],
                    "config": settings}, args.output_dir / f"{name}.pt")
    result = {"split": {key: [x[0] for x in value] for key, value in groups.items()},
              "existing_policy": args.existing_policy, "map_source": args.map_source,
              "budget": args.budget, "seed": args.seed, "config": settings,
              "training_reward_last_10": {name: float(np.mean(values[-10:]))
                                          for name, values in history.items()},
              "regions": {}}
    for group, cases in groups.items():
        rows = []
        for region, evaluator, existing, candidates, heights in cases:
            legal_count = sum(evaluator.valid_plan(existing + [Choice(site, (0, 1, 2))])
                              for site in candidates)
            ratio = legal_count / args.budget
            if ratio < args.min_candidate_ratio:
                print(f"WARNING {group}/{region}: only {legal_count} legal candidates "
                      f"for budget {args.budget} (ratio {ratio:.1f} < "
                      f"{args.min_candidate_ratio:.1f}); algorithm differences may be uninformative",
                      flush=True)
            row = {"region": region, "existing": [vars(c) for c in existing],
                   "candidates": candidates, "receiver_heights_m": heights.tolist(),
                   "candidate_count": len(candidates),
                   "legal_candidate_count": legal_count,
                   "candidate_budget_ratio": ratio,
                   "candidate_pool_sufficient": ratio >= args.min_candidate_ratio,
                   "budget_exceeds_candidate_count": args.budget > len(candidates),
                   "baseline": evaluator.evaluate(existing), "methods": {}}
            plans = {"greedy_two_stage": greedy_two_stage(evaluator, existing, candidates, args.budget)}
            for name, policy in policies.items():
                plans[name] = plan_with_policy(policy, evaluator, existing, candidates, args.budget)
            try:
                plans["exhaustive"] = exhaustive(evaluator, existing, candidates,
                                                 args.budget, args.max_exact_evaluations)
            except ValueError as error:
                if not str(error).startswith("Exact search requires"):
                    raise
                row["exhaustive_skipped"] = str(error)
            for name, plan in plans.items():
                row["methods"][name] = {"added": [vars(c) for c in plan[len(existing):]],
                                        "metrics": evaluator.evaluate(plan),
                                        "selected_all_legal_candidates":
                                        len(plan) - len(existing) == legal_count}
            baseline_score = row["baseline"]["joint_coverage"]
            greedy_score = row["methods"]["greedy_two_stage"]["metrics"]["joint_coverage"]
            exact_score = (row["methods"]["exhaustive"]["metrics"]["joint_coverage"]
                           if "exhaustive" in row["methods"] else None)
            for name, item in row["methods"].items():
                score = item["metrics"]["joint_coverage"]
                item["gain_over_baseline_pp"] = 100 * (score - baseline_score)
                item["gain_over_greedy_pp"] = 100 * (score - greedy_score)
                if exact_score is not None:
                    item["gap_to_exact_pp"] = 100 * (exact_score - score)
            rows.append(row)
            print(f"{group}: {region} complete", flush=True)
        result["regions"][group] = rows
        result.setdefault("summary", {})[group] = _summary(rows)
        if args.map_source == "sionna":
            for row, (_, evaluator, _, _, _) in zip(rows, cases):
                row["rt_cache"] = {"generated": evaluator.maps.rt_generations,
                                   "disk_hits": evaluator.maps.disk_hits}
    output = args.output_dir / "comparison.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
