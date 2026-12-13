"""Controlled high-level ablation: geometry-only versus coarse RT coverage features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.coverage_ppo import (build_profile, build_proxy_profile,
                                        calibrate_proxy_radii, plan_with_coverage_policy,
                                        train_coverage_policy)


METRICS = ("rss_coverage", "sinr_coverage", "joint_coverage")


def _choices(records: list[dict]) -> list[Choice]:
    return [Choice(row["site_id"], tuple(row["channel"]) if isinstance(
        row["channel"], list) else int(row["channel"])) for row in records]


def _check_metrics(actual: dict, expected: dict, label: str) -> None:
    for metric in METRICS:
        if not np.isclose(actual[metric], expected[metric], atol=1e-6, rtol=0):
            raise ValueError(f"{label}: {metric} differs from saved comparison. "
                             "Check the RT config, samples per TX, and cache.")


def _summarize(rows: list[dict]) -> dict:
    return {metric: float(np.mean([row["metrics"][metric] for row in rows]))
            for metric in METRICS}


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True,
                        help="Existing budget_K/comparison.json directory")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    parser.add_argument("--feature-modes",
                        choices=("geometry", "circle", "sector_proxy", "rt_coverage"),
                        nargs="+", default=["geometry", "circle", "sector_proxy",
                                            "rt_coverage"])
    parser.add_argument("--policies", choices=("ppo", "mappo"), nargs="+",
                        default=["ppo", "mappo"])
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--coarse-stride", type=int, default=8,
                        help="8 means each 8x8 grid block becomes one coarse cell")
    parser.add_argument("--coarse-min-fraction", type=float, default=0.25,
                        help="Fraction of valid pixels above RSS threshold in a coarse cell")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/site_planning/coverage_features"))
    args = parser.parse_args()
    if (len(set(args.budgets)) != len(args.budgets)
            or len(set(args.feature_modes)) != len(args.feature_modes)
            or len(set(args.policies)) != len(args.policies)
            or any(budget < 1 for budget in args.budgets)):
        parser.error("Budgets, feature modes, and policies must be unique; budgets positive")
    if args.coarse_stride < 1 or not 0 < args.coarse_min_fraction <= 1:
        parser.error("Invalid coarse pooling parameters")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    overall = {"reference_dir": str(args.reference_dir), "data_root": str(args.data_root),
               "rt_samples_per_tx": args.rt_samples_per_tx,
               "schedule": {"updates": args.updates,
                            "episodes_per_update": args.episodes_per_update,
                            "ppo_epochs": args.ppo_epochs, "seed": args.seed},
               "feature_definition": {"threshold": "evaluation.rss_threshold_dbm",
                                      "stride": args.coarse_stride,
                                      "min_fraction": args.coarse_min_fraction,
                                      "dynamic_features": ["new_rss_coverage", "rss_overlap"],
                                      "note": "circle and sector_proxy radii are calibrated "
                                              "using training-region RT only; rt_coverage "
                                              "uses candidate RT maps at inference"},
               "budgets": {}}
    for budget in args.budgets:
        reference_path = args.reference_dir / f"budget_{budget}" / "comparison.json"
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if reference["budget"] != budget:
            raise ValueError(f"Budget mismatch in {reference_path}")
        source = reference["map_source"]
        if source == "sionna" and args.dataset_code is None:
            parser.error("--dataset-code is required for Sionna comparisons")
        settings = reference["config"]
        manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                            for row in reference["regions"][group]]
                    for group in ("train", "test")}
        groups = _load_cases(manifest, args.data_root,
                             EvaluationConfig(**settings["evaluation"]),
                             int(settings["channel_count"]), "manifest", source,
                             args.dataset_code, args.rt_config,
                             args.rt_samples_per_tx, proposals)
        extents = {region: float(json.loads((args.data_root / region / "scene_manifest.json")
                                         .read_text(encoding="utf-8"))["extent_m"])
                   for group in ("train", "test")
                   for region, _, _, _, _ in groups[group]}
        for group in ("train", "test"):
            if [case[0] for case in groups[group]] != reference["split"][group]:
                raise ValueError(f"Region split changed for budget {budget}")
            for case, row in zip(groups[group], reference["regions"][group]):
                region, evaluator, existing, candidates, heights = case
                if candidates != row["candidates"] or not np.array_equal(
                        heights, row["receiver_heights_m"]):
                    raise ValueError(f"Candidate pool or receiver heights changed: {region}")
                _check_metrics(evaluator.evaluate(existing), row["baseline"], region)
                greedy = existing + _choices(row["methods"]["greedy_two_stage"]["added"])
                _check_metrics(evaluator.evaluate(greedy),
                               row["methods"]["greedy_two_stage"]["metrics"], region)
        budget_result = {"budget": budget, "split": reference["split"],
                         "map_source": source, "config": settings, "modes": {}}
        proxy_radii = (calibrate_proxy_radii(groups["train"], extents)
                       if any(mode in args.feature_modes for mode in ("circle", "sector_proxy"))
                       else None)
        if proxy_radii is not None:
            budget_result["proxy_radius_m_by_type_and_height"] = proxy_radii
        for mode in args.feature_modes:
            profiles = {}
            for group in ("train", "test"):
                profiles[group] = []
                for region, evaluator, existing, candidates, _ in groups[group]:
                    if mode == "rt_coverage":
                        profile = build_profile(evaluator, existing, candidates, device,
                                                stride=args.coarse_stride,
                                                min_fraction=args.coarse_min_fraction)
                    elif mode in {"circle", "sector_proxy"}:
                        profile = build_proxy_profile(
                            evaluator, existing, candidates, device,
                            extent_m=extents[region], radii_m=proxy_radii,
                            mode=mode, stride=args.coarse_stride)
                    else:
                        profile = None
                    profiles[group].append(profile)
            mode_result = {"policies": {}}
            train_cases = [(evaluator, existing, candidates, budget)
                           for _, evaluator, existing, candidates, _ in groups["train"]]
            for name in args.policies:
                policy, history = train_coverage_policy(
                    train_cases, profiles["train"], multi_agent=(name == "mappo"),
                    updates=args.updates, episodes_per_update=args.episodes_per_update,
                    ppo_epochs=args.ppo_epochs, seed=args.seed, device=args.device)
                policy.eval()
                checkpoint = args.output_dir / f"budget_{budget}" / f"{mode}_{name}.pt"
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": policy.state_dict(), "channel_count": policy.channel_count,
                            "multi_agent": name == "mappo", "mode": mode,
                            "train_regions": reference["split"]["train"],
                            "schedule": overall["schedule"],
                            "feature_definition": overall["feature_definition"]}, checkpoint)
                record = {"training_reward_last_10": float(np.mean(history[-10:])),
                          "regions": {}, "summary": {}}
                for group in ("train", "test"):
                    rows = []
                    for case, profile, original in zip(
                            groups[group], profiles[group], reference["regions"][group]):
                        region, evaluator, existing, candidates, _ = case
                        plan = plan_with_coverage_policy(policy, evaluator, existing,
                                                         candidates, budget, profile)
                        metrics = evaluator.evaluate(plan)
                        greedy_metrics = original["methods"]["greedy_two_stage"]["metrics"]
                        old_metrics = original["methods"][f"hierarchical_{name}"]["metrics"]
                        rows.append({"region": region,
                                     "added": [{"site_id": choice.site_id,
                                                "channel": list(choice.channels())}
                                               for choice in plan[len(existing):]],
                                     "metrics": metrics,
                                     "greedy_reference": greedy_metrics,
                                     "original_policy_reference": old_metrics,
                                     "gain_over_original_pp": 100 * (
                                         metrics["joint_coverage"] - old_metrics["joint_coverage"]),
                                     "gap_to_greedy_pp": 100 * (
                                         greedy_metrics["joint_coverage"]
                                         - metrics["joint_coverage"])})
                        print(f"K={budget} {mode}/{name} {group}/{region} complete", flush=True)
                    record["regions"][group] = rows
                    record["summary"][group] = _summarize(rows)
                mode_result["policies"][name] = record
                budget_result["modes"][mode] = mode_result
                _save(args.output_dir / f"budget_{budget}" / "comparison.json", budget_result)
            budget_result["modes"][mode] = mode_result
        overall["budgets"][str(budget)] = {
            "summary": {mode: {name: record["summary"] for name, record in value["policies"].items()}
                        for mode, value in budget_result["modes"].items()}}
        _save(args.output_dir / "summary.json", overall)
        print(f"Saved K={budget} under {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
