"""Train site replacement policies and compare direct plans against RT baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.compare_circle_greedy import _choices, _check_metrics
from site_planning.compare_circle_imitation import _augment_initial_sites, _save
from site_planning.compare_regions import _load_cases
from site_planning.core import EvaluationConfig
from site_planning.coverage_ppo import build_proxy_profile
from site_planning.circle_imitation import ImitationCase
from site_planning.diagnose_circle_k2 import _evaluate_sites
from site_planning.site_swap_dqn import SwapCase, plan, reference_plan, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--coverage-dir", type=Path, required=True)
    p.add_argument("--circle-greedy-result", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset-code", type=Path)
    p.add_argument("--rt-config", type=Path)
    p.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    p.add_argument("--proposals-file", type=Path)
    p.add_argument("--budgets", nargs="+", type=int, default=list(range(2, 8)))
    p.add_argument("--steps", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--baseline-proposals", type=int, default=16)
    p.add_argument("--random-existing-per-region", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning/site_swap_dqn"))
    args = p.parse_args()
    if (len(set(args.budgets)) != len(args.budgets) or any(k < 1 for k in args.budgets)
            or len(set(args.steps)) != len(args.steps) or any(n < 1 for n in args.steps)
            or args.episodes < 1 or args.baseline_proposals < 1
            or args.random_existing_per_region < 0):
        p.error("Invalid budgets, steps or training settings")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    circle = json.loads(args.circle_greedy_result.read_text(encoding="utf-8"))
    stride = int(json.loads((args.coverage_dir / "summary.json")
                            .read_text(encoding="utf-8"))["feature_definition"]["stride"])
    proposals = json.loads(args.proposals_file.read_text(encoding="utf-8")) if args.proposals_file else None
    summary = {"budgets": {}, "steps": args.steps, "episodes": args.episodes,
               "seed": args.seed, "training_reward": "RT planning_score increment",
               "inference": "model swaps only; RT scores final plan"}
    for budget in args.budgets:
        original = json.loads((args.reference_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        coverage = json.loads((args.coverage_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        known = circle["budgets"][str(budget)]
        if not (original["split"] == coverage["split"] == known["split"]):
            raise ValueError("Region split differs")
        if original["map_source"] == "sionna" and args.dataset_code is None:
            p.error("--dataset-code required for Sionna")
        settings = original["config"]
        manifest = {group: [{"region": r["region"], "existing": r["existing"]}
                            for r in original["regions"][group]] for group in ("train", "test")}
        groups = _load_cases(manifest, args.data_root,
                             EvaluationConfig(**settings["evaluation"]),
                             int(settings["channel_count"]), "manifest",
                             original["map_source"], args.dataset_code,
                             args.rt_config, args.rt_samples_per_tx, proposals)
        radius = coverage["proxy_radius_m_by_type_and_height"]
        extents = {region: float(json.loads((args.data_root / region / "scene_manifest.json")
                                         .read_text(encoding="utf-8"))["extent_m"])
                   for group in ("train", "test") for region, *_ in groups[group]}
        cases = {"train": [], "test": []}
        imitation_train = []
        for group in ("train", "test"):
            for row, saved, reference in zip(groups[group], known["regions"][group],
                                             original["regions"][group]):
                region, evaluator, existing, candidates, heights = row
                if (region != saved["region"] or candidates != reference["candidates"]
                        or not np.array_equal(heights, reference["receiver_heights_m"])):
                    raise ValueError(f"Changed candidate pool/grid: {region}")
                profile = build_proxy_profile(evaluator, existing, candidates,
                                              torch.device("cpu"), extent_m=extents[region],
                                              radii_m=radius, mode="circle", stride=stride)
                initial = saved["circle_greedy_sites"]
                if len(initial) != budget:
                    raise ValueError(f"Incomplete initial K-site plan: {region}")
                _check_metrics(evaluator.evaluate(existing + _choices(saved["methods"][
                    "circle_greedy_sites_greedy_frequency"]["added"])), saved["methods"][
                    "circle_greedy_sites_greedy_frequency"]["metrics"], region)
                cases[group].append(SwapCase(evaluator, existing, candidates, initial, profile))
                if group == "train":
                    imitation_train.append(ImitationCase(evaluator, existing,
                                                         candidates, budget, profile))
        augmented, initial_sites = _augment_initial_sites(
            groups["train"], imitation_train, radius, extents, stride,
            args.random_existing_per_region, torch.device("cpu"))
        training = []
        for item in augmented:
            # Rebuild a circle solution for each alternative initial network.
            from site_planning.compare_circle_greedy import circle_greedy_sites
            selected = circle_greedy_sites(item.evaluator, item.existing,
                                           item.candidates, budget, item.profile)
            if len(selected) == budget:
                training.append(SwapCase(item.evaluator, item.existing,
                                         item.candidates, selected, item.profile))
        result = {"budget": budget, "split": original["split"],
                  "training_case_count": len(training),
                  "training_initial_sites": initial_sites, "steps": {}}
        for maximum in args.steps:
            policy, stats = train(training, maximum, episodes=args.episodes,
                                  seed=args.seed, device=args.device)
            checkpoint = args.output_dir / f"budget_{budget}" / f"steps_{maximum}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": policy.state_dict(), "budget": budget,
                        "steps": maximum, "train_regions": original["split"]["train"]}, checkpoint)
            entry = {"training": stats, "regions": {}, "summary": {}}
            for group in ("train", "test"):
                rows = []
                for case, saved in zip(cases[group], known["regions"][group]):
                    selected, changes = plan(policy, case, maximum, args.device)
                    final = _evaluate_sites(case.evaluator, case.existing, selected)
                    random_sites, random_calls = reference_plan(
                        case, maximum, mode="random",
                        proposal_limit=args.baseline_proposals, seed=args.seed)
                    greedy_sites, greedy_calls = reference_plan(
                        case, maximum, mode="greedy",
                        proposal_limit=args.baseline_proposals, seed=args.seed)
                    random_metrics = _evaluate_sites(case.evaluator, case.existing,
                                                     random_sites)["metrics"]
                    greedy_metrics = _evaluate_sites(case.evaluator, case.existing,
                                                     greedy_sites)["metrics"]
                    baseline = saved["methods"]["circle_greedy_sites_greedy_frequency"]["metrics"]
                    rows.append({"region": saved["region"], "initial": case.initial,
                                 "selected": selected, "changes": changes,
                                 "metrics": final["metrics"], "initial_metrics": baseline,
                                 "random": {"sites": random_sites, "metrics": random_metrics,
                                            "rt_plan_evaluations": random_calls},
                                 "greedy": {"sites": greedy_sites, "metrics": greedy_metrics,
                                            "rt_plan_evaluations": greedy_calls},
                                 "gain_pp": 100*(final["metrics"]["joint_coverage"]
                                                  - baseline["joint_coverage"])})
                    print(f"K={budget} steps={maximum} {group}/{saved['region']}: "
                          f"{100*final['metrics']['joint_coverage']:.2f}%", flush=True)
                entry["regions"][group] = rows
                entry["summary"][group] = {
                    "mean_initial_sinr": float(np.mean([r["initial_metrics"]["sinr_coverage"] for r in rows])),
                    "mean_final_sinr": float(np.mean([r["metrics"]["sinr_coverage"] for r in rows])),
                    "mean_gain_pp": float(np.mean([r["gain_pp"] for r in rows])),
                    "regression_rate": float(np.mean([r["gain_pp"] < -1e-6 for r in rows])),
                    "mean_changes": float(np.mean([len(r["changes"]) for r in rows])),
                    "random_sinr": float(np.mean([r["random"]["metrics"]["sinr_coverage"] for r in rows])),
                    "greedy_sinr": float(np.mean([r["greedy"]["metrics"]["sinr_coverage"] for r in rows])),
                    "greedy_rt_plan_evaluations": sum(r["greedy"]["rt_plan_evaluations"] for r in rows)}
            result["steps"][str(maximum)] = entry
            _save(args.output_dir / f"budget_{budget}" / "comparison.json", result)
        summary["budgets"][str(budget)] = {key: value["summary"] for key, value in result["steps"].items()}
        _save(args.output_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
