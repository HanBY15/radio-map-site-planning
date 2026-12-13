"""Train and evaluate a circle-prior residual site policy against fixed baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.circle_residual import (ResidualCase, plan_sites,
                                           train_residual_policy)
from site_planning.compare_circle_greedy import circle_greedy_sites
from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.coverage_ppo import build_proxy_profile
from site_planning.diagnose_site_frequency import _best_frequencies


METRICS = ("rss_coverage", "sinr_coverage", "joint_coverage")


def _choices(records: list[dict]) -> list[Choice]:
    return [Choice(row["site_id"], tuple(row["channel"]) if isinstance(
        row["channel"], list) else int(row["channel"])) for row in records]


def _check_metrics(actual: dict, expected: dict, label: str) -> None:
    for metric in METRICS:
        if not np.isclose(actual[metric], expected[metric], atol=1e-6, rtol=0):
            raise ValueError(f"{label}: {metric} differs from saved result; check RT cache/config")


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _summary(rows: list[dict]) -> dict:
    return {metric: float(np.mean([row["metrics"][metric] for row in rows]))
            for metric in METRICS} | {
                "initial_policy_reference": {
                    metric: float(np.mean([row["initial_policy_metrics"][metric]
                                           for row in rows])) for metric in METRICS},
                "mean_gain_over_initial_pp": float(np.mean([
                    100 * (row["metrics"]["joint_coverage"]
                           - row["initial_policy_metrics"]["joint_coverage"])
                    for row in rows])),
                "mean_gap_to_circle_greedy_pp": float(np.mean([
                    row["gap_to_circle_greedy_pp"] for row in rows])),
                "mean_site_set_overlap": float(np.mean([
                    row["site_set_overlap"] for row in rows]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--coverage-dir", type=Path, required=True)
    parser.add_argument("--circle-greedy-result", type=Path, required=True)
    parser.add_argument("--initial-policy", choices=("circle", "dagger"), default="circle")
    parser.add_argument("--imitation-dir", type=Path,
                        help="Required when --initial-policy dagger")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    parser.add_argument("--prior-weight", type=float, default=2.0)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--top-m", type=int, default=8,
                        help="0 removes the top-M gate; positive values keep that many sites")
    parser.add_argument("--updates", type=int, default=100,
                        help="0 validates the untrained circle prior")
    parser.add_argument("--episodes-per-update", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--reward-frequency", choices=("greedy", "fixed"),
                        default="greedy")
    parser.add_argument("--entropy-weight", type=float, default=0.005)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/site_planning/circle_residual"))
    args = parser.parse_args()
    if (len(set(args.budgets)) != len(args.budgets) or any(k < 1 for k in args.budgets)
            or args.rt_samples_per_tx < 1 or args.top_m < 0
            or args.prior_weight < 0 or args.residual_scale < 0):
        parser.error("Invalid budget, RT count, top-M, or circle-prior weights")
    if args.initial_policy == "dagger" and (args.imitation_dir is None
            or args.prior_weight != 0 or args.residual_scale != 1 or args.top_m != 0):
        parser.error("DAgger initialization requires --imitation-dir, --prior-weight 0, "
                     "--residual-scale 1, and --top-m 0 for exact replay")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    circle_result = json.loads(args.circle_greedy_result.read_text(encoding="utf-8"))
    feature_info = json.loads((args.coverage_dir / "summary.json")
                              .read_text(encoding="utf-8"))["feature_definition"]
    stride = int(feature_info["stride"])
    config = {"initial_policy": args.initial_policy,
              "prior_weight": args.prior_weight, "residual_scale": args.residual_scale,
              "top_m": args.top_m, "updates": args.updates,
              "episodes_per_update": args.episodes_per_update,
              "ppo_epochs": args.ppo_epochs, "reward_frequency": args.reward_frequency,
              "entropy_weight": args.entropy_weight, "gae_lambda": args.gae_lambda,
              "seed": args.seed, "rt_samples_per_tx": args.rt_samples_per_tx,
              "evaluation_frequency": "fixed-site greedy"}
    overall = {"config": config, "reference_dir": str(args.reference_dir),
               "coverage_dir": str(args.coverage_dir),
               "circle_greedy_result": str(args.circle_greedy_result),
               "budgets": {}}
    for budget in args.budgets:
        original = json.loads((args.reference_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        coverage = json.loads((args.coverage_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        teacher = circle_result["budgets"][str(budget)]
        if (original["budget"] != budget or coverage["budget"] != budget
                or not (original["split"] == coverage["split"] == teacher["split"])
                or original["config"] != coverage["config"]
                or original["map_source"] != coverage["map_source"]):
            raise ValueError(f"Reference experiment differs for budget {budget}")
        if original["map_source"] == "sionna" and args.dataset_code is None:
            parser.error("--dataset-code is required for Sionna RT results")
        settings = original["config"]
        radius = coverage["proxy_radius_m_by_type_and_height"]
        initial_site_head = None
        dagger_reference = None
        if args.initial_policy == "dagger":
            checkpoint = torch.load(args.imitation_dir / f"budget_{budget}" / "dagger.pt",
                                    map_location=device, weights_only=True)
            imitation_result = json.loads((args.imitation_dir / f"budget_{budget}"
                                           / "comparison.json").read_text(encoding="utf-8"))
            if (checkpoint["mode"] != "dagger" or checkpoint["budget"] != budget
                    or checkpoint["train_regions"] != original["split"]["train"]
                    or checkpoint["radius"] != radius
                    or imitation_result["split"] != original["split"]):
                raise ValueError(f"DAgger checkpoint or split mismatch for K={budget}")
            initial_site_head = {key.removeprefix("site_head."): value
                                 for key, value in checkpoint["state_dict"].items()
                                 if key.startswith("site_head.")}
            dagger_reference = imitation_result["modes"]["dagger"]["regions"]
        manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                            for row in original["regions"][group]]
                    for group in ("train", "test")}
        groups = _load_cases(manifest, args.data_root,
                             EvaluationConfig(**settings["evaluation"]),
                             int(settings["channel_count"]), "manifest",
                             original["map_source"], args.dataset_code, args.rt_config,
                             args.rt_samples_per_tx, proposals)
        cases: dict[str, list[ResidualCase]] = {"train": [], "test": []}
        for group in ("train", "test"):
            if [case[0] for case in groups[group]] != original["split"][group]:
                raise ValueError(f"Region split changed for K={budget}")
            for case, old, known in zip(groups[group], original["regions"][group],
                                        teacher["regions"][group]):
                region, evaluator, existing, candidates, heights = case
                if (known["region"] != region or candidates != old["candidates"]
                        or not np.array_equal(heights, old["receiver_heights_m"])):
                    raise ValueError(f"Candidate pool or receiver heights changed: {region}")
                extent = float(json.loads((args.data_root / region / "scene_manifest.json")
                                          .read_text(encoding="utf-8"))["extent_m"])
                profile = build_proxy_profile(evaluator, existing, candidates, device,
                                              extent_m=extent, radii_m=radius,
                                              mode="circle", stride=stride)
                if circle_greedy_sites(evaluator, existing, candidates, budget,
                                       profile) != known["circle_greedy_sites"]:
                    raise ValueError(f"Circle greedy sites changed: {region}")
                _check_metrics(evaluator.evaluate(existing), old["baseline"],
                               f"K={budget} {region} baseline")
                teacher_plan = existing + _choices(known["methods"][
                    "circle_greedy_sites_greedy_frequency"]["added"])
                _check_metrics(evaluator.evaluate(teacher_plan), known["methods"][
                    "circle_greedy_sites_greedy_frequency"]["metrics"],
                    f"K={budget} {region} teacher")
                cases[group].append(ResidualCase(evaluator, existing, candidates,
                                                 budget, profile))
        initial, _ = train_residual_policy(cases["train"],
                                           prior_weight=args.prior_weight,
                                           residual_scale=args.residual_scale,
                                           top_m=args.top_m, updates=0,
                                           initial_site_head=initial_site_head,
                                           episodes_per_update=args.episodes_per_update,
                                           ppo_epochs=args.ppo_epochs,
                                           reward_frequency=args.reward_frequency,
                                           entropy_weight=args.entropy_weight,
                                           gae_lambda=args.gae_lambda,
                                           seed=args.seed, device=args.device)
        for group in ("train", "test"):
            for case, known in zip(cases[group], teacher["regions"][group]):
                target = (known["circle_greedy_sites"] if dagger_reference is None else
                          next(row["selected_sites"] for row in dagger_reference[group]
                               if row["region"] == known["region"]))
                if plan_sites(initial, case) != target:
                    raise ValueError(f"Initial {args.initial_policy} policy failed replay: "
                                     f"{known['region']}")
        policy, history = (initial, []) if args.updates == 0 else train_residual_policy(
            cases["train"], prior_weight=args.prior_weight,
            residual_scale=args.residual_scale, top_m=args.top_m,
            initial_site_head=initial_site_head,
            updates=args.updates, episodes_per_update=args.episodes_per_update,
            ppo_epochs=args.ppo_epochs, reward_frequency=args.reward_frequency,
            entropy_weight=args.entropy_weight, gae_lambda=args.gae_lambda,
            seed=args.seed, device=args.device)
        policy.eval()
        checkpoint = args.output_dir / f"budget_{budget}" / "residual.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": policy.state_dict(), "budget": budget,
                    "train_regions": original["split"]["train"], "config": config,
                    "radius": radius}, checkpoint)
        budget_result = {"budget": budget, "split": original["split"],
                         "proxy_radius_m_by_type_and_height": radius,
                         "initial_policy": args.initial_policy,
                         "initial_policy_replay_verified": True,
                         "zero_residual_replays_teacher": args.initial_policy == "circle",
                         "training_history": history, "regions": {}, "summary": {}}
        for group in ("train", "test"):
            rows = []
            for case, known in zip(cases[group], teacher["regions"][group]):
                selected = plan_sites(policy, case)
                plan = _best_frequencies(case.evaluator, case.existing, selected)
                metrics = case.evaluator.evaluate(plan)
                teacher_sites = known["circle_greedy_sites"]
                teacher_metrics = known["methods"][
                    "circle_greedy_sites_greedy_frequency"]["metrics"]
                initial_gains = case.profile.dynamic_features([])[:, 0].detach().cpu().numpy()
                indices = {site: index for index, site in enumerate(case.candidates)}
                rows.append({"region": known["region"], "selected_sites": selected,
                             "added": [{"site_id": choice.site_id,
                                        "channel": list(choice.channels())}
                                       for choice in plan[len(case.existing):]],
                             "metrics": metrics,
                             "teacher_metrics": teacher_metrics,
                             "initial_policy_metrics": (
                                 next(row["metrics"] for row in dagger_reference[group]
                                      if row["region"] == known["region"])
                                 if dagger_reference is not None else teacher_metrics),
                             "rt_greedy_reference": known["rt_greedy_reference"],
                             "site_set_overlap": len(set(selected) & set(teacher_sites))
                                                 / max(1, len(teacher_sites)),
                             "exact_site_order_match": selected == teacher_sites,
                             "first_site_circle_gain_pp": (100 * float(initial_gains[
                                 indices[selected[0]]]) if selected else None),
                             "teacher_first_circle_gain_pp": (100 * float(initial_gains[
                                 indices[teacher_sites[0]]]) if teacher_sites else None),
                             "gap_to_circle_greedy_pp": 100 * (
                                 teacher_metrics["joint_coverage"]
                                 - metrics["joint_coverage"])})
                print(f"K={budget} residual {group}/{known['region']} complete", flush=True)
            budget_result["regions"][group] = rows
            budget_result["summary"][group] = _summary(rows)
        _save(args.output_dir / f"budget_{budget}" / "comparison.json", budget_result)
        overall["budgets"][str(budget)] = {
            "initial_policy_replay_verified": True,
            "summary": budget_result["summary"]}
        _save(args.output_dir / "summary.json", overall)
        print(f"Saved K={budget} under {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
