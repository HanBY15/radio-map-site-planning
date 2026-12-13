"""Train high-level policies to imitate circle greedy, then compare RT coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.circle_imitation import ImitationCase, imitate_sites, train_imitator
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
            raise ValueError(f"{label}: {metric} differs from saved results. "
                             "Check the RT configuration, cache, and sample count.")


def _summarize(rows: list[dict]) -> dict:
    return {metric: float(np.mean([row["metrics"][metric] for row in rows]))
            for metric in METRICS} | {
                "mean_teacher_action_agreement": float(np.mean([
                    row["teacher_action_agreement"] for row in rows
                    if row["teacher_action_agreement"] is not None])),
                "mean_site_set_overlap": float(np.mean([
                    row["site_set_overlap"] for row in rows]))}


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _diverse_initial_sites(evaluator, original_site: str,
                           candidates: list[str], count: int) -> list[str]:
    """Choose spatially spread road/roof sites in training regions."""
    chosen = [original_site]
    available = set(candidates)
    result = []
    for step in range(min(count, len(available))):
        preferred_type = ("roadside", "rooftop")[step % 2]
        pool = sorted(site for site in available
                      if evaluator.site_info[site]["type"] == preferred_type)
        if not pool:
            pool = sorted(available)
        site = max(pool, key=lambda candidate: min(
            np.hypot(evaluator.site_info[candidate]["x_m"]
                     - evaluator.site_info[anchor]["x_m"],
                     evaluator.site_info[candidate]["y_m"]
                     - evaluator.site_info[anchor]["y_m"])
            for anchor in chosen))
        result.append(site)
        chosen.append(site)
        available.remove(site)
    return result


def _augment_initial_sites(train_rows: list[tuple],
                           original_cases: list[ImitationCase],
                           radius: dict[str, list[float]], extents: dict[str, float],
                           stride: int, count: int, device: torch.device
                           ) -> tuple[list[ImitationCase], dict[str, list[str]]]:
    if count == 0:
        return original_cases, {row[0]: [] for row in train_rows}
    expanded = []
    chosen_by_region = {}
    for row, original in zip(train_rows, original_cases):
        region, evaluator, existing, candidates, _ = row
        if len(existing) != 1:
            raise ValueError("Random initial-site experiment requires one original site")
        sites = _diverse_initial_sites(evaluator, existing[0].site_id, candidates, count)
        chosen_by_region[region] = sites
        # Give the original initial network half the training-case weight.
        expanded.extend([original] * len(sites))
        for site in sites:
            synthetic_existing = [Choice(site, existing[0].channels())]
            synthetic_candidates = sorted((set(candidates) | {existing[0].site_id})
                                          - {site})
            profile = build_proxy_profile(
                evaluator, synthetic_existing, synthetic_candidates, device,
                extent_m=extents[region], radii_m=radius, mode="circle", stride=stride)
            expanded.append(ImitationCase(evaluator, synthetic_existing,
                                          synthetic_candidates, original.budget, profile))
    return expanded, chosen_by_region


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--coverage-dir", type=Path, required=True)
    parser.add_argument("--circle-greedy-result", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    parser.add_argument("--modes", choices=("bc", "dagger"), nargs="+",
                        default=["bc", "dagger"])
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--candidate-dropout", type=float, default=0.2)
    parser.add_argument("--random-existing-per-region", type=int, default=0,
                        help="Additional spatially spread single-site initial networks per train region")
    parser.add_argument("--learner-rollout-final", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/site_planning/circle_imitation"))
    args = parser.parse_args()
    if (len(set(args.budgets)) != len(args.budgets)
            or len(set(args.modes)) != len(args.modes)
            or any(budget < 1 for budget in args.budgets)
            or args.rt_samples_per_tx < 1
            or args.random_existing_per_region < 0):
        parser.error("Invalid budgets, modes, or RT samples per TX")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    circle_greedy = json.loads(args.circle_greedy_result.read_text(encoding="utf-8"))
    feature_info = json.loads((args.coverage_dir / "summary.json")
                              .read_text(encoding="utf-8"))["feature_definition"]
    stride = int(feature_info["stride"])
    result = {"reference_dir": str(args.reference_dir),
              "coverage_dir": str(args.coverage_dir),
              "circle_greedy_result": str(args.circle_greedy_result),
              "rt_samples_per_tx": args.rt_samples_per_tx,
              "training": {"updates": args.updates,
                           "episodes_per_update": args.episodes_per_update,
                           "candidate_dropout": args.candidate_dropout,
                           "random_existing_per_region": args.random_existing_per_region,
                           "learner_rollout_final": args.learner_rollout_final,
                           "seed": args.seed},
              "frequency_method": "same fixed-site greedy frequency refinement for all site policies",
              "budgets": {}}
    for budget in args.budgets:
        original = json.loads((args.reference_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        coverage = json.loads((args.coverage_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        teacher = circle_greedy["budgets"][str(budget)]
        if (original["budget"] != budget or coverage["budget"] != budget
                or not (original["split"] == coverage["split"] == teacher["split"])
                or original["config"] != coverage["config"]
                or original["map_source"] != coverage["map_source"]):
            raise ValueError(f"Reference split/config differs for budget {budget}")
        if original["map_source"] == "sionna" and args.dataset_code is None:
            parser.error("--dataset-code is required for Sionna comparisons")
        manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                            for row in original["regions"][group]]
                    for group in ("train", "test")}
        settings = original["config"]
        groups = _load_cases(manifest, args.data_root,
                             EvaluationConfig(**settings["evaluation"]),
                             int(settings["channel_count"]), "manifest",
                             original["map_source"], args.dataset_code, args.rt_config,
                             args.rt_samples_per_tx, proposals)
        radius = coverage["proxy_radius_m_by_type_and_height"]
        extents = {region: float(json.loads((args.data_root / region / "scene_manifest.json")
                                         .read_text(encoding="utf-8"))["extent_m"])
                   for group in ("train", "test")
                   for region, _, _, _, _ in groups[group]}
        cases: dict[str, list[ImitationCase]] = {"train": [], "test": []}
        for group in ("train", "test"):
            if [case[0] for case in groups[group]] != original["split"][group]:
                raise ValueError(f"Region split differs for budget {budget}")
            for case, old, known in zip(groups[group], original["regions"][group],
                                        teacher["regions"][group]):
                region, evaluator, existing, candidates, heights = case
                if (known["region"] != region or candidates != old["candidates"]
                        or not np.array_equal(heights, old["receiver_heights_m"])):
                    raise ValueError(f"Candidate pool or receiver heights changed: {region}")
                profile = build_proxy_profile(evaluator, existing, candidates, device,
                                              extent_m=extents[region], radii_m=radius,
                                              mode="circle", stride=stride)
                selected = circle_greedy_sites(evaluator, existing, candidates,
                                               budget, profile)
                if selected != known["circle_greedy_sites"]:
                    raise ValueError(f"Circle greedy teacher sites changed: {region}")
                _check_metrics(evaluator.evaluate(existing), old["baseline"],
                               f"K={budget} {region} baseline")
                teacher_plan = existing + _choices(known["methods"][
                    "circle_greedy_sites_greedy_frequency"]["added"])
                _check_metrics(evaluator.evaluate(teacher_plan), known["methods"][
                    "circle_greedy_sites_greedy_frequency"]["metrics"],
                    f"K={budget} {region} teacher")
                cases[group].append(ImitationCase(evaluator, existing, candidates,
                                                  budget, profile))
        training_cases, initial_sites = _augment_initial_sites(
            groups["train"], cases["train"], radius, extents, stride,
            args.random_existing_per_region, device)
        budget_result = {"budget": budget, "split": original["split"],
                         "proxy_radius_m_by_type_and_height": radius,
                         "training_initial_sites": initial_sites,
                         "training_case_count": len(training_cases),
                         "modes": {}, "teacher_reference": {
                             group: teacher["summary"][group][
                                 "circle_greedy_sites_greedy_frequency"]
                             for group in ("train", "test")}}
        for mode in args.modes:
            policy, history = train_imitator(
                training_cases, mode=mode, updates=args.updates,
                episodes_per_update=args.episodes_per_update,
                candidate_dropout=args.candidate_dropout,
                learner_rollout_final=args.learner_rollout_final,
                seed=args.seed, device=args.device)
            policy.eval()
            checkpoint = args.output_dir / f"budget_{budget}" / f"{mode}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": policy.state_dict(), "mode": mode,
                        "budget": budget, "train_regions": original["split"]["train"],
                        "training": result["training"], "radius": radius}, checkpoint)
            mode_result = {"training_last_10": {
                "loss": float(np.mean([item["loss"] for item in history[-10:]])),
                "teacher_action_accuracy": float(np.mean([
                    item["teacher_action_accuracy"] for item in history[-10:]]))},
                "total_action_labels": int(sum(item["examples"] for item in history)),
                "history": history, "regions": {}, "summary": {}}
            for group in ("train", "test"):
                rows = []
                for case, known in zip(cases[group], teacher["regions"][group]):
                    selected = imitate_sites(policy, case)
                    plan = _best_frequencies(case.evaluator, case.existing,
                                             selected["sites"])
                    metrics = case.evaluator.evaluate(plan)
                    expert_sites = known["circle_greedy_sites"]
                    teacher_metrics = known["methods"][
                        "circle_greedy_sites_greedy_frequency"]["metrics"]
                    rows.append({"region": known["region"],
                                 "selected_sites": selected["sites"],
                                 "added": [{"site_id": choice.site_id,
                                            "channel": list(choice.channels())}
                                           for choice in plan[len(case.existing):]],
                                 "selected_count": selected["selected_count"],
                                 "teacher_action_agreement": selected[
                                     "teacher_action_agreement"],
                                 "site_set_overlap": len(set(selected["sites"])
                                                         & set(expert_sites))
                                                     / max(1, len(expert_sites)),
                                 "exact_site_order_match": selected["sites"] == expert_sites,
                                 "metrics": metrics,
                                 "teacher_metrics": teacher_metrics,
                                 "gap_to_circle_greedy_pp": 100 * (
                                     teacher_metrics["joint_coverage"]
                                     - metrics["joint_coverage"]),
                                 "rt_greedy_reference": known["rt_greedy_reference"]})
                    print(f"K={budget} {mode} {group}/{known['region']} complete", flush=True)
                mode_result["regions"][group] = rows
                mode_result["summary"][group] = _summarize(rows)
            budget_result["modes"][mode] = mode_result
            result["budgets"][str(budget)] = budget_result
            _save(args.output_dir / f"budget_{budget}" / "comparison.json", budget_result)
            _save(args.output_dir / "summary.json", {
                "training": result["training"],
                "frequency_method": result["frequency_method"],
                "budgets": {key: {"teacher_reference": value["teacher_reference"],
                                  "training_case_count": value["training_case_count"],
                                  "training_initial_sites": value["training_initial_sites"],
                                  "total_action_labels": {
                                      name: item["total_action_labels"]
                                      for name, item in value["modes"].items()},
                                  "summary": {name: item["summary"]
                                              for name, item in value["modes"].items()}}
                            for key, value in result["budgets"].items()}})
        print(f"Saved K={budget} under {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
