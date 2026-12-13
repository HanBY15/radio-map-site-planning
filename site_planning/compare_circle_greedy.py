"""Compare circle-greedy sites with saved circle PPO/MAPPO on the same RT cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.coverage_ppo import CoveragePolicy, build_proxy_profile
from site_planning.diagnose_site_frequency import _best_frequencies, _policy_frequencies


METRICS = ("rss_coverage", "sinr_coverage", "joint_coverage")


def circle_greedy_sites(evaluator, existing: list[Choice], candidates: list[str],
                        budget: int, profile) -> list[str]:
    """Choose legal sites by current circle-only uncovered RSS area, without RT lookups."""
    selected_indices: list[int] = []
    while len(selected_indices) < min(budget, len(candidates)):
        new_coverage = profile.dynamic_features(selected_indices)[:, 0].cpu().numpy()
        eligible = [index for index, site in enumerate(candidates)
                    if index not in selected_indices and evaluator.valid_plan(
                        existing + [Choice(candidates[i], (0, 1, 2))
                                    for i in selected_indices] +
                        [Choice(site, (0, 1, 2))])]
        if not eligible:
            break
        # Candidates are sorted. Ties keep the first site, as in the existing greedy search.
        chosen = max(eligible, key=lambda index: float(new_coverage[index]))
        selected_indices.append(chosen)
    return [candidates[index] for index in selected_indices]


def _choices(records: list[dict]) -> list[Choice]:
    return [Choice(row["site_id"], tuple(row["channel"]) if isinstance(
        row["channel"], list) else int(row["channel"])) for row in records]


def _check_metrics(actual: dict, expected: dict, label: str) -> None:
    for metric in METRICS:
        if not np.isclose(actual[metric], expected[metric], atol=1e-6, rtol=0):
            raise ValueError(f"{label}: {metric} differs from the saved result. "
                             "Check RT settings, cache, and candidate list.")


def _load_policy(path: Path, channel_count: int, multi_agent: bool,
                 train_regions: list[str], device: torch.device) -> CoveragePolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (checkpoint["channel_count"] != channel_count
            or checkpoint["multi_agent"] != multi_agent
            or checkpoint["mode"] != "circle"
            or checkpoint["train_regions"] != train_regions):
        raise ValueError(f"Circle checkpoint metadata mismatch: {path}")
    policy = CoveragePolicy(channel_count, multi_agent).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy


def _serialize_plan(plan: list[Choice], existing_count: int) -> list[dict]:
    return [{"site_id": choice.site_id, "channel": list(choice.channels())}
            for choice in plan[existing_count:]]


def _summary(rows: list[dict]) -> dict:
    names = rows[0]["methods"]
    return {name: {metric: float(np.mean([row["methods"][name]["metrics"][metric]
                                           for row in rows])) for metric in METRICS}
            for name in names}


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True,
                        help="Existing PPO/MAPPO budget_K comparison directory")
    parser.add_argument("--coverage-dir", type=Path, required=True,
                        help="Circle feature budget_K results and checkpoints")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    parser.add_argument("--policies", choices=("ppo", "mappo"), nargs="+",
                        default=["ppo", "mappo"])
    parser.add_argument("--device", default="cpu", help="Checkpoint inference device")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/site_planning/circle_greedy/comparison.json"))
    args = parser.parse_args()
    if (len(set(args.budgets)) != len(args.budgets)
            or len(set(args.policies)) != len(args.policies)
            or any(budget < 1 for budget in args.budgets)
            or args.rt_samples_per_tx < 1):
        parser.error("Invalid budgets, policies, or RT sample count")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    output = {"reference_dir": str(args.reference_dir),
              "coverage_dir": str(args.coverage_dir),
              "rt_samples_per_tx": args.rt_samples_per_tx,
              "site_score": "circle marginal RSS coverage on valid coarse cells",
              "frequency_variants": ["saved circle policy low head", "greedy refinement on fixed sites"],
              "budgets": {}}
    for budget in args.budgets:
        original = json.loads((args.reference_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        coverage_path = args.coverage_dir / f"budget_{budget}" / "comparison.json"
        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        if (original["budget"] != budget or coverage["budget"] != budget
                or original["split"] != coverage["split"]
                or original["config"] != coverage["config"]
                or original["map_source"] != coverage["map_source"]):
            raise ValueError(f"Saved comparison inputs differ for budget {budget}")
        if original["map_source"] == "sionna" and args.dataset_code is None:
            parser.error("--dataset-code is required for Sionna RT results")
        radius = coverage["proxy_radius_m_by_type_and_height"]
        pooling = (json.loads((args.coverage_dir / "summary.json")
                              .read_text(encoding="utf-8"))["feature_definition"]["stride"])
        manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                            for row in original["regions"][group]]
                    for group in ("train", "test")}
        settings = original["config"]
        groups = _load_cases(manifest, args.data_root,
                             EvaluationConfig(**settings["evaluation"]),
                             int(settings["channel_count"]), "manifest",
                             original["map_source"], args.dataset_code, args.rt_config,
                             args.rt_samples_per_tx, proposals)
        policies = {name: _load_policy(args.coverage_dir / f"budget_{budget}"
                                       / f"circle_{name}.pt", int(settings["channel_count"]),
                                       name == "mappo", original["split"]["train"], device)
                    for name in args.policies}
        budget_result = {"split": original["split"], "proxy_radius_m_by_type_and_height": radius,
                         "regions": {}, "summary": {}}
        for group in ("train", "test"):
            if [case[0] for case in groups[group]] != original["split"][group]:
                raise ValueError(f"Region split mismatch for budget {budget}")
            rows = []
            for case, old in zip(groups[group], original["regions"][group]):
                region, evaluator, existing, candidates, heights = case
                if candidates != old["candidates"] or not np.array_equal(
                        heights, old["receiver_heights_m"]):
                    raise ValueError(f"Candidate pool or receiver heights changed: {region}")
                extent = float(json.loads((args.data_root / region / "scene_manifest.json")
                                          .read_text(encoding="utf-8"))["extent_m"])
                profile = build_proxy_profile(evaluator, existing, candidates, device,
                                              extent_m=extent, radii_m=radius,
                                              mode="circle", stride=pooling)
                circle_sites = circle_greedy_sites(evaluator, existing, candidates,
                                                   budget, profile)
                _check_metrics(evaluator.evaluate(existing), old["baseline"],
                               f"K={budget} {region} baseline")
                greedy_reference = old["methods"]["greedy_two_stage"]["metrics"]
                _check_metrics(evaluator.evaluate(existing + _choices(
                    old["methods"]["greedy_two_stage"]["added"])),
                    greedy_reference, f"K={budget} {region} RT greedy")
                row = {"region": region, "circle_greedy_sites": circle_sites,
                       "rt_greedy_reference": greedy_reference, "methods": {}}
                greedy_frequency_plan = _best_frequencies(evaluator, existing, circle_sites)
                row["methods"]["circle_greedy_sites_greedy_frequency"] = {
                    "added": _serialize_plan(greedy_frequency_plan, len(existing)),
                    "metrics": evaluator.evaluate(greedy_frequency_plan),
                    "gap_to_rt_greedy_pp": 100 * (
                        greedy_reference["joint_coverage"]
                        - evaluator.evaluate(greedy_frequency_plan)["joint_coverage"]),
                }
                for name, policy in policies.items():
                    saved_rows = coverage["modes"]["circle"]["policies"][name]["regions"][group]
                    saved = next((item for item in saved_rows if item["region"] == region), None)
                    if saved is None:
                        raise ValueError(f"Missing circle {name} result: {region}")
                    learned = existing + _choices(saved["added"])
                    _check_metrics(evaluator.evaluate(learned), saved["metrics"],
                                   f"K={budget} {region} circle {name}")
                    learned_sites = [choice.site_id for choice in learned[len(existing):]]
                    replay = _policy_frequencies(policy, evaluator, existing, candidates,
                                                 learned_sites, budget)
                    if [choice.channels() for choice in replay[len(existing):]] != [
                            choice.channels() for choice in learned[len(existing):]]:
                        raise ValueError(f"Saved circle {name} low head did not replay: {region}")
                    variants = {
                        f"circle_{name}_original": learned,
                        f"circle_greedy_sites_{name}_frequency": _policy_frequencies(
                            policy, evaluator, existing, candidates, circle_sites, budget),
                        f"circle_{name}_sites_greedy_frequency": _best_frequencies(
                            evaluator, existing, learned_sites),
                    }
                    for label, plan in variants.items():
                        metrics = evaluator.evaluate(plan)
                        row["methods"][label] = {
                            "added": _serialize_plan(plan, len(existing)),
                            "metrics": metrics,
                            "gap_to_rt_greedy_pp": 100 * (
                                greedy_reference["joint_coverage"]
                                - metrics["joint_coverage"]),
                            "gain_over_circle_policy_pp": 100 * (
                                metrics["joint_coverage"]
                                - saved["metrics"]["joint_coverage"]),
                        }
                rows.append(row)
                print(f"K={budget} {group}/{region}: circle greedy complete", flush=True)
            budget_result["regions"][group] = rows
            budget_result["summary"][group] = _summary(rows)
        output["budgets"][str(budget)] = budget_result
        _save(args.output, output)
        print(f"Saved K={budget} to {args.output}", flush=True)


if __name__ == "__main__":
    main()
