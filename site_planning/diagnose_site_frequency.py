"""Cross saved site choices and frequency policies without retraining either policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig, sector_combinations
from site_planning.ppo import HierarchicalPolicy, candidate_features


POLICIES = ("hierarchical_ppo", "hierarchical_mappo")
METRICS = ("rss_coverage", "sinr_coverage", "joint_coverage")


def _choices(records: list[dict]) -> list[Choice]:
    return [Choice(record["site_id"], tuple(record["channel"]) if isinstance(
        record["channel"], list) else int(record["channel"])) for record in records]


def _best_frequencies(evaluator, existing: list[Choice], sites: list[str]) -> list[Choice]:
    """Fix site order; choose each site's best channel and make one refinement pass."""
    plan = list(existing)
    combinations = sector_combinations(evaluator.channel_count)
    for site in sites:
        plan.append(max((Choice(site, channel) for channel in combinations),
                        key=lambda choice: evaluator.planning_score(plan + [choice])))
    for index in range(len(existing), len(plan)):
        plan[index] = max((Choice(plan[index].site_id, channel) for channel in combinations),
                          key=lambda choice: evaluator.planning_score(
                              plan[:index] + [choice] + plan[index + 1:]))
    return plan


def _policy_frequencies(policy: HierarchicalPolicy, evaluator, existing: list[Choice],
                        candidates: list[str], sites: list[str], budget: int) -> list[Choice]:
    """Run only the saved policy's low head on a fixed ordered site sequence."""
    device = next(policy.parameters()).device
    features = candidate_features(evaluator, candidates, existing).to(device)
    context = policy.context(features, existing, budget,
                             float(evaluator.evaluate(existing)["joint_coverage"]))
    indices = {site: index for index, site in enumerate(candidates)}
    selected_channels: list[int] = []
    with torch.no_grad():
        for site in sites:
            distribution = policy.low_distribution(features[indices[site]], context,
                                                   selected_channels)
            selected_channels.append(int(distribution.logits.argmax()))
    return list(existing) + [Choice(site, policy.combinations[action])
                             for site, action in zip(sites, selected_channels)]


def _check_metrics(actual: dict, expected: dict, label: str) -> None:
    for metric in METRICS:
        if not np.isclose(actual[metric], expected[metric], atol=1e-6, rtol=0):
            raise ValueError(f"{label}: {metric} differs from the saved comparison "
                             f"({actual[metric]} versus {expected[metric]}). Check RT settings/cache.")


def _load_policy(path: Path, channel_count: int, multi_agent: bool,
                 training_regions: list[str], settings: dict, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (checkpoint["channel_count"] != channel_count
            or checkpoint["multi_agent"] != multi_agent
            or checkpoint["train_regions"] != training_regions
            or checkpoint["config"] != settings):
        raise ValueError(f"Checkpoint metadata does not match comparison: {path}")
    policy = HierarchicalPolicy(channel_count, multi_agent).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy


def _summarize(rows: list[dict]) -> dict:
    keys = next(iter(rows))["methods"]
    return {key: {metric: float(np.mean([row["methods"][key]["metrics"][metric]
                                          for row in rows])) for metric in METRICS}
            for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Directory containing budget_K/comparison.json and policy checkpoints")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path,
                        help="Required when the saved comparisons use Sionna RT")
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--device", default="cpu", help="Policy inference device, e.g. cuda:0")
    parser.add_argument("--budgets", type=int, nargs="+")
    parser.add_argument("--output", type=Path,
                        help="Default: RESULTS_DIR/site_frequency_diagnostic.json")
    args = parser.parse_args()
    if args.rt_samples_per_tx < 1:
        parser.error("--rt-samples-per-tx must be positive")
    output = args.output or args.results_dir / "site_frequency_diagnostic.json"
    paths = ([(budget, args.results_dir / f"budget_{budget}" / "comparison.json")
              for budget in args.budgets] if args.budgets else
             sorted(((int(path.parent.name.removeprefix("budget_")), path)
                     for path in args.results_dir.glob("budget_*/comparison.json")
                     if path.parent.name.removeprefix("budget_").isdigit())))
    if not paths or any(not path.is_file() for _, path in paths):
        parser.error("No comparison.json found for the requested budgets")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    result = {"source_results_dir": str(args.results_dir),
              "data_root": str(args.data_root), "rt_samples_per_tx": args.rt_samples_per_tx,
              "budgets": {}, "summary": {}}
    for budget, comparison_path in paths:
        saved = json.loads(comparison_path.read_text(encoding="utf-8"))
        if saved["budget"] != budget:
            raise ValueError(f"Budget mismatch in {comparison_path}")
        source = saved["map_source"]
        if source == "sionna" and args.dataset_code is None:
            parser.error("--dataset-code is required for saved Sionna comparisons")
        settings = saved["config"]
        manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                            for row in saved["regions"][group]] for group in ("train", "test")}
        cases = _load_cases(manifest, args.data_root,
                            EvaluationConfig(**settings["evaluation"]),
                            int(settings["channel_count"]), "manifest", source,
                            args.dataset_code, args.rt_config, args.rt_samples_per_tx,
                            proposals)
        policies = {name: _load_policy(comparison_path.parent / f"{name}.pt",
                                       int(settings["channel_count"]), name.endswith("mappo"),
                                       saved["split"]["train"], settings, device)
                    for name in POLICIES}
        budget_rows = {"train": [], "test": []}
        for group in ("train", "test"):
            if [case[0] for case in cases[group]] != saved["split"][group]:
                raise ValueError(f"Region split mismatch for budget {budget}")
            for (region, evaluator, existing, candidates, heights), reference in zip(
                    cases[group], saved["regions"][group]):
                if candidates != reference["candidates"]:
                    raise ValueError(f"Candidate pool changed in {region}")
                if not np.array_equal(heights, reference["receiver_heights_m"]):
                    raise ValueError(f"Receiver heights changed in {region}")
                _check_metrics(evaluator.evaluate(existing), reference["baseline"],
                               f"budget {budget} {region} baseline")
                greedy_records = reference["methods"]["greedy_two_stage"]["added"]
                greedy_sites = [record["site_id"] for record in greedy_records]
                greedy = existing + _choices(greedy_records)
                _check_metrics(evaluator.evaluate(greedy),
                               reference["methods"]["greedy_two_stage"]["metrics"],
                               f"budget {budget} {region} greedy")
                row = {"region": region, "baseline": reference["baseline"], "methods": {
                    "greedy_original": {"added": greedy_records,
                                        "metrics": evaluator.evaluate(greedy)}}}
                for name, policy in policies.items():
                    learned_records = reference["methods"][name]["added"]
                    learned_sites = [record["site_id"] for record in learned_records]
                    learned = existing + _choices(learned_records)
                    _check_metrics(evaluator.evaluate(learned),
                                   reference["methods"][name]["metrics"],
                                   f"budget {budget} {region} {name}")
                    replayed = _policy_frequencies(policy, evaluator, existing, candidates,
                                                   learned_sites, budget)
                    if [choice.channels() for choice in replayed[len(existing):]] != [
                            choice.channels() for choice in learned[len(existing):]]:
                        raise ValueError(f"Saved policy does not replay its original frequencies "
                                         f"for budget {budget} {region} {name}")
                    variants = {
                        f"{name}_original": learned,
                        f"{name}_greedy_sites_policy_channels": _policy_frequencies(
                            policy, evaluator, existing, candidates, greedy_sites, budget),
                        f"{name}_policy_sites_greedy_channels": _best_frequencies(
                            evaluator, existing, learned_sites),
                    }
                    for label, plan in variants.items():
                        row["methods"][label] = {
                            "added": [{"site_id": choice.site_id,
                                       "channel": list(choice.channels())}
                                      for choice in plan[len(existing):]],
                            "metrics": evaluator.evaluate(plan),
                            "gain_over_original_pp": 100 * (
                                evaluator.evaluate(plan)["joint_coverage"]
                                - evaluator.evaluate(learned)["joint_coverage"]),
                            "gap_to_greedy_pp": 100 * (
                                evaluator.evaluate(greedy)["joint_coverage"]
                                - evaluator.evaluate(plan)["joint_coverage"]),
                        }
                budget_rows[group].append(row)
                print(f"K={budget} {group}/{region}: diagnostic complete", flush=True)
        result["budgets"][str(budget)] = {"regions": budget_rows,
                                           "summary": {group: _summarize(budget_rows[group])
                                                       for group in ("train", "test")}}
        result["summary"][str(budget)] = result["budgets"][str(budget)]["summary"]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        print(f"Saved K={budget} to {output}", flush=True)


if __name__ == "__main__":
    main()
