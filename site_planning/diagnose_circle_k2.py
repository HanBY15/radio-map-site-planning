"""Explain K=2 imitation errors with action ranks and RT cross-completions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.circle_imitation import (_available, _prepare, _site_distribution,
                                            _teacher, ImitationCase)
from site_planning.compare_circle_greedy import circle_greedy_sites
from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.coverage_ppo import CoveragePolicy, build_proxy_profile
from site_planning.diagnose_site_frequency import _best_frequencies


METRICS = ("rss_coverage", "sinr_coverage", "joint_coverage")


def _choices(records: list[dict]) -> list[Choice]:
    return [Choice(row["site_id"], tuple(row["channel"]) if isinstance(
        row["channel"], list) else int(row["channel"])) for row in records]


def _check_metrics(actual: dict, expected: dict, label: str) -> None:
    for metric in METRICS:
        if not np.isclose(actual[metric], expected[metric], atol=1e-6, rtol=0):
            raise ValueError(f"{label}: {metric} changed; check RT settings/cache")


def _load_policy(path: Path, channel_count: int, mode: str, train_regions: list[str],
                 device: torch.device, budget: int = 2) -> CoveragePolicy:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (checkpoint["mode"] != mode or checkpoint["budget"] != budget
            or checkpoint["train_regions"] != train_regions):
        raise ValueError(f"Imitation checkpoint metadata mismatch: {path}")
    policy = CoveragePolicy(channel_count, False).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy


def _state_diagnostic(policy: CoveragePolicy, case, selected: list[int],
                      top_n: int) -> dict:
    available = _available(case, selected)
    if not available.any():
        return {"selected_before": [case.candidates[i] for i in selected],
                "legal_count": 0, "teacher_choice": None, "model_choice": None}
    circle = case.profile.dynamic_features(selected)
    with torch.no_grad():
        dist = _site_distribution(policy, case, selected, available)
        probabilities = dist.probs.detach().cpu().numpy()
        model_logits = dist.logits.detach().cpu().numpy()
    gains = circle[:, 0].detach().cpu().numpy()
    overlaps = circle[:, 1].detach().cpu().numpy()
    legal = available.detach().cpu().numpy()
    indices = np.flatnonzero(legal).tolist()
    circle_rank = sorted(indices, key=lambda i: (-float(gains[i]), i))
    model_rank = sorted(indices, key=lambda i: (-float(model_logits[i]), i))
    teacher = _teacher(case, selected, available)
    model = model_rank[0]

    def entry(index: int) -> dict:
        return {"site_id": case.candidates[index],
                "circle_new_coverage_pp": 100 * float(gains[index]),
                "circle_overlap_pp": 100 * float(overlaps[index]),
                "model_probability": float(probabilities[index]),
                "model_logit": float(model_logits[index])}

    return {"selected_before": [case.candidates[i] for i in selected],
            "legal_count": len(indices),
            "teacher_choice": case.candidates[teacher],
            "model_choice": case.candidates[model],
            "teacher_action_rank_in_model": model_rank.index(teacher) + 1,
            "model_action_rank_in_circle": circle_rank.index(model) + 1,
            "circle_marginal_gap_pp": 100 * float(gains[teacher] - gains[model]),
            "teacher_top": [entry(i) for i in circle_rank[:top_n]],
            "model_top": [entry(i) for i in model_rank[:top_n]]}


def _evaluate_sites(evaluator, existing: list[Choice], sites: list[str]) -> dict:
    plan = _best_frequencies(evaluator, existing, sites)
    return {"sites": sites,
            "added": [{"site_id": choice.site_id, "channel": list(choice.channels())}
                      for choice in plan[len(existing):]],
            "metrics": evaluator.evaluate(plan)}


def _summarize(rows: list[dict]) -> dict:
    names = rows[0]["plans"]
    return {"plan_joint_coverage": {
                name: float(np.mean([row["plans"][name]["metrics"]["joint_coverage"]
                                     for row in rows])) for name in names},
            "initial_circle_marginal_gap_pp": float(np.mean([
                row["states"]["initial"]["circle_marginal_gap_pp"] for row in rows])),
            "teacher_first_model_second_gap_pp": float(np.mean([
                row["gaps_pp"]["teacher_first_model_second"] for row in rows])),
            "model_first_teacher_second_gap_pp": float(np.mean([
                row["gaps_pp"]["model_first_teacher_second"] for row in rows]))}


def _save(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--coverage-dir", type=Path, required=True)
    parser.add_argument("--circle-greedy-result", type=Path, required=True)
    parser.add_argument("--imitation-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--modes", choices=("bc", "dagger"), nargs="+",
                        default=["bc", "dagger"])
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/site_planning/circle_k2_diagnostic.json"))
    args = parser.parse_args()
    if (args.top_n < 1 or args.rt_samples_per_tx < 1
            or len(set(args.modes)) != len(args.modes)):
        parser.error("Invalid top-N, RT sample count, or duplicate modes")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    original = json.loads((args.reference_dir / "budget_2" / "comparison.json")
                          .read_text(encoding="utf-8"))
    coverage = json.loads((args.coverage_dir / "budget_2" / "comparison.json")
                          .read_text(encoding="utf-8"))
    circle = json.loads(args.circle_greedy_result.read_text(encoding="utf-8"))["budgets"]["2"]
    imitation = json.loads((args.imitation_dir / "budget_2" / "comparison.json")
                           .read_text(encoding="utf-8"))
    if (not (original["split"] == coverage["split"] == circle["split"]
             == imitation["split"]) or original["config"] != coverage["config"]
            or original["map_source"] != coverage["map_source"]):
        raise ValueError("K=2 reference split, config, or map source differs")
    if original["map_source"] == "sionna" and args.dataset_code is None:
        parser.error("--dataset-code is required for Sionna RT")
    stride = int(json.loads((args.coverage_dir / "summary.json")
                            .read_text(encoding="utf-8"))["feature_definition"]["stride"])
    radius = coverage["proxy_radius_m_by_type_and_height"]
    manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                        for row in original["regions"][group]]
                for group in ("train", "test")}
    settings = original["config"]
    groups = _load_cases(manifest, args.data_root,
                         EvaluationConfig(**settings["evaluation"]),
                         int(settings["channel_count"]), "manifest",
                         original["map_source"], args.dataset_code, args.rt_config,
                         args.rt_samples_per_tx, proposals)
    policies = {mode: _load_policy(args.imitation_dir / "budget_2" / f"{mode}.pt",
                                   int(settings["channel_count"]), mode,
                                   original["split"]["train"], device)
                for mode in args.modes}
    result = {"budget": 2, "split": original["split"],
              "frequency_method": "fixed-site greedy on all counterfactual plans",
              "rt_samples_per_tx": args.rt_samples_per_tx,
              "proxy_radius_m_by_type_and_height": radius,
              "regions": {}, "summary": {}}
    for group in ("train", "test"):
        group_modes: dict[str, list[dict]] = {mode: [] for mode in args.modes}
        if [case[0] for case in groups[group]] != original["split"][group]:
            raise ValueError("Region order changed")
        for case, old, teacher_row in zip(groups[group], original["regions"][group],
                                          circle["regions"][group]):
            region, evaluator, existing, candidates, heights = case
            if (teacher_row["region"] != region or candidates != old["candidates"]
                    or not np.array_equal(heights, old["receiver_heights_m"])):
                raise ValueError(f"Candidate pool or receiver heights changed: {region}")
            extent = float(json.loads((args.data_root / region / "scene_manifest.json")
                                      .read_text(encoding="utf-8"))["extent_m"])
            profile = build_proxy_profile(evaluator, existing, candidates, device,
                                          extent_m=extent, radii_m=radius,
                                          mode="circle", stride=stride)
            teacher_sites = circle_greedy_sites(evaluator, existing, candidates,
                                                2, profile)
            if teacher_sites != teacher_row["circle_greedy_sites"]:
                raise ValueError(f"Circle teacher changed: {region}")
            _check_metrics(evaluator.evaluate(existing), old["baseline"], region)
            teacher_plan = existing + _choices(teacher_row["methods"][
                "circle_greedy_sites_greedy_frequency"]["added"])
            _check_metrics(evaluator.evaluate(teacher_plan), teacher_row["methods"][
                "circle_greedy_sites_greedy_frequency"]["metrics"], region)
            imitation_case = ImitationCase(evaluator, existing, candidates, 2, profile)
            indices = {site: index for index, site in enumerate(candidates)}
            for mode, policy in policies.items():
                prepared = _prepare(policy, [imitation_case], device)[0]
                initial = _state_diagnostic(policy, prepared, [], args.top_n)
                model_first = initial["model_choice"]
                teacher_first = initial["teacher_choice"]
                after_teacher = _state_diagnostic(policy, prepared,
                                                  [indices[teacher_first]], args.top_n)
                after_model = _state_diagnostic(policy, prepared,
                                                [indices[model_first]], args.top_n)
                if after_teacher["model_choice"] is None or after_model["model_choice"] is None:
                    raise ValueError(f"Not enough legal K=2 sites: {region}")
                teacher_pair = [teacher_first, after_teacher["teacher_choice"]]
                model_pair = [model_first, after_model["model_choice"]]
                saved = next((row for row in imitation["modes"][mode]["regions"][group]
                              if row["region"] == region), None)
                if saved is None or model_pair != saved["selected_sites"]:
                    raise ValueError(f"Saved imitation policy does not replay: {mode}/{region}")
                plans = {
                    "teacher_first_only": _evaluate_sites(evaluator, existing, teacher_pair[:1]),
                    "model_first_only": _evaluate_sites(evaluator, existing, model_pair[:1]),
                    "teacher_both": _evaluate_sites(evaluator, existing, teacher_pair),
                    "model_both": _evaluate_sites(evaluator, existing, model_pair),
                    "teacher_first_model_second": _evaluate_sites(
                        evaluator, existing, [teacher_first, after_teacher["model_choice"]]),
                    "model_first_teacher_second": _evaluate_sites(
                        evaluator, existing, [model_first, after_model["teacher_choice"]]),
                }
                _check_metrics(plans["teacher_both"]["metrics"],
                               teacher_row["methods"][
                                   "circle_greedy_sites_greedy_frequency"]["metrics"],
                               f"{region} teacher")
                _check_metrics(plans["model_both"]["metrics"], saved["metrics"],
                               f"{region} {mode}")
                teacher_score = plans["teacher_both"]["metrics"]["joint_coverage"]
                row = {"region": region, "mode": mode,
                       "states": {"initial": initial,
                                  "after_teacher_first": after_teacher,
                                  "after_model_first": after_model},
                       "plans": plans,
                       "gaps_pp": {
                           "first_site_only": 100 * (
                               plans["teacher_first_only"]["metrics"]["joint_coverage"]
                               - plans["model_first_only"]["metrics"]["joint_coverage"]),
                           "teacher_first_model_second": 100 * (
                               teacher_score - plans["teacher_first_model_second"][
                                   "metrics"]["joint_coverage"]),
                           "model_first_teacher_second": 100 * (
                               teacher_score - plans["model_first_teacher_second"][
                                   "metrics"]["joint_coverage"]),
                           "model_both": 100 * (
                               teacher_score - plans["model_both"]["metrics"][
                                   "joint_coverage"])}}
                group_modes[mode].append(row)
                print(f"K=2 {mode} {group}/{region} diagnosed", flush=True)
        result["regions"][group] = group_modes
        result["summary"][group] = {mode: _summarize(rows)
                                     for mode, rows in group_modes.items()}
        _save(args.output, result)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
