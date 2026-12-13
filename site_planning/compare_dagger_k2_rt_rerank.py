"""Re-rank the DAgger policy's top second-site proposals with full RT plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.circle_imitation import ImitationCase, _prepare
from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.coverage_ppo import build_proxy_profile
from site_planning.diagnose_circle_k2 import (_check_metrics, _evaluate_sites,
                                               _load_policy, _save, _state_diagnostic)


METRICS = ("sinr_coverage", "rss_coverage", "joint_coverage")


def _rerank(evaluator, existing, first: str, proposals: list[dict]) -> dict:
    """Use the same fixed-site frequency search for every complete plan."""
    evaluated = []
    for rank, proposal in enumerate(proposals, 1):
        plan = _evaluate_sites(evaluator, existing, [first, proposal["site_id"]])
        score = evaluator.planning_score(existing + [
            Choice(item["site_id"], tuple(item["channel"])) for item in plan["added"]])
        evaluated.append({"model_rank": rank,
                          "model_probability": proposal["model_probability"],
                          "circle_new_coverage_pp": proposal["circle_new_coverage_pp"],
                          "planning_score": score, **plan})
    # Stable tie: retain the policy's higher-ranked candidate.
    winner = max(evaluated, key=lambda row: (row["planning_score"], -row["model_rank"]))
    return {"proposals": evaluated, "selected": winner,
            "full_plan_rt_evaluations": len(evaluated),
            "additional_full_plan_evaluations": len(evaluated) - 1}


def _summary(rows: list[dict]) -> dict:
    return {"regions": len(rows),
            "model": {metric: float(np.mean([row["model_metrics"][metric] for row in rows]))
                      for metric in METRICS},
            "reranked": {metric: float(np.mean([row["reranked_metrics"][metric] for row in rows]))
                         for metric in METRICS},
            "circle_greedy": {metric: float(np.mean([row["circle_greedy_metrics"][metric]
                                                     for row in rows])) for metric in METRICS},
            "rt_greedy": {metric: float(np.mean([row["rt_greedy_metrics"][metric]
                                                 for row in rows])) for metric in METRICS},
            "mean_sinr_gain_over_model_pp": float(np.mean([
                row["sinr_gain_over_model_pp"] for row in rows])),
            "additional_full_plan_evaluations": sum(
                row["additional_full_plan_evaluations"] for row in rows),
            "new_rt_maps_generated": sum(row["new_rt_maps_generated"] for row in rows)}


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
    parser.add_argument("--top-n", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path(
        "outputs/site_planning/dagger_k2_rt_rerank/comparison.json"))
    args = parser.parse_args()
    if args.top_n < 1 or args.rt_samples_per_tx < 1:
        parser.error("--top-n and --rt-samples-per-tx must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    original = json.loads((args.reference_dir / "budget_2" / "comparison.json")
                          .read_text(encoding="utf-8"))
    coverage = json.loads((args.coverage_dir / "budget_2" / "comparison.json")
                          .read_text(encoding="utf-8"))
    circle = json.loads(args.circle_greedy_result.read_text(encoding="utf-8"))[
        "budgets"]["2"]
    imitation = json.loads((args.imitation_dir / "budget_2" / "comparison.json")
                           .read_text(encoding="utf-8"))
    if (original["budget"] != 2 or coverage["budget"] != 2
            or not (original["split"] == coverage["split"] == circle["split"]
                    == imitation["split"])
            or original["config"] != coverage["config"]
            or original["map_source"] != coverage["map_source"]):
        raise ValueError("K=2 reference split, config, or map source differs")
    if original["map_source"] == "sionna" and args.dataset_code is None:
        parser.error("--dataset-code is required for Sionna RT")
    if "dagger" not in imitation["modes"]:
        parser.error("Imitation result has no DAgger mode")
    settings = original["config"]
    stride = int(json.loads((args.coverage_dir / "summary.json")
                            .read_text(encoding="utf-8"))["feature_definition"]["stride"])
    radius = coverage["proxy_radius_m_by_type_and_height"]
    manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                        for row in original["regions"][group]]
                for group in ("train", "test")}
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    groups = _load_cases(manifest, args.data_root,
                         EvaluationConfig(**settings["evaluation"]),
                         int(settings["channel_count"]), "manifest",
                         original["map_source"], args.dataset_code, args.rt_config,
                         args.rt_samples_per_tx, proposals)
    policy = _load_policy(args.imitation_dir / "budget_2" / "dagger.pt",
                          int(settings["channel_count"]), "dagger",
                          original["split"]["train"], device)
    result = {"budget": 2, "top_n": args.top_n, "split": original["split"],
              "map_source": original["map_source"],
              "selection_objective": "planning_score; stable tie by policy rank",
              "frequency_method": "fixed-site greedy for every complete plan",
              "rt_samples_per_tx": args.rt_samples_per_tx,
              "imitation_dir": str(args.imitation_dir),
              "regions": {}, "summary": {}}
    for group in ("train", "test"):
        rows = []
        if [case[0] for case in groups[group]] != original["split"][group]:
            raise ValueError("Region order changed")
        for case, old, teacher_row, saved in zip(
                groups[group], original["regions"][group],
                circle["regions"][group], imitation["modes"]["dagger"]["regions"][group]):
            region, evaluator, existing, candidates, heights = case
            if (region != old["region"] or region != teacher_row["region"]
                    or region != saved["region"] or candidates != old["candidates"]
                    or not np.array_equal(heights, old["receiver_heights_m"])):
                raise ValueError(f"Candidate pool or receiver heights changed: {region}")
            extent = float(json.loads((args.data_root / region / "scene_manifest.json")
                                      .read_text(encoding="utf-8"))["extent_m"])
            profile = build_proxy_profile(evaluator, existing, candidates, device,
                                          extent_m=extent, radii_m=radius,
                                          mode="circle", stride=stride)
            prepared = _prepare(policy, [ImitationCase(
                evaluator, existing, candidates, 2, profile)], device)[0]
            initial = _state_diagnostic(policy, prepared, [], 1)
            first = initial["model_choice"]
            after_first = _state_diagnostic(policy, prepared,
                                            [candidates.index(first)], args.top_n)
            proposals_top = after_first["model_top"]
            if not proposals_top:
                raise ValueError(f"No legal second site: {region}")
            if saved["selected_sites"] != [first, proposals_top[0]["site_id"]]:
                raise ValueError(f"DAgger checkpoint does not replay: {region}")
            _check_metrics(evaluator.evaluate(existing), old["baseline"], region)
            generated_before = getattr(evaluator.maps, "rt_generations", 0)
            reranked = _rerank(evaluator, existing, first, proposals_top)
            _check_metrics(reranked["proposals"][0]["metrics"], saved["metrics"],
                           f"{region} original DAgger")
            winner = reranked["selected"]
            row = {"region": region, "first_site": first,
                   "model_sites": saved["selected_sites"],
                   "reranked_sites": winner["sites"],
                   "selected_model_rank": winner["model_rank"],
                   "candidates": reranked["proposals"],
                   "model_metrics": saved["metrics"],
                   "reranked_metrics": winner["metrics"],
                   "circle_greedy_metrics": teacher_row["methods"][
                       "circle_greedy_sites_greedy_frequency"]["metrics"],
                   "rt_greedy_metrics": teacher_row["rt_greedy_reference"],
                   "sinr_gain_over_model_pp": 100 * (
                       winner["metrics"]["sinr_coverage"]
                       - saved["metrics"]["sinr_coverage"]),
                   "full_plan_rt_evaluations": reranked["full_plan_rt_evaluations"],
                   "additional_full_plan_evaluations": reranked[
                       "additional_full_plan_evaluations"],
                   "new_rt_maps_generated": getattr(evaluator.maps, "rt_generations", 0)
                       - generated_before}
            rows.append(row)
            print(f"K=2 {group}/{region}: {row['model_sites']} -> "
                  f"{row['reranked_sites']}, SINR {100*row['reranked_metrics']['sinr_coverage']:.2f}%",
                  flush=True)
            result["regions"][group] = rows
            result["summary"][group] = _summary(rows)
            _save(args.output, result)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
