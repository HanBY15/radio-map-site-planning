"""Train a high-level site policy from RT plan values and compare held-out regions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.circle_imitation import ImitationCase
from site_planning.compare_circle_imitation import (_augment_initial_sites,
                                                    _check_metrics, _save)
from site_planning.compare_regions import _load_cases
from site_planning.core import EvaluationConfig
from site_planning.coverage_ppo import build_proxy_profile
from site_planning.diagnose_circle_k2 import _load_policy, _evaluate_sites
from site_planning.rt_value_learning import (RTScorer, predict_sites,
                                             train_rt_value_policy)


METRICS = ("sinr_coverage", "rss_coverage", "joint_coverage")


def _summary(rows: list[dict]) -> dict:
    return {name: {metric: float(np.mean([row[name]["metrics"][metric] for row in rows]))
                   for metric in METRICS}
            for name in ("dagger", "learned_direct", "learned_rt_rerank",
                         "circle_greedy", "rt_greedy")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--coverage-dir", type=Path, required=True)
    parser.add_argument("--circle-greedy-result", type=Path, required=True)
    parser.add_argument("--imitation-dir", type=Path, required=True)
    parser.add_argument("--k2-imitation-dir", type=Path,
                        help="Optional K=2 checkpoint; other budgets use --imitation-dir")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    parser.add_argument("--random-existing-per-region", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--epochs-per-round", type=int, default=30)
    parser.add_argument("--top-m", type=int, default=3)
    parser.add_argument("--random-candidates", type=int, default=1)
    parser.add_argument("--completion-top-m", type=int, default=2)
    parser.add_argument("--rerank-top-n", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path(
        "outputs/site_planning/rt_value_learning"))
    args = parser.parse_args()
    if (not args.budgets or len(set(args.budgets)) != len(args.budgets)
            or any(budget < 2 for budget in args.budgets)
            or args.random_existing_per_region < 0 or args.rerank_top_n < 1
            or args.rt_samples_per_tx < 1):
        parser.error("Invalid budgets or evaluation settings")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    circle = json.loads(args.circle_greedy_result.read_text(encoding="utf-8"))
    stride = int(json.loads((args.coverage_dir / "summary.json")
                            .read_text(encoding="utf-8"))["feature_definition"]["stride"])
    proposals = (json.loads(args.proposals_file.read_text(encoding="utf-8"))
                 if args.proposals_file else None)
    combined = {"budgets": {}, "training": {
        "rounds": args.rounds, "epochs_per_round": args.epochs_per_round,
        "top_m": args.top_m, "random_candidates": args.random_candidates,
        "completion_top_m": args.completion_top_m,
        "random_existing_per_region": args.random_existing_per_region,
        "temperature": args.temperature, "seed": args.seed},
        "rerank_top_n": args.rerank_top_n,
        "label": "RT planning score of completed site plans with fixed-site greedy frequencies"}
    for budget in args.budgets:
        imitation_dir = (args.k2_imitation_dir if budget == 2 and args.k2_imitation_dir
                         else args.imitation_dir)
        original = json.loads((args.reference_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        coverage = json.loads((args.coverage_dir / f"budget_{budget}" / "comparison.json")
                              .read_text(encoding="utf-8"))
        teacher = circle["budgets"][str(budget)]
        imitation = json.loads((imitation_dir / f"budget_{budget}" / "comparison.json")
                               .read_text(encoding="utf-8"))
        if (original["budget"] != budget or coverage["budget"] != budget
                or not (original["split"] == coverage["split"] == teacher["split"]
                        == imitation["split"])
                or original["config"] != coverage["config"]
                or original["map_source"] != coverage["map_source"]):
            raise ValueError(f"K={budget} reference split/config differs")
        if original["map_source"] == "sionna" and args.dataset_code is None:
            parser.error("--dataset-code is required for Sionna RT")
        settings = original["config"]
        manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                            for row in original["regions"][group]]
                    for group in ("train", "test")}
        groups = _load_cases(manifest, args.data_root,
                             EvaluationConfig(**settings["evaluation"]),
                             int(settings["channel_count"]), "manifest",
                             original["map_source"], args.dataset_code,
                             args.rt_config, args.rt_samples_per_tx, proposals)
        radius = coverage["proxy_radius_m_by_type_and_height"]
        extents = {region: float(json.loads((args.data_root / region / "scene_manifest.json")
                                         .read_text(encoding="utf-8"))["extent_m"])
                   for group in ("train", "test")
                   for region, _, _, _, _ in groups[group]}
        cases = {"train": [], "test": []}
        for group in ("train", "test"):
            if [row[0] for row in groups[group]] != original["split"][group]:
                raise ValueError("Region order changed")
            for row, old, saved in zip(groups[group], original["regions"][group],
                                       imitation["modes"]["dagger"]["regions"][group]):
                region, evaluator, existing, candidates, heights = row
                if (region != old["region"] or region != saved["region"]
                        or candidates != old["candidates"]
                        or not np.array_equal(heights, old["receiver_heights_m"])):
                    raise ValueError(f"Candidate pool/grid changed: {region}")
                _check_metrics(evaluator.evaluate(existing), old["baseline"], region)
                profile = build_proxy_profile(evaluator, existing, candidates, device,
                                              extent_m=extents[region], radii_m=radius,
                                              mode="circle", stride=stride)
                cases[group].append(ImitationCase(evaluator, existing, candidates,
                                                  budget, profile))
        dagger = _load_policy(imitation_dir / f"budget_{budget}" / "dagger.pt",
                              int(settings["channel_count"]), "dagger",
                              original["split"]["train"], device, budget)
        training_cases, initial_sites = _augment_initial_sites(
            groups["train"], cases["train"], radius, extents, stride,
            args.random_existing_per_region, device)
        generated_before = sum(getattr(case.evaluator.maps, "rt_generations", 0)
                               for case in cases["train"])
        learned, history, train_scorer = train_rt_value_policy(
            training_cases, dagger, rounds=args.rounds,
            epochs_per_round=args.epochs_per_round, top_m=args.top_m,
            random_count=args.random_candidates,
            completion_top_m=args.completion_top_m,
            temperature=args.temperature, seed=args.seed)
        generated_training = sum(getattr(case.evaluator.maps, "rt_generations", 0)
                                 for case in cases["train"]) - generated_before
        checkpoint = args.output_dir / f"budget_{budget}" / "rt_value.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": learned.state_dict(), "budget": budget,
                    "train_regions": original["split"]["train"],
                    "training": combined["training"], "radius": radius}, checkpoint)
        result = {"budget": budget, "split": original["split"],
                  "map_source": original["map_source"],
                  "imitation_dir": str(imitation_dir),
                  "frequency_method": "fixed-site greedy for every complete plan",
                  "training_case_count": len(training_cases),
                  "training_initial_sites": initial_sites,
                  "training_history": history,
                  "train_full_plans_evaluated": train_scorer.full_plans_evaluated,
                  "train_new_rt_maps_generated": generated_training,
                  "regions": {}, "summary": {}}
        for group in ("train", "test"):
            rows = []
            for case_index, (case, known, saved) in enumerate(zip(
                    cases[group], teacher["regions"][group],
                    imitation["modes"]["dagger"]["regions"][group])):
                region = known["region"]
                dagger_sites, _ = predict_sites(dagger, case)
                if dagger_sites != saved["selected_sites"]:
                    raise ValueError(f"DAgger checkpoint does not replay: {region}")
                direct_sites, _ = predict_sites(learned, case)
                direct = _evaluate_sites(case.evaluator, case.existing, direct_sites)
                scorer = RTScorer()
                generated_before = getattr(case.evaluator.maps, "rt_generations", 0)
                reranked_sites, proposals_ranked = predict_sites(
                    learned, case, top_n=args.rerank_top_n, scorer=scorer)
                reranked = _evaluate_sites(case.evaluator, case.existing, reranked_sites)
                row = {"region": region,
                       "dagger": {"sites": dagger_sites, "metrics": saved["metrics"]},
                       "learned_direct": direct,
                       "learned_rt_rerank": {**reranked,
                                             "proposals": proposals_ranked,
                                             "full_plans_evaluated": scorer.full_plans_evaluated,
                                             "new_rt_maps_generated": getattr(
                                                 case.evaluator.maps, "rt_generations", 0)
                                                 - generated_before},
                       "circle_greedy": {"sites": known["circle_greedy_sites"],
                                         "metrics": known["methods"][
                                             "circle_greedy_sites_greedy_frequency"]["metrics"]},
                       "rt_greedy": {"metrics": known["rt_greedy_reference"]}}
                _check_metrics(_evaluate_sites(case.evaluator, case.existing,
                                               dagger_sites)["metrics"],
                               saved["metrics"], f"{region} DAgger")
                rows.append(row)
                print(f"K={budget} {group}/{region}: direct "
                      f"{100*direct['metrics']['sinr_coverage']:.2f}%, "
                      f"RT rerank {100*reranked['metrics']['sinr_coverage']:.2f}%",
                      flush=True)
                result["regions"][group] = rows
                result["summary"][group] = _summary(rows)
                _save(args.output_dir / f"budget_{budget}" / "comparison.json", result)
        combined["budgets"][str(budget)] = {"summary": result["summary"],
                                             "train_full_plans_evaluated":
                                                 train_scorer.full_plans_evaluated,
                                             "train_new_rt_maps_generated":
                                                 generated_training}
        _save(args.output_dir / "summary.json", combined)
    print(f"Saved {args.output_dir}")


if __name__ == "__main__":
    main()
