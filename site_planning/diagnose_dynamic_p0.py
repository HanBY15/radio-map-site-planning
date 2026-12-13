"""Measure frequency refinement and replace the sixth site after the K=5 plan."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from site_planning.compare_regions import _load_cases
from site_planning.core import Choice, EvaluationConfig
from site_planning.dynamic_spatial_mappo import DynamicPolicy, prepare_case
from site_planning.validate_spatial_mappo import refine_channels


def choice_from_row(item):
    return Choice(item["site_id"], tuple(item["channel"]))


def best_sixth(evaluator, base, site):
    best = None
    for action in range(27):
        channel = (action // 9, (action // 3) % 3, action % 3)
        trial = base + [Choice(site, channel)]
        score = evaluator.planning_score(trial)
        if best is None or score > best[0]:
            best = (score, trial)
    refined = refine_channels(evaluator, best[1], len(base) - 5)
    return {"site_id": site, "single_site_score": best[0],
            "refined_score": evaluator.planning_score(refined),
            "joint_coverage": evaluator.evaluate(refined)["joint_coverage"],
            "channel": list(refined[-1].channels())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="sionna")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or (args.map_source == "sionna" and args.dataset_code is None):
        parser.error("Invalid workers or missing --dataset-code")
    result = json.loads(args.result.read_text(encoding="utf-8"))
    if result.get("architecture_version") != 3:
        parser.error("Expected architecture version 3 result")
    if result.get("map_source") != args.map_source:
        parser.error("Map source differs from the recorded run")
    if args.map_source == "sionna" and result.get("rt_samples_per_tx") != args.rt_samples_per_tx:
        parser.error("RT sample count differs from the recorded run")
    checkpoint = torch.load(args.result.with_suffix(".pt"), map_location=args.device,
                            weights_only=True)
    policy = DynamicPolicy().to(args.device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**settings["evaluation"]), 3,
                         map_source=args.map_source, dataset_code=args.dataset_code,
                         rt_samples_per_tx=args.rt_samples_per_tx)
    report = {"source": str(args.result), "frequency_ablation": [], "sixth_site_replacement": []}
    for region, evaluator, existing, candidates, _ in groups["test"]:
        case = prepare_case(evaluator, existing, candidates, args.device)
        for row in result["rows"]:
            if row["region"] != region or "skipped" in row:
                continue
            k = row["k"]
            with torch.no_grad():
                pure = policy.rollout(case, k, sample=False,
                                      frequency_mode=result.get("frequency_mode", "rl"))[0]
            refined = refine_channels(evaluator, pure, len(existing))
            pure_score = evaluator.planning_score(pure)
            recorded_score = row["methods"]["dynamic"]["planning_score_before_frequency_refine"]
            if abs(pure_score - recorded_score) > 1e-4:
                raise ValueError(f"{region} K={k}: replay differs from recorded score; check RT settings and data")
            report["frequency_ablation"].append({
                "region": region, "k": k,
                "pure_score": pure_score,
                "pure_joint_coverage": evaluator.evaluate(pure)["joint_coverage"],
                "refined_score": evaluator.planning_score(refined),
                "refined_joint_coverage": evaluator.evaluate(refined)["joint_coverage"],
                "pure_channels": [list(c.channels()) for c in pure[len(existing):]],
                "refined_channels": [list(c.channels()) for c in refined[len(existing):]],
            })
        by_k = {row["k"]: row for row in result["rows"] if row["region"] == region}
        if 5 not in by_k or 6 not in by_k or "skipped" in by_k[5] or "skipped" in by_k[6]:
            continue
        base = list(existing) + [choice_from_row(item) for item in by_k[5]["methods"]["dynamic"]["added"]]
        available = [site for site in candidates if site not in {c.site_id for c in base}
                     and evaluator.valid_plan(base + [Choice(site, 0)])]
        if args.workers == 1:
            options = [best_sixth(evaluator, base, site) for site in available]
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                options = list(pool.map(lambda site: best_sixth(evaluator, base, site), available))
        options.sort(key=lambda item: (-item["refined_score"], item["site_id"]))
        original_sixth = by_k[6]["methods"]["dynamic"]["added"][-1]["site_id"]
        roof_one = next((i + 1 for i, item in enumerate(options) if item["site_id"] == "roof_1"), None)
        report["sixth_site_replacement"].append({
            "region": region, "base_k5_score": evaluator.planning_score(base),
            "reported_k6_score": by_k[6]["methods"]["dynamic"]["planning_score"],
            "reported_sixth_site": original_sixth,
            "roof_1_rank": roof_one,
            "candidate_count": len(options),
            "options": options,
        })
        print(f"{region}: checked {len(options)} sixth-site replacements", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
