"""Evaluate Sionna RT planning baselines across regions and site budgets."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from site_planning.core import Choice, EvaluationConfig
from site_planning.search import greedy_two_stage


def _load_cases(*args, **kwargs):
    # Import after GPU selection to avoid initializing accelerator libraries first.
    from site_planning.compare_regions import _load_cases as load_cases
    return load_cases(*args, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-code", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1,
                        help="Physical GPU ID for Sionna RT (default: 1)")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--existing-policy", choices=("manifest", "first"), default="manifest")
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    parser.add_argument("--candidate-limit", type=int,
                        help="Use the first N spatially generated candidates for a smoke run")
    parser.add_argument("--min-candidate-ratio", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/site_planning/rt_baseline.json"))
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted matching output")
    args = parser.parse_args()
    if (not args.budgets or any(k < 1 for k in args.budgets)
            or len(set(args.budgets)) != len(args.budgets)
            or args.rt_samples_per_tx < 1 or args.min_candidate_ratio <= 0
            or args.gpu < 0
            or (args.candidate_limit is not None and args.candidate_limit < 1)):
        parser.error("Invalid budgets, RT sample count, candidate limit, or ratio")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    # Sionna runs in child processes, which inherit this GPU selection.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**settings["evaluation"]),
                         int(settings["channel_count"]), args.existing_policy,
                         "sionna", args.dataset_code, args.rt_config, args.rt_samples_per_tx)
    report = {"source": "sionna_rt", "gpu": args.gpu,
              "rt_samples_per_tx": args.rt_samples_per_tx,
              "budgets": args.budgets, "candidate_limit": args.candidate_limit,
              "config": settings, "regions": {}, "summary": {}}
    if args.output.exists():
        if not args.resume:
            parser.error(f"Output exists: {args.output}; use --resume or choose another path")
        old = json.loads(args.output.read_text(encoding="utf-8"))
        for key in ("source", "gpu", "rt_samples_per_tx", "budgets", "candidate_limit", "config"):
            if old.get(key) != report[key]:
                parser.error(f"Cannot resume: {key} differs from the existing output")
        report = old
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        temporary.replace(args.output)

    for group, cases in groups.items():
        rows = report["regions"].setdefault(group, [])
        report["regions"][group] = rows
        for region, evaluator, existing, _, heights in cases:
            # Manifest order follows the spatially balanced candidate generator.
            candidates = [site for site in evaluator.site_info
                          if site not in {choice.site_id for choice in existing}]
            if args.candidate_limit is not None:
                candidates = candidates[:args.candidate_limit]
            legal_count = sum(evaluator.valid_plan(existing + [Choice(site, (0, 1, 2))])
                              for site in candidates)
            row = next((item for item in rows if item["region"] == region), None)
            if row is None:
                row = {"region": region, "existing": [vars(c) for c in existing],
                       "candidate_count": len(candidates), "legal_candidate_count": legal_count,
                       "receiver_heights_m": heights.tolist(),
                       "baseline": evaluator.evaluate(existing), "budgets": {}}
                rows.append(row)
                save()
            elif (json.dumps(row["existing"], sort_keys=True)
                  != json.dumps([vars(c) for c in existing], sort_keys=True)
                  or row["candidate_count"] != len(candidates)):
                raise ValueError(f"Cannot resume after site set changed: {region}")
            for budget in args.budgets:
                if str(budget) in row["budgets"]:
                    print(f"{group}/{region} K={budget}: already complete", flush=True)
                    continue
                ratio = legal_count / budget
                if ratio < args.min_candidate_ratio:
                    print(f"WARNING {group}/{region}: {legal_count} legal candidates / "
                          f"budget {budget} = {ratio:.2f} < {args.min_candidate_ratio}", flush=True)
                started = time.monotonic()
                plan = greedy_two_stage(evaluator, existing, candidates, budget)
                row["budgets"][str(budget)] = {
                    "added": [vars(c) for c in plan[len(existing):]],
                    "metrics": evaluator.evaluate(plan),
                    "planning_score": evaluator.planning_score(plan),
                    "candidate_budget_ratio": ratio,
                    "elapsed_seconds": time.monotonic() - started,
                }
                print(f"{group}/{region} K={budget}: "
                      f"joint={row['budgets'][str(budget)]['metrics']['joint_coverage']:.4f}, "
                      f"added={len(plan) - len(existing)}", flush=True)
                row["rt_cache"] = {"generated": getattr(evaluator.maps, "rt_generations", 0),
                                   "disk_hits": getattr(evaluator.maps, "disk_hits", 0)}
                save()
            row["rt_cache"] = {"generated": getattr(evaluator.maps, "rt_generations", 0),
                               "disk_hits": getattr(evaluator.maps, "disk_hits", 0)}
        report["summary"][group] = {
            str(budget): {metric: float(np.mean([
                row["budgets"][str(budget)]["metrics"][metric] for row in rows]))
                for metric in ("joint_coverage", "sinr_coverage", "rss_coverage")}
            for budget in args.budgets}
        save()
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
