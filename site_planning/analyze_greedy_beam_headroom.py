"""Compare exact one-step greedy with short beam search on fixed dense NPZ cases."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from site_planning.core import Choice, CoverageEvaluator, EvaluationConfig, NpzMapProvider
from site_planning.diagnose_greedy_competition import coverage, state
from site_planning.joint_rt_mappo import PERMUTATIONS
from site_planning.validate_spatial_mappo import viable_actions


def refine(evaluator, plan, existing_count, passes):
    plan = list(plan)
    for _ in range(passes):
        changed = False
        for pos in range(existing_count, len(plan)):
            best = plan[pos]
            best_score = evaluator.planning_score(plan)
            for channels in PERMUTATIONS:
                trial = list(plan)
                trial[pos] = Choice(plan[pos].site_id, channels)
                value = evaluator.planning_score(trial)
                if value > best_score + 1e-12:
                    best, best_score = trial[pos], value
            changed |= best != plan[pos]
            plan[pos] = best
        if not changed:
            break
    return plan


def search(evaluator, existing, candidates, k, width, refine_passes, site_diverse=False):
    beams = [(list(existing), ())]
    greedy_selected = ()
    evaluated = 0
    for _ in range(k):
        branches = []
        for plan, selected in beams:
            old_signal, old_sums, old_channel = state(evaluator, plan)
            roof_count = sum(evaluator.site_info[c.site_id].get("type") == "rooftop"
                             for c in plan)
            valid_count = evaluator.geometry.sum()
            mask = viable_actions(evaluator, existing, candidates, list(selected), k).numpy()
            for index, legal in enumerate(mask):
                if not legal:
                    continue
                site = candidates[index]
                power = evaluator.maps[site].rss_w
                new_sector = power.argmax(0)
                new_power = np.take_along_axis(power, new_sector[None], axis=0)[0]
                new_serves = new_power > old_signal
                signal = np.maximum(old_signal, new_power)
                roof = int(evaluator.site_info[site].get("type") == "rooftop")
                for channels in PERMUTATIONS:
                    sums = old_sums.copy()
                    for sector, channel in enumerate(channels):
                        sums[channel] += power[sector]
                    serving_channel = np.where(new_serves,
                                               np.take(np.asarray(channels), new_sector),
                                               old_channel)
                    joint, rss = coverage(evaluator, signal, sums, serving_channel)
                    value = (joint.sum() / valid_count
                             + evaluator.config.rss_weight * rss.sum() / valid_count
                             + evaluator.config.rooftop_bonus * (roof_count + roof) / (len(plan) + 1))
                    trial = plan + [Choice(site, channels)]
                    branches.append((value, trial,
                                     selected + (index,)))
                    evaluated += 1
        if not branches:
            raise ValueError("No feasible beam continuation")
        branches.sort(key=lambda row: row[0], reverse=True)
        greedy_branch = max((row for row in branches
                             if row[2][:-1] == greedy_selected), key=lambda row: row[0])
        greedy_selected = greedy_branch[2]
        # Different insertion orders of the same configured sites are one plan.
        def branch_key(plan):
            if site_diverse:
                return tuple(sorted(c.site_id for c in plan[len(existing):]))
            return tuple(sorted((c.site_id, c.channels())
                                for c in plan[len(existing):]))
        greedy_key = branch_key(greedy_branch[1])
        unique = {greedy_key}
        beams = [(greedy_branch[1], greedy_branch[2])]
        for _, plan, selected in branches:
            if len(beams) >= width:
                break
            key = branch_key(plan)
            if key in unique:
                continue
            unique.add(key)
            beams.append((plan, selected))
            if len(beams) == width:
                break
    refined = [refine(evaluator, plan, len(existing), refine_passes) for plan, _ in beams]
    return max(refined, key=evaluator.planning_score), evaluated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation_sinr20.json"))
    parser.add_argument("--p0-counts", type=int, nargs="+", default=[10])
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--frequency-passes", type=int, default=2)
    parser.add_argument("--site-diverse", action="store_true",
                        help="Retain distinct site sets rather than frequency variants")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.beam_width < 2 or min(args.budgets) < 1:
        parser.error("Invalid width or budget")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    settings = json.loads(args.config.read_text(encoding="utf-8"))["evaluation"]
    result = {"beam_width": args.beam_width, "frequency_passes": args.frequency_passes,
              "site_diverse": args.site_diverse,
              "sinr_threshold_db": settings["sinr_threshold_db"], "rows": []}
    for item in cases:
        if item["existing_count"] not in args.p0_counts:
            continue
        region = item["region"]
        directory = args.data_root / region
        maps, geometry, _ = NpzMapProvider(directory).load()
        info = {s["site_id"]: s for s in json.loads(
            (directory / "scene_manifest.json").read_text(encoding="utf-8"))["sites"]}
        evaluator = CoverageEvaluator(maps, geometry, EvaluationConfig(**settings), 3, info)
        existing = [Choice(c["site_id"], tuple(c["channels"])) for c in item["existing"]]
        candidates = sorted(set(maps) - {c.site_id for c in existing})
        for k in args.budgets:
            start = time.perf_counter()
            greedy, greedy_evals = search(evaluator, existing, candidates, k, 1,
                                          args.frequency_passes, args.site_diverse)
            greedy_seconds = time.perf_counter() - start
            start = time.perf_counter()
            beam, beam_evals = search(evaluator, existing, candidates, k,
                                      args.beam_width, args.frequency_passes,
                                      args.site_diverse)
            beam_seconds = time.perf_counter() - start
            greedy_metrics, beam_metrics = evaluator.evaluate(greedy), evaluator.evaluate(beam)
            row = {"region": region, "p0_count": len(existing), "k": k,
                   "existing": item["existing"],
                   "greedy": {"joint_coverage": greedy_metrics["joint_coverage"],
                              "score": evaluator.planning_score(greedy),
                              "evaluated": greedy_evals, "seconds": greedy_seconds,
                              "added": [{"site_id": c.site_id, "channels": list(c.channels())}
                                        for c in greedy[len(existing):]]},
                   "beam": {"joint_coverage": beam_metrics["joint_coverage"],
                            "score": evaluator.planning_score(beam),
                            "evaluated": beam_evals, "seconds": beam_seconds,
                            "added": [{"site_id": c.site_id, "channels": list(c.channels())}
                                      for c in beam[len(existing):]]},
                   "gap_joint_pp": 100*(beam_metrics["joint_coverage"] -
                                         greedy_metrics["joint_coverage"]),
                   "gap_score_pp": 100*(evaluator.planning_score(beam) -
                                         evaluator.planning_score(greedy))}
            result["rows"].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
            print(f"{region} P0={len(existing)} K={k}: beam-greedy "
                  f"joint={row['gap_joint_pp']:+.3f}pp score={row['gap_score_pp']:+.3f}pp",
                  flush=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
