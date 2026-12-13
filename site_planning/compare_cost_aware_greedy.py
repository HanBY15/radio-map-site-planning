"""Replan dense NPZ cases with existing-coverage and site-cost penalties."""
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


def metrics(evaluator, plan, initial_joint, existing_count, protection, roof_surcharge):
    joint, _ = coverage(evaluator, *state(evaluator, plan))
    n_valid = evaluator.geometry.sum()
    roof_count = sum(evaluator.site_info[c.site_id]["type"] == "rooftop"
                     for c in plan[existing_count:])
    joint_pp = 100 * joint.sum() / n_valid
    loss_pp = 100 * np.count_nonzero(initial_joint & ~joint) / n_valid
    return {"joint_pp": float(joint_pp), "existing_loss_pp": float(loss_pp),
            "roof_count": int(roof_count),
            "objective_pp": float(joint_pp - protection * loss_pp
                                  - roof_surcharge * roof_count)}


def cost_aware_greedy(evaluator, existing, candidates, k, initial_joint,
                      protection, roof_surcharge, refine_passes):
    plan, selected = list(existing), []
    n_valid = evaluator.geometry.sum()
    for _ in range(k):
        old_signal, old_sums, old_channel = state(evaluator, plan)
        old_roofs = sum(evaluator.site_info[c.site_id]["type"] == "rooftop"
                        for c in plan[len(existing):])
        mask = viable_actions(evaluator, existing, candidates, selected, k).numpy()
        best = None
        for index in np.flatnonzero(mask):
            site = candidates[int(index)]
            power = evaluator.maps[site].rss_w
            new_sector = power.argmax(0)
            new_power = np.take_along_axis(power, new_sector[None], axis=0)[0]
            new_serves = new_power > old_signal
            signal = np.maximum(old_signal, new_power)
            roof_count = old_roofs + int(evaluator.site_info[site]["type"] == "rooftop")
            for channels in PERMUTATIONS:
                sums = old_sums.copy()
                for sector, channel in enumerate(channels):
                    sums[channel] += power[sector]
                serving_channel = np.where(new_serves,
                                           np.take(np.asarray(channels), new_sector),
                                           old_channel)
                joint, _ = coverage(evaluator, signal, sums, serving_channel)
                value = (100 * joint.sum() / n_valid
                         - protection * 100 * np.count_nonzero(initial_joint & ~joint) / n_valid
                         - roof_surcharge * roof_count)
                if best is None or value > best[0] + 1e-10:
                    best = (value, int(index), Choice(site, channels))
        if best is None:
            raise ValueError("Could not complete a legal K-site plan")
        selected.append(best[1])
        plan.append(best[2])
    for _ in range(refine_passes):
        changed = False
        for pos in range(len(existing), len(plan)):
            best_choice = plan[pos]
            best_value = metrics(evaluator, plan, initial_joint, len(existing),
                                 protection, roof_surcharge)["objective_pp"]
            for channels in PERMUTATIONS:
                trial = list(plan)
                trial[pos] = Choice(plan[pos].site_id, channels)
                value = metrics(evaluator, trial, initial_joint, len(existing),
                                protection, roof_surcharge)["objective_pp"]
                if value > best_value + 1e-10:
                    best_choice, best_value = trial[pos], value
            changed |= best_choice != plan[pos]
            plan[pos] = best_choice
        if not changed:
            break
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-plans", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("evaluation_sinr20.json"))
    parser.add_argument("--protection-weight", type=float, default=0.5)
    parser.add_argument("--roof-surcharge-pp", type=float, default=0.5)
    parser.add_argument("--frequency-passes", type=int, default=2)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = [row for path in args.baseline_plans for row in json.loads(
        path.read_text(encoding="utf-8"))["rows"] if row["k"] == args.k]
    settings = json.loads(args.config.read_text(encoding="utf-8"))["evaluation"]
    rows = []
    for region in sorted({row["region"] for row in source}):
        directory = args.data_root / region
        maps, geometry, _ = NpzMapProvider(directory).load()
        info = {s["site_id"]: s for s in json.loads(
            (directory / "scene_manifest.json").read_text(encoding="utf-8"))["sites"]}
        evaluator = CoverageEvaluator(maps, geometry, EvaluationConfig(**settings), 3, info)
        for row in (r for r in source if r["region"] == region):
            existing = [Choice(c["site_id"], tuple(c["channels"]))
                        for c in row["existing"]]
            candidates = sorted(set(maps) - {c.site_id for c in existing})
            initial_joint, _ = coverage(evaluator, *state(evaluator, existing))
            baseline = existing + [Choice(c["site_id"], tuple(c["channels"]))
                                   for c in row["greedy"]["added"]]
            t0 = time.perf_counter()
            replanned = cost_aware_greedy(
                evaluator, existing, candidates, args.k, initial_joint,
                args.protection_weight, args.roof_surcharge_pp, args.frequency_passes)
            baseline_metrics = metrics(evaluator, baseline, initial_joint, len(existing),
                                       args.protection_weight, args.roof_surcharge_pp)
            new_metrics = metrics(evaluator, replanned, initial_joint, len(existing),
                                  args.protection_weight, args.roof_surcharge_pp)
            out = {"region": region, "p0_count": len(existing), "k": args.k,
                   "existing": row["existing"],
                   "original_greedy": {**baseline_metrics, "added": row["greedy"]["added"]},
                   "replanned_greedy": {**new_metrics,
                                        "added": [{"site_id": c.site_id,
                                                   "channels": list(c.channels())}
                                                  for c in replanned[len(existing):]]},
                   "objective_gain_pp": new_metrics["objective_pp"] - baseline_metrics["objective_pp"],
                   "seconds": time.perf_counter() - t0}
            rows.append(out)
            print(f"{region} P0={len(existing)} K={args.k}: "
                  f"objective_gain={out['objective_gain_pp']:+.3f} pp "
                  f"joint_change={new_metrics['joint_pp']-baseline_metrics['joint_pp']:+.3f} pp",
                  flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"protection_weight": args.protection_weight,
                                               "roof_surcharge_pp": args.roof_surcharge_pp,
                                               "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
