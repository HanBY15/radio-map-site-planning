"""Measure positive/negative legal actions and SINR damage along a greedy path."""
from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from site_planning.core import Choice, CoverageEvaluator, EvaluationConfig, NpzMapProvider
from site_planning.validate_spatial_mappo import viable_actions

FREQUENCIES = tuple(permutations(range(3)))


def state(evaluator, plan):
    powers = np.concatenate([evaluator.maps[c.site_id].rss_w for c in plan], axis=0)
    channels = np.array([ch for c in plan for ch in c.channels()])
    serving = powers.argmax(0)
    signal = np.take_along_axis(powers, serving[None], axis=0)[0]
    sums = np.stack([powers[channels == ch].sum(0, dtype=np.float64) for ch in range(3)])
    serving_channel = channels[serving]
    return signal, sums, serving_channel


def coverage(evaluator, signal, sums, serving_channel):
    selected_sum = np.take_along_axis(sums, serving_channel[None], axis=0)[0]
    sinr = signal / (np.maximum(selected_sum - signal, 0.0) + evaluator.noise_w)
    rss = signal >= 10 ** ((evaluator.config.rss_threshold_dbm - 30) / 10)
    joint = evaluator.geometry & rss & (sinr >= 10 ** (evaluator.config.sinr_threshold_db / 10))
    return joint, evaluator.geometry & rss


def diagnose(evaluator, existing, candidates, budget):
    if not evaluator.config.same_site_interference:
        raise ValueError("This incremental diagnostic requires same_site_interference=true")
    plan, selected, rows = list(existing), [], []
    valid_count = int(evaluator.geometry.sum())
    roof_count = sum(evaluator.site_info[c.site_id].get("type") == "rooftop" for c in plan)
    for step in range(budget):
        mask = viable_actions(evaluator, existing, candidates, selected, budget).numpy()
        if not mask.any():
            raise ValueError(f"No legal continuation at step {step}")
        old_signal, old_sums, old_channel = state(evaluator, plan)
        old_joint, old_rss = coverage(evaluator, old_signal, old_sums, old_channel)
        old_score = evaluator.planning_score(plan)
        actions = []
        for index in np.flatnonzero(mask):
            site = candidates[int(index)]
            power = evaluator.maps[site].rss_w
            new_sector = power.argmax(0)
            new_power = np.take_along_axis(power, new_sector[None], axis=0)[0]
            new_serves = new_power > old_signal
            signal = np.maximum(old_signal, new_power)
            roof = int(evaluator.site_info[site].get("type") == "rooftop")
            for channels in FREQUENCIES:
                sums = old_sums.copy()
                for sector, channel in enumerate(channels):
                    sums[channel] += power[sector]
                serving_channel = np.where(new_serves,
                                           np.take(np.asarray(channels), new_sector),
                                           old_channel)
                joint, rss = coverage(evaluator, signal, sums, serving_channel)
                new_score = (joint.sum() / valid_count
                             + evaluator.config.rss_weight * rss.sum() / valid_count
                             + evaluator.config.rooftop_bonus * (roof_count + roof) / (len(plan) + 1))
                actions.append({"index": int(index), "site": site,
                                "channels": list(channels),
                                "delta_score_pp": 100 * (new_score - old_score),
                                "delta_joint_pp": 100 * (joint.sum() - old_joint.sum()) / valid_count,
                                "gained_pp": 100 * np.count_nonzero(joint & ~old_joint) / valid_count,
                                "destroyed_pp": 100 * np.count_nonzero(old_joint & ~joint) / valid_count})
        best = max(actions, key=lambda a: a["delta_score_pp"])
        positive = [a for a in actions if a["delta_score_pp"] > 1e-8]
        negative = [a for a in actions if a["delta_score_pp"] < -1e-8]
        destructive = [a for a in actions if a["destroyed_pp"] > 1e-8]
        rows.append({"step": step + 1, "legal_sites": int(mask.sum()),
                     "legal_actions": len(actions),
                     "positive_actions": len(positive), "negative_actions": len(negative),
                     "zero_actions": len(actions) - len(positive) - len(negative),
                     "positive_fraction": len(positive) / len(actions),
                     "negative_fraction": len(negative) / len(actions),
                     "destructive_fraction": len(destructive) / len(actions),
                     "mean_destroyed_pp": float(np.mean([a["destroyed_pp"] for a in actions])),
                     "max_destroyed_pp": float(max(a["destroyed_pp"] for a in actions)),
                     "mean_gained_pp": float(np.mean([a["gained_pp"] for a in actions])),
                     "old_joint_coverage": old_joint.sum() / valid_count,
                     "greedy_choice": best})
        selected.append(best["index"])
        plan.append(Choice(best["site"], tuple(best["channels"])))
        roof_count += int(evaluator.site_info[best["site"]].get("type") == "rooftop")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--sinr-thresholds", type=float, nargs="+", default=[0, 10, 20])
    parser.add_argument("--budget", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    settings = json.loads(args.config.read_text(encoding="utf-8"))["evaluation"]
    result = {"budget": args.budget, "regions": [r["region"] for r in manifest["test"]],
              "by_threshold": {}}
    for threshold in args.sinr_thresholds:
        settings_at_threshold = dict(settings, sinr_threshold_db=threshold)
        output = {}
        for item in manifest["test"]:
            region = item["region"]
            region_dir = args.data_root / region
            maps, geometry, _ = NpzMapProvider(region_dir).load()
            info = {s["site_id"]: s for s in json.loads(
                (region_dir / "scene_manifest.json").read_text(encoding="utf-8"))["sites"]}
            evaluator = CoverageEvaluator(maps, geometry, EvaluationConfig(**settings_at_threshold), 3, info)
            existing = [Choice(c["site_id"], tuple(c["channel"])) for c in item["existing"]]
            candidates = sorted(set(maps) - {c.site_id for c in existing})
            output[region] = diagnose(evaluator, existing, candidates, args.budget)
            print(f"SINR={threshold:g} dB {region}: "
                  f"final step best={output[region][-1]['greedy_choice']['delta_score_pp']:+.3f} pp",
                  flush=True)
        result["by_threshold"][str(threshold)] = output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
