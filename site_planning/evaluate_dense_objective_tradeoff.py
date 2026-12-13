"""Evaluate existing-coverage protection and illustrative site costs on saved plans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from site_planning.core import Choice, CoverageEvaluator, EvaluationConfig, NpzMapProvider
from site_planning.diagnose_greedy_competition import coverage, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, nargs="+", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("evaluation_sinr20.json"))
    parser.add_argument("--protection-weights", type=float, nargs="+",
                        default=[0, 0.2, 0.5, 1])
    parser.add_argument("--roof-surcharge-pp", type=float, nargs="+",
                        default=[-0.5, 0, 0.5, 1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for path in args.plans for row in json.loads(
        path.read_text(encoding="utf-8"))["rows"]]
    settings = json.loads(args.config.read_text(encoding="utf-8"))["evaluation"]
    if settings["sinr_threshold_db"] != 20:
        raise ValueError("Expected the 20 dB comparison configuration")
    details = []
    for region in sorted({row["region"] for row in rows}):
        directory = args.data_root / region
        maps, geometry, _ = NpzMapProvider(directory).load()
        site_info = {site["site_id"]: site for site in json.loads(
            (directory / "scene_manifest.json").read_text(encoding="utf-8"))["sites"]}
        evaluator = CoverageEvaluator(maps, geometry, EvaluationConfig(**settings), 3, site_info)
        for row in (row for row in rows if row["region"] == region):
            existing = [Choice(c["site_id"], tuple(c["channels"]))
                        for c in row["existing"]]
            initial_joint, _ = coverage(evaluator, *state(evaluator, existing))
            item = {"region": region, "p0_count": len(existing), "k": row["k"]}
            for method in ("greedy", "beam"):
                added = [Choice(c["site_id"], tuple(c["channels"]))
                         for c in row[method]["added"]]
                final_joint, _ = coverage(evaluator, *state(evaluator, existing + added))
                roof_count = int(sum(site_info[c.site_id]["type"] == "rooftop" for c in added))
                item[method] = {
                    "joint_pp": 100 * np.count_nonzero(final_joint) / geometry.sum(),
                    "initial_joint_pp": 100 * np.count_nonzero(initial_joint) / geometry.sum(),
                    "existing_loss_pp": 100 * np.count_nonzero(initial_joint & ~final_joint) / geometry.sum(),
                    "road_count": len(added) - roof_count,
                    "roof_count": roof_count,
                    "illustrative_cost_units_road1_roof2": len(added) + roof_count,
                }
            details.append(item)
    scenarios = []
    for protection in args.protection_weights:
        for surcharge in args.roof_surcharge_pp:
            gaps = []
            for row in details:
                def objective(method):
                    item = row[method]
                    return (item["joint_pp"] - protection * item["existing_loss_pp"]
                            - surcharge * item["roof_count"])
                gaps.append(objective("beam") - objective("greedy"))
            scenarios.append({"protection_weight": protection,
                              "roof_surcharge_pp": surcharge,
                              "mean_beam_minus_greedy_pp": float(np.mean(gaps)),
                              "beam_wins": sum(gap > 1e-8 for gap in gaps),
                              "ties": sum(abs(gap) <= 1e-8 for gap in gaps),
                              "greedy_wins": sum(gap < -1e-8 for gap in gaps),
                              "case_gaps_pp": [float(gap) for gap in gaps]})
    result = {"objective": "joint_pp - protection_weight*existing_loss_pp - roof_surcharge_pp*new_roof_count",
              "cost_note": "Site type is available; actual CAPEX/OPEX is not in the dataset. Surcharge is a sensitivity assumption.",
              "rows": details, "scenarios": scenarios}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                      default=lambda value: value.item()) + "\n",
                           encoding="utf-8")
    print(f"Saved {args.output}; compared {len(details)} fixed-plan pairs", flush=True)


if __name__ == "__main__":
    main()
