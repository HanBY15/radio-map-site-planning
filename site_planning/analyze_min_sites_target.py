"""Analyze first-hit site counts from saved dense 20 dB experiments.

The greedy diagnostic contains unrefined prefixes for K=0..6. Beam files
contain independently refined complete solutions for selected K values.
These two protocols are reported separately to avoid mixing their scores.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def first_hit(curve: dict[int, float], target: float) -> int | None:
    return next((k for k in sorted(curve) if curve[k] + 1e-12 >= target), None)


def summarize_counts(values: list[int | None]) -> dict[str, object]:
    reached = [v for v in values if v is not None]
    return {
        "cases": len(values), "reached": len(reached),
        "unreachable": len(values) - len(reached),
        "mean_sites_if_reached": sum(reached) / len(reached) if reached else None,
        "site_count_histogram": dict(sorted(Counter(reached).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).parent / "outputs" / "site_planning"
    parser.add_argument("--diagnostic", type=Path,
                        default=base / "dense_greedy_competition_p0_8_12_20db.json")
    parser.add_argument("--beam-files", type=Path, nargs="*",
                        default=[base / "greedy_beam_headroom_dense20_site_diverse.json",
                                 base / "greedy_beam_headroom_dense20_k5.json"])
    parser.add_argument("--output", type=Path,
                        default=base / "min_sites_target_analysis.json")
    args = parser.parse_args()

    raw = json.loads(args.diagnostic.read_text(encoding="utf-8"))
    curves = []
    for case in raw["cases"]:
        steps = case["thresholds"]["20.0"]
        curve = {0: 100 * steps[0]["old_joint_coverage"]}
        for step in steps:
            curve[step["step"]] = (100 * step["old_joint_coverage"]
                                    + step["greedy_choice"]["delta_joint_pp"])
        curves.append({"region": case["region"], "p0_count": case["existing_count"],
                       "joint_coverage_pp_by_added_sites": curve})

    absolute = {}
    for target in (45, 50, 55, 60, 65, 70):
        absolute[str(target)] = summarize_counts([
            first_hit(c["joint_coverage_pp_by_added_sites"], target) for c in curves])
    relative = {}
    for gain in (5, 10, 15):
        relative[str(gain)] = summarize_counts([
            first_hit(c["joint_coverage_pp_by_added_sites"],
                      c["joint_coverage_pp_by_added_sites"][0] + gain) for c in curves])

    grouped: dict[tuple[str, int], dict[int, dict]] = {}
    for path in args.beam_files:
        if not path.exists():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        for row in result["rows"]:
            grouped.setdefault((row["region"], row["p0_count"]), {})[row["k"]] = row

    comparisons = []
    for (region, p0), rows in sorted(grouped.items()):
        ks = sorted(rows)
        greedy = {k: 100 * rows[k]["greedy"]["joint_coverage"] for k in ks}
        beam = {k: 100 * rows[k]["beam"]["joint_coverage"] for k in ks}
        # Only infer a one-site saving between consecutive independently run K.
        savings = []
        for k in ks[:-1]:
            if k + 1 not in greedy:
                continue
            lower, upper = greedy[k], min(beam[k], greedy[k + 1])
            if upper > lower + 1e-9:
                savings.append({"beam_sites": k, "greedy_sites": k + 1,
                                "target_interval_pp": [lower, upper],
                                "interval_width_pp": upper - lower})
        comparisons.append({"region": region, "p0_count": p0,
                            "available_budgets": ks, "greedy_refined_pp": greedy,
                            "beam_refined_pp": beam, "one_site_saving_intervals": savings})

    output = {"sinr_threshold_db": 20, "max_added_sites": 6,
              "greedy_unrefined_prefix": {"cases": curves,
                  "absolute_targets_pp": absolute, "relative_to_p0_targets_pp": relative},
              "refined_beam_comparison": comparisons,
              "method_note": ("Greedy diagnostic prefixes have no final frequency refinement. "
                              "Beam comparisons use separate K runs, each with two frequency "
                              "refinement passes. Do not compare their coverage levels directly.")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
