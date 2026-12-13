"""Aggregate held-out V4 results from independent random seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
    if any(run.get("architecture_version") != 4 for run in runs):
        parser.error("All inputs must be V4 results")
    seeds = [run["seed"] for run in runs]
    if len(set(seeds)) != len(seeds):
        parser.error("Duplicate random seeds")
    reference = {(row["region"], row["k"]) for row in runs[0]["rows"] if "skipped" not in row}
    if any({(row["region"], row["k"]) for row in run["rows"] if "skipped" not in row} != reference
           for run in runs[1:]):
        parser.error("Runs have different evaluated region/budget sets")
    summary = {"seeds": seeds, "test_regions": runs[0]["test_regions"], "rows": []}
    for region, k in sorted(reference):
        rows = [next(row for row in run["rows"] if row["region"] == region and row["k"] == k)
                for run in runs]
        metrics = {}
        for method in ("pure", "beam", "enhanced", "greedy", "deployed"):
            values = np.asarray([row[method]["metrics"]["joint_coverage"] for row in rows])
            metrics[method] = {"mean_joint_coverage": float(values.mean()),
                               "std_joint_coverage": float(values.std()),
                               "per_seed": values.tolist()}
        summary["rows"].append({"region": region, "k": k, "methods": metrics,
                                "fallback_count": sum(row["fallback_to_greedy"] for row in rows)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
