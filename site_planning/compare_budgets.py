"""Run the same regional split independently for several addition budgets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--map-source", choices=("npz", "sionna"), default="npz")
    parser.add_argument("--dataset-code", type=Path)
    parser.add_argument("--rt-config", type=Path)
    parser.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    parser.add_argument("--proposals-file", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    parser.add_argument("--min-candidate-ratio", type=float, default=5.0)
    parser.add_argument("--existing-policy", choices=("manifest", "first"), default="manifest")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-exact-evaluations", type=int, default=5000)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning/budgets"))
    args = parser.parse_args()
    if any(k < 1 for k in args.budgets) or len(set(args.budgets)) != len(args.budgets):
        parser.error("--budgets must contain distinct positive integers")
    if args.map_source == "sionna" and args.dataset_code is None:
        parser.error("--dataset-code is required for --map-source sionna")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"budgets": args.budgets, "results": {}}
    for budget in args.budgets:
        output_dir = args.output_dir / f"budget_{budget}"
        command = [sys.executable, "-m", "site_planning.compare_regions",
                   "--manifest", str(args.manifest), "--data-root", str(args.data_root),
                   "--budget", str(budget), "--existing-policy", args.existing_policy,
                   "--min-candidate-ratio", str(args.min_candidate_ratio),
                   "--map-source", args.map_source,
                   "--rt-samples-per-tx", str(args.rt_samples_per_tx),
                   "--updates", str(args.updates),
                   "--episodes-per-update", str(args.episodes_per_update),
                   "--ppo-epochs", str(args.ppo_epochs), "--seed", str(args.seed),
                   "--device", args.device, "--max-exact-evaluations",
                   str(args.max_exact_evaluations), "--config", str(args.config),
                   "--output-dir", str(output_dir)]
        if args.dataset_code:
            command.extend(("--dataset-code", str(args.dataset_code)))
        if args.rt_config:
            command.extend(("--rt-config", str(args.rt_config)))
        if args.proposals_file:
            command.extend(("--proposals-file", str(args.proposals_file)))
        subprocess.run(command, check=True)
        result = json.loads((output_dir / "comparison.json").read_text(encoding="utf-8"))
        summary["results"][str(budget)] = result["summary"]
        (args.output_dir / "budget_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output_dir / 'budget_summary.json'}")


if __name__ == "__main__":
    main()
