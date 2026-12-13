"""Put the original and two K=2 DAgger data ablations in one JSON table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--more-samples-dir", type=Path, required=True)
    parser.add_argument("--random-existing-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiments = {}
    split = teacher = None
    for name, directory in (("original", args.original_dir),
                            ("more_samples", args.more_samples_dir),
                            ("random_existing", args.random_existing_dir)):
        comparison = json.loads((directory / "budget_2" / "comparison.json")
                                .read_text(encoding="utf-8"))
        if split is None:
            split = comparison["split"]
            teacher = comparison["teacher_reference"]
        elif comparison["split"] != split or comparison["teacher_reference"] != teacher:
            raise ValueError(f"Region split or teacher reference differs: {directory}")
        dagger = comparison["modes"]["dagger"]
        experiments[name] = {
            "training": dagger.get("history") and {
                "total_action_labels": dagger.get("total_action_labels",
                                                  sum(item["examples"] for item in dagger["history"])),
                "updates": len(dagger["history"]),
                "last_10": dagger["training_last_10"]},
            "training_case_count": comparison.get("training_case_count", len(split["train"])),
            "training_initial_sites": comparison.get("training_initial_sites"),
            "summary": dagger["summary"],
            "test_regions": dagger["regions"]["test"],
        }
    result = {"budget": 2, "split": split, "teacher_reference": teacher,
              "experiments": experiments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
