"""Expand roof/road candidates from dataset geometry and audit K-site feasibility."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


def sample_legal_combinations(sites: list[dict], existing_ids: list[str],
                              spacing_m: float, k_max: int, per_k: int,
                              seed: int) -> dict[int, list[list[str]]]:
    """Find diverse feasible station sets; these are examples, not extra RSS maps."""
    by_id = {site["site_id"]: site for site in sites}
    if len(by_id) != len(sites):
        raise ValueError("Duplicate site IDs in scene manifest")
    if any(site_id not in by_id for site_id in existing_ids):
        raise ValueError("Existing site absent from scene manifest")
    if len(set(existing_ids)) != len(existing_ids):
        raise ValueError("Duplicate existing site")

    def compatible(a: dict, b: dict) -> bool:
        return math.hypot(a["x_m"]-b["x_m"], a["y_m"]-b["y_m"]) + 1e-9 >= spacing_m

    existing = [by_id[site_id] for site_id in existing_ids]
    if any(not compatible(a, b) for i, a in enumerate(existing) for b in existing[i+1:]):
        raise ValueError("Existing network violates minimum spacing")
    candidates = [site for site in sites if site["site_id"] not in existing_ids and
                  all(compatible(site, old) for old in existing)]
    rng = np.random.default_rng(seed)
    results: dict[int, list[list[str]]] = {}
    for k in range(2, k_max+1):
        found: set[tuple[str, ...]] = set()
        if len(candidates) >= k:
            for _ in range(max(100, per_k*30)):
                order = rng.permutation(len(candidates))
                chosen = []
                for index in order:
                    site = candidates[int(index)]
                    if all(compatible(site, prior) for prior in chosen):
                        chosen.append(site)
                        if len(chosen) == k:
                            found.add(tuple(sorted(item["site_id"] for item in chosen)))
                            break
                if len(found) >= per_k:
                    break
            if not found:
                # Random greedy can miss a feasible set when early sites block
                # later choices. Search exactly before declaring this K absent.
                def find_one(chosen: list[int], pool: list[int]) -> tuple[str, ...] | None:
                    needed = k-len(chosen)
                    if needed == 0:
                        return tuple(sorted(candidates[i]["site_id"] for i in chosen))
                    if len(pool) < needed:
                        return None
                    for position, index in enumerate(pool):
                        rest = [j for j in pool[position+1:]
                                if compatible(candidates[index], candidates[j])]
                        answer = find_one(chosen+[index], rest)
                        if answer is not None:
                            return answer
                    return None
                exact = find_one([], list(range(len(candidates))))
                if exact is not None:
                    found.add(exact)
        results[k] = [list(combo) for combo in sorted(found)[:per_k]]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--max-sites-per-type", type=int, default=24)
    parser.add_argument("--min-site-spacing-m", type=float, default=100.0)
    parser.add_argument("--evaluation-config", type=Path,
                        default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--distribution-cells", type=int, default=6)
    parser.add_argument("--k-max", type=int, default=7)
    parser.add_argument("--combinations-per-k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-tx", type=int, default=1000000)
    parser.add_argument("--generate-rss", action="store_true",
                        help="Precompute missing RT maps; otherwise only expand positions")
    parser.add_argument("--dataset-code", type=Path,
                        help="Path to three_sector_dataset source if outside this repository")
    parser.add_argument("--report", type=Path,
                        help="JSON report; defaults to data-root/v4_candidate_report.json")
    args = parser.parse_args()
    if (args.max_sites_per_type < 1 or args.min_site_spacing_m < 0 or
            args.distribution_cells < 1 or args.samples_per_tx < 1 or
            not 2 <= args.k_max <= 7 or args.combinations_per_k < 1):
        parser.error("Invalid candidate count, spacing, K, combinations, or RT sample count")
    evaluation_spacing = float(json.loads(args.evaluation_config.read_text(encoding="utf-8"))
                               ["evaluation"]["min_site_spacing_m"])
    if not math.isclose(args.min_site_spacing_m, evaluation_spacing):
        parser.error("Candidate spacing must match evaluation.json min_site_spacing_m")
    code = args.dataset_code or Path(__file__).resolve().parents[1] / "three_sector_dataset"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = [(group, item) for group in ("train", "test") for item in manifest[group]]
    region_ids = [item["region"] for _, item in entries]
    if len(set(region_ids)) != len(region_ids):
        parser.error("Duplicate region in manifest")
    report = {"seed": args.seed, "spacing_m": args.min_site_spacing_m,
              "k_max": args.k_max, "regions": []}
    for group, item in entries:
        region_id = item["region"]
        if Path(region_id).name != region_id:
            parser.error(f"Invalid region ID: {region_id}")
        region = args.data_root / region_id
        existing_ids = [choice["site_id"] for choice in item["existing"]]
        subprocess.run([sys.executable, str(code / "prepare_scene.py"), str(region),
                        "--expand-sites", "--max-sites-per-type", str(args.max_sites_per_type),
                        "--min-site-spacing-m", str(args.min_site_spacing_m),
                        "--distribution-cells", str(args.distribution_cells)],
                       check=True, stdout=subprocess.DEVNULL)
        scene = json.loads((region / "scene_manifest.json").read_text(encoding="utf-8"))
        sites = scene["sites"]
        combinations = sample_legal_combinations(
            sites, existing_ids, args.min_site_spacing_m, args.k_max,
            args.combinations_per_k, args.seed)
        if args.generate_rss:
            subprocess.run([sys.executable, str(code / "generate_rss.py"), str(region),
                            "--samples-per-tx", str(args.samples_per_tx), "--skip-existing"],
                           check=True)
            subprocess.run([sys.executable, str(code / "validate_rss.py"), str(region)], check=True)
        mapped_ids = {path.stem for path in (region / "rss").glob("*.npz")}
        scene_ids = {site["site_id"] for site in sites}
        missing = sorted(scene_ids - mapped_ids)
        extra = sorted(mapped_ids - scene_ids)
        entry = {"group": group, "region": region_id, "existing": existing_ids,
                 "site_count": len(sites),
                 "site_catalog": sites,
                 "type_counts": {kind: sum(site["type"] == kind for site in sites)
                                 for kind in ("rooftop", "roadside")},
                 "candidate_count": len(sites)-len(existing_ids),
                 "eligible_cell_coverage": scene.get("eligible_cell_coverage"),
                 "feasible_combinations": {str(k): combos for k, combos in combinations.items()},
                 "feasible_budgets": [k for k, combos in combinations.items() if combos],
                 "missing_rss_site_ids": missing,
                 "extra_rss_site_ids": extra,
                 "npz_ready": not missing and not extra}
        report["regions"].append(entry)
        print(f"{group}/{region_id}: {len(sites)} sites, "
              f"feasible K={entry['feasible_budgets']}, "
              f"missing NPZ={len(missing)}, extra NPZ={len(extra)}",
              flush=True)
    output = args.report or args.data_root / "v4_candidate_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)
    if any(args.k_max not in row["feasible_budgets"] for row in report["regions"]):
        raise SystemExit(f"Some regions cannot place K={args.k_max}; see {output}")
    if args.generate_rss and any(not row["npz_ready"] for row in report["regions"]):
        raise SystemExit(f"Missing NPZ maps after generation; see {output}")


if __name__ == "__main__":
    main()
