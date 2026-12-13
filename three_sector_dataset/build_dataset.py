"""Run the resumable OSM, scene and RSS stages for a region plan."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


HERE = Path(__file__).parent


def invoke(script: str, *arguments: str, quiet: bool = False) -> None:
    result = subprocess.run([sys.executable, str(HERE / script), *arguments],
                            capture_output=quiet, text=True)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1500:] if quiet else "see error above"
        raise RuntimeError(f"{script} failed: {detail}")


def scene_ready(region: Path) -> bool:
    required = ("scene_manifest.json", "building_height_m.npy", "buildings.obj", "ground.obj")
    return all((region / name).is_file() for name in required)


def rss_ready(region: Path, samples: int) -> bool:
    manifest = json.loads((region / "scene_manifest.json").read_text(encoding="utf-8"))
    sites = manifest["sites"]
    if not sites:
        return False
    for site in sites:
        output = region / "rss" / f"{site['site_id']}.npz"
        meta = output.with_suffix(".json")
        if not output.is_file() or not meta.is_file():
            return False
        if json.loads(meta.read_text(encoding="utf-8"))["samples_per_tx"] != samples:
            return False
    try:
        invoke("validate_rss.py", str(region), quiet=True)
    except RuntimeError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("extract", "scene", "rss", "all"), default="all")
    parser.add_argument("--root", type=Path, default=HERE / "artifacts")
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=HERE / "configs/generation_baseline.yaml")
    parser.add_argument("--samples-per-tx", type=int)
    parser.add_argument("--expand-sites", action="store_true",
                        help="Append candidates while preserving existing site IDs and RSS files")
    parser.add_argument("--max-sites-per-type", type=int, default=2)
    parser.add_argument("--min-site-spacing-m", type=float, default=100.0)
    parser.add_argument("--distribution-cells", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Process only the first N accepted regions")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Keep processing other regions after a region fails")
    args = parser.parse_args()
    root = args.root.resolve()
    plan = (args.plan or root / "regions_300.jsonl").resolve()
    config = args.config.resolve()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.samples_per_tx is not None and args.samples_per_tx <= 0:
        parser.error("--samples-per-tx must be positive")
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    samples = args.samples_per_tx or int(settings["ray_tracing"]["samples_per_tx"])

    if args.stage in ("extract", "all"):
        invoke("extract_all_pbf.py", "--root", str(root), "--plan", str(plan))
    invoke("audit_downloads.py", "--root", str(root), "--plan", str(plan), quiet=True)
    total = sum(1 for _ in plan.open(encoding="utf-8"))
    audit = json.loads((root / f"audit_{total}.json").read_text(encoding="utf-8"))
    accepted = audit["accepted_ids"]
    print(f"OSM audit: {len(accepted)}/{total} accepted, "
          f"{len(audit['low_quality'])} low quality, {len(audit['missing'])} missing", flush=True)
    if args.stage == "extract":
        return
    if args.limit is not None:
        accepted = accepted[:args.limit]
    failures = {}
    completed = []
    attempted = 0
    for index, region_id in enumerate(accepted, 1):
        attempted = index
        region = root / region_id
        try:
            if not scene_ready(region) or args.expand_sites:
                options = ["--max-sites-per-type", str(args.max_sites_per_type),
                           "--min-site-spacing-m", str(args.min_site_spacing_m),
                           "--distribution-cells", str(args.distribution_cells)]
                if args.expand_sites:
                    options.append("--expand-sites")
                invoke("prepare_scene.py", str(region), *options, quiet=True)
            manifest = json.loads((region / "scene_manifest.json").read_text(encoding="utf-8"))
            if not manifest["sites"]:
                raise ValueError("No candidate sites in scene")
            if args.stage in ("rss", "all") and not rss_ready(region, samples):
                invoke("generate_rss.py", str(region), "--config", str(config),
                       "--samples-per-tx", str(samples), "--skip-existing")
                invoke("validate_rss.py", str(region), quiet=True)
            completed.append(region_id)
            print(f"[{index}/{len(accepted)}] ready {region_id}", flush=True)
        except (OSError, RuntimeError, ValueError) as error:
            failures[region_id] = str(error)
            print(f"[{index}/{len(accepted)}] FAILED {region_id}: {error}", flush=True)
            if not args.continue_on_error:
                break
    report = {"stage": args.stage, "plan": str(plan), "accepted_osm": audit["accepted"],
              "processed": attempted, "completed": completed, "failures": failures}
    (root / f"build_status_{args.stage}_{total}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed {len(completed)}/{len(accepted)} regions")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
