"""Compare zero-learning Beam/1-Swap/refine using RT or learned RadioMap maps.

The RadioMap model predicts candidate-site propagation only. Existing-site maps,
all reported final scores, and the optional fixed-site channel audit use the
same Sionna-RT NPZ maps as the direct-RT baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from site_planning.build_v4_radiomap_manifest import validate_v4_split_manifest
from site_planning.core import (Choice, CoverageEvaluator, EvaluationConfig,
                                NpzMapProvider, SiteMaps)
from site_planning.residual_lookahead_v4 import (
    IncrementalEvaluator, MarginalOnlyPolicy, beam_plan, one_swap,
)
from site_planning.validate_spatial_mappo import refine_channels, viable_actions


def check_split(manifest: dict) -> tuple[Path, str]:
    split_info = manifest.get("radio_map_split")
    if split_info is None or split_info.get("evaluation_group") != "val":
        raise ValueError("A frozen RadioMap train/val split is required")
    split_path = Path(split_info["path"])
    raw = split_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != split_info["sha256"]:
        raise ValueError("Frozen RadioMap split checksum mismatch")
    validate_v4_split_manifest(manifest, json.loads(raw)["regions"])
    return split_path, digest


def load_validation_cases(manifest: dict, data_root: Path, config: EvaluationConfig):
    """Load only val RT maps; RadioMap training regions are not needed here."""
    for item in manifest["test"]:
        region = item["region"]
        region_dir = data_root / region
        maps, geometry, heights = NpzMapProvider(region_dir).load()
        scene = json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))
        info = {site["site_id"]: site for site in scene["sites"]}
        existing = [Choice(spec["site_id"],
                           tuple(spec["channel"]) if isinstance(spec["channel"], list)
                           else int(spec["channel"])) for spec in item.get("existing", [])]
        if not existing or any(choice.site_id not in maps for choice in existing):
            raise ValueError(f"Invalid existing sites in {region}")
        evaluator = CoverageEvaluator(maps, geometry, config, 3, info)
        evaluator.evaluate(existing)
        candidates = sorted(set(maps)-{choice.site_id for choice in existing})
        yield region, evaluator, existing, candidates, heights


class RadioMapPredictor:
    """Load a zero-observation model and never pass RT RSS targets to it."""

    def __init__(self, checkpoint: Path, data_root: Path, split_path: Path,
                 split_sha256: str, device: str,
                 validation_regions: list[str] | None = None,
                 allow_baseline: bool = False):
        import radio_unfolding.bootstrap  # noqa: F401
        from radio_unfolding.registry import REGISTRY
        from radio_unfolding.three_sector import ThreeSectorRSSDataset

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if "model_state_dict" not in payload or "config" not in payload:
            raise ValueError("RadioMap unified checkpoint required")
        config = payload["config"]
        self.checkpoint_epoch = int(payload.get("epoch", 0))
        self.checkpoint_metrics = payload.get("metrics", {})
        self.initial_checkpoint = config.get("trainer", {}).get(
            "initialization", {}).get("checkpoint")
        data_spec = config.get("data", {})
        params = data_spec.get("params", {})
        model_spec = config.get("model", {})
        mode = config.get("trainer", {}).get("observation", {}).get("train_mode")
        if data_spec.get("name") != "three_sector_rss":
            raise ValueError("Checkpoint must train three_sector_rss")
        if allow_baseline:
            if mode != "mixed" or params.get("validity_mode") != "ray_hit":
                raise ValueError("Baseline checkpoint must use mixed observations and ray-hit training mask")
        elif mode != "zero" or params.get("validity_mode") != "geometry":
            raise ValueError("Planning checkpoint must use zero observations and geometry validity")
        if Path(params.get("root", "")).resolve() != data_root.resolve():
            raise ValueError("Checkpoint data root differs from comparison RT data root")
        training_split = Path(params.get("split_manifest_path") or "")
        if allow_baseline:
            frozen = json.loads(split_path.read_text(encoding="utf-8"))
            if (int(params.get("split_seed", -1)) != int(frozen["split_seed"])
                    or not np.allclose(params.get("split_ratios", ()), frozen["split_ratios"])
                    or int(params.get("min_samples_per_tx", -1)) != int(frozen["min_samples_per_tx"])):
                raise ValueError("Baseline split parameters differ from frozen RadioMap split")
            groups = frozen["regions"]
            selected = set(validation_regions or groups["val"])
            if not selected <= set(groups["val"]) or selected & set(groups["train"]):
                raise ValueError("Baseline evaluation regions must be frozen validation regions")
            # An older checkpoint has no training-time region snapshot. Rebuilding
            # the split from today's data directory is not a valid provenance test:
            # newly generated regions can change its permutation and assignments.
            self.split_provenance = "parameters_and_frozen_validation_membership_only"
        elif not training_split.is_file() or hashlib.sha256(training_split.read_bytes()).hexdigest() != split_sha256:
            raise ValueError("Checkpoint was not trained with this frozen RadioMap split")
        else:
            self.split_provenance = "checkpoint_frozen_split_sha256"
        self.inference_observation_mode = "zero"
        self.training_observation_mode = mode
        self.training_validity_mode = params.get("validity_mode")
        self.device = torch.device(device)
        self.model = REGISTRY.build("model", model_spec).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        self.rss_min, self.rss_max = map(float, params.get("rss_range_dbm", (-160., -30.)))
        dataset_args = dict(root=str(data_root), split="val",
            split_ratios=params.get("split_ratios", (0.8, 0.1, 0.1)),
            split_seed=int(params.get("split_seed", 42)),
            rss_range_dbm=(self.rss_min, self.rss_max),
            building_height_scale_m=float(params.get("building_height_scale_m", 50.)),
            los_mode=params.get("los_mode", "raytrace"),
            min_samples_per_tx=int(params.get("min_samples_per_tx", 0)),
            validity_mode="geometry",
            antenna_gain_enabled=bool(params.get("antenna_gain_enabled", True)),
            split_manifest_path=str(split_path))
        self.legacy_dataset_fallback = False
        try:
            self.dataset = ThreeSectorRSSDataset(
                **dataset_args, selected_regions=validation_regions,
                inference_only=True)
        except TypeError as error:
            if "selected_regions" not in str(error) and "inference_only" not in str(error):
                raise
            # Older deployed radio_unfolding copies lack the input-only API.
            # Build only the frozen val subset without invoking their global
            # completeness check. Their __getitem__ reads an RSS target, but
            # it is removed before model.forward and geometry validity is used.
            frozen = json.loads(split_path.read_text(encoding="utf-8"))
            groups = frozen.get("regions", frozen)
            regions = list(validation_regions or groups["val"])
            if len(regions) != len(set(regions)) or not set(regions) <= set(groups["val"]):
                raise ValueError("Inference regions are outside frozen RadioMap val split")
            self.dataset = object.__new__(ThreeSectorRSSDataset)
            self.dataset.root = data_root
            self.dataset.rss_min, self.dataset.rss_max = self.rss_min, self.rss_max
            self.dataset.height_scale = dataset_args["building_height_scale_m"]
            self.dataset.los_mode = dataset_args["los_mode"]
            self.dataset.validity_mode = "geometry"
            self.dataset.antenna_gain_enabled = dataset_args["antenna_gain_enabled"]
            self.dataset.inference_only = False
            self.dataset._slope_cache = OrderedDict()
            self.dataset.samples = [(data_root / region / "rss" / f"{path.stem}.npz", sector)
                                    for region in regions
                                    for path in sorted((data_root / region / "rss").glob("*.npz"))
                                    for sector in range(3)]
            if not self.dataset.samples:
                raise ValueError("No RSS NPZ files in selected validation regions")
            self.legacy_dataset_fallback = True
            print("WARNING: legacy ThreeSectorRSSDataset API; RSS targets are loaded "
                  "but excluded from RadioMap model inputs", flush=True)
        self.index = {(path.parent.parent.name, path.stem, sector): i
                      for i, (path, sector) in enumerate(self.dataset.samples)}
        self.forward_calls = 0

    def predict_site(self, region: str, site: str, geometry: np.ndarray) -> SiteMaps:
        power, hit = [], []
        for sector in range(3):
            key = (region, site, sector)
            if key not in self.index:
                raise ValueError(f"RadioMap has no RT-derived geometry input for {key}")
            sample = (self.dataset[self.index[key]] if self.legacy_dataset_fallback
                      else self.dataset.input_only(self.index[key]))
            features = {name: value[None].to(self.device)
                        for name, value in sample.items()
                        if isinstance(value, torch.Tensor) and name != "rm"}
            with torch.inference_mode():
                normalized = self.model(features).prediction[0, 0].float().cpu().numpy()
            if normalized.shape != geometry.shape or not np.isfinite(normalized).all():
                raise ValueError(f"RadioMap prediction grid mismatch for {key}")
            dbm = self.rss_min + np.clip(normalized, 0., 1.)*(self.rss_max-self.rss_min)
            visible = geometry & (dbm > self.rss_min+1e-4)
            watts = np.where(visible, 10.**((dbm-30.)/10.), 0.)
            power.append(watts.astype(np.float32))
            hit.append(visible)
            self.forward_calls += 1
        return SiteMaps(site, np.stack(power), np.stack(hit))


def plan_zero_learning(problem: IncrementalEvaluator, k: int, top_m: int,
                       beam_width: int, device: str, accelerator=None):
    start = time.perf_counter()
    beam = beam_plan(problem, MarginalOnlyPolicy(), k, device,
                     width=beam_width, beta=0., top_m=top_m,
                     accelerator=accelerator)
    beam_s = time.perf_counter()-start
    swapped = one_swap(problem, beam, accelerator=accelerator)
    swap_s = time.perf_counter()-start-beam_s
    final = refine_channels(problem.evaluator, swapped, len(problem.existing))
    refine_s = time.perf_counter()-start-beam_s-swap_s
    return final, {"beam": beam_s, "swap": swap_s, "refine": refine_s,
                   "total": time.perf_counter()-start}, beam, swapped


def describe(evaluator, plan, existing_count):
    return {"score": float(evaluator.planning_score(plan)),
            "metrics": evaluator.evaluate(plan),
            "added": [{"site_id": c.site_id, "channel": list(c.channels())}
                      for c in plan[existing_count:]],
            "valid": evaluator.valid_plan(plan)}


def verify_rt_provenance(data_root: Path, region: str, sites: list[str]) -> dict:
    """Audit per-site RT settings; use the same actual maps for both methods."""
    per_site = {}
    names = ("samples_per_tx", "max_depth", "frequency_hz",
             "rt_cache_key", "sionna_rt_version")
    for site in sites:
        path = data_root / region / "rss" / f"{site}.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        per_site[site] = {name: meta.get(name) for name in names}
    mixed = {}
    for name in names:
        values = {}
        for site, signature in per_site.items():
            values.setdefault(str(signature[name]), []).append(site)
        if len(values) > 1:
            mixed[name] = values
    if mixed:
        print(f"WARNING {region}: mixed RT metadata fields {list(mixed)}; "
              "comparison still audits both plans on the same per-site RT maps",
              flush=True)
    return {"uniform": not mixed, "mixed_fields": mixed, "by_site": per_site}


def compare_case(region, rt_evaluator, existing, candidates, predictor,
                 k_values, top_m, beam_width, device, accelerator_factory=None):
    predicted_maps = {c.site_id: rt_evaluator.maps[c.site_id] for c in existing}
    start = time.perf_counter()
    for site in candidates:
        predicted_maps[site] = predictor.predict_site(region, site, rt_evaluator.geometry)
    prediction_s = time.perf_counter()-start
    rm_evaluator = CoverageEvaluator(predicted_maps, rt_evaluator.geometry,
                                     rt_evaluator.config, rt_evaluator.channel_count,
                                     rt_evaluator.site_info)
    rt_problem = IncrementalEvaluator(rt_evaluator, existing, candidates)
    rm_problem = IncrementalEvaluator(rm_evaluator, existing, candidates)
    rt_accelerator = accelerator_factory(rt_problem) if accelerator_factory else None
    rm_accelerator = accelerator_factory(rm_problem) if accelerator_factory else None
    rows = []
    for k in k_values:
        if len(candidates) < k or not viable_actions(
                rt_evaluator, existing, candidates, [], k).any():
            rows.append({"region": region, "k": k, "skipped": "No legal K-site set"})
            continue
        rt_plan, rt_times, rt_beam, rt_swap = plan_zero_learning(
            rt_problem, k, top_m, beam_width, device, rt_accelerator)
        rm_plan, rm_times, rm_beam, rm_swap = plan_zero_learning(
            rm_problem, k, top_m, beam_width, device, rm_accelerator)
        # This only changes channels; candidate site IDs remain RadioMap-picked.
        rm_sites_rt_freq = refine_channels(rt_evaluator, rm_plan, len(existing))
        rt_sites = [c.site_id for c in rt_plan[len(existing):]]
        rm_sites = [c.site_id for c in rm_plan[len(existing):]]
        overlap = len(set(rt_sites) & set(rm_sites))
        rt_joint = rt_evaluator.evaluate(rt_plan)["joint_coverage"]
        rm_joint = rt_evaluator.evaluate(rm_plan)["joint_coverage"]
        refit_joint = rt_evaluator.evaluate(rm_sites_rt_freq)["joint_coverage"]
        rows.append({"region": region, "k": k,
                     "baseline_rt": rt_evaluator.evaluate(existing),
                     "rt_direct": describe(rt_evaluator, rt_plan, len(existing)),
                     "radiomap_predicted_score": float(rm_evaluator.planning_score(rm_plan)),
                     "radiomap_rt_audit": describe(rt_evaluator, rm_plan, len(existing)),
                     "radiomap_sites_rt_frequency": describe(
                         rt_evaluator, rm_sites_rt_freq, len(existing)),
                     "rt_beam_sites": [c.site_id for c in rt_beam[len(existing):]],
                     "radiomap_beam_sites": [c.site_id for c in rm_beam[len(existing):]],
                     "rt_swap_sites": [c.site_id for c in rt_swap[len(existing):]],
                     "radiomap_swap_sites": [c.site_id for c in rm_swap[len(existing):]],
                     "selected_site_overlap": overlap,
                     "selected_site_jaccard": overlap/(2*k-overlap),
                     "same_selected_set": set(rt_sites) == set(rm_sites),
                     "same_selected_order": rt_sites == rm_sites,
                     "rt_joint_gap_pp": 100*(rm_joint-rt_joint),
                     "rt_refit_joint_gap_pp": 100*(refit_joint-rt_joint),
                     "runtime_seconds": {"radiomap_prediction": prediction_s,
                                         "rt_planning": rt_times,
                                         "radiomap_planning": rm_times}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--radiomap-checkpoint", type=Path, required=True)
    parser.add_argument("--allow-baseline-checkpoint", action="store_true",
                        help="Accept the original mixed/ray-hit checkpoint for zero-observation planning inference")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=7)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--pair-chunk", type=int, default=8)
    parser.add_argument("--frequency-chunk", type=int, default=27)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/site_planning/radiomap_beam_rt.json"))
    args = parser.parse_args()
    if not 2 <= args.k_min <= args.k_max <= 7 or args.top_m < 1 or args.beam_width < 1:
        parser.error("Invalid K, Top-M, or Beam width")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    split_path, split_sha = check_split(manifest)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    predictor = RadioMapPredictor(args.radiomap_checkpoint, args.data_root,
                                  split_path, split_sha, args.device,
                                  [row["region"] for row in manifest["test"]],
                                  allow_baseline=args.allow_baseline_checkpoint)
    summary_path = args.radiomap_checkpoint.parent / "summary.json"
    training_summary = (json.loads(summary_path.read_text(encoding="utf-8"))
                        if summary_path.is_file() else None)
    model_load_s = time.perf_counter()-t0
    if args.parallel:
        from site_planning.parallel_v4 import ParallelIncrementalEvaluator
        factory = lambda p: ParallelIncrementalEvaluator(
            p, args.device, args.pair_chunk, args.frequency_chunk)
    else:
        factory = None
    rows = []
    rt_specs = {}
    for region, evaluator, existing, candidates, _ in load_validation_cases(
            manifest, args.data_root, EvaluationConfig(**config["evaluation"])):
        rt_specs[region] = verify_rt_provenance(
            args.data_root, region, [c.site_id for c in existing]+candidates)
        rows.extend(compare_case(region, evaluator, existing, candidates,
                                 predictor, range(args.k_min, args.k_max+1),
                                 args.top_m, args.beam_width, args.device, factory))
        print(f"{region} complete", flush=True)
    usable = [r for r in rows if "skipped" not in r]
    result = {"method": "RadioMap candidate maps versus direct RT zero-learning search",
              "evaluation_split": "RadioMap val", "rt_source": "Sionna-RT NPZ",
              "train_regions": [r["region"] for r in manifest["train"]],
              "val_regions": [r["region"] for r in manifest["test"]],
              "radio_map_split_sha256": split_sha,
              "radiomap_split_provenance": predictor.split_provenance,
              "rt_generation_settings": rt_specs,
              "radiomap_checkpoint": str(args.radiomap_checkpoint),
              "radiomap_initial_checkpoint": predictor.initial_checkpoint,
              "radiomap_checkpoint_epoch": predictor.checkpoint_epoch,
              "radiomap_checkpoint_metrics": predictor.checkpoint_metrics,
              "radiomap_training_observation_mode": predictor.training_observation_mode,
              "radiomap_training_validity_mode": predictor.training_validity_mode,
              "radiomap_inference_observation_mode": predictor.inference_observation_mode,
              "radiomap_training_summary": training_summary,
              "k_range": [args.k_min, args.k_max], "top_m": args.top_m,
              "beam_width": args.beam_width, "parallel": args.parallel,
              "radiomap_forward_calls": predictor.forward_calls,
              "legacy_dataset_fallback": predictor.legacy_dataset_fallback,
              "runtime_seconds": {"radiomap_model_load": model_load_s,
                                  "total": time.perf_counter()-t0},
              "summary": {"count": len(usable),
                          "mean_rt_direct_joint": float(np.mean([
                              r["rt_direct"]["metrics"]["joint_coverage"] for r in usable])) if usable else None,
                          "mean_radiomap_rt_joint": float(np.mean([
                              r["radiomap_rt_audit"]["metrics"]["joint_coverage"] for r in usable])) if usable else None,
                          "mean_rt_joint_gap_pp": float(np.mean([
                              r["rt_joint_gap_pp"] for r in usable])) if usable else None,
                          "mean_rt_refit_gap_pp": float(np.mean([
                              r["rt_refit_joint_gap_pp"] for r in usable])) if usable else None,
                          "same_selected_set_rate": float(np.mean([
                              r["same_selected_set"] for r in usable])) if usable else None},
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
