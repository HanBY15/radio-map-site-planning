"""Controlled scalar/circle versus spatial/circle PPO experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from site_planning.compare_regions import _load_cases
from site_planning.compare_coverage_features import _check_metrics, _choices, _save, METRICS
from site_planning.compare_circle_greedy import circle_greedy_sites
from site_planning.core import EvaluationConfig
from site_planning.diagnose_circle_k2 import _evaluate_sites
from site_planning.rt_value_learning import RTScorer
from site_planning.spatial_coverage_ppo import build_case, select_sites, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--coverage-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset-code", type=Path)
    p.add_argument("--rt-config", type=Path)
    p.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    p.add_argument("--proposals-file", type=Path)
    p.add_argument("--budgets", type=int, nargs="+", default=list(range(2, 8)))
    p.add_argument("--variants", nargs="+", choices=("scalar", "spatial"), default=["scalar", "spatial"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--episodes-per-update", type=int, default=16)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=.01)
    p.add_argument("--coarse-stride", type=int, default=4, help="4 gives 64x64 for 256x256 data")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning/spatial_coverage"))
    args = p.parse_args()
    for name in ("budgets", "variants", "seeds"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            p.error(f"Duplicate {name}")
    if (min(args.budgets) < 1 or min(args.seeds) < 0 or args.updates < 1
            or args.episodes_per_update < 2 or args.ppo_epochs < 1
            or args.coarse_stride < 1 or args.width < 1 or args.minibatch_size < 1
            or args.rt_samples_per_tx < 1 or args.learning_rate <= 0
            or args.entropy_coef < 0 or args.torch_threads < 1):
        p.error("Invalid experiment settings")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    torch.set_num_threads(args.torch_threads)
    proposals = json.loads(args.proposals_file.read_text(encoding="utf-8")) if args.proposals_file else None
    settings_record = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    overall = {"settings": settings_record, "budgets": {},
               "reward": "terminal RT planning_score minus existing network score; gamma=1",
               "inference": "geometry/circle site selection; greedy RT frequency on fixed sites; no site reranking",
               "cache": "RT maps on disk; ordered complete-plan rewards shared in memory per K",
               "baseline_note": "scalar is retrained with identical fixed-K, greedy-frequency, stepwise PPO settings"}
    for budget in args.budgets:
        original = json.loads((args.reference_dir / f"budget_{budget}" / "comparison.json").read_text(encoding="utf-8"))
        coverage = json.loads((args.coverage_dir / f"budget_{budget}" / "comparison.json").read_text(encoding="utf-8"))
        if (original["budget"] != budget or coverage["budget"] != budget
                or original["split"] != coverage["split"]
                or original["config"] != coverage["config"]
                or original["map_source"] != coverage["map_source"]):
            raise ValueError("Reference and radius calibration inputs differ")
        if original["map_source"] == "sionna" and args.dataset_code is None:
            p.error("--dataset-code is required for Sionna")
        config = original["config"]
        manifest = {g: [{"region": r["region"], "existing": r["existing"]}
                        for r in original["regions"][g]] for g in ("train", "test")}
        groups = _load_cases(manifest, args.data_root, EvaluationConfig(**config["evaluation"]),
                             int(config["channel_count"]), "manifest", original["map_source"],
                             args.dataset_code, args.rt_config, args.rt_samples_per_tx, proposals)
        radii = coverage["proxy_radius_m_by_type_and_height"]
        cases, baselines = {}, {}
        for group in ("train", "test"):
            if [row[0] for row in groups[group]] != original["split"][group]:
                raise ValueError("Region split changed")
            cases[group], baselines[group] = [], []
            for row, saved in zip(groups[group], original["regions"][group]):
                region, evaluator, existing, candidates, heights = row
                if candidates != saved["candidates"] or not np.array_equal(heights, saved["receiver_heights_m"]):
                    raise ValueError(f"Candidate pool/heights changed: {region}")
                _check_metrics(evaluator.evaluate(existing), saved["baseline"], region)
                greedy = saved["methods"]["greedy_two_stage"]
                _check_metrics(evaluator.evaluate(existing + _choices(greedy["added"])), greedy["metrics"], region)
                region_dir = args.data_root / region
                extent = float(json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))["extent_m"])
                case = build_case(evaluator, existing, candidates, budget, extent_m=extent,
                                  radii_m=radii, building_height=np.load(region_dir / "building_height_m.npy"),
                                  stride=args.coarse_stride, device=device)
                cases[group].append(case)
                circle = circle_greedy_sites(evaluator, existing, candidates, budget, case.profile)
                baselines[group].append({"region": region, "rt_greedy": greedy["metrics"],
                                         "circle_greedy": _evaluate_sites(evaluator, existing, circle)})
        result = {"budget": budget, "settings": settings_record, "split": original["split"],
                  "config": config, "map_source": original["map_source"],
                  "radii_m": radii, "baselines": baselines, "runs": {}, "summary": {}}
        scorer = RTScorer()
        for variant in args.variants:
            for seed in args.seeds:
                print(f"Starting K={budget} {variant} seed={seed}", flush=True)
                prior_cache_count = scorer.full_plans_evaluated
                policy, history = train(cases["train"], variant=variant, width=args.width,
                                        updates=args.updates, episodes_per_update=args.episodes_per_update,
                                        ppo_epochs=args.ppo_epochs, seed=seed,
                                        learning_rate=args.learning_rate, entropy_coef=args.entropy_coef,
                                        minibatch_size=args.minibatch_size, scorer=scorer)
                policy.eval()
                key = f"{variant}_seed_{seed}"
                root = args.output_dir / f"budget_{budget}"
                root.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": policy.state_dict(), "variant": variant,
                            "height_count": policy.height_count, "width": args.width,
                            "budget": budget, "radii_m": radii, "stride": args.coarse_stride,
                            "settings": settings_record, "train_regions": original["split"]["train"]}, root / f"{key}.pt")
                record = {"history": history, "regions": {}, "summary": {},
                          "new_reward_plans": scorer.full_plans_evaluated - prior_cache_count,
                          "parameter_count": sum(p.numel() for p in policy.parameters())}
                for group in ("train", "test"):
                    rows = []
                    for case, base in zip(cases[group], baselines[group]):
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        started = time.perf_counter()
                        indices = select_sites(policy, case)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        selection_s = time.perf_counter() - started
                        started = time.perf_counter()
                        final = _evaluate_sites(case.evaluator, case.existing, [case.candidates[i] for i in indices])
                        rows.append({"region": base["region"], **final,
                                     "selected_count": len(indices), "budget_complete": len(indices) == budget,
                                     "site_selection_s": selection_s,
                                     "frequency_and_evaluation_s": time.perf_counter() - started,
                                     "gain_over_circle_pp": 100 * (final["metrics"]["joint_coverage"]
                                                                  - base["circle_greedy"]["metrics"]["joint_coverage"])})
                        print(f"K={budget} {key} {group}/{base['region']}: "
                              f"SINR={100*final['metrics']['sinr_coverage']:.2f}% "
                              f"RSS={100*final['metrics']['rss_coverage']:.2f}% sites={len(indices)}", flush=True)
                    record["regions"][group] = rows
                    record["summary"][group] = {m: float(np.mean([r["metrics"][m] for r in rows])) for m in METRICS}
                result["runs"][key] = record
                for name in args.variants:
                    runs = [v for k, v in result["runs"].items() if k.startswith(name + "_seed_")]
                    if runs:
                        result["summary"][name] = {g: {m: {
                            "mean": float(np.mean([r["summary"][g][m] for r in runs])),
                            "std": float(np.std([r["summary"][g][m] for r in runs])),
                            "seed_count": len(runs)} for m in METRICS} for g in ("train", "test")}
                _save(root / "comparison.json", result)
                overall["budgets"][str(budget)] = result["summary"]
                _save(args.output_dir / "summary.json", overall)


if __name__ == "__main__":
    main()
