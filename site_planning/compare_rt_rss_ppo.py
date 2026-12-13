"""Compare binary RT coverage and continuous RT RSS as PPO site inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from site_planning.compare_regions import _load_cases
from site_planning.compare_coverage_features import _check_metrics, _choices, _save, METRICS
from site_planning.core import EvaluationConfig
from site_planning.diagnose_circle_k2 import _evaluate_sites
from site_planning.rt_rss_ppo import build_rss_case, RSSPolicy
from site_planning.rt_value_learning import RTScorer
from site_planning.spatial_coverage_ppo import select_sites, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset-code", type=Path)
    p.add_argument("--rt-config", type=Path)
    p.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    p.add_argument("--proposals-file", type=Path)
    p.add_argument("--budgets", nargs="+", type=int, default=[2])
    p.add_argument("--variants", nargs="+", choices=("binary", "rss", "joint", "joint_gain"), default=["joint"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--circle-greedy-result", type=Path,
                   help="Saved circle-greedy comparison; read-only baseline")
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--episodes-per-update", type=int, default=16)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--entropy-coef", type=float, default=.01)
    p.add_argument("--coarse-stride", type=int, default=8)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning/rt_rss_ppo"))
    args = p.parse_args()
    if (any(not getattr(args, x) or len(set(getattr(args, x))) != len(getattr(args, x))
            for x in ("budgets", "variants", "seeds"))
            or min(args.budgets) < 1 or min(args.seeds) < 0
            or min(args.updates, args.ppo_epochs, args.minibatch_size, args.coarse_stride,
                   args.width, args.rt_samples_per_tx, args.torch_threads) < 1
            or args.episodes_per_update < 2 or args.learning_rate <= 0 or args.entropy_coef < 0):
        p.error("Invalid experiment settings")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(args.torch_threads)
    proposals = json.loads(args.proposals_file.read_text(encoding="utf-8")) if args.proposals_file else None
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if args.circle_greedy_result and not args.circle_greedy_result.exists():
        p.error(f"Saved circle-greedy baseline missing: {args.circle_greedy_result}")
    circle = (json.loads(args.circle_greedy_result.read_text(encoding="utf-8"))
              if args.circle_greedy_result else None)
    overall = {"settings": settings, "budgets": {},
               "input": "candidate RT maps at training and inference; sector/height preserved",
               "reward": "joint/joint_gain: prefix RT increments and gamma=1; legacy variants: terminal gain",
               "inference": "direct PPO site choice, then greedy RT frequency; no RT site rerank"}
    for budget in args.budgets:
        reference = json.loads((args.reference_dir / f"budget_{budget}" / "comparison.json").read_text(encoding="utf-8"))
        if reference["budget"] != budget:
            raise ValueError("Budget mismatch")
        circle_rows = None
        if circle is not None and str(budget) not in circle.get("budgets", {}):
            raise ValueError(f"Saved circle-greedy baseline missing K={budget}")
        if circle is not None:
            entry = circle["budgets"][str(budget)]
            if entry["split"] != reference["split"]:
                raise ValueError("Saved circle-greedy region split differs")
            circle_rows = entry["regions"]
        if reference["map_source"] == "sionna" and not args.dataset_code:
            p.error("--dataset-code required for Sionna")
        config = reference["config"]
        manifest = {group: [{"region": r["region"], "existing": r["existing"]}
                            for r in reference["regions"][group]] for group in ("train", "test")}
        groups = _load_cases(manifest, args.data_root, EvaluationConfig(**config["evaluation"]),
                             int(config["channel_count"]), "manifest", reference["map_source"],
                             args.dataset_code, args.rt_config, args.rt_samples_per_tx, proposals)
        cases, baselines = {}, {}
        for group in ("train", "test"):
            if [r[0] for r in groups[group]] != reference["split"][group]:
                raise ValueError("Region split mismatch")
            cases[group], baselines[group] = [], []
            for row_index, (row, saved) in enumerate(zip(groups[group], reference["regions"][group])):
                region, evaluator, existing, candidates, heights = row
                if candidates != saved["candidates"] or not np.array_equal(heights, saved["receiver_heights_m"]):
                    raise ValueError(f"Candidate pool/heights changed: {region}")
                _check_metrics(evaluator.evaluate(existing), saved["baseline"], region)
                greedy = saved["methods"]["greedy_two_stage"]
                _check_metrics(evaluator.evaluate(existing + _choices(greedy["added"])), greedy["metrics"], region)
                region_dir = args.data_root / region
                extent = float(json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))["extent_m"])
                case = build_rss_case(evaluator, existing, candidates, budget, extent_m=extent,
                                      building_height=np.load(region_dir / "building_height_m.npy"),
                                      stride=args.coarse_stride, device=device)
                cases[group].append(case)
                baseline = {"region": region, "rt_greedy": greedy["metrics"]}
                if circle_rows is not None:
                    prior = circle_rows[group][row_index]
                    if prior["region"] != region:
                        raise ValueError("Saved circle-greedy region order differs")
                    baseline["circle_greedy"] = prior["methods"][
                        "circle_greedy_sites_greedy_frequency"]["metrics"]
                baselines[group].append(baseline)
        result = {"budget": budget, "split": reference["split"], "settings": settings,
                  "config": config, "baselines": baselines, "runs": {}, "summary": {}}
        scorer = RTScorer()
        for variant in args.variants:
            for seed in args.seeds:
                print(f"Starting K={budget} {variant} seed={seed}", flush=True)
                prior = scorer.full_plans_evaluated
                policy, history = train(cases["train"], variant=variant, width=args.width,
                                        updates=args.updates, episodes_per_update=args.episodes_per_update,
                                        ppo_epochs=args.ppo_epochs, seed=seed,
                                        learning_rate=args.learning_rate, entropy_coef=args.entropy_coef,
                                        minibatch_size=args.minibatch_size, scorer=scorer,
                                        policy_factory=RSSPolicy,
                                        reward_mode="incremental" if variant in {"joint", "joint_gain"} else "terminal")
                policy.eval()
                key = f"{variant}_seed_{seed}"
                root = args.output_dir / f"budget_{budget}"
                root.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": policy.state_dict(), "variant": variant,
                            "height_count": policy.height_count, "width": args.width,
                            "budget": budget, "stride": args.coarse_stride,
                            "settings": settings, "train_regions": reference["split"]["train"]},
                           root / f"{key}.pt")
                record = {"history": history, "regions": {}, "summary": {},
                          "new_reward_plans": scorer.full_plans_evaluated - prior,
                          "parameter_count": sum(x.numel() for x in policy.parameters())}
                for group in ("train", "test"):
                    rows = []
                    for case, base in zip(cases[group], baselines[group]):
                        if device.type == "cuda": torch.cuda.synchronize(device)
                        started = time.perf_counter()
                        indices = select_sites(policy, case)
                        if device.type == "cuda": torch.cuda.synchronize(device)
                        selection_s = time.perf_counter() - started
                        started = time.perf_counter()
                        final = _evaluate_sites(case.evaluator, case.existing,
                                                [case.candidates[i] for i in indices])
                        rows.append({"region": base["region"], **final,
                                     "budget_complete": len(indices) == budget,
                                     "site_selection_s": selection_s,
                                     "frequency_and_evaluation_s": time.perf_counter() - started,
                                     "gain_over_rt_greedy_pp": 100*(final["metrics"]["joint_coverage"]
                                                                   - base["rt_greedy"]["joint_coverage"]),
                                     "gain_over_circle_greedy_pp": (100*(final["metrics"]["joint_coverage"]
                                         - base["circle_greedy"]["joint_coverage"])
                                         if "circle_greedy" in base else None)})
                        print(f"K={budget} {key} {group}/{base['region']}: "
                              f"SINR={100*final['metrics']['sinr_coverage']:.2f}% "
                              f"RSS={100*final['metrics']['rss_coverage']:.2f}%", flush=True)
                    record["regions"][group] = rows
                    record["summary"][group] = {m: float(np.mean([r["metrics"][m] for r in rows])) for m in METRICS}
                result["runs"][key] = record
                variant_runs = [r for k, r in result["runs"].items()
                                if k.startswith(variant + "_seed_")]
                result["summary"][variant] = {
                    group: {metric: {"mean": float(np.mean(values)),
                                     "std": float(np.std(values)),
                                     "seed_count": len(values)}
                            for metric in METRICS
                            for values in [[r["summary"][group][metric] for r in variant_runs]]}
                    for group in ("train", "test")}
                _save(root / "comparison.json", result)
                overall["budgets"][str(budget)] = result["summary"]
                _save(args.output_dir / "summary.json", overall)


if __name__ == "__main__":
    main()
