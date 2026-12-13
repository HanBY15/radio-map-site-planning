"""K=2 RT-ranked RSS pretraining followed by short PPO fine tuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from site_planning.compare_regions import _load_cases
from site_planning.compare_coverage_features import _check_metrics, _choices, _save
from site_planning.core import EvaluationConfig
from site_planning.diagnose_circle_k2 import _evaluate_sites
from site_planning.rt_rss_ppo import build_rss_case
from site_planning.rss_supervised import build_ranking_data, fit_supervised, fine_tune
from site_planning.spatial_coverage_ppo import select_sites


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--prior-result", type=Path, required=True,
                   help="Existing K=2 joint PPO comparison.json")
    p.add_argument("--prior-run", default="joint_seed_42")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset-code", type=Path)
    p.add_argument("--rt-config", type=Path)
    p.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning/rss_supervised"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--coarse-stride", type=int, default=8)
    p.add_argument("--extra-top-single", type=int, default=1)
    p.add_argument("--temperature", type=float, default=.02)
    p.add_argument("--supervised-epochs", type=int, default=100)
    p.add_argument("--ppo-updates", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--episodes-per-update", type=int, default=16)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch-threads", type=int, default=4)
    args = p.parse_args()
    if (min(args.width, args.coarse_stride, args.supervised_epochs, args.ppo_updates,
            args.eval_every, args.episodes_per_update, args.ppo_epochs,
            args.rt_samples_per_tx, args.torch_threads) < 1 or args.extra_top_single < 0
            or args.temperature <= 0 or args.seed < 0):
        p.error("Invalid training settings")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(args.torch_threads)
    reference = json.loads((args.reference_dir / "budget_2" / "comparison.json").read_text(encoding="utf-8"))
    prior = json.loads(args.prior_result.read_text(encoding="utf-8"))
    if (reference["budget"] != 2 or prior["budget"] != 2
            or reference["split"] != prior["split"]
            or reference["config"] != prior["config"]):
        raise ValueError("Prior PPO run does not match K=2 RT reference")
    if reference["map_source"] == "sionna" and args.dataset_code is None:
        p.error("--dataset-code required for Sionna")
    config = reference["config"]
    manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                        for row in reference["regions"][group]] for group in ("train", "test")}
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**config["evaluation"]),
                         int(config["channel_count"]), "manifest", reference["map_source"],
                         args.dataset_code, args.rt_config, args.rt_samples_per_tx)
    cases = {}
    for group in ("train", "test"):
        cases[group] = []
        for row, saved in zip(groups[group], reference["regions"][group]):
            region, evaluator, existing, candidates, heights = row
            if (region != saved["region"] or candidates != saved["candidates"]
                    or not np.array_equal(heights, saved["receiver_heights_m"])):
                raise ValueError(f"Candidate pool or heights changed: {region}")
            _check_metrics(evaluator.evaluate(existing), saved["baseline"], region)
            greedy = saved["methods"]["greedy_two_stage"]
            _check_metrics(evaluator.evaluate(existing + _choices(greedy["added"])),
                           greedy["metrics"], region)
            region_dir = args.data_root / region
            extent = float(json.loads((region_dir / "scene_manifest.json").read_text(encoding="utf-8"))["extent_m"])
            case = build_rss_case(evaluator, existing, candidates, 2, extent_m=extent,
                                  building_height=np.load(region_dir / "building_height_m.npy"),
                                  stride=args.coarse_stride, device=device)
            cases[group].append(case)
    greedy_first = [r["methods"]["greedy_two_stage"]["added"][0]["site_id"]
                    for r in reference["regions"]["train"]]
    old_rows = prior["runs"][args.prior_run]["regions"]["train"]
    model_first = [r["sites"][0] for r in old_rows]
    if [r["region"] for r in old_rows] != reference["split"]["train"]:
        raise ValueError("Prior PPO train region order differs")
    output = args.output_dir
    ranking = build_ranking_data(cases["train"], greedy_first, model_first,
                                 output / "ranking_data.json",
                                 extra_top_single=args.extra_top_single)
    diagnostic = []
    for index, row in enumerate(ranking["regions"]):
        for first in row["second_scores"]:
            options = row["second_scores"][first]
            prior_second = (old_rows[index]["sites"][1]
                            if old_rows[index]["sites"][0] == first else None)
            diagnostic.append({"region": reference["split"]["train"][index], "first": first,
                               "best_second": max(options, key=options.get),
                               "best_score": max(options.values()),
                               "prior_second": prior_second,
                               "prior_second_rank": (1 + sum(v > options[prior_second]
                                    for v in options.values()) if prior_second in options else None),
                               "prior_second_gap": (max(options.values()) - options[prior_second]
                                    if prior_second in options else None)})
    supervised, supervised_history = fit_supervised(
        cases["train"], ranking, width=args.width, seed=args.seed,
        epochs=args.supervised_epochs, temperature=args.temperature)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": supervised.state_dict(), "width": args.width,
                "stride": args.coarse_stride, "seed": args.seed}, output / "supervised.pt")
    tuned, best, checkpoints, ppo_history = fine_tune(
        cases["train"], supervised, updates=args.ppo_updates,
        eval_every=args.eval_every, seed=args.seed, output_dir=output,
        episodes_per_update=args.episodes_per_update, ppo_epochs=args.ppo_epochs)
    result = {"settings": {k: str(v) if isinstance(v, Path) else v
                            for k, v in vars(args).items()},
              "split": reference["split"], "diagnostic": diagnostic,
              "supervised_history": supervised_history, "ppo_history": ppo_history,
              "best": best, "checkpoints": checkpoints, "regions": {}}
    for group in ("train", "test"):
        rows = []
        for case, old, saved in zip(cases[group], prior["runs"][args.prior_run]["regions"][group],
                                    reference["regions"][group]):
            methods = {}
            for name, policy in (("supervised", supervised), ("supervised_ppo", tuned)):
                indices = select_sites(policy, case)
                methods[name] = _evaluate_sites(case.evaluator, case.existing,
                                                 [case.candidates[i] for i in indices])
            rows.append({"region": saved["region"], "methods": methods,
                         "prior_joint_ppo": old["metrics"],
                         "rt_greedy": saved["methods"]["greedy_two_stage"]["metrics"]})
            print(f"{group}/{saved['region']}: supervised="
                  f"{100*methods['supervised']['metrics']['sinr_coverage']:.2f}% "
                  f"fine_tuned={100*methods['supervised_ppo']['metrics']['sinr_coverage']:.2f}%",
                  flush=True)
        result["regions"][group] = rows
    _save(output / "comparison.json", result)


if __name__ == "__main__":
    main()
