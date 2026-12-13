"""Train three ordered-combination scorers and audit a small RT shortlist."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from site_planning.compare_regions import _load_cases
from site_planning.compare_coverage_features import _check_metrics, _choices, _save
from site_planning.core import EvaluationConfig
from site_planning.rt_rss_ppo import build_rss_case
from site_planning.combination_scorer import (LabelStore, legal_pairs, split_pairs,
    train_ensemble, predict, acquire, audit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset-code", type=Path)
    p.add_argument("--rt-config", type=Path)
    p.add_argument("--rt-samples-per-tx", type=int, default=1000000)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/site_planning/combination_scorer"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--coarse-stride", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--initial-pairs", type=int, default=64)
    p.add_argument("--validation-groups", type=int, default=12)
    p.add_argument("--rounds", type=int, default=2, help="Additional fit rounds after RT acquisition")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--uncertain", type=int, default=5)
    p.add_argument("--random", type=int, default=5)
    p.add_argument("--test-top", type=int, default=5)
    p.add_argument("--penalty", type=float, default=1.)
    p.add_argument("--overestimate-tolerance", type=float, default=.02)
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch-threads", type=int, default=4)
    args = p.parse_args()
    if (min(args.epochs, args.width, args.coarse_stride, args.batch_size, args.initial_pairs,
            args.validation_groups, args.test_top, args.torch_threads, args.rt_samples_per_tx) < 1
            or min(args.seed, args.rounds, args.top, args.uncertain, args.random) < 0
            or args.top + args.uncertain + args.random == 0
            or args.penalty < 0 or args.overestimate_tolerance < 0):
        p.error("Invalid scorer settings")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(args.torch_threads)
    reference = json.loads((args.reference_dir / "budget_2" / "comparison.json").read_text(encoding="utf-8"))
    if reference["budget"] != 2:
        raise ValueError("Expected K=2 reference")
    if not reference['split']['train'] or not reference['split']['test']:
        raise ValueError('Both train and test regions are required')
    if set(reference['split']['train']) & set(reference['split']['test']):
        raise ValueError('Train and test regions must be disjoint')
    if reference["map_source"] == "sionna" and args.dataset_code is None:
        p.error("--dataset-code required for Sionna")
    config = reference["config"]
    manifest = {group: [{"region": row["region"], "existing": row["existing"]}
                        for row in reference["regions"][group]] for group in ("train", "test")}
    groups = _load_cases(manifest, args.data_root, EvaluationConfig(**config["evaluation"]),
                         config["channel_count"], "manifest", reference["map_source"],
                         args.dataset_code, args.rt_config, args.rt_samples_per_tx)
    cases, stores, pair_sets = {}, {}, {}
    result = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "split": reference["split"], "label_definition": "K=2 complete ordered plan; fixed greedy frequency",
              "rounds": [], "test": [], "baselines": reference["regions"],
              "warning": "Retrospective validation checks are not guarantees on arbitrary new plans"}
    for group in ("train", "test"):
        cases[group], stores[group], pair_sets[group] = [], [], []
        if [r[0] for r in groups[group]] != reference["split"][group]:
            raise ValueError("Reference region split changed")
        for row, saved in zip(groups[group], reference["regions"][group]):
            region, evaluator, existing, candidates, heights = row
            if candidates != saved["candidates"] or not np.array_equal(heights, saved["receiver_heights_m"]):
                raise ValueError(f"Changed candidates/grid: {region}")
            _check_metrics(evaluator.evaluate(existing), saved["baseline"], region)
            greedy = saved["methods"]["greedy_two_stage"]
            _check_metrics(evaluator.evaluate(existing + _choices(greedy["added"])), greedy["metrics"], region)
            directory = args.data_root / region
            scene = json.loads((directory / "scene_manifest.json").read_text(encoding="utf-8"))
            case = build_rss_case(evaluator, existing, candidates, 2, extent_m=scene["extent_m"],
                                  building_height=np.load(directory / "building_height_m.npy"),
                                  stride=args.coarse_stride, device=device)
            cases[group].append(case)
            stores[group].append(LabelStore(args.output_dir / "labels" / f"{region}.json", case))
            pair_sets[group].append(legal_pairs(case))
    pools, reserved, eligible = [], [], []
    if len({case.valid.shape[0] for group in cases.values() for case in group}) != 1:
        raise ValueError('All regions must use the same receiver height count')
    for index, (case, pairs, store) in enumerate(zip(cases["train"], pair_sets["train"], stores["train"])):
        available, heldout = split_pairs(pairs, args.validation_groups, args.seed+index)
        rng = np.random.default_rng(args.seed+index)
        initial = [available[i] for i in rng.permutation(len(available))[:args.initial_pairs]]
        greedy = reference["regions"]["train"][index]["methods"]["greedy_two_stage"]["added"]
        if len(greedy) == 2:
            pair = tuple(case.candidates.index(r["site_id"]) for r in greedy)
            if pair in available and pair not in initial:
                initial.append(pair)
        for number, pair in enumerate(initial):
            store.evaluate(pair)
            if (number+1) % 10 == 0:
                print(f"Initial RT labels region {index+1}: {number+1}/{len(initial)}", flush=True)
        pools.append(initial)
        eligible.append(available)
        reserved.append(heldout)
    started = time.perf_counter()
    for round_index in range(args.rounds + 1):
        models, history = train_ensemble(cases["train"], pools, stores["train"],
                                         epochs=args.epochs, width=args.width,
                                         batch_size=args.batch_size, seed=args.seed)
        record = {"round": round_index, "training_pairs": [len(p) for p in pools],
                  "history": history, "validation": [], "acquisition": []}
        for index, (case, store) in enumerate(zip(cases["train"], stores["train"])):
            check = audit(models, case, reserved[index], store, args.overestimate_tolerance)
            check["region"] = reference["split"]["train"][index]
            record["validation"].append(check)
            if round_index < args.rounds:
                known = set(pools[index])
                unseen = [pair for pair in eligible[index] if pair not in known]
                mean, std = predict(models, case, unseen)
                selected = acquire(unseen, mean, std, top=args.top, uncertain=args.uncertain,
                                    random=args.random, penalty=args.penalty,
                                    seed=args.seed + round_index*100 + index)
                rows = []
                for pair, predicted, spread, reason in selected:
                    actual = store.evaluate(pair)
                    rows.append({"pair": pair, "predicted": predicted, "std": spread,
                                 "reason": reason, "actual": actual,
                                 "overestimate": predicted-actual["score"]})
                    pools[index].append(pair)
                record["acquisition"].append({"region": check["region"], "rows": rows})
            print(f"Round {round_index} {check['region']}: validation MAE={check['mae']:.4f} "
                  f"overestimate_p95={check['overestimate_p95']:.4f}", flush=True)
        result["rounds"].append(record)
        result["elapsed_training_audit_s"] = time.perf_counter()-started
        _save(args.output_dir / "comparison.json", result)
    for index, model in enumerate(models):
        torch.save({"state_dict": model.state_dict(), "width": model.width,
                    "heights": model.heights, "stride": args.coarse_stride,
                    "label_fingerprints": [s.data["fingerprint"] for s in stores["train"]],
                    "train_regions": reference["split"]["train"], "seed": args.seed+index},
                   args.output_dir / f"scorer_{index}.pt")
    # Test labels never participate in model fitting or acquisition feedback.
    for index, (case, pairs, store) in enumerate(zip(cases["test"], pair_sets["test"], stores["test"])):
        mean, std = predict(models, case, pairs)
        top_indices = np.argsort(-(mean-args.penalty*std))[:args.test_top]
        shortlist = [pairs[i] for i in top_indices]
        evaluated = [store.evaluate(pair) for pair in shortlist]
        random_ids = np.random.default_rng(args.seed+index).permutation(len(pairs))[:2*args.validation_groups]
        random_audit = audit(models, case, [pairs[i] for i in random_ids], store,
                             args.overestimate_tolerance)
        entry = {"region": reference["split"]["test"][index],
                 "direct_predicted_choice": evaluated[0],
                 "rt_shortlist_best": max(evaluated, key=lambda r: r["score"]),
                 "shortlist": [{"pair": list(pairs[i]), "predicted": float(mean[i]),
                                "std": float(std[i]), "actual": row}
                               for i, row in zip(top_indices, evaluated)],
                 "random_audit": random_audit,
                 "note": "Shortlist best is not a global optimum; report separately from direct choice"}
        result["test"].append(entry)
        print(f"{entry['region']}: direct SINR={100*evaluated[0]['metrics']['sinr_coverage']:.2f}% "
              f"RT shortlist SINR={100*entry['rt_shortlist_best']['metrics']['sinr_coverage']:.2f}%", flush=True)
    result["new_rt_label_evaluations"] = {g: [s.new_evaluations for s in stores[g]] for g in stores}
    _save(args.output_dir / "comparison.json", result)


if __name__ == "__main__":
    main()
