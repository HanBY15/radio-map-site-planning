"""Time serial and chunked GPU v4 training on one fixed training region."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch

from site_planning.build_v4_radiomap_manifest import validate_v4_split_manifest
from site_planning.compare_regions import _load_cases
from site_planning.core import EvaluationConfig
from site_planning.residual_lookahead_v4 import IncrementalEvaluator, train


def benchmark(problem, *, device, updates, episodes, k, top_m, seed, variants):
    rows = []
    cells = problem.valid.size
    for label, pair_chunk, frequency_chunk in [("serial", 0, 0), *variants]:
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            free_bytes, _ = torch.cuda.mem_get_info(device)
            estimated = pair_chunk*frequency_chunk*cells*8*5
            if pair_chunk and estimated > free_bytes:
                rows.append({"variant": label, "pair_chunk": pair_chunk,
                             "frequency_chunk": frequency_chunk,
                             "skipped": "estimated temporary memory exceeds free GPU memory"})
                continue
        start = time.perf_counter()
        try:
            train([problem], updates, episodes, 1, seed, device, k, k, top_m,
                  parallel=bool(pair_chunk), pair_chunk=max(1, pair_chunk),
                  frequency_chunk=max(1, frequency_chunk))
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter()-start
            peak = (torch.cuda.max_memory_allocated(device) if device.startswith("cuda")
                    else None)
            rows.append({"variant": label, "pair_chunk": pair_chunk,
                         "frequency_chunk": frequency_chunk, "seconds": elapsed,
                         "peak_gpu_bytes": peak})
        except torch.cuda.OutOfMemoryError:
            rows.append({"variant": label, "pair_chunk": pair_chunk,
                         "frequency_chunk": frequency_chunk, "skipped": "CUDA out of memory"})
        gc.collect()
    baseline = next((row["seconds"] for row in rows if row["variant"] == "serial"
                     and "seconds" in row), None)
    for row in rows:
        if baseline and "seconds" in row:
            row["speedup_vs_serial"] = baseline/row["seconds"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("evaluation.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--episodes-per-update", type=int, default=12)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", action="append", default=None,
                        help="PAIRxFREQ; repeatable, default 2x9,8x27,16x27")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/site_planning/v4_parallel_benchmark.json"))
    args = parser.parse_args()
    if args.updates<1 or args.episodes_per_update<1 or not 2<=args.k<=7:
        parser.error("Invalid benchmark size")
    variants = []
    for value in args.variant or ["2x9", "8x27", "16x27"]:
        try:
            pair, freq = map(int, value.lower().split("x"))
        except ValueError:
            parser.error(f"Invalid variant {value}; expected PAIRxFREQ")
        if pair<1 or not 1<=freq<=27:
            parser.error(f"Invalid variant {value}")
        variants.append((value, pair, freq))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if "radio_map_split" in manifest:
        info = manifest["radio_map_split"]
        raw = Path(info["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError("Frozen RadioMap split checksum mismatch")
        validate_v4_split_manifest(manifest, json.loads(raw)["regions"])
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    groups = _load_cases(manifest, args.data_root,
                         EvaluationConfig(**settings["evaluation"]), 3)
    region, evaluator, existing, candidates, _ = groups["train"][0]
    problem = IncrementalEvaluator(evaluator, existing, candidates)
    rows = benchmark(problem, device=args.device, updates=args.updates,
                     episodes=args.episodes_per_update, k=args.k,
                     top_m=args.top_m, seed=args.seed, variants=variants)
    result = {"region": region, "updates": args.updates,
              "episodes_per_update": args.episodes_per_update,
              "k": args.k, "top_m": args.top_m, "seed": args.seed,
              "device": args.device, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
