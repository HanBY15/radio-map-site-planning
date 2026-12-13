"""Benchmark one RT site, Radio Unfolding maps, greedy, and Beam/Swap/refine.

Each stage runs in its own process. Requires psutil; GPU metrics use nvidia-smi
when available. Run from the repository root, or pass absolute paths.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def mark_phase(path: Path | None, name: str):
    if path is not None:
        path.write_text(name, encoding="utf-8")


def rt_worker(args):
    """Use the external dataset generator, timing RadioMapSolver calls separately."""
    import importlib.util
    from sionna.rt import RadioMapSolver

    generator = args.rt_config.resolve().parent.parent / "generate_rss.py"
    spec = importlib.util.spec_from_file_location("benchmark_generate_rss", generator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = RadioMapSolver.__call__
    solver_seconds = 0.0
    calls = 0
    mark_phase(args.phase_file, "rt_setup_io")
    started = time.perf_counter()

    def measured(self, *positional, **keyword):
        nonlocal solver_seconds, calls
        mark_phase(args.phase_file, "rt_solver")
        begin = time.perf_counter()
        try:
            result = original(self, *positional, **keyword)
            np.asarray(result.rss, dtype=np.float32)  # materialize lazy GPU work
            return result
        finally:
            solver_seconds += time.perf_counter() - begin
            calls += 1
            mark_phase(args.phase_file, "rt_setup_io")

    RadioMapSolver.__call__ = measured
    try:
        module.generate(args.data_root / args.region, args.rt_config,
                        samples_override=args.rt_samples_per_tx,
                        site_ids=None if args.rt_all_candidates else {args.site},
                        output_override=args.output_dir / "rt_generated")
    finally:
        RadioMapSolver.__call__ = original
    elapsed = time.perf_counter() - started
    print(json.dumps({"stage": "sionna_rt", "solver_calls": calls,
                      "substage_seconds": {"rt_solver": solver_seconds,
                                           "rt_setup_io": elapsed - solver_seconds},
                      "compute_only_seconds": solver_seconds}), flush=True)


def case(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    item = next((x for x in manifest["test"] if x["region"] == args.region), None)
    if item is None:
        raise ValueError(f"{args.region} is absent from manifest test cases")
    return item


def radiomap_phased_worker(args, existing_ids):
    import torch
    import radio_unfolding.bootstrap  # noqa: F401
    from radio_unfolding.registry import REGISTRY
    from radio_unfolding.three_sector import ThreeSectorRSSDataset

    torch.set_num_threads(args.threads)
    mark_phase(args.phase_file, "radiomap_preprocess")
    started = time.perf_counter()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    params = payload["config"]["data"]["params"]
    dataset = ThreeSectorRSSDataset(
        root=str(args.data_root), split="val", split_manifest_path=str(args.split),
        selected_regions=[args.region], inference_only=True, validity_mode="geometry",
        rss_range_dbm=params.get("rss_range_dbm", (-160, -30)),
        building_height_scale_m=params.get("building_height_scale_m", 50),
        los_mode=params.get("los_mode", "raytrace"),
        antenna_gain_enabled=params.get("antenna_gain_enabled", True))
    indices = {(path.stem, sector): i for i, (path, sector) in enumerate(dataset.samples)}
    sites = sorted({site for site, _ in indices} - existing_ids)
    samples = [(site, sector, dataset.input_only(indices[site, sector]))
               for site in sites for sector in range(3)]
    model = REGISTRY.build("model", payload["config"]["model"]).to(args.device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    lo, hi = map(float, params.get("rss_range_dbm", (-160, -30)))
    preprocessing = time.perf_counter() - started
    mark_phase(args.phase_file, "radiomap_compute")
    started = time.perf_counter()
    groups = {}
    with torch.inference_mode():
        for site, sector, sample in samples:
            features = {key: value.unsqueeze(0).to(args.device)
                        for key, value in sample.items() if isinstance(value, torch.Tensor)}
            predicted = model(features).prediction[0, 0].float().cpu().numpy()
            dbm = lo + np.clip(predicted, 0, 1) * (hi - lo)
            visible = sample["valid_mask"][0].numpy().astype(bool) & (dbm > lo + 1e-4)
            power = np.where(visible, 10 ** ((dbm - 30) / 10), 0).astype(np.float32)
            groups.setdefault(site, {})[sector] = (power, visible)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    computing = time.perf_counter() - started
    mark_phase(args.phase_file, "radiomap_postprocess")
    started = time.perf_counter()
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.cache, **{
        f"{site}_{kind}": np.stack([parts[s][index] for s in range(3)])
        for site, parts in groups.items()
        for kind, index in (("power", 0), ("hit", 1))})
    postprocessing = time.perf_counter() - started
    print(json.dumps({"stage": "radiomap", "sites": len(sites),
                      "sector_maps": 3 * len(sites),
                      "substage_seconds": {"radiomap_preprocess": preprocessing,
                                           "radiomap_compute": computing,
                                           "radiomap_postprocess": postprocessing},
                      "compute_only_seconds": computing}), flush=True)


def worker(args):
    from site_planning.core import (Choice, CoverageEvaluator, EvaluationConfig,
                                    NpzMapProvider, SiteMaps)
    from site_planning.residual_lookahead_v4 import IncrementalEvaluator, greedy_plan
    from site_planning.residual_lookahead_v4 import MarginalOnlyPolicy, beam_plan, one_swap
    from site_planning.validate_spatial_mappo import refine_channels

    item = case(args)
    existing = [Choice(x["site_id"], tuple(x["channel"])) for x in item["existing"]]
    if args.stage == "radiomap":
        radiomap_phased_worker(args, {x.site_id for x in existing})
        return
    mark_phase(args.phase_file, "planning_setup")
    rt_maps, geometry, _ = NpzMapProvider(args.data_root / args.region).load()
    candidates = sorted(set(rt_maps) - {x.site_id for x in existing})

    if args.map_source == "radiomap":
        with np.load(args.cache) as data:
            maps = {site: SiteMaps(site, data[f"{site}_power"], data[f"{site}_hit"])
                    for site in candidates}
        maps.update({x.site_id: rt_maps[x.site_id] for x in existing})
    else:
        maps = rt_maps
    scene = json.loads((args.data_root / args.region / "scene_manifest.json").read_text())
    info = {s["site_id"]: s for s in scene["sites"]}
    config = EvaluationConfig(**json.loads(args.evaluation.read_text(encoding="utf-8"))["evaluation"])
    evaluator = CoverageEvaluator(maps, geometry, config, 3, info)
    problem = IncrementalEvaluator(evaluator, existing, candidates)
    if args.stage == "greedy":
        mark_phase(args.phase_file, "greedy_search")
        started = time.perf_counter()
        plan = greedy_plan(problem, args.k)
        parts = {"greedy_search": time.perf_counter() - started}
    else:
        mark_phase(args.phase_file, "beam_search")
        started = time.perf_counter()
        beam = beam_plan(problem, MarginalOnlyPolicy(), args.k, args.device,
                         width=args.beam_width, beta=0., top_m=args.top_m)
        parts = {"beam_search": time.perf_counter() - started}
        mark_phase(args.phase_file, "one_swap")
        started = time.perf_counter()
        swapped = one_swap(problem, beam)
        parts["one_swap"] = time.perf_counter() - started
        mark_phase(args.phase_file, "frequency_refine")
        started = time.perf_counter()
        plan = refine_channels(evaluator, swapped, len(existing))
        parts["frequency_refine"] = time.perf_counter() - started
    mark_phase(args.phase_file, "reporting")
    record = {"stage": args.stage, "region": args.region, "k": args.k,
              "map_source": args.map_source, "planning_score": evaluator.planning_score(plan),
              "joint_coverage": evaluator.evaluate(plan)["joint_coverage"],
              "sites": [x.site_id for x in plan[len(existing):]],
              "substage_seconds": parts, "compute_only_seconds": sum(parts.values())}
    print(json.dumps(record), flush=True)


def gpu_sample(pid_set: set[int], gpu_index: int):
    if shutil.which("nvidia-smi") is None:
        return None
    result = {}
    try:
        app = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                              "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=3, check=True)
        memory = 0.0
        for line in app.stdout.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) >= 2 and int(fields[0]) in pid_set:
                memory += float(fields[1])
        result["process_gpu_memory_mib"] = memory
    except (OSError, ValueError, subprocess.SubprocessError):
        result["process_gpu_memory_mib"] = None
    try:
        device = subprocess.run(["nvidia-smi", "--id", str(gpu_index),
                                 "--query-gpu=utilization.gpu,memory.used",
                                 "--format=csv,noheader,nounits"], capture_output=True,
                                text=True, timeout=3, check=True)
        first = device.stdout.splitlines()[0].split(",")
        result["device_gpu_util_percent"] = float(first[0])
        result["device_gpu_memory_mib"] = float(first[1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        result["device_gpu_util_percent"] = None
        result["device_gpu_memory_mib"] = None
    return result


def summarize(values):
    valid = [x for x in values if x is not None]
    return {"mean": float(np.mean(valid)), "peak": float(np.max(valid))} if valid else None


def summarize_runs(rows):
    def stats(values):
        values = [float(x) for x in values if x is not None]
        if not values:
            return None
        return {"mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "min": float(np.min(values)), "max": float(np.max(values)),
                "count": len(values)}

    keys = ("cpu_percent_one_core", "rss_mib", "process_gpu_memory_mib",
            "device_gpu_util_percent", "device_gpu_memory_mib")
    resources = {key: {
        "run_mean": stats([r["resources"][key]["mean"] if r["resources"][key] else None
                           for r in rows]),
        "run_peak": stats([r["resources"][key]["peak"] if r["resources"][key] else None
                           for r in rows])} for key in keys}
    phases = sorted({phase for row in rows for phase in row.get("phase_resources", {})})
    phase_resources = {phase: {key: {
        "run_mean": stats([row["phase_resources"][phase][key]["mean"]
                           if row.get("phase_resources", {}).get(phase, {}).get(key) else None
                           for row in rows]),
        "run_peak": stats([row["phase_resources"][phase][key]["peak"]
                           if row.get("phase_resources", {}).get(phase, {}).get(key) else None
                           for row in rows])} for key in keys} for phase in phases}
    substages = sorted({key for r in rows if r.get("result")
                        for key in (r["result"].get("substage_seconds") or {})})
    return {"successful_runs": sum(r["returncode"] == 0 for r in rows),
            "wall_seconds": stats([r["wall_seconds"] for r in rows if r["returncode"] == 0]),
            "resources": resources,
            "phase_resources": phase_resources,
            "compute_only_seconds": stats([r["result"].get("compute_only_seconds")
                                           for r in rows if r.get("result")]),
            "planning_score": stats([r["result"].get("planning_score")
                                     for r in rows if r.get("result")]),
            "joint_coverage": stats([r["result"].get("joint_coverage")
                                     for r in rows if r.get("result")]),
            "substage_seconds": {key: stats([
                (r["result"].get("substage_seconds") or {}).get(key)
                for r in rows if r.get("result")]) for key in substages}}


def monitor(command, interval, gpu_index, phase_file=None):
    import psutil

    start = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, text=True)
        parent = psutil.Process(process.pid)
        samples = []
        while process.poll() is None:
            try:
                children = [parent] + parent.children(recursive=True)
                for child in children:
                    child.cpu_percent(None)
                time.sleep(interval)
                active = [c for c in children if c.is_running()]
                memory = sum(c.memory_info().rss for c in active) / 2**20
                cpu = sum(c.cpu_percent(None) for c in active)
                gpu = gpu_sample({c.pid for c in active}, gpu_index)
                phase = phase_file.read_text(encoding="utf-8").strip() if phase_file and phase_file.exists() else "startup"
                samples.append({"phase": phase, "cpu_percent_one_core": cpu, "rss_mib": memory,
                                **(gpu or {})})
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                time.sleep(interval)
        process.wait()
        log.seek(0)
        stdout = log.read()
    elapsed = time.perf_counter() - start
    metrics = {key: summarize([s.get(key) for s in samples]) for key in
               ("cpu_percent_one_core", "rss_mib", "process_gpu_memory_mib",
                "device_gpu_util_percent", "device_gpu_memory_mib")}
    phase_metrics = {phase: {key: summarize([s.get(key) for s in samples
                                             if s["phase"] == phase]) for key in metrics}
                     for phase in sorted({s["phase"] for s in samples})}
    last_json = None
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                last_json = json.loads(line)
            except json.JSONDecodeError:
                pass
    return {"returncode": process.returncode, "wall_seconds": elapsed,
            "samples": len(samples), "resources": metrics,
            "phase_resources": phase_metrics,
            "result": last_json, "stdout_tail": stdout[-2500:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("rt", "radiomap", "greedy", "proposed"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--cache", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--phase-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--region", default="amsterdam_west")
    parser.add_argument("--site", default="road_3", help="Site for single-site RT timing")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--map-source", choices=("radiomap", "rt"), default="radiomap")
    parser.add_argument("--data-root", type=Path, default=ROOT / "three_sector_dataset/artifacts")
    parser.add_argument("--manifest", type=Path, default=ROOT /
                        "site_planning/outputs/site_planning/v4_radiomap_regions.json")
    parser.add_argument("--split", type=Path, default=ROOT /
                        "site_planning/outputs/site_planning/v4_radiomap_split.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT /
                        "site_planning/outputs/three_sector_planning_finetune/best.pt")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "site_planning/evaluation.json")
    parser.add_argument("--rt-config", type=Path, default=ROOT /
                        "three_sector_dataset/configs/generation_baseline.yaml")
    parser.add_argument("--rt-samples-per-tx", type=int, default=1_000_000)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--gpu-index", type=int, default=0,
                        help="Physical nvidia-smi GPU index for device utilization")
    parser.add_argument("--skip-rt", action="store_true")
    parser.add_argument("--rt-all-candidates", action="store_true",
                        help="Time fresh RT generation for every site in the region")
    parser.add_argument("--output-dir", type=Path, default=ROOT /
                        "site_planning/outputs/site_planning/pipeline_benchmark")
    args = parser.parse_args()
    if args.stage:
        if args.stage == "rt":
            rt_worker(args)
        else:
            worker(args)
        return
    if args.k < 1 or args.interval <= 0 or args.repeats < 1:
        parser.error("--k, --interval and --repeats must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache = args.output_dir / f"{args.region}_predicted.npz"
    args.phase_file = args.output_dir / "current_phase.txt"
    common = ["--region", args.region, "--k", str(args.k),
              "--map-source", args.map_source, "--data-root", str(args.data_root),
              "--manifest", str(args.manifest), "--split", str(args.split),
              "--checkpoint", str(args.checkpoint), "--evaluation", str(args.evaluation),
              "--device", args.device, "--threads", str(args.threads),
              "--top-m", str(args.top_m), "--beam-width", str(args.beam_width),
              "--cache", str(args.cache), "--phase-file", str(args.phase_file)]
    commands = {}
    if not args.skip_rt:
        rt_generator = args.rt_config.resolve().parent.parent / "generate_rss.py"
        if not rt_generator.is_file():
            parser.error(f"Sionna-RT generator not found: {rt_generator}")
        rt_command = [sys.executable, "-m", "site_planning.benchmark_pipeline",
                      "--stage", "rt", *common, "--rt-config", str(args.rt_config),
                      "--rt-samples-per-tx", str(args.rt_samples_per_tx),
                      "--site", args.site, "--output-dir", str(args.output_dir)]
        if args.rt_all_candidates:
            rt_command.append("--rt-all-candidates")
        rt_stage = "sionna_rt_all_sites" if args.rt_all_candidates else "sionna_rt_one_site"
        commands[rt_stage] = rt_command
    if args.map_source == "radiomap":
        commands["radio_unfolding_all_candidates"] = [
            sys.executable, "-m", "site_planning.benchmark_pipeline",
            "--stage", "radiomap", *common]
    for stage in ("greedy", "proposed"):
        commands[stage] = [sys.executable, "-m", "site_planning.benchmark_pipeline",
                           "--stage", stage, *common]
    records = {name: [] for name in commands}
    output = args.output_dir / f"{args.region}_k{args.k}_benchmark.json"
    report = {"region": args.region, "k": args.k, "site_for_rt": args.site,
              "map_source": args.map_source, "sample_interval_s": args.interval,
              "gpu_index": args.gpu_index, "requested_repeats": args.repeats,
              "stages": records, "summary": {},
              "notes": ["Wall time includes process startup and input loading.",
                        "CPU percent is normalized to one core (100% = one full core).",
                        "GPU utilization and total memory are device-wide; process GPU memory is PID-filtered.",
                        "By default RT timing covers one site's three sectors and four heights; --rt-all-candidates times all sites.",
                        "Radio Unfolding timing covers all candidate sites; planning uses the same predicted maps.",
                        "Planning compute_only_seconds excludes propagation-map generation, setup, and reporting.",
                        "Phase CPU/GPU metrics are sampled; phases shorter than the sample interval may have no samples."]}
    failed = False
    for repeat in range(1, args.repeats + 1):
        for name, command in commands.items():
            args.phase_file.unlink(missing_ok=True)
            record = monitor(command, args.interval, args.gpu_index, args.phase_file)
            record["repeat"] = repeat
            records[name].append(record)
            print(f"run {repeat}/{args.repeats} {name}: "
                  f"{record['wall_seconds']:.2f}s", flush=True)
            report["summary"] = {stage: summarize_runs(rows)
                                 for stage, rows in records.items() if rows}
            output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            if record["returncode"]:
                print(f"{name} failed (exit {record['returncode']}):\n"
                      f"{record['stdout_tail']}", file=sys.stderr, flush=True)
                failed = True
                break
        if failed:
            break
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output)
    if failed:
        raise SystemExit("One or more stages failed; inspect stdout_tail in the JSON report")


if __name__ == "__main__":
    main()
