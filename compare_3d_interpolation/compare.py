"""Compare local 3D RBF and ordinary Kriging on three-sector RSS volumes."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree


RSS_MIN_DBM = -160.0
RSS_MAX_DBM = -30.0
RSS_SPAN_DB = RSS_MAX_DBM - RSS_MIN_DBM
FIELDS = ("region", "site", "sector", "method", "observations", "evaluation_points",
          "mae_db", "rmse_db", "mae_normalized", "rmse_normalized",
          "fit_seconds", "prediction_seconds", "total_seconds")


def paths(root: Path):
    artifacts = root / "artifacts" if (root / "artifacts").is_dir() else root
    if not artifacts.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {artifacts}")
    return sorted(artifacts.glob("*/rss/*.npz"))


def load_volume(path: Path, sector: int):
    with np.load(path) as data:
        rss = np.asarray(data["rss_dbm"][sector], dtype=np.float64)
        valid = np.asarray(data["valid_mask"], dtype=bool)
        heights = np.asarray(data["receiver_heights_m"], dtype=np.float64)
        hit = np.asarray(data["ray_hit_mask"][sector], dtype=bool) if "ray_hit_mask" in data else None
    if rss.shape != valid.shape or rss.ndim != 3 or heights.shape != (rss.shape[0],):
        raise ValueError(f"Unexpected array shapes in {path}")
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if hit is None:
        hit = rss > float(meta.get("rss_floor_dbm", -160.0)) + 1e-4
    mask = valid & hit & np.isfinite(rss)
    return rss, mask, heights, float(meta.get("cell_size_m", 5.0))


def coordinates(indices, shape, heights, cell_m):
    z, y, x = np.unravel_index(indices, shape)
    return np.column_stack(((x + .5 - shape[2] / 2) * cell_m,
                            (y + .5 - shape[1] / 2) * cell_m, heights[z]))


def kriging_predict(tree, observed_xyz, observed_rss, query_xyz, neighbors, range_m, nugget, batch):
    """Local ordinary Kriging with exponential covariance and unbiasedness constraint."""
    k = min(neighbors, len(observed_xyz))
    result = np.empty(len(query_xyz), dtype=np.float64)
    eye = np.eye(k)[None, :, :]
    for start in range(0, len(query_xyz), batch):
        stop = min(start + batch, len(query_xyz))
        q = query_xyz[start:stop]
        _, ids = tree.query(q, k=k)
        ids = np.asarray(ids).reshape(len(q), k)
        near = observed_xyz[ids]
        pair = np.linalg.norm(near[:, :, None, :] - near[:, None, :, :], axis=-1)
        cov = np.exp(-pair / range_m) + nugget * eye
        rhs = np.exp(-np.linalg.norm(near - q[:, None, :], axis=-1) / range_m)
        system = np.empty((len(q), k + 1, k + 1), dtype=np.float64)
        system[:, :k, :k] = cov
        system[:, :k, k] = 1.0
        system[:, k, :k] = 1.0
        system[:, k, k] = 0.0
        target = np.empty((len(q), k + 1), dtype=np.float64)
        target[:, :k] = rhs
        target[:, k] = 1.0
        weights = np.linalg.solve(system, target)[:, :k]
        result[start:stop] = np.sum(weights * observed_rss[ids], axis=1)
    return result


def evaluate(path, sector, args, rng):
    rss, mask, heights, cell_m = load_volume(path, sector)
    eligible = np.flatnonzero(mask)
    if len(eligible) <= args.observations:
        raise ValueError(f"Only {len(eligible)} usable cells, need more than {args.observations}: {path}")
    selected = rng.choice(eligible, size=args.observations, replace=False)
    held_out = np.setdiff1d(eligible, selected, assume_unique=False)
    if args.evaluation_points and len(held_out) > args.evaluation_points:
        held_out = rng.choice(held_out, size=args.evaluation_points, replace=False)
    obs_xyz = coordinates(selected, rss.shape, heights, cell_m)
    query_xyz = coordinates(held_out, rss.shape, heights, cell_m)
    obs_y = rss.ravel()[selected]
    target = rss.ravel()[held_out]
    base = dict(region=path.parent.parent.name, site=path.stem, sector=sector,
                observations=len(selected), evaluation_points=len(held_out))
    results = []
    start = time.perf_counter()
    rbf = RBFInterpolator(obs_xyz, obs_y, kernel="thin_plate_spline",
                          neighbors=min(args.neighbors, len(obs_y)), smoothing=args.rbf_smoothing)
    fit = time.perf_counter() - start
    start = time.perf_counter()
    pred = np.concatenate([rbf(query_xyz[i:i + args.batch])
                           for i in range(0, len(query_xyz), args.batch)])
    predict = time.perf_counter() - start
    results.append(metrics(base, "3D-RBF", target, pred, fit, predict))
    start = time.perf_counter()
    tree = cKDTree(obs_xyz)
    fit = time.perf_counter() - start
    start = time.perf_counter()
    pred = kriging_predict(tree, obs_xyz, obs_y, query_xyz, args.neighbors,
                           args.kriging_range_m, args.kriging_nugget, args.batch)
    predict = time.perf_counter() - start
    results.append(metrics(base, "3D-Kriging", target, pred, fit, predict))
    return results


def metrics(base, method, truth, prediction, fit, predict):
    error = prediction - truth
    mae_db = float(np.mean(np.abs(error)))
    rmse_db = float(np.sqrt(np.mean(error ** 2)))
    return dict(**base, method=method, mae_db=mae_db, rmse_db=rmse_db,
                mae_normalized=mae_db / RSS_SPAN_DB,
                rmse_normalized=rmse_db / RSS_SPAN_DB,
                fit_seconds=fit, prediction_seconds=predict, total_seconds=fit + predict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/sdb/hby2024/three_sector_dataset"))
    parser.add_argument("--output", type=Path, default=Path("compare_3d_interpolation/results"))
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--observations", type=int, default=512)
    parser.add_argument("--evaluation-points", type=int, default=10000)
    parser.add_argument("--neighbors", type=int, default=24)
    parser.add_argument("--kriging-range-m", type=float, default=100.0)
    parser.add_argument("--kriging-nugget", type=float, default=1e-5)
    parser.add_argument("--rbf-smoothing", type=float, default=1e-5)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.observations < 4 or args.neighbors < 4 or args.batch < 1 or
            args.max_samples < 0 or args.evaluation_points < 0 or
            args.kriging_range_m <= 0 or args.kriging_nugget <= 0 or args.rbf_smoothing < 0):
        parser.error("Invalid numeric option")
    files = paths(args.data_root)
    samples = [(path, sector) for path in files for sector in range(3)]
    if args.max_samples and len(samples) > args.max_samples:
        # Spread the default small benchmark across the whole dataset.
        indices = np.linspace(0, len(samples) - 1, args.max_samples, dtype=int)
        samples = [samples[i] for i in indices]
    if not samples:
        parser.error(f"No RSS NPZ files found under {args.data_root}")
    rng = np.random.default_rng(args.seed)
    rows = []
    for index, (path, sector) in enumerate(samples, 1):
        try:
            new_rows = evaluate(path, sector, args, rng)
        except ValueError as exc:
            print(f"Skipped {path} sector {sector}: {exc}", flush=True)
            continue
        rows.extend(new_rows)
        print(f"[{index}/{len(samples)}] {path.parent.parent.name}/{path.stem} sector={sector}: "
              + ", ".join(f"{r['method']} RMSE={r['rmse_db']:.3f} dB time={r['total_seconds']:.3f}s"
                          for r in new_rows), flush=True)
    if not rows:
        raise RuntimeError("No usable samples")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"parameters": {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                              "rss_range_dbm": [RSS_MIN_DBM, RSS_MAX_DBM]},
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "scipy": scipy.__version__, "processor": platform.processor()},
               "samples_per_method": len(rows) // 2, "methods": {}}
    for method in ("3D-RBF", "3D-Kriging"):
        group = [r for r in rows if r["method"] == method]
        weights = np.array([r["evaluation_points"] for r in group])
        mean_mae_db = float(np.average([r["mae_db"] for r in group], weights=weights))
        overall_rmse_db = float(np.sqrt(np.average([r["rmse_db"] ** 2 for r in group], weights=weights)))
        summary["methods"][method] = {
            "mean_mae_db": mean_mae_db,
            "overall_rmse_db": overall_rmse_db,
            "mean_mae_normalized": mean_mae_db / RSS_SPAN_DB,
            "overall_rmse_normalized": overall_rmse_db / RSS_SPAN_DB,
            **{f"mean_{key}": float(np.mean([r[key] for r in group])) for key in
               ("fit_seconds", "prediction_seconds", "total_seconds")}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["methods"], indent=2), flush=True)


if __name__ == "__main__":
    main()
