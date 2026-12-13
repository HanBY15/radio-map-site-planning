"""Plot masked ground truth, model prediction, and absolute RSS error."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import radio_unfolding.bootstrap  # noqa: F401
from radio_unfolding.interfaces import SamplingContext
from radio_unfolding.registry import REGISTRY
from radio_unfolding.runner import move_to_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=("zero", "sparse"), default="zero")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--device", default=None, help="Defaults to checkpoint device")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    device = torch.device(args.device or config["experiment"].get("device", "cpu"))
    data = REGISTRY.build("data", config["data"])
    model = REGISTRY.build("model", config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    sampler = REGISTRY.build("sampler", config["sampler"]).to(device)
    sampler.eval()
    low, high = map(float, config["data"]["params"]["rss_range_dbm"])
    output_dir = args.output_dir or args.checkpoint.parent / "prediction_plots" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(config["trainer"].get("validation_seed", 10042)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config["trainer"].get("validation_seed", 10042)))
    written = []
    with torch.no_grad():
        for raw in data.val_dataloader():
            batch = move_to_device(raw, device)
            target = batch["rm"]
            sample = sampler.sample(SamplingContext(
                target=target, batch={key: value for key, value in batch.items() if key != "rm"},
                model=model, training=False, epoch=0,
                total_epochs=int(config["trainer"]["epochs"])))
            mask = sample.mask if args.mode == "sparse" else torch.zeros_like(sample.mask)
            sparse = sample.sparse_observation if args.mode == "sparse" else torch.zeros_like(sample.sparse_observation)
            prediction = model(batch, mask, sparse).prediction
            for index, sample_id in enumerate(raw["sample_id"]):
                truth_dbm = (target[index, 0].cpu().numpy() * (high - low) + low)
                pred_dbm = (prediction[index, 0].cpu().numpy() * (high - low) + low)
                valid = batch["valid_mask"][index, 0].cpu().numpy() > 0.5
                observed = mask[index, 0].cpu().numpy() > 0.5
                evaluation = valid & ~observed
                error = np.abs(pred_dbm - truth_dbm)
                fig, axes = plt.subplots(4, 3, figsize=(13, 16), sharex=True, sharey=True,
                                         constrained_layout=True)
                signal_map = plt.get_cmap("turbo").copy()
                signal_map.set_bad("#d1d5db")
                error_map = plt.get_cmap("magma").copy()
                error_map.set_bad("#d1d5db")
                for height in range(4):
                    a = axes[height, 0].imshow(np.ma.masked_where(~valid[height], truth_dbm[height]),
                                                cmap=signal_map, vmin=low, vmax=high, origin="lower")
                    axes[height, 1].imshow(np.ma.masked_where(~valid[height], pred_dbm[height]),
                                           cmap=signal_map, vmin=low, vmax=high, origin="lower")
                    b = axes[height, 2].imshow(np.ma.masked_where(~evaluation[height], error[height]),
                                                cmap=error_map, vmin=0, vmax=40, origin="lower")
                    rmse = np.sqrt(np.mean((error[height][evaluation[height]]) ** 2)) if evaluation[height].any() else float("nan")
                    axes[height, 0].set_title(f"Ground truth · {[5, 10, 15, 20][height]} m")
                    axes[height, 1].set_title("Prediction")
                    axes[height, 2].set_title(f"|Error| · RMSE {rmse:.1f} dB · n={evaluation[height].sum()}")
                fig.colorbar(a, ax=axes[:, :2], label="RSS (dBm)", shrink=0.65)
                fig.colorbar(b, ax=axes[:, 2], label="Absolute error (dB)", shrink=0.65)
                fig.suptitle(f"{sample_id} · {args.mode} observation · grey = outside RT mask")
                filename = re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_id) + ".png"
                path = output_dir / filename
                fig.savefig(path, dpi=130)
                plt.close(fig)
                written.append(str(path))
                print(path)
                if len(written) >= args.count:
                    (output_dir / "manifest.json").write_text(json.dumps(written, indent=2), encoding="utf-8")
                    return


if __name__ == "__main__":
    main()
