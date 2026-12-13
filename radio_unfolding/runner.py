from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

import radio_unfolding.bootstrap  # noqa: F401
from radio_unfolding.checkpoints import describe_legacy_state_dict, extract_model_state
from radio_unfolding.config import dump_config
from radio_unfolding.interfaces import Metric, ModelOutput, SamplingContext
from radio_unfolding.registry import REGISTRY


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def move_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


class JsonlLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, values: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(values), ensure_ascii=False, default=str) + "\n")

    def reset(self) -> None:
        self.path.write_text("", encoding="utf-8")


class ExperimentRunner:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        experiment = config["experiment"]
        self.name = experiment["name"]
        self.seed = int(experiment.get("seed", 42))
        self.device = resolve_device(experiment.get("device", "auto"))
        self.run_dir = Path(experiment.get("output_dir", "outputs")) / self.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = JsonlLogger(self.run_dir / "metrics.jsonl")
        trainer = config["trainer"]
        initialization = trainer.get("initialization")
        if initialization and initialization.get("auto_configure_legacy", False):
            self._auto_configure_legacy(initialization)
        dump_config(config, self.run_dir / "resolved_config.yaml")

        set_seed(self.seed, bool(config["trainer"].get("deterministic", True)))
        self.data = REGISTRY.build("data", config["data"])
        self.model = REGISTRY.build("model", config["model"]).to(self.device)
        self.sampler = REGISTRY.build("sampler", config["sampler"]).to(self.device)
        observation = trainer.get("observation", {})
        self.train_observation_mode = observation.get("train_mode", "sparse")
        self.zero_probability = float(observation.get("zero_probability", 0.25))
        self.exclude_observed_from_metrics = bool(observation.get("exclude_observed_from_metrics", True))
        self.observation_enabled = bool(config["model"].get("params", {}).get("observation_enabled", True))
        if initialization:
            self._initialize_weights(initialization)

        self.train_model = bool(trainer.get("train_model", True))
        self.frozen_model_mode = trainer.get("frozen_model_mode", "eval")
        if self.frozen_model_mode not in {"train", "eval"}:
            raise ValueError("trainer.frozen_model_mode must be train or eval")
        for parameter in self.model.parameters():
            parameter.requires_grad_(self.train_model)

        self.objective = REGISTRY.build("objective", config["objective"])
        metric_spec = config.get("metrics", {"name": "radio_map"})
        self.train_metric: Metric = REGISTRY.build("metric", metric_spec)
        self.val_metric: Metric = REGISTRY.build("metric", metric_spec)
        base_lr = float(config["optimizer"].get("params", {}).get("lr", 1e-4))
        parameter_groups = []
        model_parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if model_parameters:
            parameter_groups.append(
                {
                    "params": model_parameters,
                    "lr": float(trainer.get("model_lr", base_lr)),
                    "name": "model",
                }
            )
        self.trainable_parameters = [
            parameter for group in parameter_groups for parameter in group["params"]
        ]
        self.optimizer = (
            REGISTRY.build("optimizer", config["optimizer"], parameters=parameter_groups)
            if parameter_groups
            else None
        )
        scheduler_spec = config.get("scheduler")
        self.scheduler = (
            REGISTRY.build("scheduler", scheduler_spec, optimizer=self.optimizer)
            if scheduler_spec and self.optimizer is not None
            else None
        )
        self.start_epoch = 0
        self.best_value = float("inf")
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            try:
                self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
            except TypeError:
                self.scaler = torch.amp.GradScaler(enabled=self.amp_enabled)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled)

    def _auto_configure_legacy(self, initialization: Mapping[str, Any]) -> None:
        checkpoint_path = initialization.get("checkpoint")
        if not checkpoint_path:
            raise ValueError("trainer.initialization.checkpoint is required")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            inferred: dict[str, Any] = {}
            checkpoint_config = checkpoint.get("config", {})
            checkpoint_model = (
                checkpoint_config.get("model", {}).get("params", {})
                if isinstance(checkpoint_config, Mapping)
                else {}
            )
            for key in (
                "parameter_sharing",
                "n_iters",
                "input_env_channels",
                "env_channels",
            ):
                if key in checkpoint_model:
                    inferred[key] = checkpoint_model[key]
            model_info = checkpoint.get("model_info", {})
            if not isinstance(model_info, Mapping):
                model_info = {}
            for key in ("parameter_sharing", "n_iters"):
                if key not in inferred and key in model_info:
                    inferred[key] = model_info[key]
            self.config["model"].setdefault("params", {}).update(inferred)
            if initialization.get("legacy_data_compatibility", True):
                checkpoint_data = (
                    checkpoint_config.get("data", {}).get("params", {})
                    if isinstance(checkpoint_config, Mapping)
                    else {}
                )
                data_params = self.config.get("data", {}).setdefault("params", {})
                for key in ("preprocessing_mode", "split_strategy"):
                    if key in checkpoint_data:
                        data_params[key] = checkpoint_data[key]
            print(f"Auto-configured unified model from checkpoint: {inferred}")
            return
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Unsupported legacy checkpoint format")
        inferred = describe_legacy_state_dict(checkpoint)
        model_params = self.config["model"].setdefault("params", {})
        for key, value in inferred.items():
            if value is not None:
                model_params[key] = value
        if initialization.get("legacy_data_compatibility", True):
            data_spec = self.config.get("data", {})
            if data_spec.get("name") == "urban_radio":
                data_params = data_spec.setdefault("params", {})
                data_params["preprocessing_mode"] = "legacy"
                data_params["split_strategy"] = "legacy_sorted"
        print(f"Auto-configured legacy model from checkpoint: {inferred}")

    def _initialize_weights(self, initialization: Mapping[str, Any]) -> None:
        checkpoint_path = initialization.get("checkpoint")
        if not checkpoint_path:
            raise ValueError("trainer.initialization.checkpoint is required")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        load_model = bool(initialization.get("load_model", True))
        strict = bool(initialization.get("strict", True))
        if load_model:
            state_dict, unified = extract_model_state(checkpoint)
            try:
                self.model.load_state_dict(state_dict, strict=strict)
            except RuntimeError as error:
                if unified:
                    raise
                inferred = describe_legacy_state_dict(checkpoint)
                raise RuntimeError(
                    f"Legacy checkpoint does not match model.params. "
                    f"Detected settings: {inferred}. Update the YAML/--set overrides.\n{error}"
                ) from error
        print(f"Initialized from {checkpoint_path} (model={load_model}, strict={strict})")

    @property
    def amp_enabled(self) -> bool:
        return bool(self.config["trainer"].get("amp", True)) and self.device.type == "cuda"

    def _autocast(self):
        return torch.autocast(device_type="cuda") if self.amp_enabled else nullcontext()

    def _run_epoch(self, loader: Any, training: bool, epoch: int, observation_mode: str | None = None) -> dict[str, float]:
        if training:
            self.model.train(self.train_model or self.frozen_model_mode == "train")
            self.sampler.train(False)
        else:
            self.model.eval()
            self.sampler.eval()
        metric = self.train_metric if training else self.val_metric
        metric.reset()
        # Accumulate per-batch terms as on-device tensors where possible so the
        # only device-to-host syncs happen once at epoch end, not every batch.
        totals: dict[str, Any] = defaultdict(float)
        batches = 0
        grad_accumulation = int(self.config["trainer"].get("gradient_accumulation", 1))
        clip_norm = self.config["trainer"].get("gradient_clip_norm", 1.0)
        if training:
            if self.optimizer is None:
                raise RuntimeError("Training requested, but the selected components have no trainable parameters")
            self.optimizer.zero_grad(set_to_none=True)

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for step, raw_batch in enumerate(loader):
                batch = move_to_device(raw_batch, self.device)
                target = batch["rm"]
                policy_batch = {key: value for key, value in batch.items() if key != "rm"}
                sampling = self.sampler.sample(
                    SamplingContext(
                        target=target,
                        batch=policy_batch,
                        model=self.model,
                        training=training,
                        epoch=epoch,
                        total_epochs=int(self.config["trainer"]["epochs"]),
                    )
                )
                mask, sparse = sampling.mask, sampling.sparse_observation
                mode = observation_mode or self.train_observation_mode
                if not self.observation_enabled or mode == "zero":
                    mask, sparse = torch.zeros_like(mask), torch.zeros_like(sparse)
                elif mode == "mixed":
                    zero_samples = (torch.rand(mask.shape[0], device=mask.device) < self.zero_probability)
                    keep = (~zero_samples).to(mask.dtype).view(-1, 1, 1, 1, 1)
                    mask, sparse = mask * keep, sparse * keep
                with self._autocast():
                    output = self.model(batch, mask, sparse)
                    if not isinstance(output, ModelOutput):
                        raise TypeError("Models must return radio_unfolding.interfaces.ModelOutput")
                    output = ModelOutput(
                        prediction=output.prediction,
                        auxiliary_losses={
                            **output.auxiliary_losses,
                            **sampling.auxiliary_losses,
                        },
                    )
                    objective = self.objective(output, batch, mask)

                if training:
                    scaled_loss = objective.loss / grad_accumulation
                    self.scaler.scale(scaled_loss).backward()
                    should_step = (step + 1) % grad_accumulation == 0 or step + 1 == len(loader)
                    if should_step:
                        self.scaler.unscale_(self.optimizer)
                        if clip_norm is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.trainable_parameters, float(clip_norm)
                            )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)

                valid = batch.get("valid_mask") if self.config["objective"].get("params", {}).get(
                    "use_valid_mask", True
                ) else None
                metric_valid = (1 - mask) if valid is None else valid * (1 - mask)
                metric.update(output.prediction.detach(), target.detach(),
                              metric_valid if self.exclude_observed_from_metrics else valid)
                for name, value in objective.terms.items():
                    totals[name] += value
                for name, value in sampling.diagnostics.items():
                    totals[f"sampling/{name}"] += (
                        float(mask.sum(dim=(1, 2, 3, 4)).mean()) if name == "selected" else value
                    )
                batches += 1

        if not batches:
            raise RuntimeError("Data loader produced zero batches")
        # Materialise once: float(tensor) and float(float) both work here.
        results = {name: float(value) / batches for name, value in totals.items()}
        results.update(metric.compute())
        results["epoch"] = float(epoch)
        if self.optimizer is not None:
            results["lr"] = float(self.optimizer.param_groups[0]["lr"])
            for group in self.optimizer.param_groups:
                if "name" in group:
                    results[f"{group['name']}_lr"] = float(group["lr"])
        return results

    def _validation_epoch(self, loader: Any, epoch: int) -> dict[str, float]:
        cpu_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(int(self.config["trainer"].get("validation_seed", self.seed + 10_000)))
        try:
            sparse = self._run_epoch(loader, training=False, epoch=epoch, observation_mode="sparse")
            zero = self._run_epoch(loader, training=False, epoch=epoch, observation_mode="zero")
            return {**sparse, **{f"sparse/{key}": value for key, value in sparse.items()},
                    **{f"zero/{key}": value for key, value in zero.items()}}
        finally:
            torch.random.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    def save_checkpoint(self, path: Path, epoch: int, metrics: Mapping[str, float]) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
                "scaler_state_dict": self.scaler.state_dict(),
                "best_value": self.best_value,
                "metrics": dict(metrics),
                "model_info": self.model.get_model_info(),
                "sampler_info": {"class": type(self.sampler).__name__},
                "trainability": {
                    "train_model": self.train_model,
                    "frozen_model_mode": self.frozen_model_mode,
                },
                "config": self.config,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path, resume: bool = False) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state_dict, unified = extract_model_state(checkpoint)
        incompatible = self.model.load_state_dict(state_dict, strict=unified)
        if not unified:
            if resume:
                raise ValueError("Legacy weights can be evaluated or fine-tuned, but cannot resume optimizer state")
            if incompatible.missing_keys or incompatible.unexpected_keys:
                print(
                    "Legacy checkpoint loaded non-strictly; "
                    f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
                )
        if resume:
            if self.optimizer is None:
                raise ValueError("Cannot resume optimizer state: this configuration is evaluation-only")
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if self.scheduler and checkpoint.get("scheduler_state_dict"):
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if checkpoint.get("scaler_state_dict"):
                self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
            self.start_epoch = int(checkpoint["epoch"])
            self.best_value = float(checkpoint.get("best_value", float("inf")))

    def train(self, resume_from: str | Path | None = None) -> dict[str, Any]:
        if resume_from:
            self.load_checkpoint(resume_from, resume=True)
        else:
            self.logger.reset()
        val_loader = self.data.val_dataloader()
        trainer = self.config["trainer"]
        epochs = int(trainer["epochs"])
        monitor = trainer.get("monitor", "loss")
        print_every = int(trainer.get("print_every", 1))
        early_stopping = trainer.get("early_stopping", {}) or {}
        patience = int(early_stopping.get("patience", 0))
        min_delta = float(early_stopping.get("min_delta", 0.0))
        warmup_epochs = int(early_stopping.get("warmup_epochs", 0))
        if patience < 0 or min_delta < 0 or warmup_epochs < 0:
            raise ValueError("early stopping values must be non-negative")
        epochs_without_improvement = 0
        early_stopping_best = self.best_value
        stopped_early = False
        history = []
        started = time.time()

        if self.optimizer is None:
            values = self._validation_epoch(val_loader, epoch=0)
            summary = {
                "experiment": self.name,
                "evaluation_only": True,
                "monitor": monitor,
                "best_value": float(values[monitor]),
                "elapsed_seconds": time.time() - started,
                "validation": values,
            }
            self.logger.log(
                {"timestamp": datetime.now().isoformat(), "evaluation_only": values}
            )
            (self.run_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"[{self.name}] evaluation-only | val/{monitor}={values[monitor]:.6f} | "
                f"val/reconstruction={values['reconstruction']:.6f} | "
                f"val/PSNR={values['PSNR']:.2f} dB"
            )
            return summary

        train_loader = self.data.train_dataloader()

        for epoch in range(self.start_epoch + 1, epochs + 1):
            train_values = self._run_epoch(train_loader, training=True, epoch=epoch)
            val_values = self._validation_epoch(val_loader, epoch)
            if self.scheduler:
                self.scheduler.step()
            record = {
                "timestamp": datetime.now().isoformat(),
                "epoch": epoch,
                "train": train_values,
                "val": val_values,
            }
            history.append(record)
            self.logger.log(record)
            monitored = float(val_values[monitor])
            if monitored < self.best_value:
                self.best_value = monitored
                self.save_checkpoint(self.run_dir / "best.pt", epoch, val_values)
            significant_improvement = monitored < early_stopping_best - min_delta
            if significant_improvement:
                early_stopping_best = monitored
            if epoch <= warmup_epochs or significant_improvement:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            self.save_checkpoint(self.run_dir / "last.pt", epoch, val_values)
            if epoch % print_every == 0 or epoch == epochs:
                print(
                    f"[{self.name}] epoch {epoch:03d}/{epochs} | "
                    f"train/loss={train_values['loss']:.6f} | "
                    f"train/reconstruction={train_values['reconstruction']:.6f} | "
                    f"val/loss={val_values['loss']:.6f} | "
                    f"val/reconstruction={val_values['reconstruction']:.6f} | "
                    f"val/PSNR={val_values['PSNR']:.2f} dB"
                )
            if patience and epoch >= warmup_epochs and epochs_without_improvement >= patience:
                stopped_early = True
                print(
                    f"[{self.name}] early stopping at epoch {epoch}: "
                    f"no val/{monitor} improvement >= {min_delta:g} for {patience} epochs"
                )
                break

        summary = {
            "experiment": self.name,
            "best_value": self.best_value,
            "monitor": monitor,
            "elapsed_seconds": time.time() - started,
            "epochs": epochs,
            "epochs_completed": len(history),
            "stopped_early": stopped_early,
            "last": history[-1] if history else None,
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary

    def evaluate(self, checkpoint: str | Path) -> dict[str, float]:
        self.load_checkpoint(checkpoint, resume=False)
        values = self._validation_epoch(self.data.val_dataloader(), epoch=0)
        self.logger.log({"timestamp": datetime.now().isoformat(), "evaluation": values})
        print(json.dumps(values, ensure_ascii=False, indent=2))
        return values
