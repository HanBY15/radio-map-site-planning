from __future__ import annotations

import copy
import itertools
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


_ENV_PATTERN = re.compile(r"^\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^}]*))?\}$")


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            previous = result[key]
            component_changed = (
                "name" in value
                and "name" in previous
                and value["name"] != previous["name"]
            )
            if value.get("_replace_") or component_changed:
                result[key] = copy.deepcopy(
                    {item_key: item for item_key, item in value.items() if item_key != "_replace_"}
                )
            else:
                result[key] = deep_merge(previous, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    if not isinstance(value, str):
        return value
    match = _ENV_PATTERN.match(value)
    if not match:
        return value
    name, default = match.groups()
    if name in os.environ:
        return yaml.safe_load(os.environ[name])
    if default is not None:
        return yaml.safe_load(default)
    raise ConfigError(f"Environment variable {name!r} is required")


def _load_file(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(str(item) for item in [*seen, path])
        raise ConfigError(f"Circular config inheritance: {chain}")
    if not path.is_file():
        raise ConfigError(f"Config file does not exist: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level YAML value must be a mapping: {path}")

    defaults = raw.pop("defaults", [])
    if isinstance(defaults, str):
        defaults = [defaults]
    if not isinstance(defaults, list):
        raise ConfigError("defaults must be a path or a list of paths")

    merged: dict[str, Any] = {}
    next_seen = {*seen, path}
    for default in defaults:
        default_path = Path(default)
        if not default_path.is_absolute():
            default_path = path.parent / default_path
        merged = deep_merge(merged, _load_file(default_path, next_seen))
    return deep_merge(merged, raw)


def set_by_path(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    if not all(parts):
        raise ConfigError(f"Invalid override key: {dotted_key!r}")
    cursor = config
    for part in parts[:-1]:
        current = cursor.get(part)
        if current is None:
            current = {}
            cursor[part] = current
        if not isinstance(current, dict):
            raise ConfigError(f"Cannot set {dotted_key!r}: {part!r} is not a mapping")
        cursor = current
    leaf = parts[-1]
    if leaf == "name" and cursor.get("name") != value and "params" in cursor:
        cursor["params"] = {}
    cursor[leaf] = value


def parse_overrides(overrides: Iterable[str]) -> list[tuple[str, Any]]:
    parsed = []
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override must use key=value syntax: {item!r}")
        key, raw_value = item.split("=", 1)
        parsed.append((key.strip(), yaml.safe_load(raw_value)))
    return parsed


def validate_config(config: Mapping[str, Any]) -> None:
    required = ("experiment", "model", "data", "sampler", "objective", "optimizer", "trainer")
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigError(f"Missing required sections: {', '.join(missing)}")
    for section in ("model", "data", "sampler", "objective", "optimizer"):
        value = config[section]
        if not isinstance(value, Mapping) or not value.get("name"):
            raise ConfigError(f"{section}.name is required")
    sampling_rate = config["sampler"].get("params", {}).get("rate")
    if sampling_rate is not None and not 0 <= float(sampling_rate) <= 1:
        raise ConfigError("sampler.params.rate must be between 0 and 1")
    epochs = config["trainer"].get("epochs", 1)
    if int(epochs) < 1:
        raise ConfigError("trainer.epochs must be at least 1")
    observation = config["trainer"].get("observation", {})
    if observation.get("train_mode", "sparse") not in {"mixed", "zero", "sparse"}:
        raise ConfigError("trainer.observation.train_mode must be mixed, zero, or sparse")
    probability = float(observation.get("zero_probability", 0.25))
    if not 0 <= probability <= 1:
        raise ConfigError("trainer.observation.zero_probability must be between 0 and 1")


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    config = _load_file(Path(path), set())
    for key, value in parse_overrides(overrides):
        set_by_path(config, key, value)
    config = _resolve_env(config)
    validate_config(config)
    return config


def dump_config(config: Mapping[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def expand_suite(path: str | Path, overrides: Iterable[str] = ()) -> list[dict[str, Any]]:
    suite_path = Path(path).resolve()
    raw = yaml.safe_load(suite_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or "suite" not in raw:
        return [load_config(suite_path, overrides)]

    suite = raw["suite"]
    if not isinstance(suite, dict) or not suite.get("base"):
        raise ConfigError("suite.base is required")
    base_path = Path(suite["base"])
    if not base_path.is_absolute():
        base_path = suite_path.parent / base_path
    base = load_config(base_path)

    experiments = suite.get("experiments", [])
    if not experiments:
        raise ConfigError("suite.experiments must not be empty")
    expanded: list[dict[str, Any]] = []
    for group in experiments:
        matrix = group.get("matrix", {})
        if not matrix:
            matrix = {"_single": [None]}
        keys = list(matrix)
        values = [items if isinstance(items, list) else [items] for items in matrix.values()]
        for combination in itertools.product(*values):
            config = copy.deepcopy(base)
            context: dict[str, Any] = {}
            for key, matrix_value in zip(keys, combination):
                if key != "_single":
                    if isinstance(matrix_value, dict) and "value" in matrix_value:
                        value = matrix_value["value"]
                        label = matrix_value.get("label", value)
                    else:
                        value = matrix_value
                        label = value
                    set_by_path(config, key, value)
                    context[key] = label
                    context[key.split(".")[-1]] = label
            template = group.get("name", "experiment")
            try:
                experiment_name = template.format(**context)
            except KeyError as error:
                raise ConfigError(f"Unknown placeholder in suite name {template!r}: {error}") from error
            config["experiment"]["name"] = experiment_name
            for key, value in parse_overrides(overrides):
                set_by_path(config, key, value)
            config = _resolve_env(config)
            validate_config(config)
            expanded.append(config)
    return expanded
