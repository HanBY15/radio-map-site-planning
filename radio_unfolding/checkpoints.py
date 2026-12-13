from __future__ import annotations

from collections import OrderedDict
import re
from typing import Any, Mapping


def convert_legacy_state_dict(state_dict: Mapping[str, Any]) -> OrderedDict[str, Any]:
    """Translate parameter names used by the previous experiment scripts."""
    converted: OrderedDict[str, Any] = OrderedDict()
    physics_parameters = {"pl_bias", "pl_scale", "scale_los", "scale_nlos"}
    environment_index = {0: 0, 2: 3}
    iterative_index = {0: 0, 1: 1, 3: 4, 4: 5, 6: 8}
    for original_key, value in state_dict.items():
        key = original_key.removeprefix("module.")
        if key in physics_parameters:
            key = f"initializer.{key}"
        elif key.startswith("env_enc."):
            match = re.match(r"env_enc\.(\d+)\.(.+)", key)
            if match and int(match.group(1)) in environment_index:
                key = (
                    f"environment_encoder.{environment_index[int(match.group(1))]}."
                    f"{match.group(2)}"
                )
        elif key.startswith("cell.conv.") or (
            key.startswith("cells.") and ".conv." in key
        ):
            match = re.match(r"(?:cell|cells\.(\d+))\.conv\.(\d+)\.(.+)", key)
            if match and int(match.group(2)) in iterative_index:
                cell_index = int(match.group(1) or 0)
                key = (
                    f"cells.{cell_index}.update.{iterative_index[int(match.group(2))]}."
                    f"{match.group(3)}"
                )
        elif key.startswith("cells.") and key.endswith(".alpha"):
            prefix, _ = key.rsplit(".", 1)
            key = f"{prefix}.consistency.alpha"
        converted[key] = value
    return converted


def describe_legacy_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Infer the model settings needed to load an older raw state_dict."""
    keys = [key.removeprefix("module.") for key in state_dict]
    cell_indices = {
        int(match.group(1))
        for key in keys
        if (match := re.match(r"cells\.(\d+)\.conv\.", key))
    }
    shared = any(key.startswith("cell.conv.") for key in keys)
    env_weight = state_dict.get("env_enc.0.weight")
    if env_weight is None:
        env_weight = state_dict.get("module.env_enc.0.weight")
    return {
        "parameter_sharing": "shared" if shared else "unshared",
        # A shared cell does not encode how many times it was reused.
        "n_iters": None if shared else (max(cell_indices) + 1 if cell_indices else None),
        "input_env_channels": int(env_weight.shape[1]) if env_weight is not None else None,
        "env_channels": int(env_weight.shape[0]) if env_weight is not None else None,
    }


def extract_model_state(checkpoint: Any) -> tuple[Mapping[str, Any], bool]:
    """Return a state dict and whether it came from the unified checkpoint format."""
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"], True
    if isinstance(checkpoint, dict) and checkpoint and all(
        isinstance(key, str) for key in checkpoint
    ):
        return convert_legacy_state_dict(checkpoint), False
    raise ValueError("Unsupported checkpoint format")
