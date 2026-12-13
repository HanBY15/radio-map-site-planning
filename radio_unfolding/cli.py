from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import yaml

from radio_unfolding.config import ConfigError, expand_suite, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified deep-unfolding experiment framework")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_arguments(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--config", required=True, help="YAML experiment or suite file")
        subparser.add_argument(
            "--set", action="append", default=[], metavar="KEY=VALUE", help="Override a dotted config key"
        )
        subparser.add_argument(
            "--gpu",
            type=int,
            default=None,
            metavar="N",
            help="GPU index to run on (sets experiment.device=cuda:N); use -1 for CPU",
        )

    train = subparsers.add_parser("train", help="Train one experiment or a YAML suite")
    add_config_arguments(train)
    train.add_argument("--resume", help="Resume a single experiment checkpoint")

    evaluate = subparsers.add_parser("evaluate", help="Evaluate one checkpoint")
    add_config_arguments(evaluate)
    evaluate.add_argument("--checkpoint", required=True)

    validate = subparsers.add_parser("validate", help="Resolve and validate YAML without importing PyTorch")
    add_config_arguments(validate)

    subparsers.add_parser("list-components", help="List registered component names")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Translate the convenience --gpu flag into a device override. --set takes
    # precedence: if the user also passed experiment.device via --set, keep it.
    if getattr(args, "gpu", None) is not None:
        has_device_override = any(
            item.split("=", 1)[0].strip() == "experiment.device" for item in args.set
        )
        if not has_device_override:
            device = "cpu" if args.gpu < 0 else f"cuda:{args.gpu}"
            args.set = list(args.set) + [f"experiment.device={device}"]
    try:
        if args.command == "validate":
            configs = expand_suite(args.config, args.set)
            print(yaml.safe_dump(configs, sort_keys=False, allow_unicode=True))
            return 0

        if args.command == "list-components":
            import radio_unfolding.bootstrap  # noqa: F401
            from radio_unfolding.registry import REGISTRY

            print(json.dumps(REGISTRY.available(), ensure_ascii=False, indent=2))
            return 0

        from radio_unfolding.runner import ExperimentRunner

        configs = expand_suite(args.config, args.set)
        if args.command == "evaluate" and len(configs) != 1:
            raise ConfigError("evaluate accepts a single experiment config, not a suite")
        if args.command == "train" and args.resume and len(configs) != 1:
            raise ConfigError("--resume accepts a single experiment config, not a suite")

        for index, config in enumerate(configs, start=1):
            print(f"\nExperiment {index}/{len(configs)}: {config['experiment']['name']}")
            runner = ExperimentRunner(config)
            if args.command == "train":
                runner.train(args.resume)
            else:
                runner.evaluate(args.checkpoint)
        return 0
    except (ConfigError, ValueError, LookupError, FileNotFoundError) as error:
        print(f"Configuration error: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

