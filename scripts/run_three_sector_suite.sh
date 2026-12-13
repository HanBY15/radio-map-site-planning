#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${THREE_SECTOR_DATA:=/sdb/hby2024/three_sector_dataset/artifacts}"
export THREE_SECTOR_DATA
python run_experiment.py train --config configs/three_sector_suite.yaml "$@"
