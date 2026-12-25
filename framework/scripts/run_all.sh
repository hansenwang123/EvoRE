#!/usr/bin/env bash
# Train each dataset, then evaluate v0 and the final model on the held-out test split.
# Example: DATASETS="dimbre recode" NAME=evore bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
read -ra datasets <<< "${DATASETS:-gutbrainie dimbre midred microbiorel recode biored}"
for dataset in "${datasets[@]}"; do
  bash scripts/run_one.sh "$dataset" "$@"
done
