#!/usr/bin/env bash
# Usage: bash scripts/run_one.sh dimbre [training options]
# Choose the same backend, model and run directory for training and both evaluations.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=${1:?Expected a dataset name}
shift
common=(--dataset "$dataset" --name "${NAME:-evore}" --llm "${LLM:-chat}" --workers "${WORKERS:-12}")
if [[ -n "${MODEL:-}" ]]; then common+=(--model "$MODEL"); fi
if [[ -n "${RESULTS_ROOT:-}" ]]; then common+=(--results-root "$RESULTS_ROOT"); fi
# Forward backend and location overrides to evaluation as well.
train=()
while (( $# )); do
  case "$1" in
    --llm|--model|--workers|--name|--results-root)
      common+=("$1" "${2:?Missing option value}"); shift 2 ;;
    --llm=*|--model=*|--workers=*|--name=*|--results-root=*|--no-cache|--trace)
      common+=("$1"); shift ;;
    *) train+=("$1"); shift ;;
  esac
done
echo "=== $dataset: training"
python3 -u -m evore train "${common[@]}" "${train[@]}"
echo "=== $dataset: initial instruction"
python3 -u -m evore eval "${common[@]}" --split test --version 0
echo "=== $dataset: final instruction and memory"
python3 -u -m evore eval "${common[@]}" --split test
