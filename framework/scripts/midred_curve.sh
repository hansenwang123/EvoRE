#!/usr/bin/env bash
# Evaluate the available MiDRED versions from a completed run, then rescore annotated pairs.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${NAME:-evore}
tag=$(python3 -c 'import argparse; from evore.cli import model_tag; print(model_tag(argparse.Namespace(llm="chat", model="")))')
run="results/$tag/midred/$name"
versions=$(python3 -c 'import json, sys; print(",".join(str(v["version"]) for v in json.load(open(sys.argv[1]))["versions"]))' "$run/instruction.json")
bash scripts/version_curve.sh "$name" "midred:$versions"
python3 scripts/midred_paper_protocol.py "$run"
