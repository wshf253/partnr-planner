#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
source_run=${1:-}
if [[ -z "$source_run" ]]; then
    source_run=$("$py" - <<'PY'
from pathlib import Path
runs = [p for p in Path("outputs").glob("robot-first-[0-9]*") if
        all((p / name).is_file() for name in ("summary.json", "keep_washing.jsonl", "switch_to_plates.jsonl"))]
if not runs:
    raise SystemExit("Pass the forced Habitat output directory as the first argument")
print(max(runs, key=lambda p: (p / "summary.json").stat().st_mtime_ns))
PY
)
fi
mkdir -p outputs
run=$(mktemp -d outputs/robot-first-qwen-XXXXXX)
echo "Forced data: $source_run; Qwen results: $run"
source scripts/start_replay_qwen.sh
"$py" -m table_partner.robot_first_qwen "$source_run" "$run"
