#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
run=${1:-}
if [[ -z "$run" ]]; then
    run=$("$py" - <<'PY'
from pathlib import Path
files = list(Path("outputs").glob("robot-first-qwen-*/summary.json"))
if not files:
    raise SystemExit("Pass the completed Qwen run directory")
print(max(files, key=lambda p: p.stat().st_mtime_ns).parent)
PY
)
fi
"$py" -m table_partner.compare_partner_history "$run"
