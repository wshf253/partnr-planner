#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
opts=()
if [[ ${1:-} == --feedback ]]; then opts+=(--feedback); shift; fi
if (( $# == 0 )); then
    # Select the latest completed Qwen parallel evaluation, excluding forced runs.
    src=$("$py" - <<'PY'
import json
from pathlib import Path
for p in sorted(Path("outputs").glob("cleanup-allocation-*/summary.json"),
                key=lambda p: p.stat().st_mtime_ns, reverse=True):
    if "all" not in json.loads(p.read_text()):
        continue
    files = sorted(p.parent.glob("seed-*/episodes.jsonl"))
    if files:
        with files[0].open() as f:
            if json.loads(next(f)).get("protocol") == "parallel_cleanup":
                print(p.parent)
                break
else:
    raise SystemExit("Pass the Qwen parallel evaluation directory or the episode files")
PY
)
    set -- "$src"
fi
mkdir -p outputs
run=$(mktemp -d outputs/cleanup-prompt-replay-XXXXXX)
echo "Inputs: $*"
echo "Results: $run"
source scripts/start_replay_qwen.sh
"$py" -m table_partner.cleanup_prompt_replay --output "$run" "${opts[@]}" "$@"
