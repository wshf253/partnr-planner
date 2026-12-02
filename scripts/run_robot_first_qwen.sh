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
if [[ -z ${QWEN_BASE_URL:-} ]]; then
    export PATH="${LLM_SERVE_ENV:-$HOME/work/llm-serving/.venv-qwen35}/bin:$PATH"
    export QWEN_HOST=127.0.0.1
    QWEN_PORT=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    export QWEN_PORT QWEN_BASE_URL="http://127.0.0.1:$QWEN_PORT/v1"
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Use a GPU allocation}"
    bash table_partner/serve_qwen.sh --tensor-parallel-size "${#devices[@]}" \
        --gpu-memory-utilization "${GPU_MEM:-0.90}" --max-model-len 8192 --language-model-only \
        >"$run/vllm.log" 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    for ((i=0; i<180; i++)); do
        kill -0 "$server" 2>/dev/null || { tail -30 "$run/vllm.log"; exit 1; }
        if curl --noproxy '*' -fsS "http://127.0.0.1:$QWEN_PORT/health" >/dev/null 2>&1; then break; fi
        sleep 5
    done
    curl --noproxy '*' -fsS "http://127.0.0.1:$QWEN_PORT/health" >/dev/null
fi
"$py" -m table_partner.robot_first_qwen "$source_run" "$run"
