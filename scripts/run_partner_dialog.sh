#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
module=table_partner.run_dialog
prefix=partner-dialog
needs_server=true
if [[ ${PARTNR_DIALOG_EXPERIMENT:-} == ask_or_act ]]; then
    module=table_partner.run_ask_or_act
    prefix=ask-or-act
    for arg in "$@"; do
        if [[ "$arg" == --forced-only ]]; then needs_server=false; fi
    done
fi
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Run inside a GPU allocation}"
if "$needs_server" && [[ -z ${devices[1]:-} && -z ${QWEN_BASE_URL:-} ]]; then
    echo 'Local serving requires separate Qwen and Habitat GPUs' >&2
    exit 2
fi
mkdir -p outputs
run=$(mktemp -d "outputs/${prefix}-XXXXXX")
echo "Results: $run"
if "$needs_server" && [[ -z ${QWEN_BASE_URL:-} ]]; then
    export PATH="${LLM_SERVE_ENV:-$HOME/work/llm-serving/.venv-qwen35}/bin:$PATH"
    export QWEN_HOST=127.0.0.1
    QWEN_PORT=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    export QWEN_PORT QWEN_BASE_URL="http://127.0.0.1:$QWEN_PORT/v1"
    CUDA_VISIBLE_DEVICES="${devices[0]}" bash table_partner/serve_qwen.sh --tensor-parallel-size 1 \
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
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
CUDA_VISIBLE_DEVICES="${devices[1]:-${devices[0]}}" "$py" -m "$module" \
    --seed "${SEED:-17}" --output "$run" "$@"
