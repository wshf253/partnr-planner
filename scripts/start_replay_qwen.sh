# Sourced by the offline replay launchers. Uses their py and run variables.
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
