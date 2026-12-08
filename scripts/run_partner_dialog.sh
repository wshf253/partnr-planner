#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
module=table_partner.run_dialog
prefix=partner-dialog
needs_server=true
if [[ ${PARTNR_DIALOG_EXPERIMENT:-} == two_rooms ]]; then
    module=table_partner.run_two_rooms
    prefix=two-rooms
fi
summarizer=table_partner.summarize_two_rooms
if [[ ${PARTNR_DIALOG_EXPERIMENT:-} == cleanup_allocation ]]; then
    module=table_partner.cleanup_allocation
    prefix=cleanup-allocation
    summarizer=$module
    for arg in "$@"; do
        if [[ "$arg" == --forced-only ]]; then needs_server=false; fi
    done
fi
if [[ ${PARTNR_DIALOG_EXPERIMENT:-} == cup_search ]]; then
    module=table_partner.cup_search
    prefix=cup-search
    summarizer=table_partner.cup_search
fi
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
if [[ "$module" == table_partner.run_two_rooms || "$module" == table_partner.cleanup_allocation || "$module" == table_partner.cup_search ]]; then
    workers=("${devices[@]}")
    if [[ -n ${server:-} ]]; then workers=("${devices[@]:1}"); fi
    read -ra seeds <<< "${SEEDS:-17 18 19}"
    pids=()
    runs=()
    stop_workers() {
        for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
        if [[ -n ${server:-} ]]; then kill "$server" 2>/dev/null || true; fi
        wait || true
    }
    trap stop_workers EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    status=0
    for i in "${!seeds[@]}"; do
        seed=${seeds[i]}
        slot=$((i % ${#workers[@]}))
        if [[ -n ${pids[slot]:-} ]]; then wait "${pids[slot]}" || status=1; fi
        runs+=("$run/seed-$seed")
        CUDA_VISIBLE_DEVICES="${workers[slot]}" "$py" -m "$module" --seed "$seed" \
            --output "$run/seed-$seed" "$@" >"$run/$seed.log" 2>&1 &
        pids[slot]=$!
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    pids=()
    for dir in "${runs[@]}"; do
        if [[ ! -s "$dir/summary.json" || ! -s "$dir/episodes.jsonl" ]]; then
            seed=${dir##*/seed-}
            echo "Seed $seed did not complete. See $run/$seed.log" >&2
            tail -n 12 "$run/$seed.log" >&2
            exit 1
        fi
    done
    "$py" -m "$summarizer" "${runs[@]}" >"$run/summary.json.tmp"
    mv "$run/summary.json.tmp" "$run/summary.json"
    exit "$status"
fi
CUDA_VISIBLE_DEVICES="${devices[1]:-${devices[0]}}" "$py" -m "$module" \
    --seed "${SEED:-17}" --output "$run" "$@"
