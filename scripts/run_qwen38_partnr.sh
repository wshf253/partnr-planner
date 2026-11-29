#!/usr/bin/env bash
# Serve Qwen3.8-27B with vLLM inside this job, check that thinking is off, run a PARTNR
# baseline with planner_demo, then stop the server (docs/PARTNR_LABRUN_PLAN.md, W1).
#
#   bash scripts/run_qwen38_partnr.sh baselines/decentralized_coop '++episode_indices=[0]' \
#       hydra.run.dir=outputs/partnr_smoke_qwen38
#
# Everything after the config name is passed to planner_demo as Hydra overrides; an explicit
# hydra.run.dir=... is required. Port of Collab-Overcooked scripts/run_qwen38_days.sh: same
# variables and defaults, except GPU_MEM (0.75: habitat-sim shares the GPU) and MAX_NUM_SEQS (8).
#
# - ICRL_LLM_BASE_URL already set: no server is started and that endpoint is used.
# - SERVE_QWEN=0: no server either (both agents on API backends); habitat-sim still needs a GPU.
# - SPLIT_GPU=1 (with lab-run --gpus 2): vLLM on the job's first GPU, habitat-sim on the second
#   (habitat.simulator.habitat_sim_v0.gpu_device_id=1); GPU_MEM then defaults to 0.85.
# - Partner endpoint: ICRL_PARTNER_BASE_URL / ICRL_PARTNER_MODEL / ICRL_PARTNER_API_KEY /
#   COOP_PARTNER_CHAT_TEMPLATE_KWARGS default to the ego's, so one server serves both agents.
# - API keys: exported in the environment, or in ${COOP_API_ENV:-~/.coop_api_env} (mode 600),
#   sourced unless OPENAI_API_KEY or ANTHROPIC_API_KEY is already exported. Never printed.
# - COOP_REPO (default ~/work/collab-overcooked): its src/ goes on PYTHONPATH for coop.llm.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:?usage: run_qwen38_partnr.sh <baseline config name> hydra.run.dir=<dir> [hydra overrides ...]}"
shift
SERVE_ENV="${LLM_SERVE_ENV:-$HOME/work/llm-serving/.venv-qwen35}"
MODEL_PATH="${LLM_MODEL_PATH:-/lab/ckpt/jsj412/Qwen3.8-27B}"
export ICRL_LLM_MODEL="${ICRL_LLM_MODEL:-qwen3.8-27b}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"                   # must be at least num_proc
GPUS="${GPUS:-1}"                                   # GPUs for the server
PARALLEL="${PARALLEL:-dp}"                          # dp: one model copy per GPU; tp: one copy split over them
SPLIT_GPU="${SPLIT_GPU:-0}"
if [[ "$SPLIT_GPU" == 1 ]]; then GPU_MEM="${GPU_MEM:-0.85}"; else GPU_MEM="${GPU_MEM:-0.75}"; fi
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"      # empty = no parser (thinking then appears inline)
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-1}"     # skip the vision tower of multimodal checkpoints
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"                 # 1 = slower but avoids CUDA-graph capture issues
SERVE_QWEN="${SERVE_QWEN:-1}"
export COOP_REPO="${COOP_REPO:-$HOME/work/collab-overcooked}"
PY="$REPO/.venv/bin/python"

# --- arguments --------------------------------------------------------------
RUN_DIR=''
NUM_PROC=1
for ARG in "$@"; do
    case "$ARG" in
        hydra.run.dir=*|+hydra.run.dir=*|++hydra.run.dir=*) RUN_DIR="${ARG#*hydra.run.dir=}" ;;
        num_proc=*|+num_proc=*|++num_proc=*) NUM_PROC="${ARG#*num_proc=}" ;;
    esac
done
[[ -n "$RUN_DIR" ]] || { echo 'Give an explicit hydra.run.dir=<dir> (a new folder per run, or the old one with resume=True).' >&2; exit 1; }
[[ "$NUM_PROC" =~ ^[0-9]+$ ]] || { echo "num_proc must be an integer (got $NUM_PROC)" >&2; exit 1; }
if [[ "$SERVE_QWEN" == 1 && -z "${ICRL_LLM_BASE_URL:-}" && "$NUM_PROC" -gt "$MAX_NUM_SEQS" ]]; then
    echo "num_proc=$NUM_PROC exceeds MAX_NUM_SEQS=$MAX_NUM_SEQS: processes would queue at the server." >&2
    exit 1
fi
EXTRA=()
if [[ "$SPLIT_GPU" == 1 ]]; then
    [[ "$GPUS" == 1 ]] || { echo 'SPLIT_GPU=1 uses one GPU for vLLM and one for habitat-sim: set GPUS=1.' >&2; exit 1; }
    IFS=, read -ra JOB_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
    [[ "${#JOB_GPUS[@]}" -ge 2 ]] || { echo "SPLIT_GPU=1 needs two GPUs in the job (lab-run --gpus 2); visible: ${CUDA_VISIBLE_DEVICES:-none}" >&2; exit 1; }
    EXTRA+=(habitat.simulator.habitat_sim_v0.gpu_device_id=1)
fi

cd "$REPO"
test -x "$PY" || { echo "Missing $PY (the PARTNR environment)." >&2; exit 1; }
test -f "$COOP_REPO/src/coop/llm.py" || { echo "Missing $COOP_REPO/src/coop/llm.py; set COOP_REPO to the Collab-Overcooked checkout." >&2; exit 1; }
case "$RUN_DIR" in /*) ;; *) RUN_DIR="$REPO/$RUN_DIR" ;; esac
LOG_DIR="$RUN_DIR/serve_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}_$$"
mkdir -p "$LOG_DIR"
export PYTHONPATH="$COOP_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
echo "Logs: $LOG_DIR"

# --- API keys ---------------------------------------------------------------
KEYFILE="${COOP_API_ENV:-$HOME/.coop_api_env}"
if [[ -z "${OPENAI_API_KEY:-}" && -z "${ANTHROPIC_API_KEY:-}" && -f "$KEYFILE" ]]; then
    perms="$(stat -c '%a' "$KEYFILE")"
    if [[ "${perms: -2}" != "00" ]]; then
        echo "refusing $KEYFILE: readable by others (mode $perms); run chmod 600 $KEYFILE" >&2
        exit 1
    fi
    set +x
    # shellcheck disable=SC1090
    source "$KEYFILE"
fi

# --- server -----------------------------------------------------------------
SERVER_PID=''
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -n "${ICRL_LLM_BASE_URL:-}" ]]; then
    echo "Using the existing endpoint $ICRL_LLM_BASE_URL; it will not be stopped by this script."
elif [[ "$SERVE_QWEN" == 1 ]]; then
    test -x "$SERVE_ENV/bin/vllm" || { echo "Missing $SERVE_ENV/bin/vllm; set LLM_SERVE_ENV." >&2; exit 1; }
    test -f "$MODEL_PATH/config.json" || { echo "Missing $MODEL_PATH/config.json; set LLM_MODEL_PATH." >&2; exit 1; }
    PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
    export ICRL_LLM_BASE_URL="http://127.0.0.1:$PORT/v1"
    ARGS=(--served-model-name "$ICRL_LLM_MODEL" --host 127.0.0.1 --port "$PORT"
          --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN"
          --max-num-seqs "$MAX_NUM_SEQS" --gpu-memory-utilization "$GPU_MEM" --enable-prefix-caching)
    case "$PARALLEL" in
        dp) ARGS+=(--tensor-parallel-size 1); [[ "$GPUS" -gt 1 ]] && ARGS+=(--data-parallel-size "$GPUS") ;;
        tp) ARGS+=(--tensor-parallel-size "$GPUS") ;;
        *) echo "PARALLEL must be dp or tp (got $PARALLEL)" >&2; exit 1 ;;
    esac
    [[ -n "$REASONING_PARSER" ]] && ARGS+=(--reasoning-parser "$REASONING_PARSER")
    [[ "$LANGUAGE_MODEL_ONLY" == 1 ]] && ARGS+=(--language-model-only)
    [[ "$ENFORCE_EAGER" == 1 ]] && ARGS+=(--enforce-eager)
    export COOP_SERVING_VERSION="vllm $("$SERVE_ENV/bin/vllm" --version 2>/dev/null | tail -n 1); model $MODEL_PATH"
    export LLM_MODEL_PATH="$MODEL_PATH"
    echo "Serving on $GPUS GPU(s), PARALLEL=$PARALLEL, MAX_NUM_SEQS=$MAX_NUM_SEQS, GPU_MEM=$GPU_MEM, SPLIT_GPU=$SPLIT_GPU"
    if [[ "$SPLIT_GPU" == 1 ]]; then
        CUDA_VISIBLE_DEVICES="${JOB_GPUS[0]}" "$SERVE_ENV/bin/vllm" serve "$MODEL_PATH" "${ARGS[@]}" > "$LOG_DIR/vllm.log" 2>&1 &
    else
        "$SERVE_ENV/bin/vllm" serve "$MODEL_PATH" "${ARGS[@]}" > "$LOG_DIR/vllm.log" 2>&1 &
    fi
    SERVER_PID=$!
    echo "Starting vLLM ($MODEL_PATH). Log: $LOG_DIR/vllm.log"
    READY=0
    for ((i=0; i<240; i++)); do
        kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 80 "$LOG_DIR/vllm.log"; exit 1; }
        if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then READY=1; break; fi
        sleep 5
    done
    [[ "$READY" == 1 ]] || { echo 'vLLM startup timed out.' >&2; tail -n 80 "$LOG_DIR/vllm.log"; exit 1; }
else
    echo "SERVE_QWEN=0: no model server; both agents must use API backends."
fi

# --- thinking check -----------------------------------------------------------
# Thinking must be off (the planner expects a short Thought + action reply). The first passing
# chat_template_kwargs is used unless COOP_CHAT_TEMPLATE_KWARGS is set.
check() {  # role report -> stdout: chosen kwargs only (the report goes to stderr on failure)
    if ! "$PY" -m habitat_llm.llm.check_backend --role "$1" --pick --report "$2"; then
        cat "$2" >&2 2>/dev/null || true
        return 1
    fi
}
if [[ -n "${ICRL_LLM_BASE_URL:-}" ]]; then
    PICKED="$(check ego "$LOG_DIR/thinking_check_ego.jsonl")" || exit 1
    cat "$LOG_DIR/thinking_check_ego.jsonl"
    export COOP_CHAT_TEMPLATE_KWARGS="${COOP_CHAT_TEMPLATE_KWARGS:-$PICKED}"
    echo "chat_template_kwargs (ego): $COOP_CHAT_TEMPLATE_KWARGS"
    # The partner uses the same server unless its own variables are set.
    PARTNER_DIFFERS=0
    if [[ -n "${ICRL_PARTNER_BASE_URL:-}" && "$ICRL_PARTNER_BASE_URL" != "$ICRL_LLM_BASE_URL" ]] \
        || [[ -n "${ICRL_PARTNER_MODEL:-}" && "$ICRL_PARTNER_MODEL" != "$ICRL_LLM_MODEL" ]]; then
        PARTNER_DIFFERS=1
    fi
    export ICRL_PARTNER_BASE_URL="${ICRL_PARTNER_BASE_URL:-$ICRL_LLM_BASE_URL}"
    export ICRL_PARTNER_MODEL="${ICRL_PARTNER_MODEL:-$ICRL_LLM_MODEL}"
    if [[ -n "${ICRL_LLM_API_KEY:-}" ]]; then export ICRL_PARTNER_API_KEY="${ICRL_PARTNER_API_KEY:-$ICRL_LLM_API_KEY}"; fi
    if [[ "$PARTNER_DIFFERS" == 1 && -z "${COOP_PARTNER_CHAT_TEMPLATE_KWARGS:-}" ]]; then
        PICKED_PARTNER="$(check partner "$LOG_DIR/thinking_check_partner.jsonl")" || exit 1
        cat "$LOG_DIR/thinking_check_partner.jsonl"
        export COOP_PARTNER_CHAT_TEMPLATE_KWARGS="$PICKED_PARTNER"
    fi
    export COOP_PARTNER_CHAT_TEMPLATE_KWARGS="${COOP_PARTNER_CHAT_TEMPLATE_KWARGS:-$COOP_CHAT_TEMPLATE_KWARGS}"
    echo "partner endpoint: $ICRL_PARTNER_BASE_URL ($ICRL_PARTNER_MODEL), chat_template_kwargs: $COOP_PARTNER_CHAT_TEMPLATE_KWARGS"
fi

# --- run ----------------------------------------------------------------------
"$PY" -m habitat_llm.examples.planner_demo --config-name "$CONFIG" "$@" ${EXTRA[@]+"${EXTRA[@]}"} \
    2>&1 | tee "$LOG_DIR/planner.log"
exit "${PIPESTATUS[0]}"
