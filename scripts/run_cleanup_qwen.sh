#!/usr/bin/env bash
# Run inside one lab-run allocation. Each Habitat process sees one job GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
seed=${SEED:-17}
routine=${ROUTINE:-cleanup}
[[ "$routine" == cleanup || "$routine" == routes ]] || exit 2
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Run inside a GPU allocation}"
sim_devices=("${devices[@]:1:3}")
if (( ${#sim_devices[@]} == 0 )); then
    sim_devices=("${devices[0]}")
    gpu_mem=${GPU_MEM:-0.75}
else
    gpu_mem=${GPU_MEM:-0.90}
fi
export PATH="${LLM_SERVE_ENV:-$HOME/work/llm-serving/.venv-qwen35}/bin:$PATH"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p outputs
run=$(mktemp -d "outputs/${routine}-${SLURM_JOB_ID:-local}-XXXXXX")
echo "Results: $run"
dataset="$run/episodes.json.gz"
if [[ -n ${CLEANUP_DATASET:-} ]]; then
    cp -- "$CLEANUP_DATASET" "$dataset"
else
    CUDA_VISIBLE_DEVICES="${sim_devices[0]}" "$py" -m table_partner.routines "$routine" \
        --generate --seed "$seed" --dataset "$dataset" >"$run/generate.log" 2>&1
fi
export QWEN_PORT=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export QWEN_HOST=127.0.0.1 QWEN_BASE_URL="http://127.0.0.1:$QWEN_PORT/v1"
export QWEN_MODEL=${QWEN_MODEL:-qwen3.8-27B}
echo "Qwen GPU ${devices[0]}, gpu-memory-utilization $gpu_mem; Habitat GPUs ${sim_devices[*]}"
CUDA_VISIBLE_DEVICES="${devices[0]}" bash table_partner/serve_qwen.sh \
    --gpu-memory-utilization "$gpu_mem" --max-model-len 16384 --max-num-seqs 3 \
    --language-model-only >"$run/vllm.log" 2>&1 &
server=$!
workers=()
stop() {
    for pid in "${workers[@]}" "$server"; do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
health="http://127.0.0.1:$QWEN_PORT/health"
for ((i=0; i<180; i++)); do
    kill -0 "$server" 2>/dev/null || { tail -30 "$run/vllm.log"; exit 1; }
    if curl --noproxy '*' -fsS --max-time 2 "$health" >/dev/null 2>&1; then break; fi
    sleep 5
done
curl --noproxy '*' -fsS --max-time 2 "$health" >/dev/null
partners=(load washing both)
status=0
for i in "${!partners[@]}"; do
    slot=$((i % ${#sim_devices[@]}))
    if [[ -n ${workers[slot]:-} ]]; then wait "${workers[slot]}" || status=1; fi
    partner=${partners[i]}
    CUDA_VISIBLE_DEVICES="${sim_devices[slot]}" "$py" -m table_partner.routines "$routine" \
        --backend habitat --policy qwen --seed "$seed" --dataset "$dataset" \
        --cleanup-partner "$partner" --output "$run/$partner.jsonl" >"$run/$partner.log" 2>&1 &
    workers[slot]=$!
done
for pid in "${workers[@]}"; do wait "$pid" || status=1; done
workers=()
(( status == 0 )) || { echo "Failed trials; see per-partner files in $run" >&2; exit 1; }
"$py" - "$run" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
starts = {}
for partner in ("load", "washing", "both"):
    shard = [json.loads(line) for line in (root / f"{partner}.jsonl").read_text().splitlines()]
    expected = {(day, "experience") for day in range(1, 4)}
    expected.update((day, f"history_{n}") for day in range(4, 8) for n in (0, 1, 3))
    if len(shard) != 15 or {(r["day"], r["condition"]) for r in shard} != expected:
        raise SystemExit(f"Incomplete shard: {partner}")
    for row in shard:
        if row["partner"] != partner or not row["success"]:
            raise SystemExit(f"Invalid trial in {partner}")
        if starts.setdefault(row["day"], row["start_positions"]) != row["start_positions"]:
            raise SystemExit(f"Starting positions differ on day {row['day']}")
    rows.extend(shard)
out = root / "results.jsonl"
out.write_text("".join(json.dumps(row) + "\n" for row in rows))
print(f"{len(rows)} matched trials: {out}")
PY
