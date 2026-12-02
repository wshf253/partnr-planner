#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
seed=${SEED:-17}
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Run inside a GPU allocation}"
mkdir -p outputs
run=$(mktemp -d "outputs/robot-first-${seed}-XXXXXX")
echo "Results: $run"
dataset=$run/episodes.json.gz
if [[ $# -gt 0 ]]; then
    cp -- "$1" "$dataset"
else
    CUDA_VISIBLE_DEVICES="${devices[0]}" "$py" -m table_partner.robot_first \
        --generate --dataset "$dataset" --seed "$seed" >"$run/generate.log" 2>&1
fi
profiles=(keep_washing switch_to_plates)
pids=()
stop() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
status=0
for i in "${!profiles[@]}"; do
    profile=${profiles[i]}
    CUDA_VISIBLE_DEVICES="${devices[i % ${#devices[@]}]}" "$py" -m table_partner.robot_first \
        --backend habitat --dataset "$dataset" --seed "$seed" --partner "$profile" \
        --output "$run/$profile.jsonl" >"$run/$profile.log" 2>&1 &
    pids+=("$!")
    if (( ${#devices[@]} == 1 )); then wait "$!" || status=1; pids=(); fi
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
"$py" -m table_partner.robot_first_summary "$run"
exit "$status"
