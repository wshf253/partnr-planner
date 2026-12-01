#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
routine=${ROUTINE:-cleanup}
[[ "$routine" == cleanup || "$routine" == routes ]] || exit 2
dataset=${1:-${CLEANUP_DATASET:-}}
if [[ -z "$dataset" && "$routine" == cleanup ]]; then
    # Select the most recently completed memory run, excluding partial runs.
    dataset=$("$py" - <<'PY'
from pathlib import Path
runs = [p for p in Path("outputs").glob("cleanup-*/results.jsonl")
        if (p.parent / "episodes.json.gz").is_file() and not p.parent.name.startswith("cleanup-forced-")]
if not runs:
    raise SystemExit("Pass the repaired episodes.json.gz as the script argument")
print(max(runs, key=lambda p: p.stat().st_mtime_ns).parent / "episodes.json.gz")
PY
)
fi

IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Run in a GPU allocation}"
mkdir -p outputs
run=$(mktemp -d "outputs/${routine}-forced-${SLURM_JOB_ID:-local}-XXXXXX")
echo "Dataset: $dataset; results: $run"
if [[ -n "$dataset" ]]; then
    cp -- "$dataset" "$run/episodes.json.gz"
else
    CUDA_VISIBLE_DEVICES="${devices[0]}" "$py" -m table_partner.routines "$routine" \
        --generate --seed "${SEED:-17}" --dataset "$run/episodes.json.gz" >"$run/generate.log" 2>&1
fi
sha256sum "$run/episodes.json.gz" > "$run/dataset.sha256"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
profiles=(load washing both)
pids=()
stop() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
status=0
for i in "${!profiles[@]}"; do
    slot=$((i % ${#devices[@]}))
    if [[ -n ${pids[slot]:-} ]]; then wait "${pids[slot]}" || status=1; fi
    profile=${profiles[i]}
    CUDA_VISIBLE_DEVICES="${devices[slot]}" "$py" -m table_partner.routines "$routine" \
        --forced-allocation --backend habitat --seed "${SEED:-17}" --cleanup-partner "$profile" \
        --dataset "$run/episodes.json.gz" --output "$run/$profile.jsonl" >"$run/$profile.log" 2>&1 &
    pids[slot]=$!
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
"$py" -m table_partner.forced_summary "$run"
exit "$status"
