#!/usr/bin/env bash
# One Habitat worker per GPU for calibration. Full runs share the Qwen launcher.
set -euo pipefail
cd "$(dirname "$0")/.."
scenario=${1:?pass delivery or search}
shift
[[ "$scenario" == delivery || "$scenario" == search ]] || exit 2
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?Run inside a GPU allocation}"
read -ra seeds <<< "${SEEDS:-17 18 19}"
forced=false
for arg in "$@"; do [[ "$arg" != --forced-only ]] || forced=true; done
if ! "$forced"; then
    export PARTNR_DIALOG_EXPERIMENT=two_rooms
    exec bash scripts/run_partner_dialog.sh --scenario "$scenario" "$@"
fi
py=${PYTHON:-.venv/bin/python}
mkdir -p outputs
root=$(mktemp -d "outputs/two-rooms-$scenario-calibration-XXXXXX")
echo "Results: $root"
pids=()
runs=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
status=0
for i in "${!seeds[@]}"; do
    seed=${seeds[i]}
    slot=$((i % ${#devices[@]}))
    if [[ -n ${pids[slot]:-} ]]; then wait "${pids[slot]}" || status=1; fi
    out="$root/seed-$seed"
    runs+=("$out")
    CUDA_VISIBLE_DEVICES="${devices[slot]}" "$py" -m table_partner.run_two_rooms \
        --scenario "$scenario" --seed "$seed" --policy reference --output "$out" "$@" >"$root/$seed.log" 2>&1 &
    pids[slot]=$!
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
pids=()
"$py" -m table_partner.summarize_two_rooms "${runs[@]}" >"$root/summary.json"
exit "$status"
