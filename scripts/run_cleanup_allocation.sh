#!/usr/bin/env bash
set -euo pipefail
export SEEDS=${SEEDS:-"31 32 33"}
export PARTNR_DIALOG_EXPERIMENT=cleanup_allocation
mode=${1:-forced}
case "$mode" in
    repair) exec "${PYTHON:-.venv/bin/python}" -m table_partner.repair_cleanup "${2:?Pass the parallel forced run directory}" ;;
    forced) set -- --forced-only "${@:2}" ;;
    qwen) [[ -d "${2:-}" ]] || { echo 'Pass the forced run directory after qwen' >&2; exit 2; }
          set -- --forced-run "$2" "${@:3}" ;;
    *) echo 'Expected forced or qwen' >&2; exit 2 ;;
esac
exec bash "$(dirname "$0")/run_partner_dialog.sh" "$@"
