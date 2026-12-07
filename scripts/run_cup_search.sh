#!/usr/bin/env bash
set -euo pipefail
export PARTNR_DIALOG_EXPERIMENT=cup_search
export SEEDS=${SEEDS:-"20 21 22"}
exec bash "$(dirname "$0")/run_partner_dialog.sh" "$@"
