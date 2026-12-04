#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PARTNR_DIALOG_EXPERIMENT=ask_or_act
exec bash scripts/run_partner_dialog.sh "$@"
