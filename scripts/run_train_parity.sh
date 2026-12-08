#!/usr/bin/env bash
# Run the single-step training API parity verification against CPU PyTorch.
#
# Usage:
#   PYTHON=/tmp/venv/bin/python bash scripts/run_train_parity.sh
#   # against a live server (start with `make run` or docker compose up api):
#   PYTHON=/tmp/venv/bin/python BASE_URL=http://127.0.0.1:8000 bash scripts/run_train_parity.sh
#
# The script writes reports/train_parity_report.json and exits non-zero if any
# loss/parameter diff exceeds 1e-6 or a rollback/selection invariant fails.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
REPORT="${REPORT:-reports/train_parity_report.json}"

if ! "$PY" -c "import torch" 2>/dev/null; then
  echo "ERROR: $PY cannot import torch. Install the CPU reference first:" >&2
  echo "  $PY -m pip install -r requirements-dev.txt" >&2
  echo "  $PY -m pip install torch --index-url https://download.pytorch.org/whl/cpu" >&2
  exit 2
fi

ARGS=(tools/verify_train_parity.py --report "$REPORT")
if [[ -n "${BASE_URL:-}" ]]; then
  ARGS+=(--base-url "$BASE_URL")
fi
PYTHONPATH="$ROOT" "$PY" "${ARGS[@]}"
