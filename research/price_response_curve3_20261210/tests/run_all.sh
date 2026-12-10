#!/usr/bin/env bash
# Portable entry point; pass the explicit paths accepted by run_fix_tests.py.
set -euo pipefail
TASK_TEST_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${PR_PYTHON:-python3}" -B "$TASK_TEST_DIR/run_fix_tests.py" "$@"
