#!/usr/bin/env bash
# Mechanical 6-gate quality harness for public/natspace.
# Fails with non-zero exit code on any lint, boundary, complexity, duplication, dead-code, or test violation.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_BIN="${VENV_BIN:-/opt/ws-venvs/ml/bin}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "==> [1/6] ruff (lint + McCabe <= 10 + branch/statement limits)"
"$VENV_BIN/ruff" check src tests tools

echo "==> [2/6] import-linter (DAG module firewalls)"
"$VENV_BIN/lint-imports"

echo "==> [3/6] vulture (dead code >= 80% confidence)"
"$VENV_BIN/vulture" src/natspace tools --min-confidence 80

echo "==> [4/6] pylint duplicate-code (blocks >= 8 lines)"
"$VENV_BIN/pylint" --disable=all --enable=duplicate-code \
    --min-similarity-lines=8 --ignore-imports=yes src/natspace tools

echo "==> [5/6] radon cc (forbid complexity grade D or worse / CC >= 21)"
radon_out="$("$VENV_BIN/radon" cc src/natspace tools -s -n D)"
if [ -n "$radon_out" ]; then
  echo "$radon_out" >&2
  echo "ERROR: radon detected D/E/F complexity block(s)." >&2
  exit 1
fi

echo "==> [6/6] pytest + coverage (fast CPU suite)"
"$VENV_BIN/pytest" -q -m "not gpu" --cov=natspace --cov-report=term-missing:skip-covered

echo "==> ALL GATES PASSED"
