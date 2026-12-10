#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> project/lock version"
python3 scripts/check_lock_version.py

echo "==> pre-commit Ruff uses locked uv"
python3 scripts/check_precommit_ruff.py

if command -v uv >/dev/null 2>&1; then
  echo "==> sync locked quality environments"
  uv sync --locked --all-groups
  RUN=(uv run --no-sync)
else
  RUN=()
fi

echo "==> pytest + coverage"
"${RUN[@]}" pytest tests/ -v --cov=ier --cov-report=term-missing

echo "==> ruff check"
"${RUN[@]}" ruff check .

echo "==> ruff format"
"${RUN[@]}" ruff format --check .

echo "==> ty"
"${RUN[@]}" ty check

echo "==> public consumer typing"
"${RUN[@]}" python scripts/check_public_typing.py

if [[ "${SKIP_DOCS:-0}" != "1" ]]; then
  echo "==> mkdocs"
  "${RUN[@]}" mkdocs build --strict
fi

echo "All checks passed."
