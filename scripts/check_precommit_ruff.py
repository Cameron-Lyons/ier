"""Require pre-commit Ruff hooks to use the locked uv toolchain.

A separate ``astral-sh/ruff-pre-commit`` rev drifts from ``uv.lock`` because
Dependabot updates pip constraints, not pre-commit pins. Local hooks that run
``uv run --locked --group lint ruff ...`` keep contributors on the same Ruff
CI already uses.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_RUFF_MIRROR = "astral-sh/ruff-pre-commit"
_LOCKED_RUFF_CHECK = re.compile(
    r"^\s*entry:\s+uv run --locked --group lint ruff check(?:\s|$)",
    flags=re.MULTILINE,
)
_LOCKED_RUFF_FORMAT = re.compile(
    r"^\s*entry:\s+uv run --locked --group lint ruff format(?:\s|$)",
    flags=re.MULTILINE,
)


def validate_precommit_ruff(precommit: Path) -> None:
    """Reject mirror-pinned Ruff and require locked local check/format hooks."""
    text = precommit.read_text(encoding="utf-8")
    if _RUFF_MIRROR in text:
        raise ValueError(
            f"{precommit} pins Ruff via {_RUFF_MIRROR}; remove that repo and use "
            "local hooks with `uv run --locked --group lint ruff check --fix` and "
            "`uv run --locked --group lint ruff format` so pre-commit matches the "
            "locked Ruff version in uv.lock (Dependabot does not update pre-commit revs)"
        )
    if _LOCKED_RUFF_CHECK.search(text) is None:
        raise ValueError(
            f"{precommit} must define a local Ruff check hook whose entry starts with "
            "`uv run --locked --group lint ruff check`"
        )
    if _LOCKED_RUFF_FORMAT.search(text) is None:
        raise ValueError(
            f"{precommit} must define a local Ruff format hook whose entry starts with "
            "`uv run --locked --group lint ruff format`"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "precommit",
        nargs="?",
        type=Path,
        default=Path(".pre-commit-config.yaml"),
    )
    args = parser.parse_args(argv)

    try:
        validate_precommit_ruff(args.precommit)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"{args.precommit} Ruff hooks use locked uv lint tools")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
