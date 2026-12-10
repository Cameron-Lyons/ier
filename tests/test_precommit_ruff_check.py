"""Tests for locked pre-commit Ruff hook enforcement."""

from __future__ import annotations

import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts.check_precommit_ruff import main, validate_precommit_ruff

_LOCKED_CONFIG = """\
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: trailing-whitespace

  - repo: local
    hooks:
      - id: ruff
        name: ruff check
        entry: uv run --locked --group lint ruff check --fix
        language: system
        types_or: [python, pyi]
      - id: ruff-format
        name: ruff format
        entry: uv run --locked --group lint ruff format
        language: system
        types_or: [python, pyi]
      - id: ty
        name: ty check
        entry: uv run --locked --group lint --group artifact ty check
        language: system
        types_or: [python, pyi]
        exclude: ^tests/
"""

# Historical shape from before da83288: mirror rev lagged the locked Ruff package.
_MIRROR_CONFIG = """\
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.14.0
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
"""


class TestPrecommitRuffCheck(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary_directory.cleanup)
        self.root = Path(self._temporary_directory.name)
        self.precommit = self.root / ".pre-commit-config.yaml"

    def test_locked_local_hooks_pass(self) -> None:
        self.precommit.write_text(_LOCKED_CONFIG, encoding="utf-8")

        validate_precommit_ruff(self.precommit)

        stdout = StringIO()
        with patch("sys.stdout", stdout):
            result = main([str(self.precommit)])
        self.assertEqual(result, 0)
        self.assertIn("Ruff hooks use locked uv lint tools", stdout.getvalue())

    def test_mirror_pin_from_history_fails(self) -> None:
        self.precommit.write_text(_MIRROR_CONFIG, encoding="utf-8")
        stderr = StringIO()

        with self.assertRaisesRegex(ValueError, "astral-sh/ruff-pre-commit"):
            validate_precommit_ruff(self.precommit)

        with patch("sys.stderr", stderr):
            result = main([str(self.precommit)])
        self.assertEqual(result, 1)
        self.assertIn("astral-sh/ruff-pre-commit", stderr.getvalue())
        self.assertIn("uv run --locked --group lint ruff", stderr.getvalue())

    def test_missing_format_hook_fails(self) -> None:
        self.precommit.write_text(
            "repos:\n"
            "  - repo: local\n"
            "    hooks:\n"
            "      - id: ruff\n"
            "        entry: uv run --locked --group lint ruff check --fix\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "ruff format"):
            validate_precommit_ruff(self.precommit)

    def test_repository_precommit_config_passes(self) -> None:
        repository = Path(__file__).resolve().parents[1] / ".pre-commit-config.yaml"
        if not repository.is_file():
            pytest.skip(
                "repository pre-commit check needs a full checkout with "
                ".pre-commit-config.yaml (source distributions omit it)"
            )
        validate_precommit_ruff(repository)
