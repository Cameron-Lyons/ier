"""Tests for supported-Python pin alignment across project metadata and CI."""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.check_supported_python import main, validate_supported_python

_ALIGNED_PYPROJECT = textwrap.dedent(
    """\
    [project]
    name = "example"
    version = "1.0.0"
    requires-python = ">=3.11"
    classifiers = [
      "Programming Language :: Python :: 3",
      "Programming Language :: Python :: 3.11",
      "Programming Language :: Python :: 3.12",
      "Programming Language :: Python :: 3.13",
      "Programming Language :: Python :: 3.14",
    ]

    [tool.ruff]
    target-version = "py311"
    """
)

_ALIGNED_WORKFLOW = textwrap.dedent(
    """\
    jobs:
      test:
        strategy:
          matrix:
            python-version: ["3.11", "3.12", "3.13", "3.14"]
      numpy-compatibility:
        strategy:
          matrix:
            include:
              - python-version: "3.11"
              - python-version: "3.14"
    """
)

# Historical shape from 7ed4c3c^: lint targets newer than requires-python.
_DRIFTED_RUFF_PYPROJECT = textwrap.dedent(
    """\
    [project]
    name = "example"
    version = "1.6.0"
    requires-python = ">=3.11"
    classifiers = [
      "Programming Language :: Python :: 3",
      "Programming Language :: Python :: 3.11",
      "Programming Language :: Python :: 3.12",
      "Programming Language :: Python :: 3.13",
      "Programming Language :: Python :: 3.14",
    ]

    [tool.ruff]
    target-version = "py314"
    """
)


class TestSupportedPythonCheck(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary_directory.cleanup)
        self.root = Path(self._temporary_directory.name)
        self.pyproject = self.root / "pyproject.toml"
        self.workflow = self.root / "ci.yml"

    def test_aligned_pins_pass(self) -> None:
        self.pyproject.write_text(_ALIGNED_PYPROJECT, encoding="utf-8")
        self.workflow.write_text(_ALIGNED_WORKFLOW, encoding="utf-8")

        self.assertEqual(
            validate_supported_python(self.pyproject, self.workflow),
            ["3.11", "3.12", "3.13", "3.14"],
        )

        stdout = StringIO()
        with patch("sys.stdout", stdout):
            result = main([str(self.pyproject), str(self.workflow)])
        self.assertEqual(result, 0)
        self.assertIn("3.11, 3.12, 3.13, 3.14", stdout.getvalue())

    def test_historical_ruff_target_drift_fails(self) -> None:
        self.pyproject.write_text(_DRIFTED_RUFF_PYPROJECT, encoding="utf-8")
        self.workflow.write_text(_ALIGNED_WORKFLOW, encoding="utf-8")
        stderr = StringIO()

        with self.assertRaisesRegex(ValueError, "tool.ruff.target-version 'py314'"):
            validate_supported_python(self.pyproject, self.workflow)

        with patch("sys.stderr", stderr):
            result = main([str(self.pyproject), str(self.workflow)])
        self.assertEqual(result, 1)
        self.assertIn("py314", stderr.getvalue())
        self.assertIn(">=3.11", stderr.getvalue())

    def test_ci_matrix_mismatch_fails(self) -> None:
        self.pyproject.write_text(_ALIGNED_PYPROJECT, encoding="utf-8")
        self.workflow.write_text(
            "jobs:\n  test:\n    strategy:\n      matrix:\n"
            '        python-version: ["3.11", "3.12", "3.13"]\n',
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "CI test matrix python-version"):
            validate_supported_python(self.pyproject, self.workflow)

    def test_classifier_minimum_must_match_requires_python(self) -> None:
        self.pyproject.write_text(
            textwrap.dedent(
                """\
                [project]
                name = "example"
                version = "1.0.0"
                requires-python = ">=3.11"
                classifiers = [
                  "Programming Language :: Python :: 3.12",
                  "Programming Language :: Python :: 3.13",
                ]

                [tool.ruff]
                target-version = "py311"
                """
            ),
            encoding="utf-8",
        )
        self.workflow.write_text(
            "jobs:\n  test:\n    strategy:\n      matrix:\n"
            '        python-version: ["3.12", "3.13"]\n',
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "lowest explicit Python classifier"):
            validate_supported_python(self.pyproject, self.workflow)

    def test_repository_pins_are_aligned(self) -> None:
        root = Path(__file__).resolve().parents[1]
        pyproject = root / "pyproject.toml"
        workflow = root / ".github" / "workflows" / "ci.yml"
        if not pyproject.is_file() or not workflow.is_file():
            pytest.skip(
                "repository pin check needs a full checkout with "
                "pyproject.toml and .github/workflows/ci.yml "
                "(source distributions omit .github/)"
            )
        versions = validate_supported_python(pyproject, workflow)
        self.assertEqual(versions, ["3.11", "3.12", "3.13", "3.14"])
