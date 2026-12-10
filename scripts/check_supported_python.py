"""Require supported Python pins to agree across project metadata and CI.

``requires-python``, explicit ``Programming Language :: Python :: X.Y``
classifiers, ``tool.ruff.target-version``, and the CI test matrix have drifted
before (Ruff/mypy targeted 3.14 while the package still declared ``>=3.11``).
Keep one ordered set of minor versions as the source of truth.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

_CLASSIFIER_PREFIX = "Programming Language :: Python :: "
_EXPLICIT_CLASSIFIER = re.compile(
    rf"^{re.escape(_CLASSIFIER_PREFIX)}(?P<major>\d+)\.(?P<minor>\d+)$"
)
_REQUIRES_PYTHON = re.compile(r"^>=\s*(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?$")
_RUFF_TARGET = re.compile(r"^py(?P<major>\d)(?P<minor>\d+)$")
_CI_MATRIX = re.compile(
    r"python-version:\s*\[(?P<body>[^\]]+)\]",
    flags=re.MULTILINE,
)
_CI_VERSION = re.compile(r'["\'](?P<version>\d+\.\d+)["\']')


def _version_label(version: tuple[int, int]) -> str:
    return f"{version[0]}.{version[1]}"


def _parse_requires_python(value: object) -> tuple[int, int]:
    if not isinstance(value, str):
        raise ValueError("project.requires-python must be a string")
    match = _REQUIRES_PYTHON.fullmatch(value.strip())
    if match is None:
        raise ValueError(
            f"project.requires-python must be a simple lower bound like '>=3.11' (got {value!r})"
        )
    return int(match.group("major")), int(match.group("minor"))


def _parse_classifiers(values: object) -> list[tuple[int, int]]:
    if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
        raise ValueError("project.classifiers must be a list of strings")
    versions: list[tuple[int, int]] = []
    for item in values:
        match = _EXPLICIT_CLASSIFIER.fullmatch(item)
        if match is None:
            continue
        versions.append((int(match.group("major")), int(match.group("minor"))))
    if not versions:
        raise ValueError(
            "project.classifiers must list explicit "
            f"'{_CLASSIFIER_PREFIX}X.Y' entries for every supported minor"
        )
    if versions != sorted(versions) or len(versions) != len(set(versions)):
        raise ValueError(
            "explicit Python classifiers must be unique and sorted ascending "
            f"(got {[_version_label(version) for version in versions]})"
        )
    return versions


def _parse_ruff_target(document: dict[str, object]) -> tuple[int, int]:
    tool = document.get("tool")
    if not isinstance(tool, dict):
        raise ValueError("pyproject.toml must define [tool.ruff].target-version")
    ruff = tool.get("ruff")
    if not isinstance(ruff, dict):
        raise ValueError("pyproject.toml must define [tool.ruff].target-version")
    target = ruff.get("target-version")
    if not isinstance(target, str):
        raise ValueError("tool.ruff.target-version must be a string like 'py311'")
    match = _RUFF_TARGET.fullmatch(target)
    if match is None:
        raise ValueError(f"tool.ruff.target-version must look like 'py311' (got {target!r})")
    return int(match.group("major")), int(match.group("minor"))


def _parse_ci_matrix(workflow: Path) -> list[tuple[int, int]]:
    text = workflow.read_text(encoding="utf-8")
    matches = list(_CI_MATRIX.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            f"{workflow} must contain exactly one top-level "
            f"python-version: [...] test matrix (found {len(matches)})"
        )
    versions = [
        (int(major), int(minor))
        for major, minor in (
            item.split(".", 1) for item in _CI_VERSION.findall(matches[0].group("body"))
        )
    ]
    if not versions:
        raise ValueError(f"{workflow} python-version matrix is empty")
    if versions != sorted(versions) or len(versions) != len(set(versions)):
        raise ValueError(
            f"{workflow} python-version matrix must be unique and sorted ascending "
            f"(got {[_version_label(version) for version in versions]})"
        )
    return versions


def validate_supported_python(pyproject: Path, workflow: Path) -> list[str]:
    """Return the shared supported minors after checking every pin agrees."""
    document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = document.get("project")
    if not isinstance(project, dict):
        raise ValueError(f"{pyproject} does not contain a [project] table")

    minimum = _parse_requires_python(project.get("requires-python"))
    classifiers = _parse_classifiers(project.get("classifiers", []))
    ruff_target = _parse_ruff_target(document)
    ci_versions = _parse_ci_matrix(workflow)

    if classifiers[0] != minimum:
        raise ValueError(
            f"lowest explicit Python classifier {_version_label(classifiers[0])} "
            f"does not match project.requires-python >={_version_label(minimum)}; "
            "keep the classifier list starting at the declared minimum"
        )
    if ruff_target != minimum:
        raise ValueError(
            "tool.ruff.target-version "
            f"'py{ruff_target[0]}{ruff_target[1]}' does not match "
            f"project.requires-python >={_version_label(minimum)}; "
            "set target-version to the oldest supported minor "
            "(historically 'py314' drifted above '>=3.11')"
        )
    if ci_versions != classifiers:
        raise ValueError(
            "CI test matrix python-version "
            f"{[_version_label(version) for version in ci_versions]} "
            "does not match explicit Python classifiers "
            f"{[_version_label(version) for version in classifiers]}; "
            "update both when adding or dropping a supported minor"
        )
    return [_version_label(version) for version in classifiers]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pyproject", nargs="?", type=Path, default=Path("pyproject.toml"))
    parser.add_argument(
        "workflow",
        nargs="?",
        type=Path,
        default=Path(".github/workflows/ci.yml"),
    )
    args = parser.parse_args(argv)

    try:
        versions = validate_supported_python(args.pyproject, args.workflow)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"supported Python versions aligned: {', '.join(versions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
