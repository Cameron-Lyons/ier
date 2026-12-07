"""Run public module docstring examples so documented outputs stay accurate.

Examples must print identically under NumPy 1.26 and 2.x: show arrays with
``.tolist()`` or ``np.round(values, 2).tolist()`` rather than NumPy reprs or bare
NumPy scalars, and reserve ``# doctest: +SKIP`` for plotting or undefined data.
"""

import contextlib
import doctest
import importlib
import io
import pkgutil
import sys
from pathlib import Path

import pytest

import ier

_PUBLIC_MODULES = sorted(
    module.name
    for module in pkgutil.iter_modules(ier.__path__)
    if not module.name.startswith("_") and module.name != "cli"
)


@pytest.mark.parametrize("name", _PUBLIC_MODULES)
def test_docstring_examples(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    importlib.import_module(f"ier.{name}")
    module = sys.modules[f"ier.{name}"]
    monkeypatch.chdir(tmp_path)
    report = io.StringIO()
    with contextlib.ExitStack() as cleanup:
        if name == "visualize":
            pytest.importorskip("matplotlib").use("Agg")
            cleanup.callback(importlib.import_module("matplotlib.pyplot").close, "all")
        cleanup.enter_context(contextlib.redirect_stdout(report))
        result = doctest.testmod(
            module,
            optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS,
            verbose=False,
        )
    assert result.failed == 0, report.getvalue()
