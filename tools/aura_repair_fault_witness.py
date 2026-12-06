"""A pytest witness for the failed call actually reached by a repair test.

The runner loads this plugin from the current checkout while the test imports
the subject from its own workspace. Pytest's display and truncation choices
never become evidence that a particular call raised.
"""

from __future__ import annotations

import json
import os
import runpy
import traceback
from pathlib import Path
from typing import Any

# Load only the standard-library helper from the runner's checkout. Importing
# the core package here would interfere with the subject checkout's imports.
_exception_evidence = runpy.run_path(str(Path(__file__).resolve().parents[1] / "core/runtime/exception_evidence.py"))[
    "exception_evidence"
]


def pytest_exception_interact(node: Any, call: Any, report: Any) -> None:
    """Save the exception type and the closest in-workspace application frame."""
    output = os.environ.get("AURA_FAULT_WITNESS")
    if not output or report.when != "call" or call.excinfo is None:
        return
    exception = call.excinfo.value
    recorded_class = getattr(node.module, "_RecordedFaultAgain", None)
    if type(exception) is recorded_class:
        evidence = exception.evidence
    else:
        root = Path.cwd().resolve()
        causes, codes = _exception_evidence(exception)
        evidence = {}
        for frame, line in reversed(list(traceback.walk_tb(exception.__traceback__))):
            try:
                path = Path(frame.f_code.co_filename).resolve().relative_to(root)
            except (ValueError, OSError):
                continue
            if path.parts[0] in ("tests", "test", ".venv") or "site-packages" in path.parts:
                continue
            evidence = {
                "kind": f"{type(exception).__module__}.{type(exception).__qualname__}",
                "module": frame.f_globals.get("__name__"),
                "function": frame.f_code.co_qualname,
                "file": path.as_posix(),
                "line": line,
                "recorded": False,
                "causes": causes,
                "codes": codes,
            }
            break
    if evidence:
        # This file is confined to the runner's private scratch directory.
        Path(output).write_text(json.dumps(evidence), encoding="utf-8")


if __name__ == "__main__":
    import sys

    import pytest

    # Only the subject imports should resolve relative to the workspace.
    sys.path.insert(0, str(Path.cwd()))
    raise SystemExit(pytest.main(sys.argv[1:], plugins=[sys.modules[__name__]]))
