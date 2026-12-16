"""A live harness sets up its own process only when it runs as a script (16 December 2026).

Four of the five harnesses here set up their process when imported. Two replaced ``require_governance`` and
``governance_runtime_active`` with lambdas, so nothing was governed, and two set environment variables. A test worker
that imported one kept that for every test after it. In gates b97 and b100, about twenty tests that need governance
then failed, in whatever order each worker ran them, and each passed alone. Each harness is imported here in a fresh
process, after everything it imports, and nothing about that process may change.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HARNESSES = sorted(path.stem for path in (ROOT / "tests").glob("live_harness_*.py"))

_IMPORT_IT_AND_LOOK = r"""
import ast, importlib, json, os, sys
name = sys.argv[1]
tree = ast.parse(open(os.path.join("tests", name + ".py"), encoding="utf-8").read())
for node in tree.body:
    if isinstance(node, ast.Import):
        for alias in node.names:
            importlib.import_module(alias.name)
    elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
        importlib.import_module(node.module)
import core.governance_context as governance
before = dict(os.environ)
require, active = governance.require_governance, governance.governance_runtime_active
importlib.import_module("tests." + name)
print(json.dumps({
    "environment": sorted(k for k in set(before) | set(os.environ) if before.get(k) != os.environ.get(k)),
    "require_governance": governance.require_governance is require,
    "governance_runtime_active": governance.governance_runtime_active is active,
}))
"""


def test_every_harness_is_looked_at():
    assert len(HARNESSES) >= 5 and "live_harness_personhood" in HARNESSES


@pytest.mark.parametrize("harness", HARNESSES)
def test_importing_a_live_harness_changes_nothing_about_the_process(harness):
    done = subprocess.run(
        [sys.executable, "-c", _IMPORT_IT_AND_LOOK, harness],
        cwd=ROOT, env=dict(os.environ), capture_output=True, text=True, timeout=300, check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen == {"environment": [], "require_governance": True, "governance_runtime_active": True}, harness
