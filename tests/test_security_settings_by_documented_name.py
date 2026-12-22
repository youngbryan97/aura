"""A security setting given under the name the install guide uses is the setting she runs with."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHOWN = ("from core.config import config; import os; s = config.security; "
         "print(s.internal_only_mode, s.allow_network_access, s.security_profile, os.environ['AURA_INTERNAL_ONLY'])")


def _loaded(tmp_path: Path, **given: str) -> list[str]:
    """The security settings a fresh process loads; the config is built once per process."""
    kept = {k: v for k, v in os.environ.items() if not k.startswith(("AURA_SECURITY", "AURA_INTERNAL", "AURA_ALLOW"))}
    done = subprocess.run([sys.executable, "-c", SHOWN], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**kept, "AURA_STATE_ROOT": str(tmp_path), "AURA_LOG_DIR": str(tmp_path / "logs"), **given})
    assert done.returncode == 0, done.stderr[-800:]
    return done.stdout.split()[-4:]


@pytest.mark.parametrize(("given", "expected"), [
    ({}, ["False", "True", "owner_autonomous", "0"]),
    ({"AURA_INTERNAL_ONLY": "1"}, ["True", "True", "owner_autonomous", "1"]),
    ({"AURA_ALLOW_NETWORK_ACCESS": "0"}, ["False", "False", "owner_autonomous", "0"]),
    ({"AURA_INTERNAL_ONLY": "0", "AURA_SECURITY__INTERNAL_ONLY_MODE": "true"}, ["True", "True", "owner_autonomous", "1"]),
])
def test_the_documented_name_sets_it(tmp_path: Path, given: dict[str, str], expected: list[str]) -> None:
    assert _loaded(tmp_path, **given) == expected
