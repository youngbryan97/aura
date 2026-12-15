"""A test run takes only the processors her live instance leaves (tests/conftest.py): it runs at the lowest priority,
and so does every process it starts."""
from __future__ import annotations

import subprocess
import sys


def test_a_test_run_is_at_the_lowest_priority():
    assert __import__("os").nice(0) == 19


def test_a_process_it_starts_is_at_the_lowest_priority_too():
    said = subprocess.run([sys.executable, "-c", "import os; print(os.nice(0))"], capture_output=True, text=True,
                          check=True, timeout=60)
    assert said.stdout.strip() == "19"
