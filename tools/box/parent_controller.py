"""Compatibility entry point for Aura's process-owning watchdog.

The runtime watchdog launches one child under a singleton lock, waits for
its exit and applies the restart budget. A missed UDP heartbeat is not an
exit signal and cannot start another runtime.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    entrypoint = Path(__file__).resolve().parents[2] / "aura_main.py"
    os.execv(sys.executable, [sys.executable, str(entrypoint), "--watchdog", *sys.argv[1:]])


if __name__ == "__main__":
    main()
