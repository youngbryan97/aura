"""Opening a file, or an application bundle, for the person: with what their system opens it with, as they would by
opening it from the Finder.

It goes through the governed subprocess gateway (core/runtime/subprocess_gateway.py), never a bare process, and it is
foreground desktop control: it puts a window in front of the person (core/skills/effect_reach.py counts it so). Until
1 December 2026 two skills ran `open` themselves while declaring that they only read and wrote files.
"""
from __future__ import annotations

import logging
import platform
import subprocess
from pathlib import Path

logger = logging.getLogger("Aura.OpeningForThePerson")

__all__ = ["open_for_the_person"]


async def open_for_the_person(path: str | Path) -> bool:
    """Whether ``path`` was opened in front of the person; False off a Mac, or where opening failed."""
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    if platform.system() != "Darwin":
        return False
    try:
        # `open` hands the file to what opens it, and runs no model of its own. The gateway refuses a call that does
        # not say so, and until it did, nothing was ever opened.
        done = await get_subprocess_gateway().run_async(["open", str(path)], timeout=30.0,
                                                        source="capabilities.opening_for_the_person",
                                                        accelerator_capability="none")
    except (OSError, RuntimeError, subprocess.SubprocessError) as why:
        logger.info("%s could not be opened: %s", path, why)
        return False
    if done.returncode != 0:
        logger.info("%s could not be opened: %s", path, str(done.stderr or "").strip()[:200])
    return done.returncode == 0
