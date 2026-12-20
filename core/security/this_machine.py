"""What this machine can be told by, from its own signals and without running another program.

What is sealed to a machine has to be opened again by the same one. ``uuid.getnode`` gives the address of whichever
network interface the system lists first, and a Mac lists its own in another order after it starts again. That changed
the key of her memory vault at four restarts of this one, on 8 October, 23 October, 8 November and 17 December 2026. The
first three times the vault was set aside with what it held and an empty one begun.

So every address and name the machine has now is given, the one read first leading, and an id that stays with it. Which
of them something was sealed with is for the seal to show.
"""
from __future__ import annotations

import ctypes
import logging
import plistlib
import platform
import sys
import uuid
from pathlib import Path

import psutil

logger = logging.getLogger("Aura.ThisMachine")

__all__ = ["addresses", "device_id", "names"]

_MAC_NAMES = Path("/Library/Preferences/SystemConfiguration/preferences.plist")
_MACHINE_IDS = (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id"))


def addresses() -> tuple[int, ...]:
    """The hardware address of each network interface, ``uuid.getnode``'s first; () where none can be read."""
    found = {uuid.getnode(): None}
    try:
        links = [one.address for held in psutil.net_if_addrs().values() for one in held if one.family == psutil.AF_LINK]
    except (OSError, psutil.Error) as exc:
        logger.info("The network interfaces could not be listed: %s", exc)
        links = []
    for address in sorted(links):
        digits = address.replace(":", "").replace("-", "")
        if len(digits) == 12 and int(digits, 16):
            found[int(digits, 16)] = None
    return tuple(one for one in found if one)


def names() -> tuple[str, ...]:
    """What the machine is called, as it is on this network and as it is on any; () where it has no name."""
    found = {platform.node(): None}
    if sys.platform == "darwin":
        try:
            kept = plistlib.loads(_MAC_NAMES.read_bytes())
            local = str(kept["System"]["Network"]["HostNames"]["LocalHostName"])
            found |= {f"{local}.local": None, local: None}
        except (OSError, KeyError, TypeError, ValueError, plistlib.InvalidFileException) as exc:
            logger.info("The machine's own name could not be read: %s", exc)
    return tuple(one for one in found if one)


def device_id() -> bytes:
    """An id that stays with the machine through restarts, networks and names; b"" where it gives none."""
    if sys.platform == "darwin":
        class _Wait(ctypes.Structure):
            _fields_ = [("seconds", ctypes.c_long), ("nanoseconds", ctypes.c_long)]

        given = (ctypes.c_ubyte * 16)()
        try:
            if ctypes.CDLL(None).gethostuuid(given, ctypes.byref(_Wait(5, 0))) == 0 and any(given):
                return bytes(given)
        except (AttributeError, OSError) as exc:
            logger.info("The machine's hardware id could not be read: %s", exc)
        return b""
    for path in _MACHINE_IDS:
        try:
            if kept := path.read_text(encoding="utf-8").strip():
                return kept.encode()
        # not a failure: a system keeps it in one place or the other, or in neither.
        except (OSError, UnicodeDecodeError):
            continue
    return b""
