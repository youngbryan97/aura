"""Data identifying the cause of a failure without reading its prose."""
from __future__ import annotations

import sys


def exception_evidence(error: BaseException) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Capture qualified cause types and typed exception codes."""
    chain: list[BaseException] = []
    held: BaseException | None = error
    while held is not None and len(chain) < 6:
        chain.append(held)
        held = held.__cause__ or (None if held.__suppress_context__ else held.__context__)
    codes = tuple((name, str(value)) for one in chain for name in ("sqlite_errorname", "sqlite_errorcode")
                  if isinstance(value := getattr(one, name, None), (str, int)) and not isinstance(value, bool))
    return tuple(f"{type(one).__module__}.{type(one).__qualname__}" for one in chain[1:]), codes


def is_external_failure(error_type: str, causes: tuple[str, ...] = ()) -> bool:
    """Recognize environmental failures by exception ancestry, including wrapped causes."""
    import http.client
    import socket
    import ssl
    import urllib.error

    external = (TimeoutError, ConnectionError, socket.gaierror, ssl.SSLError, urllib.error.URLError,
                http.client.HTTPException)

    def is_external(spelled: str) -> bool:
        parts = spelled.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            found = sys.modules.get(".".join(parts[:cut]))
            for name in parts[cut:]:
                found = getattr(found, name, None)
            if isinstance(found, type):
                return issubclass(found, external)
        return False

    return any(is_external(spelled) for spelled in (error_type, *causes) if spelled)
