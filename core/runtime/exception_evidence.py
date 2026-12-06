"""Data identifying the cause of a failure without reading its prose."""
from __future__ import annotations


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
