"""Remove retired private affordance controls from visible chat replies."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Include unknown names, alternate brackets, and partial controls in cleanup.
_CONTROL_SPAN_RE = re.compile(
    r"(?:"
    r"⟦\s*affordance\s*:[^⟧]{0,4096}⟧"
    r"|\[\[\s*affordance\s*:[^\]]{0,4096}\]\]"
    r"|<<\s*affordance\s*:[^>]{0,4096}>>"
    r"|\[\s*affordance\s*:[^\]]{0,4096}\]"
    r")",
    re.IGNORECASE | re.DOTALL,
)
_CONTROL_HEAD_RE = re.compile(
    r"(?:⟦|\[\[|<<|\[)\s*affordance\s*:\s*[a-z_][a-z0-9_-]*"
    r"(?:\s+[a-z_][a-z0-9_]*=(?:\"[^\"]*\"|'[^']*'|[^\s⟧\]>]+))*"
    r"\s*(?:⟧|\]\]|>>|\])?",
    re.IGNORECASE,
)
_CONTROL_START_RE = re.compile(
    r"(?:⟦|\[\[|<<|\[)\s*affordance\s*:",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AffordanceSanitization:
    """Result of enforcing the private-control/user-prose boundary."""

    text: str
    changed: bool
    removed_controls: int
    malformed_controls: int


def sanitize_affordance_control_syntax(text: str) -> AffordanceSanitization:
    """Strip complete and malformed affordance controls from visible prose.

    Complete spans are removed first. A malformed control then loses only its
    control head and parseable key/value arguments, preserving surrounding
    natural language whenever possible. The final start-marker pass guarantees
    that no executable-looking prefix survives.
    """

    original = str(text or "")
    complete = list(_CONTROL_SPAN_RE.finditer(original))
    cleaned = _CONTROL_SPAN_RE.sub("", original)
    partial = list(_CONTROL_HEAD_RE.finditer(cleaned))
    cleaned = _CONTROL_HEAD_RE.sub("", cleaned)
    residual = list(_CONTROL_START_RE.finditer(cleaned))
    cleaned = _CONTROL_START_RE.sub("", cleaned)
    if complete or partial or residual:
        from core.utils.text_after_removal import closed_up

        # The gap a removed control left is closed inside its line; indentation and fenced code stay as written.
        cleaned = closed_up(cleaned.replace("⟦", "").replace("⟧", ""))
    cleaned = cleaned.strip()
    removed = len(complete) + len(partial) + len(residual)
    return AffordanceSanitization(
        text=cleaned,
        changed=cleaned != original.strip(),
        removed_controls=removed,
        malformed_controls=len(partial) + len(residual),
    )
