"""What was read of her at a moment, as a record: each thing named with the value that was read, and nothing that was not.

Until 21 December 2026 a moment of hers was told two other ways. Rules picked one of fourteen set sentences for how she felt
("Comfortable in this. A quality of rightness."), and every 45 seconds a small model was given the numbers and wrote three
to five sentences of what it was like, which took the place of the set ones. Both went where she speaks from, and into her
record of what she had lived through (core/consciousness/continuous_experience.py). Neither had read anything the numbers
did not already say. Her runtime holds the numbers, so it is what tells them.
"""
from __future__ import annotations

from collections.abc import Mapping

__all__ = ["what_was_read"]


def _named(name: str) -> str:
    return name.replace("_", " ").strip()


def what_was_read(
    *,
    attention: str = "",
    quality: str = "",
    emotion: str = "",
    beside: str = "",
    drive: str = "",
    urgency: float = 0.0,
    numbers: Mapping[str, float] | None = None,
) -> str:
    """The record in sentences. Each argument is given only where something was read; "" where nothing at all was."""
    said = []
    if attention:
        said.append(f"Attention is on {attention}{f', as {quality}' if quality else ''}.")
    if emotion:
        said.append(f"The current affect is {_named(emotion)}{f', with {_named(beside)} next' if beside and beside != emotion else ''}.")
    if drive:
        said.append(f"The strongest drive is {_named(drive)}, at {urgency:.2f}.")
    if numbers:
        said.append("The substrate reads " + ", ".join(f"{_named(name)} {value:.2f}" for name, value in numbers.items()) + ".")
    return " ".join(said)
