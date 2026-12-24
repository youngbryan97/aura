"""Typed state for continuing an interrupted user-facing answer."""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping

logger = logging.getLogger(__name__)

# Leave room beneath the resident prefill ceiling for the system contract,
# original request, and recent conversation. The complete draft remains in
# request state for validation and deterministic merging; only the suffix is
# placed back in the model's context when an unusually large answer continues.
CONTINUATION_PROMPT_PREFIX_MAX_CHARS = 32_000


def continuation_state_text(value: object) -> str:
    """Return the authored partial answer without flattening its structure."""

    return str(value or "").strip()


def continuation_prompt_prefix(value: object) -> str:
    """Return the exact suffix ending at the interrupted decoding boundary."""

    text = continuation_state_text(value)
    if len(text) <= CONTINUATION_PROMPT_PREFIX_MAX_CHARS:
        return text
    return text[-CONTINUATION_PROMPT_PREFIX_MAX_CHARS:]


#: The fewest tokens a reply is given to go on in.
_LEAST_ROOM = 512
_SENTENCE_ENDS = re.compile(r"\n+|(?<=[.!?])\s+")
#: English and code run at about this many characters to a token, taken low so that the room is never less than what is written.
_CHARACTERS_TO_A_TOKEN = 3


def room_to_go_on(written: object, answer_floor: int) -> int:
    """How many tokens a reply goes on in: as many as it has taken so far. Its length is not known before it is written, and doubling
    reaches any length in a few pieces, where pieces of one size reach a long reply in dozens."""

    return max(_LEAST_ROOM, min(int(answer_floor), 1024), len(continuation_state_text(written)) // _CHARACTERS_TO_A_TOKEN)


def says_more(before: object, now: object) -> bool:
    """Whether ``now`` goes on from ``before`` with something that was not there. A reply going round writes the same sentences again."""

    first, whole = continuation_state_text(before), continuation_state_text(now)
    added = whole[len(first):].strip()
    if not added or added in first:
        return False
    # The first piece ends a sentence that was cut and the last may be cut itself, so neither shows anything.
    pieces = [piece.strip() for piece in _SENTENCE_ENDS.split(added)][1:-1]
    return not pieces or any(piece and piece not in first for piece in pieces)


#: The most pieces a reply is written in. Each may be as long as all before it, so no reply that fits a conversation needs so many.
MOST_PIECES = 12


def goes_on(before: object, now: object, pieces: int) -> bool:
    """Whether a reply whose room ran out is given more, after ``pieces`` further ones. That is no failed attempt, so none is counted and
    it has the rest of the turn. 23 December 2026 two replies of thousands of characters were served cut, because a request of one
    part is allowed two attempts."""

    more = pieces < MOST_PIECES and says_more(before, now)
    if more:
        logger.info("The reply's room ran out at %d characters; it goes on (piece %d).", len(continuation_state_text(now)), pieces + 1)
    return more


def stopped_for_room(stop_reason: object) -> bool:
    """Whether the writing stopped because the room it was given was full, and not because it was finished."""

    return str(stop_reason or "").strip().lower() == "max_tokens"


def space_around(written: object) -> dict[str, str]:
    """The white space a piece of writing begins and ends with. A piece is handed on without it, and where the next one is joined on it
    tells the end of a line from the middle of a word."""

    text = str(written or "")
    if not text.strip():
        return {}
    return {"space_before": text[: len(text) - len(text.lstrip())], "space_after": text[len(text.rstrip()):]}


def space_kept(receipt: Mapping[str, object]) -> dict[str, str]:
    """The two of ``space_around`` as a receipt carries them, where they are white space and no more."""

    return {one: str(receipt[one]) for one in ("space_before", "space_after") if one in receipt and re.fullmatch(r"\s{0,8}", str(receipt[one]))}


def space_between(before: Mapping[str, object], now: Mapping[str, object]) -> str | None:
    """What stood between two pieces, where the second was written on from the very end of the first; None where that is not known."""

    left, right = space_kept(before).get("space_after"), space_kept(now).get("space_before")
    return left + right if now.get("continuation_resume_applied") is True and left is not None and right is not None else None
