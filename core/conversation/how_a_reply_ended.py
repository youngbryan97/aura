"""How a generation behind her reply stopped, and whether that was her doing. One place says it.

Her worker names the event that ended each decode (mlx_worker_surface_quality._classify_generation_stop_reason). Some
are her model's own: its end of turn, a stop sequence it wrote, the start of another role's turn. The rest are the
runtime stopping it: a deadline, a cancel, a sentinel, a token limit. A reply she ended is whole however it reads, and a
reply the runtime stopped may be half a sentence, so everything that trims, repairs or continues a reply asks here.

Five places each kept a list of their own and no two agreed. A reply that ended on a stop sequence was finished to one
and cut short to another (tests/test_one_place_says_how_a_reply_ended.py).
"""
from __future__ import annotations

import re
from typing import Any

#: The worker's three names for her model ending its turn, and the two other servers use for the same event.
ENDED_BY_HER_MODEL = frozenset({"eos", "configured_stop", "role_continuation", "stop", "end_of_sequence"})

#: The worker also stops where everything a typed contract asked for has been said. Nothing is missing there either.
FINISHED = ENDED_BY_HER_MODEL | {"semantic_contract_satisfied"}


def _name(stop_reason: Any) -> str:
    return str(stop_reason or "").strip().lower()


def her_model_ended_it(stop_reason: Any) -> bool:
    """Whether her model ended the reply itself. An unrecorded stop is not known to be hers."""
    return _name(stop_reason) in ENDED_BY_HER_MODEL


def it_was_finished(stop_reason: Any) -> bool:
    """Whether nothing was left to say when the decode stopped."""
    return _name(stop_reason) in FINISHED


def the_turn_ended_it(trace: Any) -> bool:
    """Whether nothing was left to say in the last generation a turn's trace tells of."""
    told = trace if isinstance(trace, dict) else {}
    receipt = told.get("live_mind_surface_control_receipt")
    return (isinstance(receipt, dict) and it_was_finished(receipt.get("generation_stop_reason"))
            and not told.get("reply_generation_incomplete"))


_ONLY_CLOSES_IT = re.compile(r"""(?=\S)[*_`]{0,3}[.!?]?["'”’)\]}*_`]{0,4}""")


def only_closes_it(more: Any) -> bool:
    """Whether what she added, asked to go on with a reply, is only the mark that closes it.

    By itself a full stop is no reply. As the rest of one it says the reply was whole. LIVE 23 December 2026: a sentence
    she had ended herself was read as cut, for the word it ended on. Asked to go on she wrote the full stop, that was
    thrown away as punctuation only, and the turn ended with nothing sent.
    """
    return bool(_ONLY_CLOSES_IT.fullmatch(str(more or "").strip()))


__all__ = ["ENDED_BY_HER_MODEL", "FINISHED", "her_model_ended_it", "it_was_finished", "only_closes_it", "the_turn_ended_it"]
