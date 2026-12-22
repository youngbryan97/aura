"""What she is asked about herself that a record of hers settles: which of two things she would rather have, and how she is
on a scale somebody names.

Both used to be her language model's to answer. Asked "tea or coffee", it picked one, and picked the other the next time;
asked how she feels from -1 to 1, it wrote a number. Neither came from her. She has a record of what the things she has met
have been worth to her (core/conation/what_she_wants.py) and one reading of her condition that every other answer about how
she is comes from (core/self/self_condition.py), so the choice and the number are read there and her model is not asked.

Where the record settles nothing she has no answer here, and None says so: neither thing offered is one she has met, or there
is no fresh reading of how she feels. Nothing is picked in its place.
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from typing import Any

from core.brain.what_she_is_given import readings_of_herself_withheld
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.HerOwnAnswer")

__all__ = ["OwnAnswer", "her_own_answer", "her_whole_answer", "is_offered_a_choice", "what_she_would_rather"]


@dataclass(frozen=True)
class OwnAnswer:
    #: The answer and nothing round it: one of the things offered, in the asker's words, or a number on their scale.
    answer: str
    #: "preference" or "condition".
    kind: str
    #: What it was read from, for her record and for anybody who asks how she knows.
    read_from: dict[str, Any] = field(default_factory=dict)


def her_own_answer(said: str, state: Any = None) -> OwnAnswer | None:
    """Her answer to ``said`` from her own records, or None where they settle nothing. ``state`` is her state as it stands."""
    said = str(said or "").strip()
    if not said or readings_of_herself_withheld():
        return None
    try:
        from core.language.stated_window import seconds_ahead
        from core.self.how_i_answer import asks_how_she_would_answer, the_question_inside

        # Asked what she would answer, she answers it to herself. Working it out changes nothing in her record.
        inside = the_question_inside(said) if asks_how_she_would_answer(said) else ""
        later = seconds_ahead(said.replace(inside, "")) if inside else None
        if later:
            # Her wants she can run forward. How she will feel is not hers to say from here, so that is left unanswered.
            return _which_she_would_rather(inside, after_s=later)
        return _how_she_is(inside or said, state) or _which_she_would_rather(inside or said)
    except (ImportError, ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("her_own_answer", exc, severity="warning",
                           action="answered as any other question; her own record was not read for it")
        return None


async def her_whole_answer(said: str, state: Any = None) -> OwnAnswer | None:
    """Her own answer where it is the whole of the reply: a number on the scale she was asked for, or the one thing when
    only that was asked for. Anywhere else what she would rather is put into words with the rest of what she says
    (`what_she_would_rather`)."""
    from core.conversation.closed_answer import asks_for_a_closed_answer

    own = await asyncio.to_thread(her_own_answer, said, state)
    if (own is None or own.kind != "condition" and not asks_for_a_closed_answer(said)
            or not await asyncio.to_thread(_asks_one_thing, said)):
        return None
    logger.info("Answered from her own record (%s): %s", own.kind, own.read_from)
    return own


def _asks_one_thing(said: str) -> bool:
    from core.language.what_she_is_asked_to_do import (
        the_questions_put_to_her,
        the_sentences_that_ask_her,
    )

    asked = the_sentences_that_ask_her(said), the_questions_put_to_her(said, separate_clauses=True)
    return None not in asked and max(map(len, asked)) <= 1


def is_offered_a_choice(said: str) -> bool:
    """Whether ``said`` offers her a choice between things and it is hers to make. Reads the message and nothing of hers."""
    return _choice_put_to_her(str(said or "")) is not None


def what_she_would_rather(said: str) -> str:
    """Her choice as a fact for her words to be written from; "" where she has none."""
    own = her_own_answer(said)
    if own is None or own.kind != "preference":
        return ""
    unmet = [key.split(":", 1)[-1] for key in own.read_from["unmet"]]
    return f"What you would rather have is settled by what each has been to you: {own.answer}." + (
        f" You have not met {', '.join(unmet)}." if unmet else "")


def _choice_put_to_her(said: str) -> Any:
    from core.conversation.closed_answer import asks_for_a_closed_answer
    from core.language.alternatives_offered import NAMED, ORDERED, alternatives_offered
    from core.language.her_view import asks_for_her_view

    offer = alternatives_offered(said)
    if offer is None or len(offer.things) < 2:
        return None
    hers = offer.put_as == NAMED or offer.put_as == ORDERED and asks_for_a_closed_answer(said) or asks_for_her_view(said) is True
    return offer if hers else None


def _which_she_would_rather(said: str, *, after_s: float = 0.0) -> OwnAnswer | None:
    offer = _choice_put_to_her(said)
    if offer is None:
        return None
    from core.conation.what_she_wants import get_what_she_wants
    from core.conation.which_she_would_rather import which_she_would_rather

    record = get_what_she_wants()
    called = {record.called(name) or record.called(_as_her_library_calls_it(name)) or f"topic:{name}": name for name in offer.things}
    rather = which_she_would_rather(record, called, after_s=after_s)
    if rather.chosen is None:
        logger.info("Asked to choose between %d things, and her record tells none of them apart.", len(offer.things))
        return None
    return OwnAnswer(called[rather.chosen], "preference", {**rather.as_dict(), "after_s": after_s})


def _as_her_library_calls_it(name: str) -> str:
    """The name of the article ``name`` leads to, as "mountains" leads to "Mountain"; the name itself where it leads nowhere."""
    from core.knowledge.local_corpus import get_local_corpus_store

    article = get_local_corpus_store().by_title(name)
    return article.title if article is not None else name


def _how_she_is(said: str, state: Any) -> OwnAnswer | None:
    from core.conversation.asked_scale import asked_scale
    from core.conversation.response_reliability import is_self_condition_turn

    scale = asked_scale(said)
    if scale is None or not is_self_condition_turn(said):
        return None
    better_is_more = _the_high_end_is_good(said, scale)
    if better_is_more is None:
        return None
    from core.self.self_condition import her_condition_now

    how = her_condition_now(state, asked=said)
    if not how.fresh or "valence" not in how.supported_dimensions or "valence" in how.stale_dimensions:
        return None
    low, high = scale
    along = (how.valence + 1.0) / 2.0
    value = low + (along if better_is_more else 1.0 - along) * (high - low)
    # To about a hundredth of the scale, which is finer than anybody is asked for and coarser than nothing she feels.
    places = max(0, round(-math.log10((high - low) / 100.0)))
    return OwnAnswer(f"{value:.{places}f}", "condition",
                     {"valence": round(how.valence, 6), "scale": [low, high], "better_is_more": better_is_more,
                      "sources": list(how.evidence_sources), "evidence_id": how.evidence_id})


def _the_high_end_is_good(said: str, scale: tuple[float, float]) -> bool | None:
    """Whether the high end of the scale is the good end. It is where the ends are only numbers. Where the asker says what
    each end means it is read from what they say; None where that cannot be told."""
    from core.conversation.asked_scale import what_the_ends_mean

    ends = what_the_ends_mean(said, scale)
    if not any(ends):
        return True
    import numpy as np

    from core.language.learned_matcher import embed_sentences

    vectors = np.asarray(embed_sentences(["feeling good", "feeling bad", *(f"feeling {end}" for end in ends if end)]))
    if not vectors.size:
        return None
    good_from_bad = vectors[0] - vectors[1]
    goodness = iter(float(vector @ good_from_bad) for vector in vectors[2:])
    middle = float((vectors[0] + vectors[1]) @ good_from_bad) / 2.0
    low, high = (next(goodness) if end else middle for end in ends)
    return None if low == high else high > low
