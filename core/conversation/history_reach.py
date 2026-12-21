"""How much of the conversation this turn can afford to read.

LIVE 2026-09-17, asked "Aura, what is it like to be you":

    Prefill size: 10414 tokens from 44192 rendered chars (83 messages)
    prefill=10414 tokens/83.44s, decode=457 tokens/71.27s

Eighty-three of the hundred and fifty-five seconds went into reading a
conversation, for a question thirty-one characters long. Forty exchanges
were admitted because forty existed: recency deciding relevance, and the
one input to the prompt with no budget at all. The system prompt got one
on 2026-08-28, for the same defect measured the same way — a 96,430-character
system message serving an answer of fifty tokens — and history was left
out of it, counted as ``room_taken`` and treated as fixed.

So the rule here is the rule there, and it is not a number chosen by
hand: a turn may read for about as long as its own answer takes to write,
at rates the thinking reserve measured on this machine and kept across
restarts. The system prompt is what she cannot answer without and is
served first; history takes what is left, oldest exchanges dropped first,
so what is retained is always a contiguous suffix and no reference
resolves across a hole.

**What this deliberately does not do, and why.** The obvious mechanism is
to find the topic the turn is part of and keep that — admit the run of
exchanges that hang together and drop the rest. It was built and it was
measured, and on the live 33-exchange conversation of 2026-09-17 it found
nothing: scoring each junction by how much vocabulary the exchange before
it shares with everything after, against a null that places each term
across the conversation in proportion to how many exchanges carry it, the
z-score sat between -2.2 and +2.6 with no structure — 0.02, -0.09, 0.12,
0.13, 0.30 through the middle of it. Shared vocabulary between exchanges
in that conversation is what chance predicts, to two decimal places,
because almost all of it is function words. Lexical overlap does not find
a topic boundary in real dialogue, and three different nulls
(more-than-average, less-than-the-least, and drawn bags of words) each
failed differently before the honest one said there was nothing there.
A budget does not need to know what the turn is about.

**What meaning adds, measured 2026-10-02.** A budget still reads everything
it can afford, related or not, and on the desktop path nothing was timed, so
there was no budget at all. LIVE 20:26, "Bam 83 point game or Kobe 81 point
game?" reached all 40 exchanges about her code and a personality test; the
cortex read 9,935 tokens of them in 32.6s and the fallback read 18,137 in
84.8s, for an answer of two words. The judge in
``core/cognition/evidence_relevance.py`` is not the lexical overlap that
failed above: it compares meaning with the local encoder, at a boundary
calibrated on matched and mismatched query-passage pairs. Over that
conversation's 130 requests it placed the Bam question at 0.341 against every
earlier exchange, "how do you feel about getting tested like this" at 0.56
against the test runs, and 0.53 is the closest a request about her code came
to a test run. So a request also reaches back only as far as the oldest
earlier exchange the judge says it bears on. That can only shorten what a
budget allows, never lengthen it.

**Only what it bears on, measured 2026-10-03.** Reaching back to the oldest
exchange a request bears on brought everything after it along. Asked "Which
was better, Bam's 83 point game or Kobe's 81 point game?" in a conversation
where the same question had come up nine times among unrelated turns, the
reach went 22 exchanges back and the cortex read 10,071 tokens in 35 seconds,
most of it about other things. A request now reads the exchanges it bears on
and the last one, the adjacency pair it answers into; an exchange between
them that it does not bear on is left out, and the note that goes with the
history says how many were. A reference inside a kept exchange to one left
out can no longer resolve, which is the cost; the judge has said the request
does not need what was left out.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any

__all__ = [
    "HistoryReach",
    "measure_reach",
]


def _exchange_chars(entry: Any) -> int:
    if isinstance(entry, dict):
        return len(str(entry.get("user") or "")) + len(str(entry.get("aura") or ""))
    return len(str(entry or ""))


@dataclass
class HistoryReach:
    """What this turn can afford, and what it leaves behind."""

    #: Index of the oldest retained exchange. Everything from here on is kept.
    boundary: int
    #: Number of exchanges retained.
    retained: int
    #: Exchanges older than the boundary, not shown to the model.
    dropped: int = 0
    #: Characters retained, and the budget they were fitted to.
    kept_chars: int = 0
    budget_chars: int = 0
    #: Why the boundary landed where it did — for the turn record.
    reason: str = ""
    #: Indices of the exchanges retained, oldest first. From ``boundary`` on,
    #: less the ones the request does not bear on.
    kept: tuple[int, ...] = ()

    @property
    def cuts_anything(self) -> bool:
        return self.dropped > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary": self.boundary,
            "retained": self.retained,
            "dropped": self.dropped,
            "kept_chars": self.kept_chars,
            "budget_chars": self.budget_chars,
            "reason": self.reason,
            "kept": list(self.kept),
        }


def _exchange_text(entry: Any) -> str:
    if isinstance(entry, dict):
        return f"{entry.get('user') or ''}\n{entry.get('aura') or ''}"
    return str(entry or "")


def _exchanges_it_bears_on(exchanges: Sequence[Any], request: str) -> tuple[list[int], str]:
    """Indices of the exchanges before the last that ``request`` bears on.

    The last exchange is the adjacency pair the turn answers into and is never
    judged; with nothing earlier bearing on the request, the reach is the last
    exchange alone.
    """
    from core.cognition.evidence_relevance import assess_evidence_alignments

    earlier = exchanges[:-1]
    verdicts = assess_evidence_alignments(request, [_exchange_text(entry) for entry in earlier])
    bearing = [index for index, verdict in enumerate(verdicts) if verdict.measured and verdict.relevant]
    if not all(verdict.measured for verdict in verdicts):
        return bearing, f"{len(bearing)} measured match(es); some earlier exchange relevance was unavailable"
    if not bearing:
        return [], "no earlier exchange bears on this request (by meaning)"
    return bearing, f"{len(bearing)} earlier exchange(s) bear on this request (by meaning), the oldest {len(earlier) - min(bearing)} back"


def _from_earlier_sittings(exchanges: Sequence[Any], now: float | None) -> int:
    """How many of ``exchanges`` (oldest first) come before the sitting that is going on now.

    What a person and she said in an earlier sitting reaches her as memory, recalled with when it was; the
    conversation in front of her is this sitting's, and the last exchange, which a new one answers into after any
    break. LIVE 7 November 2026, after a day of rehearsals, each asking the same four things of other videos: "So what
    did you think of all three?" bore by meaning on seven earlier exchanges asking it, each answered of three other
    videos; one answer was given again word for word, of the wrong three. The next sitting's first answer named the
    presenter of an earlier sitting's video, read with that sitting's request.
    """
    from core.conversation.sitting import sitting_begins, when

    times = [when(entry.get("at")) if isinstance(entry, dict) else None for entry in exchanges]
    return sitting_begins(times, time.time() if now is None else float(now))


#: How much of the sitting going on now is read whole, in characters: about 3,000 tokens, which her model read in
#: about ten seconds on 8 November 2026 (300 to 330 tokens a second). Past it, what the request bears on is read.
#: LIVE 8 November 2026, rehearsal 10: "So what did you think of all three?" bore by meaning on none of the sitting's
#: three watchings, only its last exchange reached her, a failed step's "This did not complete", and she answered "I
#: can't watch the videos, so I don't have a personal reaction to them."
A_SITTING_READ_WHOLE_CHARS = 12_000


#: How much of the sitting going on now is read as it goes on, in characters, before the oldest of it is let go; and how much
#: is left when it is. About 7,000 tokens, of the 22,000 her model keeps read for one conversation.
#:
#: What was read for the turn before is read already. Her model keeps what it has read, and reads on from the first thing
#: that is different; a conversation whose beginning is the same each turn costs what is new in it. LIVE 24 November 2026,
#: over 43 turns, the median turn waited 14 s for its prompt to be read and the 90th in a hundred 53 s: of the prompts read
#: for a person, 28 in 28 that were looked up shared no more than three tokens with one read before, because which exchanges
#: a turn bore on, and how many its answer could afford, were chosen again each turn, and the first was never the same one.
READ_AS_IT_GOES_CHARS, LEFT_WHEN_LET_GO_CHARS = 28_000, 14_000

#: Where the conversation that is read began, for the sittings read lately: each the exchange it began with.
_BEGAN_WITH: deque[int] = deque(maxlen=64)
_BEGAN_LOCK = Lock()


def _read_as_it_goes(exchanges: Sequence[Any], sitting: range, sizes: Sequence[int]) -> range:
    """The exchanges of this sitting that are read: all of it, and once that is more than is read, the last of it, from one
    exchange on that stays where it is until what has been said since is as much again."""
    if sum(sizes[index] for index in sitting) <= READ_AS_IT_GOES_CHARS:
        return sitting
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    audience = (scope.principal_id, scope.principal_surface, scope.session_id) if scope is not None else ()
    marks = {}
    for index in sitting:
        exchange = exchanges[index]
        identity = exchange.get("exchange_id")
        marks[index] = hash((audience, identity or _exchange_text(exchange)))
    since, began = 0, {}
    for index in reversed(sitting):
        since += sizes[index]
        began[index] = since
    with _BEGAN_LOCK:
        for index in sitting:
            if marks[index] in _BEGAN_WITH and began[index] <= READ_AS_IT_GOES_CHARS:
                return range(index, sitting.stop)
        first = next((index for index in sitting if began[index] <= LEFT_WHEN_LET_GO_CHARS), sitting.stop - 1)
        _BEGAN_WITH.append(marks[first])
        return range(first, sitting.stop)


def _this_sitting(exchanges: Sequence[Any], now: float | None) -> range | None:
    """The indices of the sitting going on now; None where an exchange's time is unknown, so where it began is too."""
    from core.conversation.sitting import when

    if not all(isinstance(entry, dict) and when(entry.get("at")) is not None for entry in exchanges):
        return None
    return range(_from_earlier_sittings(exchanges, now), len(exchanges))


def measure_reach(
    exchanges: Sequence[Any], *, budget_chars: int = 0, request: str = "", now: float | None = None
) -> HistoryReach:
    """Fit ``exchanges`` to ``budget_chars`` and to what ``request`` bears on.

    A budget of zero means nothing was timed, so there is nothing for the
    reading to be proportionate to; only meaning then shortens the reach.
    Without a request either, the conversation goes through whole rather
    than cut by a guess, which is the same answer
    :func:`core.brain.llm.context_budget.budget_for_answer` gives.
    """

    count = len(exchanges)
    sizes = [_exchange_chars(entry) for entry in exchanges]
    total = sum(sizes)
    if count == 0:
        return HistoryReach(boundary=0, retained=0, reason="no delivered exchanges")

    sitting = _this_sitting(exchanges, now)
    if sitting is not None and len(sitting):
        # The conversation in front of her: read already but for what is new, so neither what an answer affords nor what
        # this turn bears on is what decides how much of it there is.
        read = _read_as_it_goes(exchanges, sitting, sizes)
        kept = tuple(read)
        return HistoryReach(
            boundary=read.start, retained=len(kept), dropped=count - len(kept), kept_chars=sum(sizes[index] for index in kept),
            budget_chars=max(0, budget_chars), kept=kept,
            reason=f"this sitting's {len(kept)} of {len(sitting)} exchange(s) are read as it goes on"
                   + (f"; {sitting.start} from sittings before this one, which reach her as memory" if sitting.start else ""))

    boundary = 0
    reasons = []
    if budget_chars <= 0:
        reasons.append("nothing timed yet, so no budget to be proportionate to")
    elif total <= budget_chars:
        reasons.append(f"the whole conversation fits: {total} of {budget_chars} chars")
    else:
        # The last completed exchange is the adjacency pair this turn answers
        # into. Cutting what was just said is never the right saving, so it is
        # retained even when it alone is over budget.
        boundary = count - 1
        kept = sizes[-1]
        for index in range(count - 2, -1, -1):
            if kept + sizes[index] > budget_chars:
                break
            kept += sizes[index]
            boundary = index
        reasons.append(
            f"an answer this long affords {budget_chars} chars of reading; "
            f"{count - boundary} of {count} exchanges fit in {kept}"
        )
    kept = tuple(range(boundary, count))
    if str(request or "").strip() and count > 1:
        begins = _from_earlier_sittings(exchanges, now)
        if begins == count:
            kept = (count - 1,)
            reasons.append("the previous sitting ended; retained the last completed exchange")
        else:
            bearing, said = _exchanges_it_bears_on(exchanges, str(request))
            reasons.append(said)
            kept = tuple(index for index in kept if (index >= begins and index in bearing) or index == count - 1)
        boundary = kept[0]

    return HistoryReach(
        boundary=boundary,
        retained=len(kept),
        dropped=count - len(kept),
        kept_chars=sum(sizes[index] for index in kept),
        budget_chars=max(0, budget_chars),
        reason="; ".join(reasons),
        kept=kept,
    )
