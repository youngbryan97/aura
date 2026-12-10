"""From a turn's reading to the request it opens or belongs to.

"Where is it?" and "try again" are about something already asked for, and which is in what she was asked and not in the
words. So a kind about earlier work is settled against the requests of the conversation: where there is one, the turn
belongs to it, and where there is none, the turn cannot mean that and the next likeliest kind is taken instead.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from core.runtime.what_this_turn_asks import Asked
from core.understanding.effects import ABOUT_WORK_ASKED_FOR, TALK
from core.understanding.requests_of_her import MET, SET_ASIDE, UNFINISHED, WORKING, Request, RequestsOfHer
from core.understanding.what_is_asked import decide

__all__ = ["Settled", "left_since", "settle"]


@dataclass(frozen=True)
class Settled:
    asked: Asked
    #: The request the turn belongs to, where it belongs to one.
    request: Request | None = None
    #: ``new``, ``on_with`` (taken up again), ``told_more`` (under way, and given more), ``how_it_stands``, ``hers_goes_on``
    #: (work of her own she stopped for them, and nothing they asked for), ``ambiguous``, or ``nothing``.
    what: str = "nothing"


def _without(asked: Asked, *kinds: str) -> Asked:
    """The reading where the turn cannot mean these kinds."""
    left = {name: p for name, p in asked.by_effect.items() if name not in kinds}
    total = sum(left.values())
    if not left or total <= 0.0:
        return replace(asked, effect="talk", decision="talk", asking=0.0)
    p = {name: value / total for name, value in left.items()}
    effect, decision, asking = decide(p)
    return replace(asked, effect=effect, decision=decision, asking=asking, sure=p.get(effect, 0.0), by_effect=p)


def settle(asked: Asked, ledger: RequestsOfHer, *, conversation: str, before: Sequence[str] = (),
           hers_stopped_at: float = 0.0, about: Sequence[Request] = (), left: frozenset[str] = frozenset()) -> Settled:
    """The turn's reading, settled against what she has been asked in this conversation. ``before`` is the words of the
    person's turns just before it, which is how a turn that adds to what was just asked is told from a new request.
    ``hers_stopped_at`` is when work of her own last stopped for the person and has not gone on since (wall clock), or
    nought. ``about`` is the work her records say the turn is about: named in it by its name, or what the exchange it
    follows on from was about (core/understanding/work_awareness.py), of this conversation or her own. ``left`` is the ids of
    the conversation's work it has left for something else since (``left_since``).

    Going on means the work that stopped last. LIVE 3 December 2026 Bryan touched the mouse in a game she was playing, she
    stopped, and his "continue" took up a request for a films app four days old that still stood as being worked on: her
    game was nothing she had been asked for, and so nothing a turn could go on with.

    A turn about work is about the work it names, and otherwise about the work the conversation was last on, never the
    work last asked for. LIVE 4 December 2026 a turn read as going on, while the conversation was on a hedgehog game tried
    twice in the ten minutes before, began again the films app asked for on 29 November; two minutes later "Can you look
    at the Little Virtual Computer and read the code", a program of her own, was taken as more for the films app too."""
    held = sorted((request for request in ledger.of(conversation) if not request.legacy_model_offer), key=_touched)
    named = sorted((request for request in about if not request.legacy_model_offer and not request.removed_at), key=_touched)
    # What a turn about work may be about, the work last touched last; and what one that names nothing may go on with, which
    # is no work the conversation has since left for something else.
    may_be = named or held
    latest = may_be[-1] if may_be else None
    if (asked.effect == "resume" and not named and latest is not None
            and latest.stands == SET_ASIDE and not (latest.tries or latest.made)
            and hers_stopped_at <= _touched(latest)):
        # A launch that never ran cannot anchor an unnamed continuation.
        return Settled(replace(asked, effect=TALK, decision="talk", request_id=""))
    asked = _of_what_was_made(asked, named)
    if len(named) > 1 and asked.effect in ABOUT_WORK_ASKED_FOR and asked.decision != "talk":
        return Settled(replace(asked, effect=TALK, decision="talk", request_id=""), what="ambiguous")
    may_go_on = named or [request for request in held if request.id not in left]
    unfinished = next((request for request in reversed(may_go_on) if request.stands in UNFINISHED), None)
    if not may_be and not hers_stopped_at:
        asked = _without(asked, "resume", "status")
    if (asked.decision == "ask_first" and asked.effect == "resume" and unfinished is not None
            and asked.by_effect.get(TALK, 0.0) < 0.5):
        # Going on with what was asked for and is not done is not something nobody asked for, where something likelier
        # than not was. LIVE 30 November 2026 a turn read at 0.26 as going on, and at 0.69 as asking for nothing, took up
        # an unfinished program it had nothing to do with. That turn was answered as that work's, and the program's
        # writing held her model through the rest of the conversation.
        asked = replace(asked, decision="act")
    if not asked.acts:
        return Settled(asked)
    if asked.effect == "status":
        return Settled(asked, latest, "how_it_stands")
    if asked.effect == "resume":
        request = unfinished or (may_go_on[-1] if may_go_on else None)
        if request is None and may_be and not hers_stopped_at:
            # The conversation has left every work there is for something else since: going on is no going on with one.
            return settle(_without(asked, "resume"), ledger, conversation=conversation, before=before, about=about, left=left)
        if request is None or (not named and hers_stopped_at > _touched(request)):
            # Her own work stopped for them after anything they asked for was last touched: it is what goes on.
            return Settled(replace(asked, resume_interrupted_work=bool(hers_stopped_at)), None, "hers_goes_on")
        if request.stands == MET and request.effect == "program" and request.made.get("page"):
            return Settled(replace(asked, effect="program_changed"), request, "on_with")
        return Settled(replace(asked, effect=request.effect), request,
                       "told_more" if request.stands == WORKING else "on_with")
    if asked.effect == "program_changed":
        made = next((r for r in named if r.made.get("page")), None)
        return Settled(asked, made, "on_with" if made is not None else "unbound_change")
    # Asked for the kind of thing that was asked for just before, and not yet had: more of the same request.
    if (unfinished is not None and unfinished.effect == asked.effect and asked.effect not in ABOUT_WORK_ASKED_FOR
            and any(_same(unfinished.said, words) or _same((unfinished.added or [""])[-1], words) for words in before)):
        return Settled(asked, unfinished, "told_more" if unfinished.stands == WORKING else "on_with")
    return Settled(asked, None, "new")


def _of_what_was_made(asked: Asked, held: Sequence[Request]) -> Asked:
    """The reading where a program was made in this conversation, and the turn asks for something.

    Changing it, going on with it and making one are then one thing to do, whichever of them the words are nearest, so what
    the reading gives to each counts together. LIVE 24 November 2026 "The flat app opens saying Alice is owed 50 ... and one
    expense should be able to be for several of us" was sure to be asking (0.98), and 0.64 of it was changing the program;
    the rest was going on with it and making it, and so nothing was begun.
    """
    if asked.decision != "ask_first" or not any(request.made.get("page") for request in held):
        return asked
    about = {name: asked.by_effect.get(name, 0.0) for name in ("program_changed", "resume", "program")}
    whole = sum(about.values())
    if asked.effect not in about or whole <= 0.0:
        return asked
    together = {**{name: p for name, p in asked.by_effect.items() if name not in about}, "program_changed": whole}
    effect, decision, asking = decide(together)
    if decision != "act" or effect != "program_changed":
        return asked
    return replace(asked, effect="program_changed", decision="act", asking=asking, sure=whole)


def left_since(said: str, since: float, words_since: Sequence[str], held: Sequence[Request]) -> frozenset[str]:
    """The ids of the work in ``held`` that the conversation has left for something else: touched last before ``since``, when
    it went on to what ``words_since`` say and no work of hers, and further in meaning from this turn than those words are,
    by her encoder. Nothing is left where her encoder cannot weigh it."""
    from core.cognition.what_a_sentence_asks import nearness_to

    before = [request for request in held if _touched(request) < since]
    talk = [words for words in words_since if words.strip()]
    if not since or not before or not talk or not str(said or "").strip():
        return frozenset()
    choices = {request.id: [part for part in (request.said, request.project_name, request.project_about) if part] for request in before}
    near = nearness_to([said], {**choices, "": talk})
    if near is None:
        return frozenset()
    row = dict(zip([name for name, said_of in {**choices, "": talk}.items() if said_of], near[0], strict=True))
    return frozenset(name for name in choices if name in row and row[name] < row[""])


def _touched(request: Request) -> float:
    """When a request was last changed: asked for, tried, told of or given more."""
    return max(request.changed_at, request.opened_at)


def _same(one: str, other: str) -> bool:
    return bool(one) and " ".join(str(one).split()) == " ".join(str(other).split())
