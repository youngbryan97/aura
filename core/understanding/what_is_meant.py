"""What a turn means that names nothing of its own: what was last put between them.

"Do it" says that something is to be done and not what. What it is was said before, as something they asked her for or
something she offered. LIVE 30 November 2026, in a half hour in which she was to act with Bryan, each turn was taken by
its own words alone. How far it could reach, and what it could use, were worked out from a few words that said neither.

Whether a turn names anything is told from its grammar: a noun, a name, a number or an address, as "the blue kettle" is
and "it" is not. One that names something is taken as it always was. One that does not goes on from the latest turn, of
theirs or hers, that says what is to be done. What each says is told from its grammar too: what asks her for something,
and what she puts to them as an offer. What else she offers is held as a request of theirs that waits for a yes
(interface/routes/chat_carrying_out.py).

What was said before is not taken along with it. Somebody can have put a password there, and what she works from is put
into forms, and kept. What is taken is what is to be done, and the addresses they named, without whatever else an
address can carry.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from core.understanding.examples import Turn

__all__ = ["Meant", "confirms_the_previous_act", "names_something", "what_it_goes_on_from"]

#: The kinds of word that name something.
_NAMES = frozenset({"NOUN", "PROPN", "NUM", "SYM"})


@dataclass(frozen=True)
class Meant:
    """What a turn goes on from."""

    #: What is to be done, in order.
    acts: tuple[str, ...]
    #: The requested acts and any addresses the person named, latest first.
    theirs: tuple[str, ...]


def confirms_the_previous_act(typed: str, meant: Meant) -> bool:
    """Check whether the person's new act explicitly refers back to this action."""
    from core.language.what_she_is_asked_to_do import referential_action_predicate, the_verbs_asked_of_her

    predicate = referential_action_predicate(typed)
    if predicate is None or not meant.acts:
        return False
    if predicate == "do":
        # English pro-verb with a referential object stands for the whole act.
        return True
    return len(meant.acts) == 1 and the_verbs_asked_of_her(meant.acts[0]) == [predicate]


def names_something(said: str) -> bool | None:
    """Whether ``said`` names anything; None where it cannot be parsed."""
    from core.language.english_grammar import parse

    parsed = parse(" ".join(str(said).split()))
    if parsed is None:
        return None
    return any(word.pos_ in _NAMES or word.like_url or word.like_email for word in parsed)


def _addresses(turns: Sequence[Turn]) -> list[str]:
    """The web addresses they named, the latest first: where each is and no more, since what comes after the path, and a
    name before the host, can be a way in."""
    from core.language.english_grammar import parse

    found: dict[str, None] = {}
    for turn in reversed(turns):
        if turn.role != "user" or (parsed := parse(" ".join(turn.said.split()))) is None:
            continue
        for word in parsed:
            if not word.like_url:
                continue
            try:
                at = urlsplit(word.text if "://" in word.text else f"https://{word.text}")
                host = at.hostname if at.scheme in ("http", "https") else None
                where = f"{at.scheme}://{host}{f':{at.port}' if at.port else ''}{at.path}" if host else ""
            # not a failure: what looks like an address and is none names nowhere.
            except ValueError:
                continue
            if where:
                found.setdefault(where)
    return list(found)


def what_it_goes_on_from(said: str, before: Sequence[Turn]) -> Meant | None:
    """What ``said`` means, where it names nothing and what was said ``before`` it, the latest last, says what is to be
    done. None where it names something, where nothing before it says that, or where it cannot be told."""
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her
    from core.runtime.hardening import redact_text
    from core.understanding.steps_of_a_promise import what_she_offers

    if names_something(said) is not False:
        return None
    for turn in reversed(before):
        # Before it is parsed: what shows that something is a password can be a mark an act leaves out.
        words = redact_text(turn.said)
        if turn.role == "assistant":
            # An offer can make an earlier referent ambiguous. Only an admitted
            # request record can make the offer itself executable.
            if what_she_offers(words, put=True):
                return None
            continue
        if turn.role != "user":
            continue
        acts = tuple(the_acts_asked_of_her(words) or ())
        if any(names_something(act) for act in acts):
            return Meant(acts, (*acts, *_addresses(before)))
    return None
