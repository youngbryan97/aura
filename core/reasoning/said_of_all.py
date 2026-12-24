"""What follows from statements of everybody, somebody and nobody, beside those of one that is named.

Two forms are added to the statements of core/reasoning/what_is_said.py, with ``ANYBODY`` standing in them for whoever it is:

- ``["every", of, then]``: whoever ``of`` is so of, ``then`` is so of too. ``of`` is None where it is said of everybody.
- ``["some", of, then]``: there is one of whom both are so.

Such statements are of one individual at a time, so nothing has to be searched that has no end. Take the ones that are named, and for
each statement of all or of some one more, who is its exception or its example. If any world fits the statements, the part of it that
holds only these fits them too: what is so of everybody is so of fewer, and each exception and example is still there. So the
statements are put of each of these in turn, and the engine that works them out does so exactly.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from core.reasoning.what_is_said import NOT_SETTLED, Statements, is_a_statement

__all__ = ["ANYBODY", "both", "either", "follows", "implied", "is_said_of_all", "of_whom", "put_of"]

ANYBODY = "*"


def both(*claims: Any) -> Any:
    return claims[0] if len(claims) == 1 else ["count", list(claims), len(claims), len(claims)]


def either(*claims: Any) -> Any:
    return claims[0] if len(claims) == 1 else ["count", list(claims), 1, len(claims)]


def implied(given: Any, then: Any) -> Any:
    return ["count", [given, ["not", then]], 0, 1]


def is_said_of_all(one: Any) -> bool:
    """Whether ``one`` is a statement in the forms of what_is_said, or in the two above."""
    if not isinstance(one, (list, tuple)) or not one:
        return False
    if one[0] in ("every", "some"):
        return len(one) == 3 and (one[1] is None or is_a_statement(one[1])) and is_a_statement(one[2])
    if one[0] == "not":
        return len(one) == 2 and is_said_of_all(one[1])
    if one[0] == "count":
        return (len(one) == 4 and isinstance(one[1], (list, tuple)) and bool(one[1]) and all(map(is_said_of_all, one[1]))
                and all(type(bound) is int for bound in one[2:]))
    return is_a_statement(one)


def put_of(claim: Any, who: str) -> Any:
    """``claim`` with ``who`` for whoever it is."""
    if isinstance(claim, (list, tuple)):
        return [put_of(part, who) for part in claim]
    return who if claim == ANYBODY else claim


def of_whom(claim: Any) -> Iterator[str]:
    """Each one a statement names."""
    kind = claim[0]
    if kind in ("so", "stands"):
        yield claim[1]
    elif kind == "one":
        yield from claim[1:3]
    elif kind == "place":
        yield from claim[1]
    elif kind == "says":
        yield claim[1]
        yield from of_whom(claim[2])
    elif kind == "not":
        yield from of_whom(claim[1])
    elif kind == "count":
        for part in claim[1]:
            yield from of_whom(part)
    else:
        for part in claim[1:]:
            yield from of_whom(part) if part is not None else ()


def _of_all(claim: Any) -> Iterator[Any]:
    """The statements of all or of some in ``claim``."""
    if claim[0] in ("every", "some"):
        yield claim
    elif claim[0] == "not":
        yield from _of_all(claim[1])
    elif claim[0] == "count":
        for part in claim[1]:
            yield from _of_all(part)


def _put(claim: Any, everybody: Sequence[str]) -> Any:
    kind = claim[0]
    if kind == "every":
        return both(*(put_of(claim[2] if claim[1] is None else implied(claim[1], claim[2]), who) for who in everybody))
    if kind == "some":
        return either(*(put_of(claim[2] if claim[1] is None else both(claim[1], claim[2]), who) for who in everybody))
    if kind == "not":
        return ["not", _put(claim[1], everybody)]
    if kind == "count":
        return ["count", [_put(part, everybody) for part in claim[1]], *claim[2:]]
    return claim


def _each(claim: Any) -> Iterator[Any]:
    """``claim`` as the statements it is made of, where all of them have to hold."""
    if claim[0] == "count" and claim[2] == len(claim[1]):
        for part in claim[1]:
            yield from _each(part)
    else:
        yield claim


def _of_some_one(claim: Any) -> Any | None:
    """What ``claim`` says of the one it is about, whoever that is, where it says that there is one."""
    if claim[0] == "some":
        return claim[2] if claim[1] is None else both(claim[1], claim[2])
    if claim[0] == "not" and claim[1][0] == "every":
        return ["not", claim[1][2]] if claim[1][1] is None else both(claim[1][1], ["not", claim[1][2]])
    return None


def _hold_together(claims: Sequence[Any], within_s: float, line: Sequence[str]) -> bool:
    # The one a statement of some one is about is somebody, and gets a name of their own. That leaves fewer to be found.
    claims = [one if (some := _of_some_one(one)) is None else put_of(some, f"the one of statement {at}")
              for at, one in enumerate(part for claim in claims for part in _each(claim))]
    named = dict.fromkeys(who for claim in claims for who in of_whom(claim) if who != ANYBODY)
    others = [f"{at} of them" for at, _ in enumerate(one for claim in claims for one in _of_all(claim) if one is not claim)]
    everybody = [*named, *others] or ["one of them"]
    put = [part for claim in claims for part in _each(_put(claim, everybody))]
    if line:
        return Statements(put, places=len(line), apart=[line], within_s=within_s).a_way() is not None
    return all(Statements(some, within_s=within_s).a_way() is not None for some in _apart(put))


def _apart(claims: Sequence[Any]) -> list[list[Any]]:
    """``claims`` in groups that name nobody in common, each of which can be worked out by itself."""
    groups: list[tuple[set[str], list[Any]]] = []
    for claim in claims:
        whom, held = set(of_whom(claim)), [claim]
        for group in [one for one in groups if one[0] & whom]:
            whom, held = whom | group[0], [*group[1], *held]
            groups.remove(group)
        groups.append((whom, held))
    return [held for _, held in groups]


def follows(claims: Sequence[Any], goal: Any, *, within_s: float = 10.0, line: Sequence[str] = ()) -> str | None:
    """Whether ``goal`` has to hold where all of ``claims`` do: "yes", "no" or ``NOT_SETTLED``. None where they cannot all hold.
    ``line`` is everyone who stands in the order the claims give places in. TimeoutError where it was not found out."""
    holds, fails = _hold_together([*claims, goal], within_s, line), _hold_together([*claims, ["not", goal]], within_s, line)
    if not holds and not fails:
        return None
    return "yes" if not fails else "no" if not holds else NOT_SETTLED
