"""What her mend loop finds out about the tests that fail, from her own trials and the record of every version she tried.

Bryan, 9 December 2026, of her builds beside a coding agent's: "why doesnt Aura code to this depth and precision and
specificity?" LIVE 7 December 2026 her houseplant tracker's loop told her model of every failing test at once, four times.
Each mend rewrote 142 lines and left the same tests failing. Worked through by hand, three of its seven failures had one
cause (the plant was never added), two were tests no program could pass, and two asked for dates that no one program gives.

Three findings are made here, each from what was tried and none from her model:

- which failing tests share a cause, read from what each test saw go wrong (``causes``);
- which two tests no version has held together, where each has held without the other (``contradicting``);
- whether a mend that moved nothing changed any code the tests it was for ran (``not_run_by``).

What each finds is told to her model as a fact and shown in her work. It decides nothing that an exact check does not
bear out after.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from core.making.code_parts import BEFORE
from core.making.trying import Result

__all__ = ["Cause", "Contradiction", "causes", "contradicting", "not_run_by"]


@dataclass(frozen=True)
class Cause:
    """Failing tests that went wrong the same way, and what that way was."""

    tests: tuple[str, ...]
    says: str


@dataclass(frozen=True)
class Contradiction:
    """Two tests that no version tried has held together, though each has held without the other.

    ``right`` is the one the versions that hold it agree with more of the other tests on; "" where they agree with as many.
    """

    one: str
    other: str
    one_only: int
    other_only: int
    right: str = ""
    one_agrees: int = 0
    other_agrees: int = 0

    def wrong(self) -> str:
        return "" if not self.right else self.other if self.right == self.one else self.one


def _root(path: str) -> str:
    found = re.match(r"[\w$]+", path)
    return found.group(0) if found else path


def _first_clause(why: str) -> str:
    return " ".join(why.split(";")[0].split())


def causes(failing: Sequence[Result]) -> list[Cause]:
    """The failing tests of rules, grouped by one thing each was seen to go wrong by, the largest group first.

    What a test can share with another: where it stopped, word for word; functions in which what it looks for is written, or
    what it reads is set, and none of that ran; a part of the state it reads from, where what it read stayed as it began;
    and something it looked for and found shown nowhere. The group taken first is the largest that share one of these, then
    the largest of the rest, and so on; tests that share nothing are each a group of their own. A thing shared is one fact
    found of each test in the group, and no chain of them: two tests that each share something with a third need share
    nothing with each other. A test that asks for what there is not is the test's own fault, and is in none.
    """
    tests = [r for r in failing if not r.ok and not r.the_test]
    having: dict[tuple[int, str], list[str]] = {}
    for r in tests:
        keys = {(0, _first_clause(r.why))} if r.why else set()
        keys |= {(1, f) for f in r.untried} | {(2, _root(path)) for path in r.reads} | {(3, v) for v in r.unseen}
        for key in keys:
            having.setdefault(key, []).append(r.name)
    found, left = [], {r.name for r in tests}
    while True:
        shared = [(key, [n for n in names if n in left]) for key, names in having.items()]
        shared = [(key, names) for key, names in shared if len(names) > 1]
        if not shared:
            break
        (kind, what), names = min(shared, key=lambda kn: (-len(kn[1]), kn[0][0], kn[0][1]))
        found.append(Cause(tuple(names), _SAYS[kind].format(what=what)))
        left -= set(names)
    found += [Cause((r.name,), "") for r in tests if r.name in left]
    return found


_SAYS = {0: "each stopped the same way: {what}",
         1: "what each looks for is written in, or what it reads is set by, “{what}”, and none of that ran",
         2: "each reads “{what}”, and what it reads of it stayed as it began from where the test began it to its end: nothing any of them did changed it",
         3: "each looked for “{what}” and found it shown nowhere"}


def contradicting(held_by: Mapping[str, Iterable[str]], failed_by: Mapping[str, Iterable[str]], among: Iterable[str] = ()) -> list[Contradiction]:
    """Pairs of tests that no version tried has held together, where a version held each and failed the other.

    ``held_by`` and ``failed_by`` name, for each test, the versions of the program that held or failed it. Which of the two is
    right is read from the versions that hold each: how many of the other tests the best of them holds (dual agreement, CodeT,
    Chen and others 2023). Where those are as many, neither is said to be right. ``among`` limits the pairs to tests that
    include one of these names.
    """
    held = {name: set(versions) for name, versions in held_by.items() if versions}
    failed = {name: set(versions) for name, versions in failed_by.items()}
    holds_of: dict[str, set[str]] = {}
    for name, versions in held.items():
        for version in versions:
            holds_of.setdefault(version, set()).add(name)
    wanted = set(among)
    names = sorted(held)
    found = []
    for i, one in enumerate(names):
        for other in names[i + 1:]:
            if wanted and one not in wanted and other not in wanted:
                continue
            if held[one] & held[other]:
                continue
            one_only, other_only = held[one] & failed.get(other, set()), held[other] & failed.get(one, set())
            if not one_only or not other_only:
                continue
            one_agrees = max(len(holds_of[v] - {one}) for v in held[one])
            other_agrees = max(len(holds_of[v] - {other}) for v in held[other])
            right = one if one_agrees > other_agrees else other if other_agrees > one_agrees else ""
            found.append(Contradiction(one, other, len(one_only), len(other_only), right, one_agrees, other_agrees))
    return found


def not_run_by(before: Mapping[str, str], after: Mapping[str, str], results: Sequence[Result], names: Iterable[str]) -> tuple[list[str], list[str]] | None:
    """Where a change to a program's parts touched no function that the named tests ran: what it changed, and what they ran.

    ``before`` and ``after`` are its parts by name. None where it changed nothing, where it changed a part that is no
    function of its object (a value read by what runs may change what runs, and a function written before the object is
    not seen to run), where any of the tests ran what it changed, or where what they ran is not known.
    """
    changed_parts = [name for name in set(before) | set(after) if before.get(name) != after.get(name)]
    # What runs is known only of the program's own functions, its object's: one written before it is called by its name, and
    # her frame does not see it run (core/making/frame.js, rules).
    if any(name.startswith(BEFORE) or not _A_FUNCTION.match(after.get(name) or before.get(name, "")) for name in changed_parts):
        return None
    changed = sorted(changed_parts)
    wanted = set(names)
    ran = [r for r in results if r.name in wanted]
    if not changed or not ran or not all(r.ran for r in ran):
        return None
    run = sorted({f for r in ran for f in r.ran})
    return None if set(changed) & set(run) else (changed, run)


#: A part that is a function: declared so, a method, or a name given an arrow or a function.
_A_FUNCTION = re.compile(r"\s*(?:async\s+)?(?:function\b|[\w$]+\s*\([^)]*\)\s*\{|(?:(?:const|let|var)\s+)?[\w$]+\s*[:=]\s*(?:async\s*)?"
                         r"(?:function\b|\([^)]*\)\s*=>|[\w$]+\s*=>))")
