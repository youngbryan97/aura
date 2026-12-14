"""Making new actions the same way she makes new words.

Everything built so far grows the language she DESCRIBES with. A7 is the same
question on the other side: can she arrive at an action nobody gave her, out of
the ones she has?

The shape carries over exactly, which is the point of having one algebra. A
word was a term over places in a thing of some size; an action is a term over
states of a world. Composition, repetition, branching and undoing mean the same
thing in both, and the heads say so:

    do        one of the actions she was given
    then      this, and then that
    until     this, over and over, while it still changes anything
    if it     this when the world says so, otherwise that
    instead   this, and that only if this changed nothing

Two of those are worth saying out loud.

``until`` takes no count. "Press left three times" needs a three from
somewhere, and there is nowhere honest to get one; "press left while it still
moves" reads its own stopping point off the world. The world supplies the
number, which is the rule everywhere else here.

``instead`` exists because an action that does nothing is the commonest thing
on a screen and the hardest to see. A player who presses left into a wall and
carries on as though the board moved is not playing. Making "and if that did
nothing, do this" a piece of the grammar means she can BUILD the recovery
rather than have it written for her.

What earns an action its place is what earns a word its place, and the first
attempt got the unit wrong. "One right, while it still moves" costs the same
number of key presses as pressing right eight times, so counted in acts it
saves nothing and was refused. What it saves is eight DECISIONS. With b actions
and a plan L long there are b**L plans to walk, and a composed action turns
eight of those choices into one.

So it is weighed in plans-she-would-otherwise-walk. That is the unit a word is
weighed in too, but the word's own function cannot be borrowed for it: that one
charges the new word against plans of the OLD length, which is right for a
language searched to a fixed depth and wrong here, because the whole effect of
a composed action is that the depth collapses. Borrowed anyway, it made "one
right while it still moves" cost 9,330 plans to save 510, and refused it.

The comparison is between the two searches themselves:

    without it   b actions, plans as long as the primitives need   N(b, L)
    with it      b+1 actions, plans as long as they now need       N(b+1, L')

and the difference is the answer. For a line ten places long that is 510
against 3.

Weighed one state at a time this still missed half of what an action is for,
and "press left, and if that changed nothing, press right" was refused: for
each single state some one key does the job in one act, so state by state it
saves nothing. What it does is cover EVERY state with one action where the
primitives need a different key each time — and a different key each time is a
decision she can only make by already knowing which. So the weighing asks of
the whole set at once: is there one plan of primitives that takes every state
to where it should go? Where there is not, the composed action reaches
something no arrangement of primitives reaches, which is the whole search.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from core.cognition.procedure import _same_constant
from core.runtime.what_is_left_to_spend import ABudget, a_budget_of

__all__ = [
    "ActionCycle",
    "ActionWorkLimit",
    "Doing",
    "World",
    "an_action_she_composed",
    "every_doing",
    "read_back",
    "what_it_does",
    "written_down",
]

logger = logging.getLogger("Aura.AnActionSheComposed")


@dataclass(frozen=True)
class World:
    """What she can do and what she can tell, in whatever world this is.

    Nothing here knows about boards, screens or files. A world is what answers
    "if I do this from here, what then" and "what does it say about here".
    """

    #: The actions she was given, by name.
    can_do: Mapping[str, Callable[[Any], Any]]
    #: What she can tell about a state, by name. Each answers yes or no.
    can_tell: Mapping[str, Callable[[Any], bool]]
    #: Answers already worked out, kept for as long as this world is. None
    #: means do not remember, which is right for a world whose actions are not
    #: pure functions of the state.
    remembers: dict[tuple[object, int, Any], tuple[Doing, _Forecast]] | None = field(
        default_factory=dict, compare=False, repr=False
    )
    _cache_identity: object = field(default_factory=object, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "can_do", MappingProxyType(dict(self.can_do)))
        object.__setattr__(self, "can_tell", MappingProxyType(dict(self.can_tell)))

    def act(self, state: Any, named: str) -> Any:
        return self.can_do[named](state)

    def tells(self, state: Any, named: str) -> bool:
        return bool(self.can_tell[named](state))


@dataclass(frozen=True)
class Doing:
    """One action, in the same shape a word is in."""

    head: str
    parts: tuple["Doing", ...] = ()
    value: Any = None

    @property
    def name(self) -> str:
        if self.head == "do":
            return str(self.value)
        if self.head == "then":
            return f"{self.parts[0].name}, then {self.parts[1].name}"
        if self.head == "until":
            return f"{self.parts[0].name} while it still changes anything"
        if self.head == "if it":
            return (
                f"if {self.value} then {self.parts[0].name} "
                f"else {self.parts[1].name}"
            )
        if self.head == "instead":
            return (
                f"{self.parts[0].name}, and if that changed nothing, "
                f"{self.parts[1].name}"
            )
        return self.head

    def how_long(self) -> int:
        return 1 + sum(part.how_long() for part in self.parts)


_EVALUATION_STEPS = 16_384
_MEMO_ENTRIES = 16_384
_PLAN_SEARCH_STEPS = 100_000
_SYNTHESIS_STEPS = 250_000


class ActionWorkLimit(ValueError):
    """The action has not settled within the computation available."""


class ActionCycle(ValueError):
    """A deterministic action returned to an earlier state before settling."""


@dataclass(frozen=True, slots=True)
class _Forecast:
    state: Any
    acts: int


def _work(max_work: int) -> ABudget:
    if type(max_work) is not int or max_work <= 0:
        raise ValueError("a composed action needs a positive step budget")
    return a_budget_of("action simulation steps", max_work)


def what_it_does(doing: Doing, state: Any, world: World, depth: int = 0, *, max_work: int = _EVALUATION_STEPS) -> Any:
    """Where this action leaves the world, from this state."""
    return _forecast(doing, state, world, depth, _work(max_work)).state


def how_many_acts(
    doing: Doing, state: Any, world: World, depth: int = 0, *, max_work: int = _EVALUATION_STEPS,
) -> int:
    """Count the primitive acts on the same path that gives the final state."""
    return _forecast(doing, state, world, depth, _work(max_work)).acts


def _forecast(doing: Doing, state: Any, world: World, depth: int, budget: ABudget) -> _Forecast:
    if depth > 32 or not budget.spend():
        raise ActionWorkLimit("the action did not settle within its simulation budget")
    remembered = world.remembers
    state_key = _key(state) if remembered is not None else None
    if remembered is None or state_key is None:
        return _follow(doing, state, world, depth, budget)
    mark = (world._cache_identity, id(doing), state_key)
    if mark in remembered:
        return remembered[mark][1]
    answer = _follow(doing, state, world, depth, budget)
    # The entry holds the instruction alive while its identity is in use.
    remembered[mark] = doing, answer
    if len(remembered) > _MEMO_ENTRIES:
        remembered.pop(next(iter(remembered)))
    return answer


def _follow(doing: Doing, state: Any, world: World, depth: int, budget: ABudget) -> _Forecast:
    head = doing.head
    if head == "do":
        return _Forecast(world.act(state, str(doing.value)), 1)
    if head == "then":
        first = _forecast(doing.parts[0], state, world, depth + 1, budget)
        second = _forecast(doing.parts[1], first.state, world, depth + 1, budget)
        return _Forecast(second.state, first.acts + second.acts)
    if head == "until":
        here, acts = state, 0
        visited = _VisitedStates()
        while True:
            if world.remembers is not None and not visited.admit(here, budget):
                raise ActionCycle("the repeated action returned to an earlier state")
            next_step = _forecast(doing.parts[0], here, world, depth + 1, budget)
            acts += next_step.acts
            if _same_constant(next_step.state, here):
                return _Forecast(here, acts)
            here = next_step.state
    if head == "if it":
        which = 0 if world.tells(state, str(doing.value)) else 1
        return _forecast(doing.parts[which], state, world, depth + 1, budget)
    if head == "instead":
        first = _forecast(doing.parts[0], state, world, depth + 1, budget)
        if not _same_constant(first.state, state):
            return first
        second = _forecast(doing.parts[1], state, world, depth + 1, budget)
        return _Forecast(second.state, first.acts + second.acts)
    raise ValueError(f"nothing in the grammar called {head!r}")


def every_doing(world: World, deepest: int = 2) -> Iterator[Doing]:
    """Grow the grammar by nesting depth and yield each new action as it is formed."""
    given = [Doing(head="do", value=name) for name in sorted(world.can_do)]
    yield from given
    standing = list(given)
    seen = set(given)

    def make(parts: list[Doing]) -> Iterator[Doing]:
        for one in parts:
            yield Doing(head="until", parts=(one,))
            for other in parts:
                yield Doing(head="then", parts=(one, other))
                if one != other:
                    yield Doing(head="instead", parts=(one, other))
                    for telling in sorted(world.can_tell):
                        yield Doing(head="if it", parts=(one, other), value=telling)

    for _round in range(max(0, int(deepest))):
        fresh = []
        for candidate in make(standing):
            if candidate not in seen:
                seen.add(candidate)
                fresh.append(candidate)
                yield candidate
        standing.extend(fresh)


@dataclass(frozen=True)
class WhatItWasWorth:
    """What a composed action buys, in plans, on states it was not built from."""

    doing: Doing
    #: Plans the primitives alone would have to walk to reach what it reaches.
    removes: int = 0
    #: Plans she walks with it in hand, one action richer and far shorter.
    adds: int = 0
    #: Decisions it stands in for, added up over the states it was weighed on.
    decisions_saved: int = 0
    tried: int = 0

    @property
    def keep_it(self) -> bool:
        return self.removes > self.adds

    def describes(self) -> str:
        verdict = "earns its place" if self.keep_it else "costs more than it buys"
        return (
            f"{verdict}: stands in for {self.decisions_saved} decision(s) over "
            f"{self.tried} state(s) it was not built from — {self.removes:,} "
            f"plan(s) to walk without it against {self.adds:,} with it"
        )


def an_action_she_composed(
    world: World,
    shown: Sequence[tuple[Any, Any]],
    *,
    held_out: Sequence[tuple[Any, Any]] = (),
    deepest: int = 2,
    max_candidates: int = 16_384,
    max_work: int = _SYNTHESIS_STEPS,
) -> tuple[Doing, WhatItWasWorth] | None:
    """An action that takes each of these states to the one beside it.

    ``shown`` is what she watched happen and wants to be able to do. Nothing is
    consulted but the grammar: what she can arrive at is not a list of useful
    macros but anything the algebra can say.
    """
    from itertools import islice

    if not shown or world.remembers is None:
        return None
    if type(max_candidates) is not int or max_candidates <= 0:
        raise ValueError("an action search needs a positive candidate budget")
    budget = _work(max_work)
    for doing in islice(every_doing(world, deepest=deepest), max_candidates):
        if not budget.spend():
            return None
        if doing.head == "do":
            # A primitive is not a new action. It is already hers.
            continue
        trial = budget.under("candidate simulation steps", at_most=_EVALUATION_STEPS)
        if not _takes_each_there(doing, shown, world, trial):
            continue
        worth = _what_it_was_worth(doing, world, held_out or shown, budget)
        if not worth.keep_it:
            logger.info("not keeping %r — %s", doing.name, worth.describes())
            continue
        logger.info("she composed an action: %s", doing.name)
        return doing, worth
    return None


def _takes_each_there(doing: Doing, shown: Sequence[tuple[Any, Any]], world: World, trial: ABudget) -> bool:
    for state, wanted in shown:
        try:
            if not _same_constant(_forecast(doing, state, world, 0, trial).state, wanted):
                return False
        # not a failure: a candidate that refuses has not solved it, which is the verdict
        # this search is here to reach.
        except (ArithmeticError, KeyError, RecursionError, TypeError, ValueError):
            return False
    return True


def _what_it_was_worth(
    doing: Doing, world: World, held_out: Sequence[tuple[Any, Any]], budget: ABudget,
) -> WhatItWasWorth:
    """Weighed on states it was not built from, in plans she does not walk.

    One composed action is one decision. Whatever the primitives would have
    needed to get to the same place is that many decisions, and the difference
    is what it stands in for. A state the primitives cannot reach at all inside
    that many acts is the whole search, which is why reaching and shortening
    are the same measurement here rather than two.
    """
    from core.cognition.what_it_costs_to_say import how_many_expressions

    rejected = WhatItWasWorth(doing=doing, removes=0, adds=1, tried=len(held_out))
    fits: list[tuple[Any, Any, int]] = []
    validation = budget.under("held-out simulation steps", at_most=_EVALUATION_STEPS)
    for state, wanted in held_out:
        try:
            forecast = _forecast(doing, state, world, 0, validation)
            if not _same_constant(forecast.state, wanted):
                return rejected
            fits.append((state, wanted, forecast.acts))
        except (ArithmeticError, KeyError, RecursionError, TypeError, ValueError):
            return rejected
    if not fits:
        return rejected

    actions = max(1, len(world.can_do))
    deepest = max(acts for _s, _w, acts in fits)

    # One plan of primitives that works for all of them, or none.
    try:
        uniform = _one_plan_for_all(
            world, [(state, wanted) for state, wanted, _a in fits], within=deepest, parent_budget=budget,
        )
    except ActionWorkLimit:
        return rejected
    if uniform is None:
        # Nothing the primitives can be arranged into covers this set, so what
        # it stands in for is every plan she would walk looking for one.
        saved = sum(max(0, acts - 1) for _s, _w, acts in fits) or len(fits)
        return WhatItWasWorth(
            doing=doing,
            removes=how_many_expressions(actions, deepest),
            adds=how_many_expressions(actions + 1, 1),
            decisions_saved=saved,
            tried=len(held_out),
        )

    # A single plan of primitives does cover it, so the only thing left to buy
    # is length: hers against theirs.
    saved = max(0, uniform - 1)
    return WhatItWasWorth(
        doing=doing,
        removes=how_many_expressions(actions, uniform),
        adds=how_many_expressions(actions + 1, 1),
        decisions_saved=saved,
        tried=len(held_out),
    )


def _one_plan_for_all(
    world: World, pairs: Sequence[tuple[Any, Any]], *, within: int, max_work: int = _PLAN_SEARCH_STEPS,
    parent_budget: ABudget | None = None,
) -> int | None:
    """Length of the shortest primitive plan that works for EVERY pair.

    The same keys in the same order from each state. Where none exists, no
    arrangement of what she was given does uniformly what the composed action
    does, however well each state does on its own.

    Walked over where the pairs have got to, not over the plans themselves.
    Listing every plan is one branch per action per step — eight actions and a
    plan eighteen long is 8**18, and that is what made six kept actions take
    seventy-two seconds. What actually matters is where the pairs stand, and
    two plans that leave them in the same places are the same plan from here
    on, so the walk is over positions and finishes.
    """
    if not pairs:
        return None
    budget = (_work(max_work) if parent_budget is None
              else parent_budget.under("primitive comparison steps", at_most=max_work))
    names = sorted(world.can_do)
    wanted = tuple(want for _state, want in pairs)
    start = tuple(state for state, _want in pairs)
    if _same_constant(start, wanted):
        return 0
    edge = [start]
    seen = _VisitedStates()
    seen.admit(start, budget)
    for length in range(1, within + 1):
        nxt = []
        for here in edge:
            for name in names:
                went = []
                if not budget.spend(len(here)):
                    raise ActionWorkLimit("the primitive comparison exhausted its search budget")
                for one in here:
                    try:
                        went.append(world.act(one, name))
                    except (ArithmeticError, KeyError, TypeError, ValueError):
                        went = None
                        break
                if went is None:
                    continue
                there = tuple(went)
                if _same_constant(there, wanted):
                    return length
                if seen.admit(there, budget):
                    nxt.append(there)
        edge = nxt
        if not edge:
            return None
    return None


def _runs_to(world: World, state: Any, plan: Sequence[str]) -> Any:
    here = state
    for name in plan:
        try:
            here = world.act(here, name)
        # not a failure: a plan that cannot be run to the end reaches no state.
        except (ArithmeticError, KeyError, TypeError, ValueError):
            return None
    return here


def _shortest_way_there(
    world: World, state: Any, wanted: Any, *, within: int
) -> int | None:
    """Acts the primitives alone need, or None if they cannot inside that many."""
    return _one_plan_for_all(world, [(state, wanted)], within=within)


def _key(state: Any) -> tuple[type, Any] | None:
    # Tuple equality can merge different typed states, including operands
    # that make a primitive or a condition behave differently.
    if type(state) is tuple:
        children = tuple(_key(value) for value in state)
        if None in children:
            return None
        return tuple, children
    try:
        hash(state)
    except TypeError:
        return None
    return type(state), state


@dataclass(slots=True)
class _VisitedStates:
    hashed: set[tuple[type, Any]] = field(default_factory=set)
    unhashed: list[Any] = field(default_factory=list)

    def admit(self, state: Any, budget: ABudget) -> bool:
        key = _key(state)
        if key is not None:
            if key in self.hashed:
                return False
            self.hashed.add(key)
            return True
        if not budget.spend(1 + len(self.unhashed)):
            raise ActionWorkLimit("state comparisons exhausted the computation budget")
        if any(_same_constant(state, earlier) for earlier in self.unhashed):
            return False
        self.unhashed.append(state)
        return True


def written_down(doing: Doing) -> dict[str, Any]:
    """The action as data, so one she composed survives the process."""
    return {
        "head": doing.head,
        "value": doing.value,
        "parts": [written_down(one) for one in doing.parts],
    }


def read_back(row: Any) -> Doing | None:
    """An action she composed, back from what was written down."""
    if not isinstance(row, dict) or not isinstance(row.get("head"), str):
        return None
    parts = []
    for one in row.get("parts") or ():
        back = read_back(one)
        if back is None:
            return None
        parts.append(back)
    return Doing(head=row["head"], parts=tuple(parts), value=row.get("value"))
