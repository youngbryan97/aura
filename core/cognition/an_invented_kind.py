"""Kinds of rule whose meaning she worked out, not kinds somebody wrote a branch for.

A learned rule is a node with a kind, and the interpreter knows three kinds:
apply these in turn, read the positions, read the cells. Anything else returns
None. So she can compose programs out of the meanings she was given, and the
set of meanings never grows — a node of an unknown kind has no semantics, and
acquiring one has always meant a person editing the interpreter.

This is the registry that makes the set grow. A kind admitted here carries its
own executable meaning, and the interpreter consults it exactly as it consults
the three it was born with. Adding one is not an edit to the interpreter.

Where the meaning comes from
----------------------------
Not from a name. A meaning here is a point in a small algebra over finite
states: which two places the value at each position is read from, and what is
done with the pair. Reversal, rotation, shifting, taking the larger of a pair and
combining a pair all fall out of the same two choices, and none of them is in
the space by name — the same discipline the rule space and the measure space
already follow.

What will not be admitted
-------------------------
Anything that only explains the examples it was induced from. A meaning is
admitted on transitions it was NOT built from, and refused otherwise, because
a rule fitted to everything has been tested against nothing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Iterator, Sequence

__all__ = [
    "ENOUGH_HELD_BACK",
    "WAYS_TO_BUILD",
    "addressings",
    "UNSETTLED",
    "hold_unsettled",
    "settle_with",
    "what_they_agree_on",
    "everything_that_fits",
    "what_would_tell_them_apart",
    "Induced",
    "KINDS",
    "admit",
    "every_meaning",
    "forget",
    "how_many_were_walked",
    "induce_from",
    "start_counting_again",
    "interpretation_of",
    "resolve_addressings",
]

logger = logging.getLogger("Aura.AnInventedKind")

#: How many transitions a meaning must get right that it was not induced from.
#: One is a coincidence when states are short.
ENOUGH_HELD_BACK = 2


# ── where the value at a position comes from ─────────────────────────────

WHERE_FROM: dict[str, Callable[[int, int], int]] = {
    "here": lambda index, size: index,
    "the far end": lambda index, size: size - 1 - index,
    "one along": lambda index, size: (index + 1) % size,
    "one back": lambda index, size: (index - 1) % size,
    "its partner": lambda index, size: index + 1 if index % 2 == 0 else index - 1,
}

#: A second place, chosen the same way. What makes the pair itself something
#: she works out rather than something fixed: pairing each place with the one
#: after it, with its partner, or with its mirror are different meanings, and
#: which one holds is a question for the examples.


# ── what is done with what is found there ────────────────────────────────


def _as_it_is(one: Any, _other: Any) -> Any:
    return one


def _the_larger(one: Any, other: Any) -> Any:
    try:
        return one if float(one) >= float(other) else other
    except (TypeError, ValueError):
        return one


def _the_smaller(one: Any, other: Any) -> Any:
    try:
        return one if float(one) <= float(other) else other
    except (TypeError, ValueError):
        return one


def _both_together(one: Any, other: Any) -> Any:
    try:
        return type(one)(float(one) + float(other)) if isinstance(one, (int, float)) else one
    except (TypeError, ValueError):
        return one


WHAT_OF_IT: dict[str, Callable[[Any, Any], Any]] = {
    "as it is": _as_it_is,
    "the larger of it and its neighbour": _the_larger,
    "the smaller of it and its neighbour": _the_smaller,
    "both together": _both_together,
}


@dataclass(frozen=True)
class Induced:
    """One meaning: where each value comes from, and what is done with it.

    Executable, and expressible in the same breath, so what she admitted can
    be said out loud as well as run.
    """

    where_from: str
    and_from: str
    what_of_it: str
    #: How it did on transitions it was not induced from. Nought means it was
    #: never held to any, which is not the same as failing them.
    held_back: float = 0.0
    from_examples: int = 0

    @property
    def name(self) -> str:
        if self.what_of_it == "as it is":
            return f"take {self.where_from}"
        return f"take {self.where_from} and {self.and_from}, {self.what_of_it}"

    def read(self, cells: Sequence[Any]) -> tuple[Any, ...] | None:
        """The state this meaning turns ``cells`` into, or None where it cannot."""
        found = tuple(cells)
        size = len(found)
        if size == 0:
            return ()
        try:
            where_all = resolve_addressings(self.where_from, self.and_from)
            where = where_all[self.where_from]
            other = where_all[self.and_from]
            what = WHAT_OF_IT[self.what_of_it]
        # not a failure: a word naming an addressing she no longer has cannot read.
        except KeyError:
            return None
        out: list[Any] = []
        for index in range(size):
            try:
                one = found[where(index, size) % size]
                two = found[other(index, size) % size]
                out.append(what(one, two))
            # not a failure: the comment below says it: a word she derived refuses what it
            # has never seen.
            except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
                # A word she derived refuses what it has never seen: an
                # addressing read off length four says nothing about length
                # six, and an operation read off the pairs in front of her
                # says nothing about a pair that was not. Refusing is the
                # honest answer and it is what makes a derived word safe to
                # put in the language everything else is built from.
                return None
        return tuple(out)

    def describe(self) -> str:
        held = (
            f", right about {self.held_back:.0%} of what it was not built from"
            if self.from_examples
            else ""
        )
        return f"{self.name}{held}"


#: Ways of BUILDING an addressing out of addressings.
#:
#: One at first, and it is not written here because it is the absence of one:
#: use a word as it is. A second entry is not a new word, it is a new kind of
#: word-making — and admitting one enlarges the language everywhere at once,
#: because every addressing she has and every one she ever derives is put
#: through it.
#:
#: This is the difference between inventing a thought, inventing a kind of
#: thought, and inventing a way of inventing kinds of thought. WHERE_FROM and
#: WHAT_OF_IT are the first. A word derived and admitted to them is the second.
#: An entry here is the third.
WAYS_TO_BUILD: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}


@dataclass(frozen=True, slots=True)
class _AddressingVocabulary:
    base: tuple[tuple[str, Any], ...]
    makers: tuple[tuple[str, Any], ...]
    sizes: tuple[int, ...]
    representatives: dict[str, Any]
    resolved_aliases: dict[str, Any]
    unavailable: frozenset[str]


_LAST_BUILT: _AddressingVocabulary | None = None


def _same_definitions(left: tuple, right: tuple) -> bool:
    return len(left) == len(right) and all(
        first == second and old is new for (first, old), (second, new) in zip(left, right)
    )


def _addressing_vocabulary(needed: tuple[str, ...] = ()) -> _AddressingVocabulary:
    global _LAST_BUILT
    from core.cognition.one_thing_many_spellings import one_of_each, sizes_words_are_told_apart_at

    base = tuple(WHERE_FROM.items())
    makers = tuple(WAYS_TO_BUILD.items())
    sizes = sizes_words_are_told_apart_at()
    prior = _LAST_BUILT
    if (prior is not None and (sizes != prior.sizes or not _same_definitions(base, prior.base)
                              or not _same_definitions(makers, prior.makers))):
        prior = None
    if prior is not None:
        needed = tuple(name for name in needed if name not in prior.representatives
                       and name not in prior.resolved_aliases and name not in prior.unavailable)
        if not needed:
            return prior
    made = dict(base)
    # Makers run in admission order and can use all words their predecessors made.
    for _, build in makers:
        try:
            made.update(build(dict(made)))
        except (TypeError, ValueError, KeyError):
            continue
    if prior is None:
        try:
            representatives = one_of_each(made)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("words were not deduplicated by behaviour (%s: %s)", type(exc).__name__, exc)
            representatives = made
        aliases: dict[str, Any] = {}
        unavailable = frozenset()
    else:
        representatives = prior.representatives
        aliases = dict(prior.resolved_aliases)
        unavailable = prior.unavailable
    # Only retain nonrepresentative definitions an executable recipe addresses.
    aliases.update((name, made[name]) for name in needed if name in made and name not in representatives)
    unavailable |= frozenset(name for name in needed if name not in made)
    vocabulary = _AddressingVocabulary(base, makers, sizes, representatives, aliases, unavailable)
    _LAST_BUILT = vocabulary
    return vocabulary


def resolve_addressings(*names: str) -> dict[str, Any]:
    """Resolve only the exact spellings an executable recipe references."""
    vocabulary = _addressing_vocabulary(names)
    return {
        name: vocabulary.representatives[name] if name in vocabulary.representatives else vocabulary.resolved_aliases[name]
        for name in names if name not in vocabulary.unavailable
    }


def addressings() -> dict[str, Any]:
    """Return representatives for search over the observed sizes."""
    return _addressing_vocabulary().representatives


def every_meaning() -> Iterator[Induced]:
    """The whole space, shortest first, so nothing had to be thought of in advance.

    The order matters as much as the contents. Enumerated however the loops
    happen to run, a nine-symbol coincidence is checked before a two-symbol
    explanation, and whichever is checked first wins a tie — so a language that
    grew a composed word would start preferring the composed reading of things
    the simple word already explained. Shortest first is the same preference as
    favouring the simpler hypothesis.

    Ordered by bucketing the words by what they cost and walking the buckets,
    rather than by building the space and sorting it. Once she has grown a
    level the space runs past a million expressions, and the answer is usually
    in the first few hundred — so materialising all of it to find out costs
    more than the search does.
    """
    from core.cognition.what_it_costs_to_say import _symbols

    where_all = addressings()
    by_cost: dict[int, list[str]] = {}
    for name in where_all:
        by_cost.setdefault(_symbols(name), []).append(name)
    for names in by_cost.values():
        names.sort()
    costs = sorted(by_cost)
    combining = sorted(name for name in WHAT_OF_IT if name != "as it is")

    longest = max(costs) if costs else 0
    for total in range(1, 2 * longest + 2):
        # Taking a value as it is never reads the second place, so it is not
        # charged for one.
        for name in by_cost.get(total - 1, ()):
            yield Induced(where_from=name, and_from=name, what_of_it="as it is")
        for first in costs:
            second = total - first - 1
            if second not in by_cost:
                continue
            for where_from in by_cost[first]:
                for and_from in by_cost[second]:
                    for what_of_it in combining:
                        yield Induced(
                            where_from=where_from,
                            and_from=and_from,
                            what_of_it=what_of_it,
                        )


#: Kinds she has worked out the meaning of, by name. Empty at import: nothing
#: is here that a person put here.
KINDS: dict[str, Induced] = {}


#: Lengths a pair of meanings is compared over. Short, because behaviour here
#: is decided by which places a value is read from — a difference that shows up
#: at one length shows up at every length that has those places.
_LENGTHS_TO_SETTLE_IT = (2, 3, 4, 5)


def _how_it_behaves(meaning: Induced, of_length: int = 4) -> tuple[Any, ...]:
    """What a meaning does across every telling state, as one comparable value.

    Computed once per meaning rather than once per pair. Comparing meanings by
    searching for a disagreement between each of them is quadratic in a set
    that is often twenty strong, and the search is exhaustive — which turned a
    correct answer into a suite that took half an hour.

    A length past the ones walked whole is compared by what each position reads
    there (``_what_each_position_reads``). Walking it holds one result for each
    ordering of the row, and a row of thirty has more orderings than any machine
    can hold.
    """
    walked = tuple(
        meaning.read(state)
        for size in sorted({int(of_length), *_LENGTHS_TO_SETTLE_IT})
        if size >= 2 and _is_walked_whole(size)
        for state in _every_telling_state(size)
    )
    if _is_walked_whole(int(of_length)):
        return walked
    return (*walked, _what_each_position_reads(meaning, int(of_length)))


def _is_walked_whole(size: int) -> bool:
    """Whether every telling state of this length is few enough to try.

    The lengths this module settles meanings over, and none longer: the states of
    length five number 152, and of length ten over three and a half million.
    """
    return size <= max(_LENGTHS_TO_SETTLE_IT)


#: What a position comes to where the operation refuses the pair it was given.
_REFUSED = ("refused",)


def _what_a_pair_comes_to(what: Callable[[Any, Any], Any], one: Any, other: Any) -> Any:
    try:
        return what(one, other)
    # not a failure: a derived operation refuses a pair it was never shown, as ``read`` has it.
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return _REFUSED


def _what_each_position_reads(meaning: Induced, size: int) -> tuple[Any, ...] | None:
    """What a meaning does at one length, exactly, without trying a single row of it.

    A position's value is one operation on the values at two places. So two
    meanings agree on every row when, at each position, they read the same places
    and make the same of what they find. Three spellings of one thing are brought
    together: a place whose value never matters is left out, the two places are
    put in order with the operation turned to match, and a position that reads one
    place twice is known by what it makes of a single value. The values are those
    the telling states of this length hold: any two different ones up to the
    length, and one or two standing twice.

    Exact from length five up, where some place is always free of the four that
    two meanings can read between them. None where the meaning has nothing to say
    at this length.
    """
    try:
        where_all = resolve_addressings(meaning.where_from, meaning.and_from)
        where, other = where_all[meaning.where_from], where_all[meaning.and_from]
        what = WHAT_OF_IT[meaning.what_of_it]
        places = [(where(index, size) % size, other(index, size) % size) for index in range(size)]
    # not a failure: a word she no longer has, or one that says nothing of this length.
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    values = range(1, size + 1)
    twice = tuple(_what_a_pair_comes_to(what, one, one) for one in values)
    made = {
        (one, two): _what_a_pair_comes_to(what, one, two)
        for one in values for two in values if one != two or one <= 2
    }
    of_the_first: dict[Any, set[Any]] = {}
    of_the_second: dict[Any, set[Any]] = {}
    for (one, two), came in made.items():
        of_the_first.setdefault(one, set()).add(came)
        of_the_second.setdefault(two, set()).add(came)
    first_alone = all(len(came) == 1 for came in of_the_first.values())
    second_alone = all(len(came) == 1 for came in of_the_second.values())
    by_first = tuple(next(iter(of_the_first[one])) for one in values) if first_alone else ()
    by_second = tuple(next(iter(of_the_second[two])) for two in values) if second_alone else ()
    as_read = tuple(made[pair] for pair in sorted(made))
    turned = tuple(made[(two, one)] for one, two in sorted(made))

    def at(one: int, two: int) -> tuple[Any, ...]:
        if one == two:
            return ((), twice[:1]) if len(set(twice)) == 1 else ((one,), twice)
        if first_alone and second_alone:
            return ((), by_first[:1])
        if first_alone:
            return ((one,), by_first)
        if second_alone:
            return ((two,), by_second)
        return ((one, two), as_read) if one < two else ((two, one), turned)

    return tuple(at(one, two) for one, two in places)


def what_would_tell_them_apart(
    one: Induced, other: Induced, *, of_length: int = 4
) -> tuple[Any, ...] | None:
    """A state these two answer differently, searched EXHAUSTIVELY.

    Not sampled. Two hundred random probes over the six and a half thousand
    states of length four is "no counterexample found", and using that as "the
    same meaning" is exactly the kind of quiet approximation this subsystem
    exists not to make.

    The domain is finite and small enough to walk. Behaviour here depends on
    which two places each position reads from and what is done with the pair,
    so a state whose values are all different exposes every difference in the
    reading, and states with repeats expose differences in the doing. Both are
    enumerated, over several lengths, and None means checked rather than
    unlucky.
    """
    for size in sorted({int(of_length), *_LENGTHS_TO_SETTLE_IT}):
        if size < 2:
            continue
        for state in _every_telling_state(size) if _is_walked_whole(size) else _rows_that_part(one, other, size):
            mine, theirs = one.read(state), other.read(state)
            if mine is not None and theirs is not None and mine != theirs:
                return state
    return None


def _rows_that_part(one: Induced, other: Induced, size: int) -> Iterator[tuple[int, ...]]:
    """Rows of a length too long to walk whole, among which one parts these two if any does.

    Where they differ, they differ at some position, and what that position comes
    to rests on the places the two of them read for it, four at the most. So those
    places take every set of values, and the rest of the row takes what is left.
    """
    from itertools import permutations, product

    mine, theirs = _what_each_position_reads(one, size), _what_each_position_reads(other, size)
    if mine is None or theirs is None:
        return
    for (read, came), (also_read, also_came) in zip(mine, theirs, strict=True):
        if (read, came) == (also_read, also_came):
            continue
        places = sorted({*read, *also_read})
        for held in permutations(range(1, size + 1), len(places)):
            rest = iter([value for value in range(1, size + 1) if value not in held])
            told = dict(zip(places, held, strict=True))
            yield tuple(told[at] if at in told else next(rest) for at in range(size))
        for held in product((1, 2), repeat=len(places)):
            told = dict(zip(places, held, strict=True))
            yield tuple(told.get(at, 1) for at in range(size))


def _every_telling_state(size: int) -> Iterator[tuple[int, ...]]:
    """States of this length that between them expose any difference.

    All-distinct values first, which separate any two readings that take from
    different places. Then every state over two values, which separates any two
    doings that treat a pair differently — including the ties a set of distinct
    values can never produce.
    """
    from itertools import permutations, product

    yield from permutations(range(1, size + 1))
    yield from product((1, 2), repeat=size)
def everything_that_fits(
    transitions: Sequence[tuple[Sequence[Any], Sequence[Any]]],
) -> list[Induced]:
    """Every meaning in the space that accounts for all of these.

    More than one usually does, and that is a fact about the examples rather
    than about her. Four examples where the first value happens to be the
    smallest are explained by "repeat the first" and by "take the smaller of
    each pair" alike, and picking one of those quietly is how a confident
    answer gets made out of evidence that does not support it.
    """
    pairs = [(tuple(before), tuple(after)) for before, after in transitions]
    if not pairs:
        return []
    fitting = [
        meaning
        for meaning in every_meaning()
        if all(meaning.read(before) == after for before, after in pairs)
    ]
    # Told apart by what they DO, not by how they are written. Taking the
    # smaller of a pair reads two ways round and is one meaning either way, and
    # reporting that as two readings of the evidence would invent a doubt that
    # is not there.
    size = len(pairs[0][0])
    distinct: list[Induced] = []
    seen: set[tuple[Any, ...]] = set()
    for meaning in fitting:
        behaves = _how_it_behaves(meaning, size)
        if behaves in seen:
            continue
        seen.add(behaves)
        distinct.append(meaning)
    return distinct or fitting[:1]


def how_many_were_walked() -> int:
    """Candidates walked since the counter was last reset.

    What a failed search costs, in the one unit everything about developing is
    priced in, and a measurement rather than an estimate: a search that finds
    nothing walks all of them. The counter lives in
    `the_record_of_her_own_work` so that every search reports to one place.
    """
    from core.cognition.the_record_of_her_own_work import steps_walked

    return steps_walked()


def start_counting_again() -> int:
    """Reset the walk counter and give back what it held."""
    from core.cognition.the_record_of_her_own_work import (
        start_counting_again as reset,
    )

    return reset()


def induce_from(
    transitions: Sequence[tuple[Sequence[Any], Sequence[Any]]],
) -> Induced | None:
    """Work out a meaning that accounts for these before-and-after pairs.

    Half to solve on, half to be judged on, because a meaning fitted to every
    example it has seen has been tested against nothing. Returns nothing when
    no meaning in the space survives the half it never saw — which is the
    honest answer and how "the language cannot say this" stays sayable.
    """
    pairs = [(tuple(before), tuple(after)) for before, after in transitions]
    if len(pairs) < ENOUGH_HELD_BACK + 1:
        return None
    # Words are told apart at the sizes something has asked about, and this is
    # the asking. Without it, identity was decided on three fixed sizes and the
    # only word answering a family of size six was dropped as a duplicate.
    try:
        from core.cognition.one_thing_many_spellings import also_compare_at

        also_compare_at({len(before) for before, _after in pairs})
    except (ImportError, AttributeError, TypeError, ValueError):
        logger.debug("could not widen where words are told apart", exc_info=True)
    solving = pairs[0::2]
    judging = pairs[1::2]
    if len(judging) < ENOUGH_HELD_BACK:
        return None
    from core.cognition.the_record_of_her_own_work import note_a_step

    for meaning in every_meaning():
        note_a_step()
        if not all(meaning.read(before) == after for before, after in solving):
            continue
        right = sum(1 for before, after in judging if meaning.read(before) == after)
        if right < len(judging):
            continue
        found = Induced(
            where_from=meaning.where_from,
            and_from=meaning.and_from,
            what_of_it=meaning.what_of_it,
            held_back=right / len(judging),
            from_examples=len(solving),
        )
        logger.info(
            "a meaning nobody wrote accounts for this: %s", found.describe()
        )
        return found
    return None


#: Kinds whose meaning is NOT settled: several readings account for everything
#: seen and they disagree about what comes next. Held as a set on purpose.
UNSETTLED: dict[str, tuple[Induced, ...]] = {}


def hold_unsettled(kind: str, meanings: Sequence[Induced]) -> str:
    """Keep several readings of a kind, because the evidence chose none of them.

    Reporting an ambiguity and then admitting one of the candidates anyway is
    saying two different things: out loud, "your examples do not settle it";
    in memory, "I learned this one". The second is what steers the next
    answer, so the first was decoration.

    A kind whose evidence is thin has a SET of meanings, and it keeps that set
    until something tells them apart.
    """
    name = str(kind or "").strip()
    kept = tuple(one for one in meanings if isinstance(one, Induced))
    if not name or len(kept) < 2:
        return ""
    UNSETTLED[name] = kept
    logger.info("%r is not settled: %d readings account for everything seen", name, len(kept))
    return name


def what_they_agree_on(kind: str, cells: Sequence[Any]) -> tuple[Any, ...] | None:
    """What every unsettled reading of this kind says, when they all say the same.

    None when they disagree, which is the honest answer: the evidence does not
    determine this case, and picking one of them would be inventing a
    certainty. Cases they happen to agree on are answerable without settling
    anything, and that is worth having — most cases are.
    """
    meanings = UNSETTLED.get(str(kind or ""))
    if not meanings:
        return None
    said = [one.read(cells) for one in meanings]
    if any(answer is None for answer in said):
        return None
    return said[0] if all(answer == said[0] for answer in said) else None


def settle_with(kind: str, transitions: Sequence[tuple[Sequence[Any], Sequence[Any]]]) -> str:
    """Rule out the readings these observations contradict.

    When one survives it is admitted and the set is gone: the discriminating
    observation promoted it, which is what an unsettled set is FOR.
    """
    name = str(kind or "").strip()
    meanings = UNSETTLED.get(name)
    if not meanings:
        return ""
    pairs = [(tuple(before), tuple(after)) for before, after in transitions]
    surviving = tuple(
        one for one in meanings
        if all(one.read(before) == after for before, after in pairs)
    )
    if not surviving:
        UNSETTLED.pop(name, None)
        logger.info("%r: nothing that fitted before fits now — the set is gone", name)
        return "none"
    if len(surviving) == len(meanings):
        return ""
    if len(surviving) == 1:
        UNSETTLED.pop(name, None)
        # The survivor carries what settled it. A meaning admitted with no
        # evidence behind it is refused, rightly — and the evidence here is
        # every observation it has survived, including the one that ruled the
        # others out.
        settled = Induced(
            where_from=surviving[0].where_from,
            and_from=surviving[0].and_from,
            what_of_it=surviving[0].what_of_it,
            held_back=1.0,
            from_examples=len(pairs),
        )
        admit(name, settled)
        logger.info("%r is settled: %s", name, settled.name)
        return "settled"
    UNSETTLED[name] = surviving
    return "narrowed"


def admit(kind: str, meaning: Induced) -> str:
    """Give a kind of node a meaning, so the interpreter can run it.

    No edit to the interpreter. That is the whole point: the set of things a
    node can mean grows because she worked one out, not because somebody added
    a branch for it.
    """
    name = str(kind or "").strip()
    if not name or not isinstance(meaning, Induced):
        return ""
    if not meaning.from_examples:
        # A meaning that was never held to anything it did not come from is a
        # guess with an executable body, and running it would be worse than
        # saying she cannot.
        return ""
    KINDS[name] = meaning
    logger.info("she gave %r a meaning: %s", name, meaning.describe())
    return name


def forget(kind: str) -> bool:
    """Take a meaning back out. What was admitted on evidence can lose it."""
    return KINDS.pop(str(kind), None) is not None


def interpretation_of(kind: str) -> Callable[[Sequence[Any]], tuple[Any, ...] | None] | None:
    """How to run a node of that kind, or nothing if she has no meaning for it."""
    meaning = KINDS.get(str(kind or ""))
    if meaning is not None:
        return meaning.read
    # A kind whose meaning is not settled still answers the cases its readings
    # agree about, and refuses the ones they do not.
    if str(kind or "") in UNSETTLED:
        return lambda cells: what_they_agree_on(str(kind), cells)
    return None
