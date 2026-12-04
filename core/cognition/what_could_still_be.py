"""What could still be: every way something could be, held at once, until what happens rules some out.

Bryan, 3 December 2026: "Why explode? Why not have it represent all the states it symbolically represents
simultaneously? ... they may interpret and assume all of those meanings are true at the same time and only bias their
direction based on reality? As reality moves forward, the impossible ones die and from the vantage point of the reader
never happened because they were never experienced"; and of "small strings" that stand for "bigger bits of
information".

Some things are not known yet: which kind a piece she has seen is, what setting another player plays at, what a control
on a screen does, which reading of a request is meant. Each is an unknown with the values it could take. A way the world
could be gives each unknown one value, and there are as many ways as the product of how many each could take, which
grows past anything that could be written out. So they are not written out. A block stands for every way that gives
each unknown one of a set of values: at the start one block stands for them all.

What happens is told as an observation: which unknowns it bears on, and how likely it would have been for each value
they could have. A block is split only where an observation tells its ways apart, and only along the unknowns it bears
on. A way under which what happened could not have happened dies. What ruled it out is kept as the exact sets of values
together that could not have been, so that "these two alike" is never kept as "anything of these", with the observation
and why. What is left is weighed by how well each way foretold what happened (Bayes' rule, a way at a time). Every
question asked of it, how likely a value is, what is settled, how many ways are left, is answered over all the ways each
block stands for at once.

Where more blocks are held than a caller allows, the least likely are set aside. That is approximation, not elimination:
what they stood for is inconvenient to keep track of, not shown impossible. A block set aside is kept whole and is no
longer split, but each later observation still raises or lowers the most weight any way in it could have, and still
rules out ways in it that could not have been. So a value it holds is still something an unknown could be, nothing is
settled while one could, and how far the shares given may be off is the most weight the ways set aside could hold now,
which grows when what happens favours them. While what happened since is still held, one that could now outweigh a block
kept is taken back and weighed exactly.

A value thought of after things happened, such as an answer proposed later, is weighed by everything that happened as
if it had been held from the start, where what happened is still held. Where it is not (after the record was read back)
its ways are every way with it that nothing ruled out, never one put together from what each unknown could be alone, and
it is marked as not weighed by what came before.

Advice of 3 December 2026, through Bryan: keep elimination apart from approximation; the weight set aside is no bound
once later observations can favour it; ruled-out sets must keep how values went together; a value proposed later must
not bring back what was ruled out.

Nothing here knows what the unknowns are about.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Aside", "Block", "RuledOut", "WhatCouldStillBe"]


@dataclass
class Block:
    """Every way that gives each unknown one of the values it holds for it, each way weighed alike: the log of how
    likely all that has happened was under any one of them."""

    values: dict[str, frozenset]
    weight: float = 0.0

    def ways(self) -> int:
        return math.prod(len(v) for v in self.values.values())


@dataclass
class Aside:
    """Ways set aside to keep within the most blocks held: not shown impossible, no longer split or weighed exactly.
    ``values`` holds every way it stands for that is not ruled out, and may hold some that are; ``upper`` is the log of
    a weight no way in it can now exceed. ``weight`` and ``since`` are its exact weight when it was set aside and the
    observation it was set aside after, from which it can be weighed again exactly (``again``) while what happened
    since is still held. One merged from several cannot."""

    values: dict[str, frozenset]
    upper: float
    weight: float
    since: int
    again: bool = True

    def ways(self) -> int:
        return math.prod(len(v) for v in self.values.values())


@dataclass(frozen=True)
class RuledOut:
    """Ways that died: values of the unknowns an observation bore on that could not have been together (every way
    giving each of them one of its values, whatever the other unknowns are), which observation, and why."""

    values: tuple[tuple[str, tuple], ...]
    observation: int
    because: str


@dataclass(frozen=True, slots=True)
class _ExcludedProducts:
    boxes: tuple[dict[str, frozenset], ...]

    def without(self, blocks: list[Block]) -> list[Block]:
        for box in self.boxes:
            blocks = [
                Block(values, block.weight)
                for block in blocks
                for values in _without(block.values, box)
            ]
        return blocks


@dataclass
class WhatCouldStillBe:
    """Every way some unknowns could be, held as blocks, and what has ruled ways out."""

    unknowns: dict[str, tuple] = field(default_factory=dict)
    blocks: list[Block] = field(default_factory=list)
    ruled_out: list[RuledOut] = field(default_factory=list)
    observed: int = 0
    #: The most blocks weighed, and the most set aside; past it the least likely are set aside. None holds all.
    most_blocks: int | None = None
    #: Values thought of after the start, each with the unknown it is a value of and where it came from.
    proposed: list[tuple[str, Any, str]] = field(default_factory=list)
    #: Ways set aside for room: could still be, not weighed exactly.
    aside: list[Aside] = field(default_factory=list)
    #: Values thought of after what happened was no longer held: the unknown, the value, and how many observations
    #: before it never weighed it.
    unweighed: list[tuple[str, Any, int]] = field(default_factory=list)
    #: What happened, each observation's reads, likelihood and why, from observation ``_heard_from`` + 1 on. Not kept
    #: in the record: a likelihood is a function.
    _heard: list[tuple[tuple[str, ...], Callable[..., float] | _ExcludedProducts, str]] = field(default_factory=list, repr=False,
                                                                             compare=False)
    _heard_from: int = field(default=0, repr=False, compare=False)

    @classmethod
    def of(cls, unknowns: Mapping[str, Iterable[Hashable]], *, most_blocks: int | None = None) -> WhatCouldStillBe:
        """Every way ``unknowns`` (each a name and the values it could take) could be, as one block."""
        held = {str(name): tuple(dict.fromkeys(values)) for name, values in unknowns.items()}
        if any(not values for values in held.values()):
            raise ValueError("an unknown with no value it could take leaves no way at all")
        if most_blocks is not None and most_blocks < 1:
            raise ValueError("at least one block is held")
        return cls(unknowns=held, blocks=[Block({name: frozenset(v) for name, v in held.items()})],
                   most_blocks=most_blocks)

    # ── what happens ────────────────────────────────────────────────────────────────────────────────────────────────

    def observe(self, reads: Sequence[str], likelihood: Callable[..., float], because: str = "") -> int:
        """What happened, told by how likely it would have been for each set of values of the unknowns it bears on
        (``likelihood(*values)``, in the order of ``reads``): ways under which it could not have happened die, the
        rest are weighed by it. ``likelihood`` may be asked again of values thought of later, so it answers the same
        way later. How many of the ways weighed died."""
        reads = tuple(reads)
        unknown = [r for r in reads if r not in self.unknowns]
        if unknown:
            raise KeyError(f"not unknowns here: {unknown}")
        self.observed += 1
        self._heard.append((reads, likelihood, because))
        dead: set[tuple] = set()
        self.blocks, died = _weighed(self.blocks, reads, likelihood, dead)
        self.aside = [a for a in (_bounded(a, reads, likelihood, dead) for a in self.aside) if a is not None]
        self._rule_out(reads, dead, self.observed, because)
        self.unweighed = [u for u in self.unweighed if u[1] in self.could_be(u[0])]
        self._weigh_again()
        self._within_bounds()
        return died

    def exclude_products(
        self, exclusions: Iterable[tuple[Mapping[str, Iterable[Hashable]], str]],
    ) -> int:
        """Apply one observation that refutes a union of products."""
        refuted: list[tuple[dict[str, frozenset], str]] = []
        for values, because in exclusions:
            if any(name not in self.unknowns for name in values):
                raise KeyError("the refutation refers to a different possibility space")
            box = {name: frozenset(group).intersection(self.unknowns[name]) for name, group in values.items()}
            if all(box.values()):
                refuted.append((box, because))
        if not refuted:
            return 0

        count = self.ways()
        refutation = _ExcludedProducts(tuple(box for box, _ in refuted))
        kept = refutation.without(self.blocks)
        aside = self.aside
        for box in refutation.boxes:
            aside = [
                Aside(piece, prior.upper, prior.weight, prior.since, prior.again)
                for prior in aside
                for piece in _without(prior.values, box)
            ]
        self.observed += 1
        self._heard.append(((), refutation, ""))
        self.blocks, self.aside = kept, aside
        removed = count - self.ways()
        self.ruled_out.extend(
            RuledOut(
                tuple((name, tuple(sorted(group, key=repr))) for name, group in box.items()),
                self.observed,
                because,
            )
            for box, because in refuted
        )
        self.unweighed = [item for item in self.unweighed if item[1] in self.could_be(item[0])]
        self._weigh_again()
        self._within_bounds()
        return removed

    def could_also_be(self, name: str, value: Hashable, because: str = "") -> None:
        """A value ``name`` could take that was not thought of before, such as an answer proposed later. While what
        happened is still held, its ways are weighed by all of it as if held from the start. Otherwise they are every
        way with it that nothing ruled out, as likely as the least likely held, and it is marked as not weighed by
        what came before."""
        if name not in self.unknowns:
            raise KeyError(f"not an unknown here: {name}")
        if value in self.unknowns[name]:
            return
        self.unknowns[name] = (*self.unknowns[name], value)
        self.proposed.append((name, value, because))
        start = {n: frozenset(v) for n, v in self.unknowns.items()}
        start[name] = frozenset([value])
        if self._heard_from == 0:
            self.blocks.extend(self._replayed([Block(start)], 0))
        else:
            pieces = [start]
            for ruled in self.ruled_out:
                box = dict(ruled.values)
                pieces = [p for piece in pieces for p in _without(piece, box)]
            floor = min((b.weight for b in self.blocks), default=0.0)
            self.blocks.extend(Block(p, floor) for p in pieces)
            if pieces and self.observed:
                self.unweighed.append((name, value, self.observed))
        self._within_bounds()

    def _rule_out(self, reads: tuple[str, ...], dead: set[tuple], observation: int, because: str) -> None:
        """The sets of values that could not have been together, kept as exactly those, once each."""
        if not dead:
            return
        known = {r for r in self.ruled_out if r.observation == observation}
        for part in _as_blocks(sorted(dead, key=repr), len(reads)):
            ruled = RuledOut(tuple((r, tuple(sorted(part[i], key=repr))) for i, r in enumerate(reads)),
                             observation, because)
            if ruled not in known:
                self.ruled_out.append(ruled)

    def _replayed(self, blocks: list[Block], since: int) -> list[Block]:
        """``blocks``, as they stood after observation ``since``, weighed by every observation after it."""
        for number in range(since + 1, self.observed + 1):
            reads, likelihood, because = self._heard[number - self._heard_from - 1]
            if isinstance(likelihood, _ExcludedProducts):
                blocks = likelihood.without(blocks)
                continue
            dead: set[tuple] = set()
            blocks, _died = _weighed(blocks, reads, likelihood, dead)
            self._rule_out(reads, dead, number, because)
        return blocks

    def _weigh_again(self) -> None:
        """Ways set aside that could now outweigh a block kept are weighed again exactly, where what happened since
        they were set aside is still held."""
        if not self.aside:
            return
        floor = min((b.weight + math.log(b.ways()) for b in self.blocks), default=-math.inf)
        back = [a for a in self.aside
                if a.again and a.since >= self._heard_from and a.upper + math.log(a.ways()) > floor]
        if not back:
            return
        taken = {id(a) for a in back}
        self.aside = [a for a in self.aside if id(a) not in taken]
        for a in back:
            self.blocks.extend(self._replayed([Block(dict(a.values), a.weight)], a.since))

    def _within_bounds(self) -> None:
        """Past ``most_blocks``, the least likely blocks are set aside; past it again, the least likely set aside are
        merged into one, whose ways are those of every one merged and more, at the most weight any could have."""
        if self.most_blocks is None:
            return
        if len(self.blocks) > self.most_blocks:
            self.blocks.sort(key=lambda b: b.weight + math.log(b.ways()), reverse=True)
            self.aside.extend(Aside(b.values, b.weight, b.weight, self.observed) for b in self.blocks[self.most_blocks:])
            del self.blocks[self.most_blocks:]
        if len(self.aside) > self.most_blocks:
            self.aside.sort(key=lambda a: a.upper + math.log(a.ways()), reverse=True)
            rest = self.aside[self.most_blocks - 1:]
            upper = max(a.upper for a in rest)
            merged = Aside({n: frozenset().union(*(a.values[n] for a in rest)) for n in self.unknowns}, upper, upper,
                           self.observed, again=False)
            self.aside[self.most_blocks - 1:] = [merged]

    # ── kept ─────────────────────────────────────────────────────────────────────────────────────────────────────────

    def as_record(self) -> dict[str, Any]:
        """What is held, as plain data, for values that are text or numbers. What happened is not kept: a value
        thought of after the record is read back is marked as not weighed by it."""
        return {"unknowns": {n: list(v) for n, v in self.unknowns.items()},
                "blocks": [{"values": _plain(b.values), "weight": b.weight} for b in self.blocks],
                "ruled_out": [{"values": [[n, list(vs)] for n, vs in r.values], "observation": r.observation,
                               "because": r.because} for r in self.ruled_out],
                "observed": self.observed, "most_blocks": self.most_blocks,
                "proposed": [[n, v, why] for n, v, why in self.proposed],
                "aside": [{"values": _plain(a.values), "upper": a.upper, "weight": a.weight, "since": a.since,
                           "again": a.again} for a in self.aside],
                "unweighed": [[n, v, missed] for n, v, missed in self.unweighed]}

    @classmethod
    def from_record(cls, held: Mapping[str, Any]) -> WhatCouldStillBe:
        observed = int(held.get("observed", 0))
        # Records before 4 December 2026 kept set-aside values with no weight ("set_aside"); the one caller that keeps
        # these records (core/epistemics/inquiry_engine.py) sets no most_blocks, so nothing was ever set aside in one.
        return cls(unknowns={str(n): tuple(v) for n, v in dict(held.get("unknowns") or {}).items()},
                   blocks=[Block(_sets(b["values"]), float(b["weight"])) for b in held.get("blocks") or []],
                   ruled_out=[RuledOut(tuple((str(n), tuple(vs)) for n, vs in r.get("values") or []),
                                       int(r.get("observation", 0)), str(r.get("because", "")))
                              for r in held.get("ruled_out") or []],
                   observed=observed, most_blocks=held.get("most_blocks"),
                   proposed=[(str(n), v, str(why)) for n, v, why in held.get("proposed") or []],
                   aside=[Aside(_sets(a["values"]), float(a["upper"]), float(a["weight"]), int(a["since"]),
                                bool(a.get("again", False))) for a in held.get("aside") or []],
                   unweighed=[(str(n), v, int(missed)) for n, v, missed in held.get("unweighed") or []],
                   _heard_from=observed)

    # ── what is asked of it ─────────────────────────────────────────────────────────────────────────────────────────

    def ways(self) -> int:
        """How many ways are still weighed, counted without writing them out. Where some were set aside (``exact()``
        is False), more could still be."""
        return sum(b.ways() for b in self.blocks)

    def written(self) -> int:
        """How many blocks stand for the ways weighed."""
        return len(self.blocks)

    def spread(self, name: str) -> dict[Any, float]:
        """How likely each value of ``name`` is now, over every way still weighed. The share everything that happened
        gives each differs from this by at most ``off_by_at_most()``."""
        if not self.blocks:
            return {}
        weights = [block.weight + math.log(block.ways()) for block in self.blocks]
        top = max(weights)
        mass: dict[Any, float] = {}
        for b, weight in zip(self.blocks, weights, strict=True):
            each = math.exp(weight - top) / len(b.values[name])
            for value in b.values[name]:
                mass[value] = mass.get(value, 0.0) + each
        total = sum(mass.values())
        return {value: m / total for value, m in sorted(mass.items(), key=lambda kv: -kv[1])}

    def chance(self, name: str, value: Hashable) -> float:
        return self.spread(name).get(value, 0.0)

    def chance_of(self, values: Mapping[str, Hashable]) -> float:
        """How likely it is now that each unknown named has the value given, together, over every way still
        weighed."""
        if not self.blocks:
            return 0.0
        weights = [block.weight + math.log(block.ways()) for block in self.blocks]
        top = max(weights)
        total = sum(math.exp(weight - top) for weight in weights)
        hit = sum(
            math.exp(weight - top - sum(math.log(len(b.values[name])) for name in values))
            for b, weight in zip(self.blocks, weights, strict=True)
            if all(value in b.values[name] for name, value in values.items())
        )
        return hit / total

    def most_likely(self, name: str) -> Any:
        spread = self.spread(name)
        return next(iter(spread)) if spread else None

    def off_by_at_most(self) -> float:
        """How far a share given here can be from the one everything that happened gives: the most weight the ways
        set aside could hold now, beside all the weight. What happens after ways are set aside can make them likely,
        and this grows with it. One where a value held was never weighed by some of what happened."""
        if self.unweighed:
            return 1.0
        if not self.aside:
            return 0.0
        kept_weights = [b.weight + math.log(b.ways()) for b in self.blocks]
        aside_weights = [a.upper + math.log(a.ways()) for a in self.aside]
        top = max([*kept_weights, *aside_weights])
        weighed = sum(math.exp(weight - top) for weight in kept_weights)
        aside = sum(math.exp(weight - top) for weight in aside_weights)
        return aside / (weighed + aside)

    def settled(self, name: str) -> Any:
        """The one value ``name`` could still be; None while it could be more than one, a value set aside included."""
        left = self.could_be(name)
        return next(iter(left)) if len(left) == 1 else None

    def tracked(self, name: str) -> set:
        """Every value ``name`` has in some way still weighed."""
        return set().union(*(b.values[name] for b in self.blocks)) if self.blocks else set()

    def could_be(self, name: str) -> set:
        """Every value ``name`` could still be: those still weighed, and those held only by ways set aside, which
        nothing ruled out."""
        return self.tracked(name).union(*(a.values[name] for a in self.aside))

    def exact(self) -> bool:
        """Whether every way not ruled out is weighed by everything that happened: none set aside, and no value held
        that some of what happened never weighed."""
        return not self.aside and not self.unweighed

    def why_not(self, name: str, value: Hashable) -> list[str]:
        """What ruled out ways in which ``name`` was ``value``, in the order it happened."""
        return [r.because for r in self.ruled_out
                if any(n == name and value in vs for n, vs in r.values)]

    def why_not_these(self, values: Mapping[str, Hashable]) -> list[str]:
        """What ruled out ways giving each unknown named the value given, whatever the unknowns not named are: for a
        value for every unknown, everything that ruled that one way out, in the order it happened."""
        return [r.because for r in self.ruled_out if all(n in values and values[n] in vs for n, vs in r.values)]


def _weighed(blocks: list[Block], reads: tuple[str, ...], likelihood: Callable[..., float],
             dead: set[tuple]) -> tuple[list[Block], int]:
    """``blocks`` split along ``reads`` where ``likelihood`` tells their ways apart, each part weighed by it. The sets
    of values under which it was nought are added to ``dead``. The parts, and how many ways died."""
    kept: list[Block] = []
    died = 0
    for block in blocks:
        asked: dict[float, list[tuple]] = {}
        for combo in itertools.product(*(sorted(block.values[r], key=repr) for r in reads)):
            asked.setdefault(max(0.0, float(likelihood(*combo))), []).append(combo)
        other = block.ways() // math.prod(len(block.values[r]) for r in reads)
        for chance, combos in asked.items():
            if chance <= 0.0:
                died += len(combos) * other
                dead.update(combos)
                continue
            for part in _as_blocks(combos, len(reads)):
                values = dict(block.values)
                values.update(zip(reads, part, strict=True))
                kept.append(Block(values, block.weight + math.log(chance)))
    return kept, died


def _bounded(aside: Aside, reads: tuple[str, ...], likelihood: Callable[..., float], dead: set[tuple]) -> Aside | None:
    """``aside`` after an observation: the most weight any way in it could have raised by the most the observation
    gives any, its values narrowed to those some way not ruled out has, and none left if every way died. The sets of
    values under which it was nought are added to ``dead``."""
    alive: list[tuple] = []
    most = 0.0
    for combo in itertools.product(*(sorted(aside.values[r], key=repr) for r in reads)):
        chance = max(0.0, float(likelihood(*combo)))
        if chance <= 0.0:
            dead.add(combo)
        else:
            alive.append(combo)
            most = max(most, chance)
    if not alive:
        return None
    values = dict(aside.values)
    values.update({r: frozenset(c[i] for c in alive) for i, r in enumerate(reads)})
    return Aside(values, aside.upper + math.log(most), aside.weight, aside.since, aside.again)


def _without(values: dict[str, frozenset], box: Mapping[str, Iterable]) -> list[dict[str, frozenset]]:
    """The ways ``values`` stands for that ``box`` (some unknowns' values that could not have been together) does not,
    as blocks."""
    box = {n: frozenset(v) for n, v in box.items()}
    if any(n not in values or not values[n] & v for n, v in box.items()):
        return [values]
    out, inside = [], dict(values)
    for n, v in box.items():
        if inside[n] - v:
            out.append({**inside, n: inside[n] - v})
        inside[n] = inside[n] & v
    return out


def _plain(values: Mapping[str, frozenset]) -> dict[str, list]:
    return {n: sorted(v, key=repr) for n, v in values.items()}


def _sets(values: Mapping[str, Iterable]) -> dict[str, frozenset]:
    return {str(n): frozenset(v) for n, v in dict(values).items()}


def _as_blocks(combos: list[tuple], width: int) -> list[tuple[frozenset, ...]]:
    """The sets of values ``combos`` (each a value for each of ``width`` unknowns) can be held as, as few as this
    finds: combos alike but in the last unknown share a block, and blocks alike but in the last set share one again."""
    if width == 0:
        return [()]
    if width == 1:
        return [(frozenset(c[0] for c in combos),)]
    by_rest: dict[tuple, set] = {}
    for c in combos:
        by_rest.setdefault(c[:-1], set()).add(c[-1])
    by_last: dict[frozenset, list[tuple]] = {}
    for rest, last in by_rest.items():
        by_last.setdefault(frozenset(last), []).append(rest)
    out = []
    for last, rests in by_last.items():
        for part in _as_blocks(rests, width - 1):
            out.append((*part, last))
    return out
