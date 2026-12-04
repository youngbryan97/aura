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
on. A way under which what happened could not have happened dies, and is kept only as a record of what ruled it out and
why, so that what was ruled out can be shown. What is left is weighed by how well each way foretold what happened (Bayes'
rule, a way at a time). Every question asked of it, how likely a value is, what is settled, how many ways are left, is
answered over all the ways each block stands for at once.

Where more blocks are held than a caller allows, the least likely are set aside. That is approximation, not
elimination: what they stood for is inconvenient to keep track of, not shown impossible. So a value they held is still
something an unknown could be, and nothing is settled while one could; and how much of the weight was set aside is
kept, as how far the shares it gives may be off. Only what happened rules a way out.

Nothing here knows what the unknowns are about.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Block", "RuledOut", "WhatCouldStillBe"]


@dataclass
class Block:
    """Every way that gives each unknown one of the values it holds for it, each way weighed alike: the log of how
    likely all that has happened was under any one of them."""

    values: dict[str, frozenset]
    weight: float = 0.0

    def ways(self) -> int:
        return math.prod(len(v) for v in self.values.values())


@dataclass(frozen=True)
class RuledOut:
    """Ways that died: the values of the unknowns an observation bore on, which observation, and why."""

    values: tuple[tuple[str, tuple], ...]
    observation: int
    because: str


@dataclass
class WhatCouldStillBe:
    """Every way some unknowns could be, held as blocks, and what has ruled ways out."""

    unknowns: dict[str, tuple] = field(default_factory=dict)
    blocks: list[Block] = field(default_factory=list)
    ruled_out: list[RuledOut] = field(default_factory=list)
    observed: int = 0
    #: The most blocks held; past it the least likely give way, and are recorded as having done so. None holds all.
    most_blocks: int | None = None
    #: Values thought of after the start, each with the unknown it is a value of and where it came from.
    proposed: list[tuple[str, Any, str]] = field(default_factory=list)
    #: Values held only by blocks set aside to keep within ``most_blocks``: not shown impossible, no longer weighed.
    set_aside: dict[str, set] = field(default_factory=dict)
    #: The share of all the weight held that was set aside, over every time it was: how far the shares may be off.
    set_aside_share: float = 0.0
    #: Each time blocks were set aside: at which observation, how many, the share of the weight, and why.
    set_aside_when: list[tuple[int, int, float, str]] = field(default_factory=list)

    @classmethod
    def of(cls, unknowns: Mapping[str, Iterable[Hashable]], *, most_blocks: int | None = None) -> WhatCouldStillBe:
        """Every way ``unknowns`` (each a name and the values it could take) could be, as one block."""
        held = {str(name): tuple(dict.fromkeys(values)) for name, values in unknowns.items()}
        if any(not values for values in held.values()):
            raise ValueError("an unknown with no value it could take leaves no way at all")
        return cls(unknowns=held, blocks=[Block({name: frozenset(v) for name, v in held.items()})],
                   most_blocks=most_blocks)

    # ── what happens ────────────────────────────────────────────────────────────────────────────────────────────────

    def observe(self, reads: Sequence[str], likelihood: Callable[..., float], because: str = "") -> int:
        """What happened, told by how likely it would have been for each set of values of the unknowns it bears on
        (``likelihood(*values)``, in the order of ``reads``): ways under which it could not have happened die, the
        rest are weighed by it. How many ways died."""
        unknown = [r for r in reads if r not in self.unknowns]
        if unknown:
            raise KeyError(f"not unknowns here: {unknown}")
        self.observed += 1
        died = 0
        kept: list[Block] = []
        for block in self.blocks:
            asked: dict[float, list[tuple]] = {}
            for combo in itertools.product(*(sorted(block.values[r], key=repr) for r in reads)):
                asked.setdefault(max(0.0, float(likelihood(*combo))), []).append(combo)
            other = block.ways() // math.prod(len(block.values[r]) for r in reads) if reads else block.ways()
            for chance, combos in asked.items():
                if chance <= 0.0:
                    died += len(combos) * other
                    self.ruled_out.append(RuledOut(tuple((r, tuple(sorted({c[i] for c in combos}, key=repr)))
                                                         for i, r in enumerate(reads)), self.observed, because))
                    continue
                for part in _as_blocks(combos, len(reads)):
                    values = dict(block.values)
                    values.update({r: part[i] for i, r in enumerate(reads)})
                    kept.append(Block(values, block.weight + math.log(chance)))
        self.blocks = kept
        self._within_bounds(because)
        return died

    def _within_bounds(self, because: str) -> None:
        """Past ``most_blocks``, the least likely blocks are set aside: kept as values an unknown could still be,
        with the share of the weight they held, and no longer weighed."""
        if self.most_blocks is None or len(self.blocks) <= self.most_blocks:
            return
        self.blocks.sort(key=lambda b: b.weight + math.log(b.ways()), reverse=True)
        top = self.blocks[0].weight
        mass = [math.exp(b.weight - top) * b.ways() for b in self.blocks]
        dropped = self.blocks[self.most_blocks:]
        share = sum(mass[self.most_blocks:]) / sum(mass)
        for block in dropped:
            for name, values in block.values.items():
                self.set_aside.setdefault(name, set()).update(values)
        self.set_aside_share = 1.0 - (1.0 - self.set_aside_share) * (1.0 - share)
        self.set_aside_when.append((self.observed, len(dropped), share, because))
        del self.blocks[self.most_blocks:]

    def could_also_be(self, name: str, value: Hashable, because: str = "") -> None:
        """A value ``name`` could take that was not thought of before, such as an answer proposed later: held beside
        the rest as likely as the least likely of them, so that what happened before neither favours nor sinks it, and
        weighed by what happens from now on."""
        if name not in self.unknowns:
            raise KeyError(f"not an unknown here: {name}")
        if value in self.unknowns[name]:
            return
        self.unknowns[name] = (*self.unknowns[name], value)
        floor = min((b.weight for b in self.blocks), default=0.0)
        # Beside what the other unknowns are still weighed as, not what was ruled out of them.
        others = {n: frozenset(self.tracked(n)) if self.blocks else frozenset(v)
                  for n, v in self.unknowns.items() if n != name}
        self.blocks.append(Block({**others, name: frozenset([value])}, floor))
        self.proposed.append((name, value, because))

    # ── kept ─────────────────────────────────────────────────────────────────────────────────────────────────────────

    def as_record(self) -> dict[str, Any]:
        """What is held, as plain data, for values that are text or numbers."""
        return {"unknowns": {n: list(v) for n, v in self.unknowns.items()},
                "blocks": [{"values": {n: sorted(v, key=repr) for n, v in b.values.items()}, "weight": b.weight}
                           for b in self.blocks],
                "ruled_out": [{"values": [[n, list(vs)] for n, vs in r.values], "observation": r.observation,
                               "because": r.because} for r in self.ruled_out],
                "observed": self.observed, "most_blocks": self.most_blocks,
                "proposed": [[n, v, why] for n, v, why in self.proposed],
                "set_aside": {n: sorted(v, key=repr) for n, v in self.set_aside.items()},
                "set_aside_share": self.set_aside_share,
                "set_aside_when": [list(row) for row in self.set_aside_when]}

    @classmethod
    def from_record(cls, held: Mapping[str, Any]) -> WhatCouldStillBe:
        return cls(unknowns={str(n): tuple(v) for n, v in dict(held.get("unknowns") or {}).items()},
                   blocks=[Block({str(n): frozenset(v) for n, v in dict(b["values"]).items()}, float(b["weight"]))
                           for b in held.get("blocks") or []],
                   ruled_out=[RuledOut(tuple((str(n), tuple(vs)) for n, vs in r.get("values") or []),
                                       int(r.get("observation", 0)), str(r.get("because", "")))
                              for r in held.get("ruled_out") or []],
                   observed=int(held.get("observed", 0)), most_blocks=held.get("most_blocks"),
                   proposed=[(str(n), v, str(why)) for n, v, why in held.get("proposed") or []],
                   set_aside={str(n): set(v) for n, v in dict(held.get("set_aside") or {}).items()},
                   set_aside_share=float(held.get("set_aside_share", 0.0)),
                   set_aside_when=[(int(o), int(n), float(sh), str(why))
                                   for o, n, sh, why in held.get("set_aside_when") or []])

    # ── what is asked of it ─────────────────────────────────────────────────────────────────────────────────────────

    def ways(self) -> int:
        """How many ways the unknowns could still be, counted without writing them out."""
        return sum(b.ways() for b in self.blocks)

    def written(self) -> int:
        """How many blocks stand for them."""
        return len(self.blocks)

    def spread(self, name: str) -> dict[Any, float]:
        """How likely each value of ``name`` is now, over every way still weighed. Where blocks were set aside, these
        shares may be off by as much as ``set_aside_share``."""
        if not self.blocks:
            return {}
        top = max(b.weight for b in self.blocks)
        mass: dict[Any, float] = {}
        for b in self.blocks:
            each = math.exp(b.weight - top) * b.ways() / len(b.values[name])
            for value in b.values[name]:
                mass[value] = mass.get(value, 0.0) + each
        total = sum(mass.values())
        return {value: m / total for value, m in sorted(mass.items(), key=lambda kv: -kv[1])}

    def chance(self, name: str, value: Hashable) -> float:
        return self.spread(name).get(value, 0.0)

    def most_likely(self, name: str) -> Any:
        spread = self.spread(name)
        return next(iter(spread)) if spread else None

    def settled(self, name: str) -> Any:
        """The one value ``name`` could still be; None while it could be more than one, a value set aside included."""
        left = self.could_be(name)
        return next(iter(left)) if len(left) == 1 else None

    def tracked(self, name: str) -> set:
        """Every value ``name`` has in some way still weighed."""
        return set().union(*(b.values[name] for b in self.blocks)) if self.blocks else set()

    def could_be(self, name: str) -> set:
        """Every value ``name`` could still be: those still weighed, and those only set aside, which nothing ruled
        out."""
        return self.tracked(name) | self.set_aside.get(name, set())

    def exact(self) -> bool:
        """Whether every way not ruled out is still weighed: nothing was set aside."""
        return not self.set_aside_when

    def why_not(self, name: str, value: Hashable) -> list[str]:
        """What ruled out ways in which ``name`` was ``value``, in the order it happened."""
        return [r.because for r in self.ruled_out
                if any(n == name and value in vs for n, vs in r.values)]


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
