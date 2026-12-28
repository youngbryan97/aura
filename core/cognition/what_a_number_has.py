"""What a number is said to have: "has exactly three positive divisors", "leaves a remainder of 3 when divided by 5", "with a units digit of 3"."""
from __future__ import annotations

import functools
from collections.abc import Iterator
from typing import Any

from core.cognition.naming_numbers import Descriptions
from core.cognition.operation_conditions import operation_condition
from core.cognition.words_of_numbers import (
    Condition,
    PendingNumberOperation,
    State,
    Way,
    compared,
    counted,
    divides,
    is_value,
    kind_named,
    operation_named,
    remainder_holds,
    verb_is,
)
from core.reasoning.numbers_that_fit import Things
from core.reasoning.radix_projection import RadixCount

__all__ = ["WhatItHas"]


class WhatItHas(Descriptions):
    """What follows "has", "leaves" and "with" in a sentence about a number."""

    def _leaving(self, one: Any, at: int, state: State) -> Iterator[Way]:
        """"leaves a remainder of 3 when divided by 5"."""
        at = at + 1 if self.word(at).tag == "DT" else at
        if operation_named(self.word(at).lemma) != "remainder":
            return
        step = at + 2 if self.said(at + 1, "of") else at + 1
        for left, then, now in self.term(step, state):
            if is_value(left) and self.said(then, "when") and verb_is(self.word(then + 1).lemma, "divide") and self.said(then + 2, "by"):
                for by, end, last in self.listed(then + 3, now):
                    if all(map(is_value, by)):
                        conds = [remainder_holds(one, each, left) for each in by]
                        yield functools.reduce(lambda a, b: a + b, conds), end, last

    def _having(self, one: Any, at: int, state: State) -> Iterator[Way]:
        """"has exactly three positive divisors", "with a units digit of 3"."""
        import sympy as sp

        owners = one if isinstance(one, tuple) else (one,)
        if not owners or not all(map(is_value, owners)):
            return
        if is_value(one):
            # "Have both 11 and 8 as factors"
            for values, then, now in self.listed(at + int(self.said(at, "both")), state):
                if self.said(then, "as") and all(map(is_value, values)):
                    step = then + 1 + int(self.word(then + 1).tag == "DT")
                    if kind_named(self.word(step).lemma) == "divisor":
                        yield functools.reduce(lambda a, b: a + b, (divides(each, one) for each in values)), step + 1, now
            for cond, then, now in self._leaving(one, at, state):
                yield cond, then, now
                step = then + int(self.said(then, ","))
                step += int(self.said(step, "and"))
                if step > then:
                    yield from ((cond + more, end, last) for more, end, last in self._having(one, step, now))
        sign, step = "==", at
        for said, (each, _) in (("exactly", ("==", "")), ("at least", (">=", "")), ("at most", ("<=", "")), ("more than", (">", "")), ("fewer than", ("<", ""))):
            if self.said(at, *said.split()):
                sign, step = each, at + len(said.split())
        # A property with its value: "a units digit of 3".
        name = self.word(step)
        if sign == "==" and (name.low in ("a", "an", "the") or name.tag in ("NN", "NNS", "JJ")):
            start = step + int(name.low in ("a", "an", "the"))
            for high in range(start + 1, min(start + 4, len(self.words)) + 1):
                for value, stop, owned in self._headed(self.words[start:high], high, state, owners, True, None):
                    if stop != high or not (is_value(value) or isinstance(value, PendingNumberOperation)):
                        continue
                    after = high + 1 if self.said(high, "of") else high
                    for other, then, now in self.value(after, owned):
                        if not is_value(other):
                            continue
                        if isinstance(value, PendingNumberOperation):
                            relation = operation_condition(value, other)
                            if relation is None:
                                continue
                        else:
                            relation = Condition((sp.Eq(value, other, evaluate=False),))
                        yield relation, then, now
                        nxt = then + int(self.said(then, ","))
                        if self.said(nxt, "and"):
                            for more, end, last in self._having(one, nxt + 1, now):
                                yield relation + more, end, last
        if not is_value(one):
            return
        many, then = self.number(step)
        parity = None
        if many is None and name.tag == "DT" and self.word(step + 1).low in ("even", "odd") and self.said(step + 2, "number", "of"):
            parity, then = self.word(step + 1).low, step + 4
        if many is None and parity is None:
            return
        for high in range(then + 1, min(then + 6, len(self.words)) + 1):
            head = self.words[high - 1]
            if head.tag not in ("NN", "NNS"):
                continue
            for things, stop, now in self._headed(self.words[then:high], high, state, (one,), False, None):
                if stop != high:
                    continue
                if isinstance(things, tuple) and things[:1] == ("digits",):
                    if parity:
                        test = RadixCount(one, things[2], parity=int(parity == "odd"))
                    elif getattr(many, "is_Integer", False):
                        low = int(many) + int(sign == ">") if sign in ("==", ">=", ">") else 0
                        high_bound = int(many) - int(sign == "<") if sign in ("==", "<=", "<") else None
                        test = RadixCount(one, things[2], low, high_bound)
                    else:
                        continue
                    count = Condition(tests=((frozenset(one.free_symbols), test),))
                elif isinstance(things, Things):
                    if parity:
                        count = counted(one, things, lambda size, parity=parity: size % 2 == (parity == "odd"))
                    else:
                        count = counted(one, things, lambda size, many=many, sign=sign: compared(size, sign, many))
                else:
                    continue
                yield count, high, now
