"""Count finite strings from exact inventories or independent uniform choices.

Prefixes are interchangeable when they leave the same inventory, have the
same residual pattern constraints and end in the same live pattern prefix.
Transitions count overlapping occurrences, even for a pattern inside another.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import factorial, prod


@dataclass(frozen=True, slots=True)
class Occurrences:
    pattern: str
    least: int
    most: int | None = None


@dataclass(frozen=True, slots=True)
class StringSpace:
    alphabet: str
    length: int
    stock: tuple[int, ...] | None = None
    prefix: str = ""
    suffix: str = ""
    distinct_neighbors: bool = False
    counts: tuple[Occurrences, ...] = ()


@dataclass(frozen=True, slots=True)
class Count:
    accepted: int
    total: int
    widths: tuple[int, ...]
    transitions: int


class StringLimit(ValueError):
    """Counting could not be completed within the declared limits."""


def _check(space: StringSpace) -> int:
    n = space.length
    alphabet = set(space.alphabet)
    if (type(n) is not int or not 1 <= n <= 256 or not 1 <= len(space.alphabet) <= 36
            or len(alphabet) != len(space.alphabet) or len(space.counts) > 8
            or type(space.distinct_neighbors) is not bool
            or not set(space.prefix + space.suffix) <= alphabet
            or max(len(space.prefix), len(space.suffix)) > 256):
        raise ValueError("Invalid or excessive string space.")
    for rule in space.counts:
        if (not 1 <= len(rule.pattern) <= 32 or not set(rule.pattern) <= alphabet
                or type(rule.least) is not int or not 0 <= rule.least <= 10000
                or rule.most is not None and (type(rule.most) is not int or not 0 <= rule.most <= 10000)):
            raise ValueError("Invalid occurrence constraint.")
    if space.stock is None:
        return len(alphabet)**n
    if (len(space.stock) != len(alphabet) or any(type(c) is not int or c < 1 for c in space.stock)
            or sum(space.stock) != n):
        raise ValueError("The inventory must account for the entire string.")
    return factorial(n) // prod(factorial(c) for c in space.stock)


def count_strings(space: StringSpace, *, max_transitions: int = 160_000) -> Count:
    total = _check(space)
    n, alphabet = space.length, space.alphabet
    # Characters excluded from every constraint can be inserted as one
    # class. Under an exact inventory their internal order is counted by
    # a multinomial only once, after the slots have been placed.
    relevant = set(space.prefix + space.suffix + "".join(rule.pattern for rule in space.counts))
    if space.distinct_neighbors:
        relevant.update(alphabet)
    named = [i for i, token in enumerate(alphabet) if token in relevant]
    anonymous = [i for i, token in enumerate(alphabet) if token not in relevant]
    wildcard = next(chr(i) for i in range(37) if chr(i) not in alphabet)
    tokens = [alphabet[i] for i in named] + ([wildcard] if anonymous else [])
    stock = ()
    interleavings = 1
    if space.stock is not None:
        others = [space.stock[i] for i in anonymous]
        stock = tuple(space.stock[i] for i in named) + ((sum(others),) if others else ())
        interleavings = factorial(sum(others)) // prod(factorial(x) for x in others)
    if len(space.prefix) > n or len(space.suffix) > n:
        return Count(0, total, (), 0)

    live = {""}
    for rule in space.counts:
        live.update(rule.pattern[:k] for k in range(1, len(rule.pattern)))
    if space.distinct_neighbors:
        live.update(tokens)
    edges = {}
    for state in live:
        for i, token in enumerate(tokens):
            if space.distinct_neighbors and state.endswith(token):
                continue
            new = state + token
            future = next(new[j:] for j in range(len(new)+1) if new[j:] in live)
            hits = tuple(int(new.endswith(rule.pattern)) for rule in space.counts)
            weight = len(anonymous) if token == wildcard and not stock else 1
            edges[state, i] = future, hits, weight

    layer = {("", stock, (0,) * len(space.counts)): 1}
    widths = [1]
    spent = 0
    for index in range(n):
        following = Counter()
        for (state, left, counts), ways in layer.items():
            for i, token in enumerate(tokens):
                spent += 1
                if spent > max_transitions:
                    raise StringLimit("String transition budget exhausted.")
                if (left and not left[i] or (state, i) not in edges
                        or index < len(space.prefix) and space.prefix[index] != token
                        or index >= n - len(space.suffix) and space.suffix[index - n] != token):
                    continue
                future, hits, weight = edges[state, i]
                updated = []
                for rule, value, hit in zip(space.counts, counts, hits, strict=True):
                    amount = value + hit
                    if (rule.most is not None and amount > rule.most) or amount + n-index-1 < rule.least:
                        break
                    updated.append(min(amount, rule.least) if rule.most is None else amount)
                else:
                    remaining = left[:i] + (left[i]-1,) + left[i+1:] if left else ()
                    following[future, remaining, tuple(updated)] += ways * weight
                    if len(following) > 8192:
                        raise StringLimit("String state budget exhausted.")
        layer = following
        widths.append(len(layer))
        if not layer:
            break
    return Count(sum(layer.values()) * interleavings, total, tuple(widths), spent)


def reverse_space(space: StringSpace) -> StringSpace:
    """A bijection that can replay the count starting from the opposite end."""
    return StringSpace(space.alphabet, space.length, space.stock, space.suffix[::-1], space.prefix[::-1],
                       space.distinct_neighbors,
                       tuple(Occurrences(rule.pattern[::-1], rule.least, rule.most) for rule in space.counts))
