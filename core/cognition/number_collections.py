"""Keep a named collection as a value with its own type and member scope."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

from core.cognition.words_of_numbers import (
    NumberCollection,
    NumberSolutionSet,
    State,
    Way,
    LeftError,
    is_a_collection,
    is_value,
    kind_named,
)
from core.reasoning.numbers_that_fit import Things
from core.reasoning.integer_region import IntegerBounds, IntegerRegion

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader


class SetConnective(Enum):
    UNION = "union"
    INTERSECTION = "intersection"
    DIFFERENCE = "difference"
    SYMMETRIC = "symmetric difference"


@dataclass(frozen=True, slots=True)
class SetExpression:
    connective: SetConnective
    left: NumberCollection
    right: NumberCollection

    def members(self, state: State, *, closed: bool) -> list[Any]:
        from operator import and_, or_, sub, xor

        import sympy as sp

        from core.cognition.what_numbers_come_to import values_of

        apply = {SetConnective.UNION: or_, SetConnective.INTERSECTION: and_,
                 SetConnective.DIFFERENCE: sub, SetConnective.SYMMETRIC: xor}
        seen: dict[int, set[Any]] = {}

        def collect(collection: NumberCollection) -> set[Any]:
            key = id(collection)
            if key not in seen:
                body = collection.members
                seen[key] = (apply[body.connective](collect(body.left), collect(body.right))
                             if isinstance(body, SetExpression) else set(values_of(collection, state, closed=closed)))
            return seen[key]

        result = apply[self.connective](collect(self.left), collect(self.right))
        return sorted(result, key=sp.default_sort_key)


def _combined(kind: SetConnective, left: NumberCollection, right: NumberCollection) -> NumberCollection:
    if left is right:
        return left if kind in (SetConnective.UNION, SetConnective.INTERSECTION) else NumberCollection((), True)
    return NumberCollection(SetExpression(kind, left, right), distinct=True)


def set_totals(
    collection: NumberCollection,
    resolve: Callable[[NumberCollection, IntegerBounds], IntegerRegion | None],
    envelope: Callable[[NumberCollection], IntegerBounds],
) -> tuple[int, int] | None:
    """Use the algebra of set indicators to count and sum without enumeration."""
    seen: dict[int, dict[IntegerRegion, int] | None] = {}
    envelopes: dict[int, IntegerBounds] = {}

    def bound(node: NumberCollection) -> IntegerBounds:
        key = id(node)
        if key in envelopes:
            return envelopes[key]
        expression = node.members
        if not isinstance(expression, SetExpression):
            result = envelope(node)
        elif expression.connective == SetConnective.DIFFERENCE:
            result = bound(expression.left)
        elif expression.connective == SetConnective.INTERSECTION:
            result = bound(expression.left).intersection(bound(expression.right))
        else:
            result = bound(expression.left).union_envelope(bound(expression.right))
        envelopes[key] = result
        return result

    window = bound(collection)
    if window.first is None or window.last is None:
        return None
    if window.empty:
        return 0, 0
    mask = IntegerRegion(((window.first, 1, window.last - window.first + 1),))

    def indicator(node: NumberCollection) -> dict[IntegerRegion, int] | None:
        key = id(node)
        if key not in seen:
            seen[key] = compile_indicator(node)
        return seen[key]

    def compile_indicator(node: NumberCollection) -> dict[IntegerRegion, int] | None:
        expression = node.members
        if not isinstance(expression, SetExpression):
            region = resolve(node, window)
            return {region.intersection(mask): 1} if region is not None else None
        left, right = indicator(expression.left), indicator(expression.right)
        if left is None or right is None or len(left)*len(right) > 256:
            return None
        weights: dict[IntegerRegion, int] = {}

        def include(run: IntegerRegion, weight: int) -> None:
            if run.runs:
                weights[run] = weights.get(run, 0) + weight

        if expression.connective != SetConnective.INTERSECTION:
            for region, weight in left.items():
                include(region, weight)
        if expression.connective in (SetConnective.UNION, SetConnective.SYMMETRIC):
            for region, weight in right.items():
                include(region, weight)
        shared = {SetConnective.INTERSECTION: 1, SetConnective.UNION: -1,
                  SetConnective.DIFFERENCE: -1, SetConnective.SYMMETRIC: -2}[expression.connective]
        for a, a_weight in left.items():
            for b, b_weight in right.items():
                include(a.intersection(b), shared*a_weight*b_weight)
        return {region: weight for region, weight in weights.items() if weight}

    result = indicator(collection)
    if result is None:
        return None
    return (sum(weight*region.count for region, weight in result.items()),
            sum(weight*region.total for region, weight in result.items()))


def written_collection(tex: str, state: State) -> NumberCollection | None:
    """Read set notation only when every operand is a declared collection."""
    from core.reasoning.tex_and_its_words import _split

    tokens = _split(tex)
    names = {label.name: collection for label, collection in state.collections.items()}
    if not any(token in names for token in tokens):
        return None
    if len(tokens) == 1:
        return names[tokens[0]]
    marks = {r"\cup": SetConnective.UNION, r"\cap": SetConnective.INTERSECTION, r"\setminus": SetConnective.DIFFERENCE}
    priority = {SetConnective.UNION: 1, SetConnective.INTERSECTION: 2, SetConnective.DIFFERENCE: 2}
    at = 0

    def read(minimum: int) -> NumberCollection:
        nonlocal at
        if at == len(tokens):
            raise LeftError("a set operation needs another operand")
        head = tokens[at]
        at += 1
        if head == "(":
            item = read(0)
            if at == len(tokens) or tokens[at] != ")":
                raise LeftError("an open group in a set expression")
            at += 1
        elif head in names and names[head].distinct:
            item = names[head]
        else:
            raise LeftError("only sets can be operands of a set operation")
        while at < len(tokens) and (kind := marks.get(tokens[at])) is not None and priority[kind] >= minimum:
            at += 1
            item = _combined(kind, item, read(priority[kind] + 1))
        return item

    if len(tokens) > 64:
        raise LeftError("too many terms in a written set expression")
    open_groups: list[set[SetConnective]] = [set()]
    for token in tokens:
        if token == "(":
            open_groups.append(set())
        elif token == ")" and len(open_groups) > 1:
            open_groups.pop()
        elif token in marks:
            open_groups[-1].add(marks[token])
            if SetConnective.DIFFERENCE in open_groups[-1] and len(open_groups[-1]) > 1:
                # Writers differ on whether A ∪ B \ C takes C from both or from B alone.
                raise LeftError("a set difference beside another operation needs its groups written")
    item = read(0)
    if at != len(tokens):
        raise LeftError("a collection cannot fill a scalar operand")
    return item


def collection_operation(reader: _Reader, head: str, at: int, state: State) -> Iterator[Way]:
    """Resolve the two objects of a nominal set operator through the same grammar."""
    by_name = {kind.value: kind for kind in SetConnective}
    kind = by_name.get(head.removeprefix("set "))
    if kind is None or not state.collections or reader.word(at).low not in ("of", "between"):
        return
    for left, then, now in reader.value(at + 1, state):
        if not isinstance(left, NumberCollection) or not left.distinct or not reader.said(then, "and"):
            continue
        for right, end, after in reader.value(then + 1, now):
            if isinstance(right, NumberCollection) and right.distinct:
                yield _combined(kind, left, right), end, after


def declarations(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """Bind a name to a collection without binding it as a scalar variable."""
    import sympy as sp

    if reader.word(at + 1).low != "be":
        return
    name = reader.word(at).tex.strip()
    if not (len(name) == 1 and name.isascii() and name.isalpha()):
        return
    symbol = sp.Symbol(name)
    if (symbol in state.things or name in state.functions or symbol in state.collections
            or any(symbol in row.free_symbols for row in state.relations)):
        return
    head = at + 2
    head += int(reader.word(head).tag == "DT")
    noun = reader.word(head).lemma
    if state.collections:
        for value, end, now in reader.value(at + 2, state):
            if isinstance(value, NumberCollection):
                yield replace(now, collections={**now.collections, symbol: value},
                              spoken=(*now.spoken, ("collection", (value,)))), end
    if not is_a_collection(noun):
        return
    member = head + 1
    explicit = reader.said(member, "of")

    def bind(now: State, members: object) -> State:
        collection = NumberCollection(members, noun == "set")
        return replace(now, collections={**now.collections, symbol: collection},
                       spoken=(*now.spoken, ("collection", (collection,))))

    # The existing reader knows list and set notation. Its output is a
    # collection even when it contains only one item.
    for values, end, now in reader._written_out(member, state):
        if all(map(is_value, values)):
            yield bind(now, values), end
    if not explicit:
        return
    for members, end, now in reader.value(member + 1, state):
        if isinstance(members, NumberSolutionSet) or isinstance(members, Things) and members.many is None:
            yield bind(now, members), end


def cardinalities(reader: _Reader, at: int, state: State) -> Iterator[Way]:
    """Bind a count to a collection, preserving any restriction on its members."""
    if reader.word(at).lemma in ("cardinality", "size") and reader.said(at + 1, "of"):
        start = at + 2
    elif reader.word(at).tag == "NNS" and (kind_named(reader.word(at).lemma) in ("number", "integer")
            or reader.word(at).lemma in ("element", "member")):
        step = at + 1 + (2 if reader.said(at + 1, "are", "there") else 0)
        if reader.word(step).low not in ("in", "of"):
            return
        start = step + 1
    else:
        return
    for value, end, now in reader.value(start, state):
        if isinstance(value, NumberCollection):
            yield ("how many", value), end, now
