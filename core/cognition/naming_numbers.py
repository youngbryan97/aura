"""How a number is named in words: "three times the sum of 4 and x", "the positive factors of 48", "the least prime above 90"."""
from __future__ import annotations

import contextlib
import itertools
import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from core.cognition.figures_and_sums import Figures
from core.cognition.lines_told_of import LinesToldOf
from core.cognition.number_projections import (
    coordinated_heads,
    group_referent,
    operation_domain,
    operation_in_apposition,
    unary,
)
from core.cognition.said_of_a_number import SaidOfNumbers
from core.cognition.what_numbers_come_to import resolve_number_operation, worked_by_name
from core.cognition.words_of_numbers import (
    BOUNDS,
    ORDINALS,
    PLACES,
    SAME_THING,
    TESTS,
    Condition,
    NumberSolutionSet,
    OrderedNumbers,
    PendingNumberOperation,
    State,
    Way,
    Word,
    end_of_two,
    gone_on,
    is_a_collection,
    is_value,
    kind_named,
    moved_to,
    names_what_is_written,
    number_in,
    operation_named,
    verb_is,
    which_end,
    with_this,
)
from core.reasoning.forms_of_an_expression import term_with
from core.reasoning.numbers_described import OPERATIONS, digits_of, first_of
from core.reasoning.numbers_that_fit import NoOneValueError, Things
from core.utils.english_cardinals import read_spoken_integer

__all__ = ["Descriptions", "Figures"]

logger = logging.getLogger(__name__)


class Descriptions(LinesToldOf, SaidOfNumbers):
    """Numbers that are described: by a noun, by what is said of it before and after, and by an operation."""

    if TYPE_CHECKING:
        def predicate(self, one: Any, at: int, state: State) -> Iterator[Way]: ...
        def complement(self, one: Any, at: int, state: State, *, after_noun: bool = False) -> Iterator[Way]: ...
        def satisfied(self, at: int, state: State) -> Iterator[Way]: ...
        def _having(self, one: Any, at: int, state: State) -> Iterator[Way]: ...
        def clauses(self, at: int, state: State) -> Iterator[Way]: ...
        def _how_many(self, at: int, state: State) -> Iterator[Way]: ...

    # ---- things named: "the least positive multiple of 7 greater than 50"

    def noun_phrase(self, at: int, state: State) -> Iterator[Way]:
        from core.cognition.coordinate_groups import named_group

        yield from named_group(self, at, state)
        if state.counterpart is not None and self.said(at, "the", "other"):
            yield state.counterpart, at + 2, state
            return
        if named := list(self.measured_on_the_plane(at, state)) or list(self.in_a_row(at, state)) or list(self.measured(at, state)):
            yield from named
            return
        whose, then, state = self._whose(at, state)
        if whose is not None:
            yield from self._shared_subject(whose, then, state)
        word = self.word(then)
        if whose is None and word.low in ("it", "they", "them", "this", "that", "these", "those") and state.spoken:
            _, values = state.spoken[-1]
            if (len(values) == 1) == (word.low in ("it", "this", "that")):
                yield (values[0] if len(values) == 1 else values), then + 1, state
        if word.tag == "DT" or word.low in ("all", "each", "every", "any", "both"):
            then += 1
            then += int(self.said(then, "of") and self.word(then + 1).tag == "DT")  # "all of the factors"
            if self.word(then).tag == "DT":
                then += 1
        definite = word.low in ("the", "both", "this", "these", "that", "those")
        if whose is None and (word.tag != "DT" or word.low == "the"):
            yield from self._shared_object(then, state)
        if whose is None and definite and (end := which_end(self.word(then).low) or end_of_two(self.word(then).low)):
            yield from self._an_end_of_them(end, then + 1, state)
        if whose is None and word.low in ("all", "each", "every", "any") and (found := self.math(then, state)) and all(getattr(one, "is_Symbol", False) for one in found):
            if len(found) == 1:
                yield from self._letter_said_of(found[0], True, 0, then + 1, state)
        for value, end, now in self._named(then, state, whose, definite, plural_ok=True):
            yield value, end, now
            for next_end, retained in self._possessed_constraint(value, end, now):
                yield value, next_end, retained

    def _shared_subject(self, owners: tuple[Any, ...], at: int, state: State) -> Iterator[Way]:
        for heads, stop in coordinated_heads(self.words, at, possessed=True):
            yield from self._projections(heads, owners, stop, state)

    def _possessed_constraint(self, value: Any, at: int, state: State, *, continuing: bool = False) -> Iterator[tuple[int, State]]:
        """Bind a relative clause to the value or collection it modifies."""
        at += int(self.said(at, ","))
        joined = self.said(at, "and")
        at += int(joined)
        if not self.said(at, "whose") and not (continuing and joined):
            return
        owners = value if isinstance(value, tuple) else (value,)
        if not owners or not all(map(is_value, owners)):
            return
        start = at + int(self.said(at, "whose"))
        for projections, cut, now in self._shared_subject(owners, start, state):
            for condition, after, last in self.predicate(projections, cut, now):
                yield after, last.holding(condition)
        for cut in range(start + 1, min(start + 9, len(self.words))):
            if self.word(cut).tag not in ("VB", "VBP", "VBZ", "MD", "VBD"):
                continue
            for property_value, end, now in self._headed(self.words[start:cut], cut, state, owners, True, None):
                if end == cut and is_value(property_value):
                    for condition, after, last in self.predicate(property_value, cut, now):
                        retained = last.holding(condition)
                        yield after, retained
                        yield from self._possessed_constraint(value, after, retained, continuing=True)

    def _an_end_of_them(self, end: int, at: int, state: State) -> Iterator[Way]:
        """"The smallest of them", "the largest of the three numbers", "the smaller": one of those already spoken of."""
        import sympy as sp

        pick = sp.Max if end > 0 else sp.Min
        if self.said(at, "of"):
            if state.spoken and self.said(at + 1, "the"):
                many, stop = self.number(at + 2)
                values = state.spoken[-1][1]
                if len(values) > 1 and many == len(values) and all(map(is_value, values)):
                    yield pick(*values), stop, state
            for values, then, now in self.noun_phrase(at + 1, state):
                if isinstance(values, tuple) and len(values) > 1 and all(map(is_value, values)):
                    yield pick(*values), then, now
                elif isinstance(values, NumberSolutionSet) and not values.direction:
                    yield replace(values, direction=end), then, now  # "the greater of the solutions to x^2 = 9"
        elif self.word(at).tag in (".", "END", ",", "VB", "VBP", "VBZ", "VBD", "MD"):
            values = next((said for _, said in reversed(state.spoken) if len(said) > 1), ())
            if values and all(map(is_value, values)):
                yield pick(*values), at, state

    def _whose(self, at: int, state: State) -> tuple[tuple[Any, ...] | None, int, State]:
        word = self.word(at)
        if word.tag == "PRP$" and state.spoken and word.low in ("its", "their"):
            values = state.spoken[-1][1]
            if (len(values) == 1) == (word.low == "its"):
                return values, at + 1, state
        if word.tag == "MATH" and self.word(at + 1).tag == "POS":
            found = self.math(at, state)
            if found and all(map(is_value, found)):
                return tuple(found), at + 2, state
        return None, at, state

    def _named(self, at: int, state: State, whose: tuple[Any, ...] | None, definite: bool, *, plural_ok: bool) -> Iterator[Way]:
        """Adjectives and nouns up to the head, then what is said after it."""
        many, begins = self.number(at)
        if many is not None and (self.said(begins, "-") or not many.is_Integer):
            many, begins = None, at
        for low in ({at, begins} if many is not None else {at}):
            for high in range(low + 1, min(low + 8, len(self.words)) + 1):
                run = self.words[low:high]
                if run[-1].tag not in ("NN", "NNS", "NNP", "NNPS", "JJ", "VBZ", "CD"):
                    if run[-1].tag in ("MATH", "IN", ".", ",", "VB", "VBP", "MD", "WDT", "WP", "CC", "END"):
                        break
                    continue
                if run[-1].tag in ("JJ", "CD", "VBZ") and self.word(high).tag in ("NN", "NNS"):
                    continue
                yield from self._headed(run, high, state, whose, definite, many if low == begins and many is not None else None)

    def _headed(self, run: Sequence[Word], at: int, state: State, whose: tuple[Any, ...] | None, definite: bool, many: Any | None) -> Iterator[Way]:
        if len(run) == 1 and whose is None and run[0].lemma == "parity":
            from core.cognition.parity_in_words import projection as parity_projection

            yield from parity_projection(self, at, state)
        if state.collections and whose is None and all(word.tag.startswith(("NN", "JJ")) for word in run):
            from core.cognition.number_collections import collection_operation

            head = " ".join([*(word.low for word in run[:-1]), run[-1].lemma])
            yield from collection_operation(self, head, at, state)
        if len(run) == 1 and whose is None and run[0].lemma in ("cardinality", "size"):
            from core.cognition.number_collections import cardinalities

            yield from cardinalities(self, at - 1, state)
            if run[0].lemma == "cardinality":
                return
        if run[-1].lemma in ("degree", "coefficient") or len(run) > 1 and run[-1].lemma == "term" and run[-2].lemma == "constant":
            if many is None:
                yield from self._projection(run, at, state, whose)
            return
        if len(run) > 2 and run[0].low in ORDINALS and which_end(run[1].low) and many is None:
            # "The second smallest prime"
            place = ORDINALS.index(run[0].low)
            for things, then, now in self._headed(run[2:], at, state, whose, False, None):
                if isinstance(things, Things):
                    with contextlib.suppress(NoOneValueError, TypeError, ValueError, AttributeError):
                        yield first_of(things, place + 1, from_the_top=which_end(run[1].low) > 0)[place], then, now
            return
        if run[-1].lemma == "residue" and len(run) == 1 and self.said(at, "of"):
            for one in self.math(at + 1, state):
                if isinstance(one, tuple) and one[:1] == ("residue",):
                    yield OPERATIONS["remainder"](*one[1:]), at + 2, state
        if run[-1].lemma == "inverse" and self.said(at, "of") and all(self._says_nothing(one) for one in run[:-1]):
            yield from self.inverse_of(at + 1, state)
        if whose is None and run[-1].lemma == "digit":
            yield from self.digit_beyond_the_point(run, at, state)
        if whose is None and kind_named(run[-1].lemma) in ("number", "integer"):
            yield from self.represented_by(run, at, state)
            if letters := list(self.number_in_letters(run, at, state)):
                yield from letters
                return
        if run[-1].lemma in ("domain", "range") and self.said(at, "of") and all(self._says_nothing(one) for one in run[:-1]):
            yield from self._reach_of(run[-1].lemma, at + 1, state)
        # The longest name wins: "greatest common divisor" before "divisor".
        for size in range(len(run), 0, -1):
            name = "_".join(one.lemma if at_ == size - 1 else one.low for at_, one in enumerate(run[-size:])) if size > 1 else run[-1].lemma
            before = run[:-size]
            operation = operation_named(name)
            if operation is not None:
                modifiers = tuple(one for one in before if not self._says_nothing(one))
                if not modifiers:
                    yield from self._operated(operation, at, state, whose)
                    if not before and (boundary := operation_in_apposition(run, self, at)) is not None:
                        yield from self._operated(operation, boundary, state, whose)
                    if size > 1 or whose is not None:
                        return
                if operation == "difference" and all(one.low in ("positive", "absolute") for one in modifiers) and modifiers:
                    import sympy as sp

                    yield from ((sp.Abs(value), then, now) for value, then, now in self._operated(operation, at, state, whose) if is_value(value))
                    return
                if len(modifiers) == 1 and (direction := which_end(modifiers[0].low)):
                    for value, then, now in self._operated(operation, at, state, whose):
                        if is_value(value):
                            yield ("values", value, direction), then, now
                    return
            if size == 1:
                break
        head = run[-1].lemma
        kind = kind_named(head)
        if head == "real" and run[-1].tag in ("NN", "NNS"):
            kind = "number"
        an_operation = operation_named(head) is not None
        if kind == "digit" and len(run) > 1 and run[-2].lemma in PLACES or kind == "digit" and run[0].low == "last":
            yield from self._a_digit(run, at, state, whose, many)
        # "the expression X", "the number n", "the sum: X"
        if self.said(at, ":") and self.word(at + 1).tag == "MATH":
            at += 1
        found = self.math(at, state)
        if head in ("matrix", "vector") and all(self._says_nothing(one) for one in run[:-1]):
            for values, then, now in self.listed(at, state):
                if values and all(getattr(value, "is_Matrix", False) and (head == "matrix" or 1 in value.shape) for value in values):
                    yield values[0] if len(values) == 1 else values, then, now
            return
        if kind in ("number", "integer", "numeral", "digit") and any(getattr(one, "is_Matrix", False) for one in found):
            return
        if kind == "pair" and len(run) <= 2 and (len(run) == 1 or run[0].low == "ordered"):
            for value, then, now in self.term(at, state):
                if isinstance(value, OrderedNumbers) and len(value.coordinates) == 2:
                    yield value, then, now
                    for cond, end, last in self.said_after(value, then, now):
                        yield value, end, last.holding(cond)
            return
        if kind in ("number", "integer", "numeral") and (based := self._in_its_base(run[:-1], at)) is not None:
            yield based, at + 1, state
            return
        if kind in ("number", "integer") and self.word(at).tag == "CD" and all(self._says_nothing(one) for one in run[:-1]):
            for values, then, now in self.listed(at, state) if run[-1].tag == "NNS" else self.term(at, state):
                yield values, then, now
        if is_a_collection(head) and all(self._says_nothing(one) or is_a_collection(one.lemma) for one in run[:-1]):
            yield from self._written_out(at, state)
        if found and (names_what_is_written(head) or all(not getattr(one, "is_Symbol", False) and (self.cond_of(one) is not None or is_value(one) and one.free_symbols) for one in found)):
            if all(map(is_value, found)) and not (kind and all(one.is_Symbol for one in found)) and all(self._says_nothing(one) for one in run[:-1]):
                yield (found[0] if len(found) == 1 else tuple(found)), at + 1, state
            if any(self.cond_of(one) for one in found) and all(self._says_nothing(one) for one in run[:-1]):
                yield tuple(found), at + 1, state
        if an_operation and found and len(found) == 1 and is_value(found[0]) and all(self._says_nothing(one) for one in run[:-1]):
            yield found[0], at + 1, state
        if head == "number" and self.said(at, "of") and len(run) == 1 and self.word(at + 1).tag != "NNP":
            for asked, then, now in self._how_many(at + 1, state):
                yield asked, then, now
        if kind == "value":
            yield from self._value_of(run, at, state)
            return
        if kind == "solution" and all(self._says_nothing(one) or one.low in BOUNDS or one.low in TESTS
                                      or which_end(one.low) or kind_named(one.lemma) == "integer" for one in run[:-1]):
            yield from self._solutions_of(run, at, state)
            return
        if kind == "pair" or kind is None and not (head == "one" and len(run) > 1):
            return
        # One already spoken of.
        if definite and state.spoken and whose is None:
            cardinal, end = number_in(run, 0)
            if cardinal is not None and end == len(run) - 1 and many is None:
                # _named also visits the head with its cardinal attached.
                # Both forms of the same definite mention must refer back.
                yield from self._headed(run[end:], at, state, whose, definite, cardinal)
                return
            for said, values in reversed(state.spoken):
                # "The larger one", "the larger number": what was called an integer goes by these as well.
                if (said == head or head == "one" or kind == "number" and kind_named(said) == "integer") and (many is None or many == len(values)):
                    if len(run) == 1:
                        yield (values[0] if len(values) == 1 else values), at, state
                        # Nothing more is said of which ones: "the product of the two integers is 27" is of the two spoken of.
                        if at == len(self.words) or self.word(at).tag in ("VBZ", "VBP", "VBD", "MD"):
                            return
                    elif len(run) == 2 and len(values) > 1 and (end := end_of_two(run[0].low) if len(values) == 2 else which_end(run[0].low)):
                        import sympy as sp

                        yield (sp.Max if end > 0 else sp.Min)(*values), at, state
                        # A definite comparison over this collection has
                        # consumed its head. Do not also invent an unbound
                        # collection of numbers with the same head.
                        if at == len(self.words):
                            return
                    break
        if kind is None:
            return
        yield from self._described(run, kind, at, state, whose, many)

    def _projection(self, run: Sequence[Word], at: int, state: State, whose: tuple[Any, ...] | None) -> Iterator[Way]:
        """Bind the requested monomial separately from the polynomial it belongs to."""
        import sympy as sp

        from core.cognition.polynomial_projections import expansion

        head = run[-1]
        modifiers = tuple(w.lemma for w in run[:-1] if not self._says_nothing(w))
        name = head.lemma
        if name == "degree" and modifiers in ((), ("total",)):
            pass
        elif name == "coefficient" and modifiers == ("lead",) and head.tag != "NNS":
            name = "leading"
        elif name == "coefficient" and not modifiers:
            name = "coefficients" if head.tag == "NNS" else name
        elif name == "term" and modifiers == ("constant",) and head.tag != "NNS":
            name = "constant"
        else:
            return
        target = None
        if name == "coefficient":
            its = at + 1 + int(self.word(at + 1).tag == "DT")  # "of x^2", "of the x^2 term"
            selected = self.math(its, state)
            if not self.said(at, "of") or len(selected) != 1 or its > at + 1 and self.word(its + 1).lemma != "term":
                return
            target = selected[0]
            at = its + 1 + int(self.word(its + 1).lemma == "term")
        if whose is not None:
            sources = ((whose[0], at, state),) if len(whose) == 1 else ()
        elif self.word(at).low in (("in",) if target is not None else ("of", "in")):
            # An expansion names another representation of the same
            # object. It can itself be an operand of a subsequent query.
            at += 1
            if self.word(at).tag == "DT" and self.word(at + 1).lemma == "expansion" and self.said(at + 2, "of"):
                at += 3
            sources = self.value(at, state)
        elif self.said(at, "when"):
            # "The coefficient of x when 2(x + 1) is simplified": writing it out another way changes no coefficient.
            sources = ((one, then + 2, now) for one, then, now in self.value(at + 1, state)
                       if self.word(then).lemma == "be" and any(verb_is(self.word(then + 1).lemma, verb) for verb in ("simplify", "expand")))
        else:
            sources = ()
        for source, then, now in sources:
            if not is_value(source):
                continue
            expression = now.told().with_functions_worked(source)
            if (form := expansion(expression)) is not None:
                if (result := form.project(name, target)) is not None:
                    yield result, then, now
            elif name in ("constant", "coefficient") and (result := term_with(expression, sp.S.One if name == "constant" else target)) is not None:
                yield result, then, now
            elif name == "degree" and expression.free_symbols and (written := expression.as_poly(*expression.free_symbols)) is not None:
                yield sp.Integer(written.total_degree()), then, now

    def _reach_of(self, name: str, at: int, state: State) -> Iterator[Way]:
        """"The domain of the function f(x) = ...", "the range of f": what may be put into it, or what comes out."""
        import sympy as sp

        while self.word(at).tag == "DT" or self.word(at).lemma in ("function", "expression"):
            at += 1
        for one in self.math(at, state):
            expression, by = one, None
            if isinstance(one, sp.Eq) and isinstance(one.lhs, sp.core.function.AppliedUndef) and len(one.lhs.args) == 1 and one.lhs.args[0].is_Symbol:
                expression, by = one.rhs, one.lhs.args[0]
            elif isinstance(one, sp.Eq) and one.lhs.is_Symbol and one.lhs not in one.rhs.free_symbols:
                expression = one.rhs
            elif isinstance(one, sp.core.function.AppliedUndef) and len(one.args) == 1 and one.args[0].is_Symbol or one.is_Symbol and str(one) in state.functions:
                by = one.args[0] if one.args else sp.Symbol("x")
                expression = state.told().with_functions_worked(sp.Function(str(one.func if one.args else one))(by))
            if not is_value(expression) or expression.atoms(sp.core.function.AppliedUndef) or len(expression.free_symbols) != 1 or by is not None and expression.free_symbols != {by}:
                continue
            yield (name, expression), at + 1, state

    def _written_out(self, at: int, state: State) -> Iterator[Way]:
        """"the list 3, 5, 7", "the set of numbers {1, 4, 9}": the numbers that are written out."""
        import sympy as sp

        if self.said(at, "of") and self.word(at + 1).tag == "NNS" and kind_named(self.word(at + 1).lemma) in ("number", "integer"):
            at += 2
        found = self.math(at, state)
        if len(found) == 1 and isinstance(found[0], sp.FiniteSet):
            yield tuple(found[0].args), at + 1, state
        elif found and (numbers := gone_on(found)) is not None:
            yield numbers, at + 1, state

    @staticmethod
    def _says_nothing(word: Word) -> bool:
        return word.low in SAME_THING or word.low in ("-", "numerical", "exact", "simplified", "common")

    def _in_its_base(self, before: Sequence[Word], at: int) -> Any | None:
        """"the base-7 number 524", "the base 10 integer 300": what the figures come to in the base that is named."""
        import sympy as sp

        said = " ".join(one.text for one in before if not self._says_nothing(one)).lower().replace("-", " ").split()
        if len(said) != 2 or said[0] != "base":
            return None
        base = int(said[1]) if said[1].isdigit() else read_spoken_integer(said[1])
        word = self.word(at)
        figures = re.sub(r"_\{?\d+\}?$|[\s,{}!\\]", "", word.tex if word.tag == "MATH" else word.text)
        if base is None or not 2 <= base <= 36 or not re.fullmatch(r"[0-9A-Z]+", figures):
            return None
        try:
            return sp.Integer(int(figures, base))
        except ValueError:
            return None

    # ---- operations

    def _shared_object(self, at: int, state: State) -> Iterator[Way]:
        """Read the object once. Re-reading it per head would allocate distinct variables."""
        for heads, start in coordinated_heads(self.words, at):
            for values, then, now in self.listed(start, state):
                yield from self._projections(heads, values, then, now)

    @staticmethod
    def _projections(heads: tuple[str, ...], values: tuple[Any, ...], then: int, now: State) -> Iterator[Way]:
        if not values or not all(map(is_value, values)) or any(str(v) in now.functions for v in values):
            return
        with contextlib.suppress(NoOneValueError, TypeError, ValueError):
            projected = tuple(worked_by_name(head, values) for head in heads)
            if all(map(is_value, projected)):
                for head in heads:
                    now = operation_domain(now, head, values)
                yield projected, then, group_referent(now, values)

    def _operated(self, name: str, at: int, state: State, whose: tuple[Any, ...] | None) -> Iterator[Way]:
        def done(values: Sequence[Any], then: int, now: State) -> Iterator[Way]:
            # A bare scalar cannot close an aggregate. The solver accepts a
            # one-element collection, but "the product of 3" has an open
            # operand slot. Keep named sets unresolved until their members
            # are known, even when that set ends up having one member.
            if len(values) == 1 and is_value(values[0]) and not unary(name):
                return
            # A declared function without arguments is not a scalar or
            # collection of numbers. Its image is handled by _reach_of.
            if any(getattr(value, "is_Symbol", False) and str(value) in now.functions for value in values):
                return
            try:
                came = worked_by_name(name, values)
                if isinstance(came, PendingNumberOperation):
                    try:
                        came = resolve_number_operation(came, now, closed=True)
                    except (NoOneValueError, TypeError, ValueError, AttributeError):
                        logger.debug("what the operation is of is still open")
                if is_value(came):
                    now = operation_domain(now, name, values)
                yield came, then, group_referent(now, values)
            except (NoOneValueError, TypeError, ValueError):
                return

        if whose is not None:
            if self.word(at - 1).tag == "NNS" and len(whose) > 1:
                yield from self._done_to_each(name, [(whose, at, state)])
                return
            yield from done(whose, at, state)
            return
        if name in ("remainder", "quotient"):
            if state.division is not None:
                yield from done(state.division, at, state)
            step = at + 1 if self.word(at).low in ("when", "if", "of", "upon", "on", "after") else None
            if self.said(at, "of") and name == "remainder" and len(left := self.math(at + 1, state)) == 1 and isinstance(left[0], tuple) and left[0][:1] == ("residue",):
                yield from done(left[0][1:], at + 2, state)
            if step is not None:
                for (one, other), then, now in self._a_division(step, state):
                    yield from done((one, other), then, now)
        if self.word(at).low in ("of", "between"):
            lists = list(self.listed(at + 1, state))
            if self.word(at - 1).tag == "NNS" and (each := list(self._done_to_each(name, lists))):
                yield from each
                return
            for values, then, now in lists:
                if name == "ratio" and len(values) == 1 and self.said(then, "to"):
                    for other, end, last in self.value(then + 1, now):
                        if is_value(other):
                            yield from done((*values, other), end, last)
                    continue
                yield from done(values, then, now)

    def _done_to_each(self, name: str, lists: Sequence[Way]) -> Iterator[Way]:
        """"The squares of 18 and 16" are two squares: what is done to one number, said of several, is done to every one of them."""
        if not unary(name):
            return
        most = max((len(values) for values, _, _ in lists), default=0)  # the list is as long as it is told
        for values, then, now in lists:
            if len(values) != most or most < 2 or any(isinstance(one, Things) or not is_value(one) for one in values):
                continue
            with contextlib.suppress(NoOneValueError, TypeError, ValueError):
                projected = tuple(worked_by_name(name, [one]) for one in values)
                yield projected, then, group_referent(operation_domain(now, name, values), values)

    # ---- a digit, a value, a solution

    def _a_digit(self, run: Sequence[Word], at: int, state: State, whose: tuple[Any, ...] | None, many: Any | None) -> Iterator[Way]:
        import sympy as sp

        last = run[0].low == "last"
        size = 1
        if last:
            rest = [one for one in run[1:-1] if one.low != "-"]
            if rest:
                size = read_spoken_integer(rest[0].low) or 0
            if size < 1 or len(rest) > 1:
                return
        place = 0 if last else PLACES[run[-2].lemma]
        if not last and len(run) > 2:
            return

        if self.word(at).low in ("of", "in") and size == 1:
            for (_, one), then, now in self._written_in_a_base(at + 1, state):
                if one.is_Integer and one > 0:
                    digits = digits_of(one, now.form[1])
                    yield sp.Integer(digits[-1 - place] if place < len(digits) else 0), then, replace(now, form=state.form)

        # "The last two digits" are one number, and "the sum of the last two digits" is of each of them.
        begins = at - len(run)
        apart = last and size > 1 and self.word(begins - 1).tag == "DT" and self.word(begins - 2).low == "of" and operation_named(self.word(begins - 3).lemma) is not None

        def digit(value: Any) -> Any:
            by = 10 ** (place + size)
            if apart and value.is_number:
                end = int(OPERATIONS["remainder"](value, sp.Integer(by))) if value > 0 else 0
                return tuple(sp.Integer(one) for one in str(end).zfill(size))
            if value.is_number:
                return sp.Integer((int(OPERATIONS["remainder"](value, sp.Integer(by))) if value > 0 else 0) // 10 ** place)
            return sp.floor(sp.Mod(value, by) / 10 ** place)

        if whose is not None and len(whose) == 1:
            yield digit(whose[0]), at, state
        elif self.word(at).low in ("of", "in"):
            for one, then, now in self.value(at + 1, state):
                if is_value(one):
                    try:
                        yield digit(one), then, now
                    except NoOneValueError:
                        continue

    def _value_of(self, run: Sequence[Word], at: int, state: State) -> Iterator[Way]:
        ends = [which_end(one.low) for one in run[:-1] if which_end(one.low)]
        end = ends[0] if ends else 0
        if self.word(at).low not in ("of", "for") and self.word(at).tag != "MATH" or len(ends) > 1:
            return
        plural = run[-1].tag == "NNS"
        begins = at if self.word(at).tag == "MATH" else at + 1
        bounded = self.word(begins + 1).low in ("less", "greater") and self.said(begins + 2, "than") and [one for one in self.math(begins, state) if getattr(one, "is_Symbol", False)]
        # "The largest value of n less than 100": n is less than 100, and nothing is taken from it.
        for one, then, now in ((each, begins + 1, state) for each in bounded) if bounded else self.value(begins, state):
            if isinstance(one, Things) and one.many in (None, 1):
                one, now = self._as_letter(one, now)
            if not is_value(one):
                continue
            said = [each for each in run[:-1] if not self._says_nothing(each) and not which_end(each.low)]
            if said:
                if not one.is_Symbol:
                    continue
                things: Things | None = now.things.get(one) or Things(one, whole=False)
                for each in said:
                    if things is not None:
                        things = replace(things, whole=True) if kind_named(each.lemma) == "integer" else self._adjective(things, each.low)
                if things is None:
                    continue
                now = replace(now, things={**now.things, one: things})
            if one.is_Symbol or end:
                # "all values of x that satisfy ...", "the least value of n for which ..."
                yield from self._letter_said_of(one, plural or bool(end) and one.is_Symbol, end, then, now)
            if not end and (not plural or one.is_number):
                yield one, then, now
            elif not end and not one.is_Symbol:
                yield ("values", one, 0), then, now  # "all possible values of x² + 1"

    def _letter_said_of(self, one: Any, several: bool, end: int, at: int, state: State) -> Iterator[Way]:
        for cond, then, now in itertools.chain([(None, at, state)], self.said_after(one, at, state)):
            after = now.holding(cond) if cond is not None else now
            yield ("values", one, end if end else 0) if several or end else ("the value", one), then, after
            for more, stop, last in self.said_after(one, then, after) if cond is not None else ():  # "less than 100, for which ..."
                yield ("values", one, end if end else 0) if several or end else ("the value", one), stop, last.holding(more)

    def _solutions_of(self, run: Sequence[Word], at: int, state: State) -> Iterator[Way]:
        import sympy as sp

        modifiers = tuple(word for word in run[:-1] if not which_end(word.low))
        direction = {end for word in run[:-1] if (end := which_end(word.low))}
        if len(direction) > 1:
            return
        integer = any(kind_named(word.lemma) == "integer" for word in modifiers)
        letter_things = self._only_adjectives(tuple(word for word in modifiers if kind_named(word.lemma) != "integer"))
        placeholder = sp.Dummy("solution")
        restrictions = itertools.chain([(Condition(), at, state)],
                                       self.said_after(placeholder, at, state))
        for restriction, before, restricted in restrictions:
            if self.word(before).low not in ("of", "to", "for"):
                continue
            step = before + 1
            conditions = self.satisfied(step, restricted)
            if run[-1].lemma != "solution":
                step += int(self.word(step).tag == "DT")
                while self.word(step).tag in ("NN", "JJ") and names_what_is_written(self.word(step).lemma) or self.word(step).lemma in ("polynomial", "quadratic"):
                    step += 1
                roots = ((Condition((sp.Eq(value, 0, evaluate=False),)), end, now)
                         for value, end, now in self.value(step, restricted)
                         if is_value(value) and value.free_symbols)
                conditions = itertools.chain(conditions, roots)
            for condition, then, now in conditions:
                free = set().union(*(row.free_symbols for row in condition.relations),
                                   *(names for names, _ in condition.tests))
                if len(free) > 1:
                    # "3 is a root of x² − 7x + v": the unknown of a polynomial is x, or the one of x, y and z that stands in it.
                    free = {one for one in free if str(one) in ("x", "y", "z")}
                if len(free) != 1:
                    continue
                letter = free.pop()
                kept = now.things.get(letter) or Things(letter, whole=integer)
                kept = replace(kept, whole=kept.whole or integer)
                if letter_things:
                    kept = letter_things(kept)
                bounds = replace(restriction, relations=tuple(row.xreplace({placeholder: letter})
                                                              for row in restriction.relations),
                                 tests=tuple((frozenset(letter if name == placeholder else name for name in names),
                                              moved_to(test, placeholder, letter)) for names, test in restriction.tests))
                # Keep numeric bounds as a domain and replay the full
                # conditions inside this solution set's own scope.
                if bounds.tests or bounds.whole or bounds.low is not None:
                    scoped = NumberSolutionSet(letter, condition, with_this(kept, bounds), next(iter(direction), 0))
                else:
                    scoped = NumberSolutionSet(letter, condition + bounds, kept, next(iter(direction), 0))
                yield scoped, then, now


    # ---- numbers described


