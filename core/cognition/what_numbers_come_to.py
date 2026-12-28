"""What a question of numbers comes to, once it has been read: the value asked for, worked out exactly and written as the question wants it."""
from __future__ import annotations

import inspect
import logging
import re
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from inspect import signature
from typing import TYPE_CHECKING, Any

from core.cognition.figure_labels import solved_triangles
from core.cognition.words_of_numbers import (
    Condition,
    NumberCollection,
    NumberSolutionSet,
    OrderedNumbers,
    PendingNumberOperation,
    State,
    StatedNumberRelation,
    is_value,
    with_this,
)
from core.reasoning.figures_measured import worked_through
from core.reasoning.forms_of_an_expression import by_the_values_given, divided_as_polynomials, known_by_an_identity, over_every_name
from core.reasoning.numbers_described import (
    OPERATIONS,
    all_of,
    digits_of,
    first_of,
    known_outright,
    least_or_greatest,
    settled,
    settled_in,
)
from core.reasoning.numbers_that_fit import NoOneValueError, Things, replayable_assignments, solutions
from core.reasoning.said_for_every_number import by_the_laws, factorials_undone, member_by_its_formula

if TYPE_CHECKING:
    from core.reasoning.integer_region import IntegerBounds, IntegerRegion
    from core.reasoning.radix_projection import RadixCount

logger = logging.getLogger(__name__)

__all__ = ["answer_of", "every_one", "the_pick", "values_of", "worked_by_name"]


def worked_by_name(name: str, values: Sequence[Any]) -> Any:
    """An operation put to its values. One put to things that are described waits until they are found."""
    if len(values) == 1 and isinstance(values[0], tuple) and all(map(is_value, values[0])):
        values = values[0]
    if any(isinstance(value, NumberCollection) for value in values):
        from core.cognition.number_projections import unary

        if len(values) != 1 or unary(name):
            raise NoOneValueError("a collection is not a scalar operand")
    if len(values) > 1 and any(isinstance(one, PendingNumberOperation) for one in values):
        # A unary operation cannot take extra operands from a nested list.
        signature(OPERATIONS[name]).bind_partial(*values)
    if any(isinstance(one, (Things, tuple, NumberSolutionSet, NumberCollection, PendingNumberOperation)) for one in values):
        return PendingNumberOperation(name, tuple(values))
    if name in ("remainder", "quotient") and len(values) == 2 and values[1].free_symbols and values[0].free_symbols and (parts := divided_as_polynomials(*values)) is not None:
        return parts[name == "remainder"]
    if name in ("geometric mean", "harmonic mean", "remainder", "greatest common divisor",
                "least common multiple", "median", "mode", "range") and any(one.free_symbols for one in values):
        # Order, sign and integrality can depend on which solution holds.
        return PendingNumberOperation(name, tuple(values))
    if len(values) == 1 and name in ("sum", "product", "mean", "median", "mode", "range",
                                     "greatest common divisor", "least common multiple", "difference"):
        if name in ("greatest common divisor", "least common multiple", "difference") and values[0].is_number:
            raise NoOneValueError("one number has none with itself alone")
        return PendingNumberOperation(name, tuple(values))
    return OPERATIONS[name](*values)


def _by_what_holds_for_every(state: State) -> State:
    """The state with each member of a sequence that was told of by a formula put in, and each factorial that is known undone."""
    import sympy as sp

    def symbols(one: Any) -> set[Any]:
        if isinstance(one, PendingNumberOperation):
            return set().union(*map(symbols, one.operands))
        return set().union(*map(symbols, one)) if isinstance(one, tuple) else one.free_symbols if isinstance(one, sp.Basic) else set()

    def put(one: Any) -> Any:
        if isinstance(one, PendingNumberOperation):
            return replace(one, operands=tuple(map(put, one.operands)))
        return tuple(map(put, one)) if isinstance(one, tuple) else one.subs(members) if is_value(one) else one

    members = member_by_its_formula(state.relations, dict.fromkeys(set().union(symbols(state.asked), *map(symbols, state.relations)))) if state.relations else {}
    if members:
        state = replace(state, asked=put(state.asked), relations=tuple(one.subs(members) for one in state.relations))
        letters = {name for one in state.relations if isinstance(one, sp.Eq) and one.lhs.is_Symbol and "_" in str(one.lhs) for name in one.rhs.free_symbols}
        if not symbols(state.asked) & letters:
            state = replace(state, relations=tuple(one for one in state.relations if one not in (True, False) and not one.free_symbols & letters))
    if any(isinstance(one, sp.Eq) and one.has(sp.factorial) for one in state.relations):
        state = replace(state, relations=tuple(map(factorials_undone, state.relations)))
    return state


def _may_be_zero(term: Any, state: State) -> bool:
    """Whether a divisor could be nothing: a number told of as a positive one could not."""
    held = state.things.get(term)
    return held is None or not (held.low is not None and held.low > 0)


def _is_done_to_one(name: str) -> bool:
    """Whether an operation is one done to a single number: a square is, a sum is not."""
    from core.reasoning.numbers_described import OPERATIONS

    takes = inspect.signature(OPERATIONS[name]).parameters.values()
    return len(takes) == 1 and all(one.kind is not inspect.Parameter.VAR_POSITIONAL for one in takes)


def _bind_number_operation(operation: PendingNumberOperation, state: State, *, closed: bool) -> PendingNumberOperation:
    """Resolve each operand according to whether it denotes a scalar or a collection."""
    if not closed and len(operation.operands) == 1:
        projected = _project_integer_region(operation.name, operation.operands[0], state)
        if projected is not None:
            return PendingNumberOperation("sum", (projected,))
    arguments = []
    for value in operation.operands:
        if isinstance(value, PendingNumberOperation):
            inner = _bind_number_operation(value, state, closed=closed)
            if len(inner.operands) > 1 and _is_done_to_one(inner.name):  # "the squares of the first 5 odd numbers" are five numbers
                arguments += [PendingNumberOperation(inner.name, (one,)) for one in inner.operands]
            else:
                arguments.append(inner)
        elif isinstance(value, tuple) and value[:1] == ("the value",):
            if closed:
                raise NoOneValueError("the number has not been settled")
            arguments.append(settled(value[1], state.told()))
        elif is_value(value):
            if closed and not value.is_number:
                raise NoOneValueError("the number has not been settled")
            arguments.append(value if value.is_number else settled(value, state.told()))
        else:
            arguments.extend(values_of(value, state, closed=closed))
    if not arguments:
        if (len(operation.operands) == 1 and isinstance(operation.operands[0], NumberCollection)
                and operation.name in ("sum", "product")):
            import sympy as sp

            return PendingNumberOperation(operation.name, (sp.Integer(operation.name == "product"),))
        raise NoOneValueError("no numbers to work with")
    return PendingNumberOperation(operation.name, tuple(arguments))


def _put_to_every_root(node: Any, state: State) -> Any:
    """``node`` with each sum, mean or product over all the roots of one polynomial put in as what it comes to."""
    from core.reasoning.over_every_root import over_every_root

    if not isinstance(node, PendingNumberOperation):
        return node
    sets: list[NumberSolutionSet] = []

    def of_one_root(part: Any) -> Any | None:
        if isinstance(part, NumberSolutionSet):
            sets.append(part)
            return part.letter
        if is_value(part):
            return part if part.is_number else None
        if not isinstance(part, PendingNumberOperation) or part.name in ("sum", "mean", "product"):
            return None
        inside = [of_one_root(one) for one in part.operands]
        return None if any(one is None for one in inside) else OPERATIONS[part.name](*inside)

    if node.name in ("sum", "mean", "product") and len(node.operands) == 1 and (term := of_one_root(node.operands[0])) is not None and len(sets) == 1:
        found, = sets
        rows = {*state.relations, *found.conditions.relations}
        if (not found.direction and found.domain == Things(found.letter, whole=False) and not found.conditions.tests and not found.conditions.whole
                and found.conditions.low is None and len(rows) == 1 and is_value(term)
                and (value := over_every_root(node.name, term, rows.pop(), found.letter)) is not None):
            return value
    return PendingNumberOperation(node.name, tuple(_put_to_every_root(one, state) for one in node.operands))


def resolve_number_operation(
    operation: PendingNumberOperation, state: State, *, closed: bool = False, source: str = "",
) -> Any:
    if not closed and not isinstance(operation := _put_to_every_root(operation, state), PendingNumberOperation):
        return operation
    if not closed and (state.relations or state.things):
        answer = _shared_operation_value(operation, state, source)
        if answer is not None:
            return answer
        if operation.name == "remainder" and len(operation.operands) == 2:
            import sympy as sp

            from core.reasoning.periodic_projection import common_remainder

            dividend, modulus = operation.operands
            if isinstance(modulus, sp.Integer):
                residue = common_remainder(dividend, int(modulus), state.told())
                if residue is not None:
                    return sp.Integer(residue)
    bound = _bind_number_operation(operation, state, closed=closed)
    return _replay_operation(bound, source)


def _shared_operation_value(operation: PendingNumberOperation, state: State, source: str) -> Any | None:
    """Evaluate the whole tree at each allowed point of one finite real set."""
    import sympy as sp

    from core.reasoning.numbers_that_fit import _holds
    from core.reasoning.real_condition import bounded_polynomial, real_region

    # An explicit collection has its own scope. Only scalar leaves can
    # share a substitution across the entire operation.
    leaves: list[Any] = []

    def collect(node: Any) -> bool:
        if isinstance(node, PendingNumberOperation):
            return all(map(collect, node.operands))
        if not isinstance(node, sp.Expr):
            return False
        leaves.append(node)
        return True

    if not collect(operation):
        return None
    letters = set().union(*(node.free_symbols for node in leaves))
    if not letters:
        return None

    def bind(node: Any, values: dict[Any, Any]) -> Any:
        if isinstance(node, PendingNumberOperation):
            return PendingNumberOperation(node.name, tuple(bind(child, values) for child in node.operands))
        return node.xreplace(values)

    told = state.told()
    if (points := replayable_assignments(told, tuple(letters), targets=leaves)) is not None:
        if not points:
            raise NoOneValueError("no assignment satisfies the listed domains")
        first = None
        for values in points:
            value = sp.simplify(_replay_operation(bind(operation, values), source, require_real=True))
            if value.is_finite is not True or first is not None and sp.simplify(value - first) != 0:
                raise NoOneValueError("operation has no shared finite result")
            first = value
        return first
    if len(letters) != 1 or state.things.keys() - letters or not state.relations:
        return None
    letter, = letters
    domain = state.things.get(letter)
    region = real_region(state.relations, letter)
    if region is sp.S.EmptySet:
        raise NoOneValueError("no real solution")
    if not isinstance(region, sp.FiniteSet):
        return None
    if domain and (domain.listed is not None or domain.goes_into is not None):
        raise NoOneValueError("the letter has an additional collection constraint")
    # Bound growth before substituting into a power or a function.
    try:
        for node in leaves:
            if node.free_symbols:
                bounded_polynomial(node, letter)
    except ValueError:
        return None

    shared = None
    for point in region:
        if domain and domain.every != 1:
            multiple = (point / domain.every).is_integer
            if multiple is None:
                raise NoOneValueError("unknown divisibility at a solution")
            if not multiple:
                continue
        allowed = _holds(told, {letter: point})
        if allowed is None:
            raise NoOneValueError("an unresolved condition on a solution")
        if allowed:
            value = sp.simplify(_replay_operation(bind(operation, {letter: point}), source, require_real=True))
            if shared is not None and sp.simplify(value - shared) != 0:
                raise NoOneValueError("the operation gives different answers")
            shared = value
    if shared is None:
        raise NoOneValueError("no solution satisfies all the conditions")
    return shared


def _replay_operation(bound: PendingNumberOperation, source: str, *, require_real: bool = False) -> Any:
    def replay(node: Any) -> Any:
        if isinstance(node, PendingNumberOperation):
            operands = tuple(map(replay, node.operands))
            if node.name == "factorial":
                from core.reasoning.read_as_mathematics import _bounded_count

                _bounded_count(*operands)
            node = OPERATIONS[node.name](*operands)
        if require_real and (node.is_real is not True or node.is_finite is not True):
            raise NoOneValueError("an intermediate value is undefined over the reals")
        return node

    reference = replay(bound)
    if source:
        from core.cognition.number_program import lower_number_program
        from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck

        if (program := lower_number_program(bound)) is not None:
            try:
                checked = program.execute(source).result
            except (FloorResourceLimit, OutOfFuel, Stuck) as problem:
                raise NoOneValueError("the compiled number program did not finish") from problem
            if checked != reference:
                raise NoOneValueError("the compiled number program disagrees with direct evaluation")
    return reference


def the_pick(picked: tuple[Any, ...], state: State) -> Any:
    _, things, end, size = picked
    if size != 1:
        raise NoOneValueError("more than one")
    return first_of(things, 1, from_the_top=end > 0)[0]


def _bare(said: str) -> str:
    return re.sub(r"[^\w+\-/^=<>]", "", said)


def _integer_region(operand: Any, state: State, *,
                    window: IntegerBounds | None = None) -> tuple[IntegerRegion, tuple[RadixCount, ...]] | None:
    """Extract the exact finite integer region and any filters still to apply."""
    import sympy as sp

    from core.reasoning.integer_region import (
        IntegerRegion,
        RemainderTest,
        integers_in_region,
        restrict_progression,
    )
    from core.reasoning.radix_projection import RadixCount
    from core.reasoning.real_condition import real_region

    scope = state
    if isinstance(operand, NumberCollection):
        operand = operand.members
    if isinstance(operand, NumberSolutionSet):
        if operand.direction:
            return None
        scope = operand.in_state(state)
        domain = operand.domain
    elif isinstance(operand, Things):
        domain = operand
    elif isinstance(operand, tuple) and operand[:1] == ("values",) and operand[2] == 0:
        domain = state.things.get(operand[1])
        if domain is None:
            return None
    else:
        return None
    if (not domain.whole or domain.listed is not None or domain.in_a_row or domain.many is not None
            or domain.goes_into is not None or {*scope.things} - {domain.letter}):
        return None
    letter = domain.letter
    premises = list(scope.relations)
    if domain.low is not None:
        premises.append(sp.Ge(letter, domain.low))
    if domain.high is not None:
        premises.append(sp.Le(letter, domain.high))
    if window is not None:
        if window.first is not None:
            premises.append(sp.Ge(letter, window.first))
        if window.last is not None:
            premises.append(sp.Le(letter, window.last))
    constraints = (*domain.tests, *(test for _, test in scope.tests))
    progression = (0, domain.every)
    counts = []
    for test in constraints:
        if isinstance(test, RadixCount) and test.expression == letter:
            counts.append(test)
            continue
        if isinstance(test, StatedNumberRelation):
            premises.append(test.relation)
            continue
        if not isinstance(test, RemainderTest) or (affine := test.affine_in(letter)) is None:
            return None
        if progression is not None:
            coefficient, offset = affine
            if test.modulus.bit_length() > 256 or progression[1].bit_length() > 256:
                return None
            progression = restrict_progression(*progression, coefficient, test.remainder - offset, test.modulus)
    region = real_region(tuple(dict.fromkeys(premises)), letter)
    if region is None:
        return None
    integers = IntegerRegion(()) if progression is None else integers_in_region(region, residue=progression[0], step=progression[1])
    return (integers, tuple(counts)) if integers is not None else None


def _project_integer_region(name: str, operand: Any, state: State) -> Any | None:
    """Use a range summary only where all restrictions are accounted for."""
    import sympy as sp

    from core.cognition.number_collections import SetExpression, set_totals
    from core.reasoning.integer_region import IntegerBounds, IntegerRegion
    from core.reasoning.radix_projection import projected_totals

    if isinstance(operand, NumberCollection) and isinstance(operand.members, SetExpression):
        if name not in ("sum", "count", "mean"):
            return None

        def resolve(leaf: NumberCollection, window: IntegerBounds | None = None) -> IntegerRegion | None:
            if isinstance(leaf.members, tuple) and all(getattr(m, "is_Integer", False) for m in leaf.members):
                return IntegerRegion(tuple((n, 1, 1) for n in sorted(set(map(int, leaf.members)))))
            if (region := _integer_region(leaf, state, window=window)) is not None and not region[1]:
                return region[0]
            return None

        def envelope(leaf: NumberCollection) -> IntegerBounds:
            if (region := resolve(leaf)) is not None:
                return region.envelope()
            body = leaf.members.domain if isinstance(leaf.members, NumberSolutionSet) else leaf.members
            if not isinstance(body, Things) or not body.whole:
                return IntegerBounds()
            low, high = (sp.Rational(end) if isinstance(end, int | Fraction) else end for end in (body.low, body.high))
            low = int(sp.ceiling(low)) if getattr(low, "is_number", False) and low.is_finite and low.is_real else None
            high = int(sp.floor(high)) if getattr(high, "is_number", False) and high.is_finite and high.is_real else None
            return IntegerBounds(low, high)

        totals = set_totals(operand, resolve, envelope)
        if totals is None:
            return None
        count, total = totals
        if name == "count":
            return sp.Integer(count)
        if name == "sum":
            return sp.Integer(total)
        if count:
            return sp.Rational(total, count)
        raise NoOneValueError("an empty set has no mean")
    if name not in ("sum", "count", "mean", "median", "range") or (spec := _integer_region(operand, state)) is None:
        return None
    integers, counts = spec
    if counts:
        if name not in ("sum", "mean", "count"):
            return None
        filtered = projected_totals(integers, counts)
        if filtered is None:
            return None
        count, total = filtered
    else:
        count, total = integers.count, integers.total
    if name == "count":
        return sp.Integer(count)
    if not count:
        if name == "sum" and isinstance(operand, NumberCollection):
            return sp.S.Zero
        raise NoOneValueError("no values in the region")
    if name == "sum":
        return sp.Integer(total)
    if name == "mean":
        return sp.Rational(total, count)
    if name == "median":
        return sp.Rational(integers.value_at((count - 1) // 2) + integers.value_at(count // 2), 2)
    return sp.Integer(integers.value_at(count - 1) - integers.value_at(0))


def answer_of(state: State, text: str = "") -> str:  # noqa: PLR0911, PLR0912
    """What ``state`` asks for. An answer that only says over what ``text`` asks for is none: "find m + n" where nothing is said of either."""
    import sympy as sp

    assert state.asked is not None
    state = _by_what_holds_for_every(state)
    kind, what = state.asked[0], state.asked[1]
    if kind == "functional parity" or isinstance(what, tuple) and what[:1] == ("functional parity",):
        request = state.asked if kind == "functional parity" else what
        kind, what = "functional parity", request[1]
        choices = request[2]
    if isinstance(what, tuple) and what[:1] == ("how many",):
        kind, what = "how many", what[1]
    told = state.told()
    if state.function_guards:
        known = known_outright(told)
        for call in state.source_function_calls:
            told.with_functions_worked(call.xreplace(known))
    if kind == "how many":
        from core.cognition.number_counts import count_real_inputs

        if (count := count_real_inputs(what, state)) is not None:
            return _written(sp.Integer(count), state)
    if (told.relations or told.tests) and len(told.relations) <= 24:
        from core.reasoning.numbers_that_fit import _holds

        if _holds(told, known_outright(told)) is False:
            raise NoOneValueError("the stated premises contradict each other")
    if state.required_nonzero:
        from core.cognition.polynomial_domain import defined_on_every_solution

        variables = set().union(*(term.free_symbols for term in state.required_nonzero))
        points = replayable_assignments(told, tuple(variables), targets=state.required_nonzero)
        if points is not None:
            if not points or any(term.subs(point).is_zero is not False for point in points for term in state.required_nonzero):
                raise NoOneValueError("a cancelled divisor is undefined on the stated set")
        elif (open_ones := tuple(term for term in state.required_nonzero if _may_be_zero(term, state))) and not defined_on_every_solution(open_ones, state.relations):
            raise NoOneValueError("a simplified divisor may have been zero")
    if kind == "functional parity":
        from core.reasoning.function_parity import parity_of

        result = parity_of(what, state.function_parities, told)
        if result not in choices:
            raise NoOneValueError("the reflection law is not determined")
        if state.form and state.form[0] == "classification wording":
            if result not in state.form[1]:
                raise NoOneValueError("the proved classification is not among the permitted choices")
            return state.form[1][result]
        return result
    if len(state.units) > 1:
        raise NoOneValueError("more units than one")
    if kind == "value" and state.form and state.form[0] == "interval":
        if isinstance(what, NumberSolutionSet) and not what.direction:
            state = replace(what.in_state(state), every_root=False)
            kind, what = "solve", (what.letter,)
        elif isinstance(what, Things) and what.letter not in state.things and not what.whole and what.listed is None:
            state = replace(state, things={**state.things, what.letter: what})
            kind, what = "solve", (what.letter,)
        elif isinstance(what, tuple) and what[:1] == ("values",) and getattr(what[1], "is_Symbol", False) and not what[2]:
            kind, what = "solve", (what[1],)
        elif getattr(what, "is_Symbol", False):
            kind, what = "solve", (what,)
        state = as_relations_alone(state) if kind == "solve" else state
    if kind == "value" and is_value(what):
        for said, names in state.spoken:
            if said == "root" and (came := over_every_name(what, names, state.relations)) is not None:
                return _written(came, state)
        applied = getattr(what, "atoms", lambda *_: ())(sp.core.function.AppliedUndef)
        if applied and not any(str(one.func).removesuffix("^-1") in state.functions for one in applied) and (came := by_the_values_given(what, state.relations)) is not None:
            return _written(sp.simplify(came), state)
        if applied and not state.functions and state.relations and (came := by_the_laws(what, state.relations)) is not None:
            return _written(came, state)
        if len(applied) == 1 and not (one := next(iter(applied))).free_symbols and len(one.args) == 1 and str(one.func) not in state.functions:
            if (came := known_by_an_identity(state.relations, one.func, one.args[0])) is not None:
                return _written(sp.simplify(what.subs(one, came)), state)
    if state.figures and kind == "value" and (came := _of_a_figure(what, state)) is not None:
        return _written(came, state)
    if kind in ("simplify", "expand", "factor"):
        what = told.with_functions_worked(what)
        if told.relations:
            what = settled(what, told)
        if kind == "expand":
            return _written(sp.expand(what), state)
        if kind == "factor":
            return _written(sp.factor_list(what)[0] and sp.factor(what), state)
        return _written(_simplest(what), state)
    if kind == "in terms of":
        came = _simplest(settled_in(what, told, state.asked[2]))
        return _written(came, state)
    if kind == "solve":
        return _solved(what, state)
    if kind == "how many":
        if isinstance(what, OrderedNumbers):
            points = replayable_assignments(told, what.coordinates)
            if points is None:
                raise NoOneValueError("no proof that the joint domain is exhausted")
            projections = {tuple(point[letter] for letter in what.coordinates) for point in points}
            return _written(sp.Integer(len(projections)), state)
        if (count := _project_integer_region("count", what, state)) is not None:
            return _written(count, state)
        if isinstance(what, NumberCollection):
            return _written(sp.Integer(len(values_of(what, state))), state)
        return _written(sp.Integer(len(every_one(what, state))), state)
    if kind == "value" and isinstance(what, NumberCollection):
        return _written(tuple(values_of(what, state)), state)
    if isinstance(what, tuple) and what[:1] in (("domain",), ("range",)):
        return _region(_reach(what[0], what[1]))
    if isinstance(what, tuple) and what[:1] == ("the value",):
        what = what[1]
    if isinstance(what, NumberSolutionSet):
        return answer_of(replace(what.in_state(state), asked=(kind, ("values", what.letter, what.direction))), text)
    if isinstance(what, tuple) and what[:1] == ("values",):
        if not what[2] and what[1].is_Symbol and what[1] not in told.things and any(isinstance(one, (sp.Lt, sp.Le, sp.Gt, sp.Ge)) for one in told.relations) \
                and not any(isinstance(one, sp.Eq) for one in told.relations):
            return _solved((what[1],), state)
        if what[2] and what[1].is_Symbol and (things := told.things.get(what[1])) is not None and things.whole and not {*told.things} - {what[1]}:
            for one in told.relations:
                things = with_this(things, Condition((one,)))
            things = things.also(*(test for _, test in told.tests))
            return _written(first_of(things, 1, from_the_top=what[2] > 0, known=known_outright(told))[0], state)
        if what[2] and (not what[1].is_Symbol or not any(isinstance(one, sp.Eq) for one in told.relations)):
            try:
                return _written(least_or_greatest(what[1], told, greatest=what[2] > 0), state)
            except NoOneValueError:
                logger.debug("not one letter over the real numbers")
        found = every_one(what, state)
        if what[2]:
            return _written(max(found) if what[2] > 0 else min(found), state)
        if not found:
            raise NoOneValueError("none")
        return ", ".join(_written(one, state) for one in sorted(found, key=lambda one: (float(sp.re(one)), float(sp.im(one)))))
    if isinstance(what, tuple) and what[:1] == ("pick",):
        _, things, end, size = what
        found = first_of(things, size, from_the_top=end > 0, known=known_outright(told))
        return ", ".join(_written(one, state) for one in found)
    if isinstance(what, PendingNumberOperation):
        return _written(resolve_number_operation(what, state, source=text), state)
    if isinstance(what, OrderedNumbers):
        points = tuple(settled(coordinate, told) for coordinate in what.coordinates)
        if any(point.free_symbols for point in points):
            raise NoOneValueError("a coordinate is not settled")
        return "(" + ", ".join(_written(point, state) for point in points) + ")"
    if isinstance(what, Things):
        found = every_one(what, state)
        if not found:
            raise NoOneValueError("none")
        return ", ".join(_written(one, state) for one in found)
    if isinstance(what, tuple):
        came = tuple(settled(one, told) for one in what)
        return ", ".join(_written(one, state) for one in came)
    if (kind == "value" and isinstance(what, sp.Expr) and what.free_symbols and told.relations
            and not what.free_symbols <= known_outright(told).keys()):
        from core.cognition.polynomial_domain import proved_value_of_expression

        premises = tuple(told.with_functions_worked(row) for row in told.relations)
        scope = told if told.things or told.tests else None
        if (proved := proved_value_of_expression(told.with_functions_worked(what), premises, scope=scope)) is not None:
            return _written(proved, state)
    if getattr(what, "free_symbols", None) and not told.relations and not told.tests and not {*told.things} & what.free_symbols:
        # Nothing is said of its letters, so what it comes to is said with them.
        came = _written(_simplest(told.with_functions_worked(what)), state)
        if _bare(came) in _bare(text):
            raise NoOneValueError("that is the question over again")
        return came
    return _written(settled(what, told), state)


def values_of(inner: Any, state: State, *, closed: bool = False) -> list[Any]:
    """The numbers an operation is put to."""
    import sympy as sp

    if isinstance(inner, NumberCollection):
        from core.cognition.number_collections import SetExpression

        if isinstance(inner.members, SetExpression):
            return inner.members.members(state, closed=closed)
        if isinstance(inner.members, tuple):
            if closed and not all(value.is_number for value in inner.members):
                raise NoOneValueError("the collection is still open")
            values = [value if value.is_number else settled(value, state.told()) for value in inner.members]
        else:
            values = values_of(inner.members, state, closed=closed)
        return list(dict.fromkeys(values)) if inner.distinct else values
    if isinstance(inner, Things):
        if not closed and (inner.listed is None and (inner.low is None or inner.high is None)):
            return every_one(inner, state)
        return all_of(inner)
    if isinstance(inner, tuple) and inner[:1] == ("pick",):
        _, things, end, size = inner
        return first_of(things, size, from_the_top=end > 0)
    if closed:
        raise NoOneValueError("still open")
    if isinstance(inner, NumberSolutionSet):
        return values_of(("values", inner.letter, inner.direction), inner.in_state(state))
    if isinstance(inner, tuple) and inner[:1] == ("values",):
        _, value, direction = inner
        if not direction:
            return every_one(inner, state)
        try:
            return [least_or_greatest(value, state.told(), greatest=direction > 0)]
        except NoOneValueError:
            values = every_one(inner, state)
            if not values:
                raise NoOneValueError("no value to select") from None
            return [(max if direction > 0 else min)(values)]
    if getattr(inner, "is_Symbol", False):
        # "The sum of the possible values of x" is of all there are, be it one.
        return every_one(("values", inner, 0), state)
    if isinstance(inner, tuple) and inner[:1] == ("digits",):
        value = settled(inner[1], state.told())
        if not value.is_Integer:
            raise NoOneValueError("digits require an integer")
        return list(map(sp.Integer, inner[2].select(digits_of(value))))
    if is_value(inner):
        # "The sum of 2 + 5" is written out as a sum already.
        return [settled(inner, state.told())]
    raise NoOneValueError("nothing it can be put to")


def every_one(what: Any, state: State) -> list[Any]:
    """Every value a letter can have, or each of the things described."""
    import sympy as sp

    told = state.told()
    if isinstance(what, NumberSolutionSet) or isinstance(what, tuple) and what[:1] == ("digits",):
        return values_of(what, state)
    if isinstance(what, Things):
        if what.listed is not None or what.whole and what.low is not None and what.high is not None:
            return all_of(what, known_outright(told))
        told.relations += [one for one in what.said if one not in told.relations]
        told.things[what.letter] = what
        what = ("values", what.letter, 0)
    letter = what[1]
    if not letter.is_Symbol:
        try:
            came = solutions(told, sorted(letter.free_symbols, key=str))
        except NoOneValueError:
            return [settled(letter, told)]  # what is stated can settle a − c with neither a nor c settled
        return sorted({sp.simplify(letter.subs(one)) for one in came}, key=sp.default_sort_key)
    things = told.things.get(letter)
    if things is not None and things.whole and things.listed is None and not told.tests:
        bounded = things
        for one in told.relations:
            if one.free_symbols == {letter}:
                bounded = with_this(bounded, Condition((one,)))
        if bounded.low is not None and bounded.high is not None and all(one.free_symbols == {letter} for one in told.relations):
            return all_of(bounded)
    kept: list[Any] = []
    for one in solutions(told, [letter]):
        value = sp.simplify(one[letter])
        if not any(sp.simplify(value - other) == 0 for other in kept):
            kept.append(value)
    return kept


def _opened(root: Any) -> Any:
    """The square root of a + b, where b squared is rational, as two roots: "the root of 6 + 4 root 2" is 2 + root 2. As it was where a
    squared less b squared is no square."""
    import sympy as sp

    whole, rest = root.base.as_coeff_Add()
    apart = sp.sqrt(whole ** 2 - sp.expand(rest ** 2))
    if not (whole.is_Rational and whole > 0 and sp.expand(rest ** 2).is_Rational and apart.is_Rational):
        return root
    return sp.sqrt((whole + apart) / 2) + sp.sign(rest) * sp.sqrt((whole - apart) / 2)


def _without_its_angles(value: Any) -> Any:
    """A number with sines and tangents left in it, by the least polynomial it is a root of: exact, where that is of degree 1 or 2."""
    import sympy as sp
    from sympy.functions.elementary.trigonometric import TrigonometricFunction
    from sympy.polys.polyerrors import PolynomialError

    if not getattr(value, "is_real", False) or not value.has(TrigonometricFunction):
        return value
    try:
        least = sp.minimal_polynomial(value.rewrite((sp.sec, sp.csc), sp.cos).rewrite(sp.cot, sp.tan), sp.Dummy("x"), polys=True)
    except (sp.polys.polyerrors.NotAlgebraic, PolynomialError, NotImplementedError, ZeroDivisionError):
        return value
    # A polynomial that no smaller one divides has no root twice, so the nearest of its roots is the number.
    return min(sp.roots(least), key=lambda root: abs(sp.N(root - value, 40))) if least.degree() <= 2 else value


def _simplest(what: Any) -> Any:
    import sympy as sp

    if not what.free_symbols:
        what = what.replace(lambda one: one.is_Pow and one.exp == sp.Rational(1, 2) and one.base.is_Add, _opened)
    ways = [sp.simplify(what), sp.radsimp(sp.simplify(what)), sp.expand(what), sp.factor(what) if what.free_symbols else sp.simplify(what)]
    if not what.free_symbols:
        return _without_its_angles(ways[1])
    return min(ways, key=lambda one: (one.count_ops(), len(str(one))))


def as_relations_alone(state: State, *, any_number: bool = False) -> State:
    """What is said of letters that may be any real or complex number, as relations: that a letter is such a number needs no test."""
    import sympy as sp

    from core.cognition.words_of_numbers import TESTS, NumberProperty, StatedNumberRelation

    relations = list(state.relations)
    for things in state.things.values():
        rows = [one.relation for one in things.tests if isinstance(one, StatedNumberRelation)]
        others = [one for one in things.tests if not isinstance(one, StatedNumberRelation) and not (isinstance(one, NumberProperty) and one.test is TESTS["real"])]
        if others or things.whole or things.listed is not None or things.every != 1 or things.goes_into is not None:
            return state
        ends = [] if any_number else [tie(things.letter, end) for tie, end in ((sp.Ge, things.low), (sp.Le, things.high)) if end is not None]
        relations += [one for one in (*things.said, *rows, *ends) if one not in relations]
    return replace(state, relations=tuple(relations), things={})


def _solved(letters: Sequence[Any], state: State) -> str:
    import sympy as sp

    told = state.told()
    compound = any(isinstance(row, (sp.And, sp.Or, sp.Not)) for row in told.relations)
    if compound and len(letters) == 1 and not (told.tests or told.things):
        from core.reasoning.real_condition import real_region

        region = real_region(tuple(told.with_functions_worked(row) for row in told.relations), letters[0])
        if region is None:
            raise NoOneValueError("unresolved alternatives")
        if not isinstance(region, sp.FiniteSet):
            return _region(region)
    # Intersecting intervals cannot enforce the remaining tests of an alternative.
    if len(letters) == 1 and not (told.tests or told.things) and any(isinstance(one, (sp.Lt, sp.Le, sp.Gt, sp.Ge)) for one in told.relations):
        letter = letters[0]
        if any(one.free_symbols != {letter} for one in told.relations):
            raise NoOneValueError("more letters than one")
        region = sp.S.Reals
        for one in told.relations:
            region = region.intersect(sp.solveset(one, letter, sp.S.Reals))
        return _region(region)
    came = solutions(told, letters)
    if not came:
        raise NoOneValueError("no solution")
    if len(letters) == 1:
        found = sorted({sp.simplify(one[letters[0]]) for one in came}, key=lambda one: (float(sp.re(one)), float(sp.im(one))))
        return ", ".join(_written(one, state) for one in found)
    return ", ".join("(" + ",".join(_written(one[letter], state) for letter in letters) + ")" for one in came)


def _of_a_figure(what: Any, state: State) -> Any | None:
    """What a measure comes to, where one equation after another settles it. An angle is said in degrees."""
    import sympy as sp

    if isinstance(what, tuple) and what[:1] == ("the value",):
        what = what[1]
    if not is_value(what) or not what.free_symbols:
        return None
    extra = solved_triangles(state)
    if any("corner" in str(one) for one in what.free_symbols):
        came = sp.simplify(what.subs({row.lhs: row.rhs for row in extra}))
        if came.free_symbols:
            raise NoOneValueError("the triangle is not settled")
        return sp.simplify(came * 180 / sp.pi) if what.is_Symbol else came
    came = worked_through((*state.relations, *extra), what)
    if came.free_symbols:
        came = settled(what, state.told())
    return sp.simplify(came * 180 / sp.pi) if all("angle" in str(one) for one in what.free_symbols) else came


def _reach(name: str, expression: Any) -> Any:
    """What a function of one letter may be given, or what can come out of it, over the real numbers."""
    import sympy as sp
    from sympy.calculus.util import continuous_domain, function_range

    letter, = expression.free_symbols
    if isinstance(expression, sp.Piecewise):
        from core.reasoning.piecewise_image import piecewise_image

        checked = piecewise_image(expression, letter, include_image=name == "range")
        if checked is None:
            raise NoOneValueError("the case regions could not be checked")
        return checked.domain if name == "domain" else checked.image
    may = continuous_domain(expression, letter, sp.S.Reals)
    # A factor that was cancelled still may not be nought: where any part of it has no value, neither has the whole.
    for one in sp.preorder_traversal(expression):
        if one.free_symbols and (one.is_Pow or one.is_Function):
            may = may.intersect(continuous_domain(one, letter, sp.S.Reals))
    return may if name == "domain" else function_range(expression, letter, may)


def _region(region: Any) -> str:
    import sympy as sp

    parts = region.args if isinstance(region, sp.Union) else (region,)
    out = []
    for one in parts:
        if isinstance(one, sp.FiniteSet):
            out.append(r"\{" + ",".join(sp.latex(each) for each in one) + r"\}")
            continue
        if not isinstance(one, sp.Interval):
            raise NoOneValueError("a region that is not written")
        out.append(("(" if one.left_open else "[") + sp.latex(one.start) + "," + sp.latex(one.end) + (")" if one.right_open else "]"))
    return r" \cup ".join(out)


def _decimal_digits(scaled: int, places: int) -> str:
    """Write an integer coefficient of a power of ten with all its places."""
    if not 0 <= places <= 4000 or abs(scaled) >= 10**4000:
        raise NoOneValueError("too many digits to write")
    if not places:
        return str(scaled)
    digits = str(abs(scaled)).zfill(places + 1)
    return ("-" if scaled < 0 else "") + digits[:-places] + "." + digits[-places:]


def _terminating_decimal(value: Any) -> str:
    if not value.is_Rational:
        raise NoOneValueError("a decimal that does not end")
    denominator = int(value.q)
    twos = (denominator & -denominator).bit_length() - 1
    remainder = denominator >> twos
    fives = 0
    while remainder % 5 == 0:
        remainder //= 5
        fives += 1
    if remainder != 1:
        raise NoOneValueError("a decimal that does not end")
    places = max(twos, fives)
    if places > 4000:
        raise NoOneValueError("too many digits to write")
    scaled = int(value.p) * 2 ** (places - twos) * 5 ** (places - fives)
    return _decimal_digits(scaled, places)


def _roots_as_roots(value: Any) -> str:
    """``value`` in TeX, with the cube root of 9 written as that and not as 3 to the two thirds."""
    from sympy.printing.latex import LatexPrinter

    class Written(LatexPrinter):  # type: ignore[misc]
        def _print_Pow(self, expr: Any) -> str:
            base, raised = expr.base, expr.exp
            if base.is_Integer and base > 0 and raised.is_Rational and raised.q > 2 and 1 < raised.p < raised.q:
                return rf"\sqrt[{raised.q}]{{{base ** raised.p}}}"
            return super()._print_Pow(expr)

    return Written({"mul_symbol": None, "fold_short_frac": False}).doprint(value)


def _written(value: Any, state: State) -> str:
    import sympy as sp

    how, by = state.form or ("plain", None)
    if how == "base" and by == 10 and value.is_Integer:
        return str(value)
    if how == "base":
        if not value.is_Integer:
            raise NoOneValueError("not a whole number")
        return ("-" if value < 0 else "") + "".join("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[one] for one in digits_of(value, by)) + f"_{by}"
    if how == "decimal":
        return _terminating_decimal(value)
    if how == "rounded":
        if not value.is_real or not value.is_number:
            raise NoOneValueError("only a real number is rounded")
        whole = sp.floor(abs(value) * sp.Integer(10) ** by + sp.Rational(1, 2))
        if not whole.is_Integer or sp.sign(value) not in (-1, 0, 1):
            raise NoOneValueError("the rounded value was not established")
        scaled = int(sp.sign(value) * whole)
        return _decimal_digits(scaled * 10 ** max(0, -by), max(0, by))
    if how == "rational denominator":
        value = sp.radsimp(value) if value.free_symbols else _with_a_rational_denominator(value)
    if how == "within":
        low, high = state.form[1]
        if not getattr(value, "is_Integer", False) or not low <= value <= high:
            raise NoOneValueError("not among the numbers the answer is to be from")
    if how == "percent":
        value = value * 100
    if how == "mixed" and value.is_Rational and abs(value) > 1 and value.q > 1:
        whole, rest = divmod(abs(value.p), value.q)
        return f"{'-' if value < 0 else ''}{whole}\\frac{{{rest}}}{{{value.q}}}"
    if getattr(value, "is_Matrix", False):
        return r"\begin{pmatrix} " + r" \\ ".join(" & ".join(_written(value[row, column], state) for column in range(value.cols)) for row in range(value.rows)) + r" \end{pmatrix}"
    if value.has(sp.Pow) and any(one.is_Pow and one.exp.is_Integer and abs(one.exp) > 4000 for one in sp.preorder_traversal(value)):
        raise NoOneValueError("too long to write")
    if value.atoms(sp.core.function.AppliedUndef):
        raise NoOneValueError("a function that is not known")
    if value.has(sp.Sum, sp.Product, sp.Integral, sp.Limit, sp.nan, sp.zoo):
        raise NoOneValueError("a sum that was not worked out")
    if value.is_Add and value.is_number and value.has(sp.Pow):
        value = sp.together(value)  # one number with a root in it is one fraction
    said = _roots_as_roots(value)
    return re.sub(r"\bn__\d+\b", "n", said) if "n__" not in str(value) else _no_letter()


def _with_a_rational_denominator(value: Any) -> Any:
    """``value`` over a whole number: its reciprocal's minimal polynomial says what to multiply by, whatever roots stand below."""
    import sympy as sp

    above, below = sp.fraction(sp.together(value))
    if below.is_Rational:
        return value
    x = sp.Symbol("x")
    found = sp.Poly(sp.minimal_polynomial(below, x), x)
    last = found.TC()
    # p(below) = 0 gives below * q(below) = -last.
    other = sum(coefficient * below ** (degree - 1) for (degree,), coefficient in found.terms() if degree)
    return sp.radsimp(sp.expand(above * sp.expand(other))) / -last


def _no_letter() -> str:
    raise NoOneValueError("a letter the question does not use")
