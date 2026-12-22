"""Her ways of thinking, each one she can turn to in the middle of anything (core/cognition/invoking_herself.py).

She could turn to her skills, and to what the task she was in offered. On 29 November 2026 no way of thinking was
registered at all, so nothing she was doing could turn to her exact reasoning, or to the reasoning that answers her
hard questions, unless a skill happened to use it. Bryan: "any intellectual thinking and pursuits should also be able
to invoke anything".

Each way reports when it can read the problem. The whole mind weighs the available ways.

- Exact ones. An engine works the problem out, in a process of its own (core/cognition/worked_apart.py), and says what
  it was asked, so a problem put to it wrongly can be seen to be. What theory settles is not counted case by case,
  except to check that the two agree (core/reasoning/counting.py, core/reasoning/pile_games.py). Engines take structured
  problems supplied by the caller. Mathematics and grids can also read inputs in their own notation. All numeric
  bounds, premises, variables, and operations come from those inputs.
The explicit consultation APIs return ``Advised``. They are kept outside
the registry of executable reasoning methods.

Left out:

- simulating her own actions (core/simulation/internal_simulator.py): it gives every choice the same cost and risk
  unless told otherwise, and reads her values by matching words, so what it says would look like foresight;
- the audit of inferences (core/reasoning/inference_audit.py), the reading of sentences into logic beside it, and the
  reading of games (core/reasoning/game_planner.py): they find a problem by its wording. The first read none of five
  plain arguments of several sentences.

A way that reads a problem from words says so here (``ways_that_read_words``). What it can read, she knows she can settle, in the
middle of a task or in conversation, and nothing keeps a list of its own beside this one. Statements about people or things are
read through her grammar (core/cognition/what_follows_from_it.py). Most prose is still read by none of them.

Running code and designing physical things are skills she has, and are turned to as those.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from core.cognition.distinct_placements import DistinctPlacementInput
from core.cognition.finite_game_history import FiniteHistoryGame
from core.cognition.finite_nonloss import FiniteNonLoss
from core.cognition.finite_outcome_laws import (
    FiniteImpossibility,
    FiniteOutcomeBounds,
    FiniteOutcomeLaw,
    FiniteOutcomeTransfer,
    FiniteStrategyRepair,
)
from core.cognition.finite_product_game import (
    FiniteProductBarrier,
    FiniteProductComparison,
    FiniteProductGame,
)
from core.cognition.finite_progress import FiniteProgress
from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteCompositionCheck,
    FiniteConsequenceQuery,
    FiniteConsequenceTransfer,
    FiniteObservationWorld,
    FiniteOutcomeRefinement,
    FiniteOutcomeSource,
)
from core.cognition.finite_subgoal import FiniteSubgoal
from core.cognition.finite_time import FiniteTime
from core.cognition.finite_trace_acquisition import FiniteTraceAcquisitionSpec
from core.cognition.finite_trace_model import FiniteTraceSpec
from core.cognition.grounded_finite_trace import GroundedFiniteTrace
from core.cognition.observed_task_learning import ObservedTaskEvaluation
from core.cognition.floor_problem import FloorProblemRequest
from core.cognition.floor_procedure import FLOOR_PROBLEM, FLOOR_WAY, ObservedFloorProblem
from core.cognition.integer_list_function import IntegerListFunction
from core.cognition.invoking_herself import Concern, a_way_she_can
from core.cognition.lattice_paths import LatticePathSpec
from core.cognition.lattice_tiles import LatticeTilesSpec
from core.cognition.numeric_scale import NumericScale, read_numeric_scale_request
from core.cognition.observed_dynamics import MotionInvestigation
from core.cognition.plot_integer_function import IntegerFunctionPlot
from core.cognition.ranked_threshold_game import RankedThresholdGame
from core.cognition.settled_from_the_words import (
    BY_DEFINITION,
    CHANGED_HANDS,
    FILLING_IN,
    PUT_TOGETHER,
    RULE_OF_EXAMPLES,
    SEATED,
    Reader,
    ReadsWords,
)
from core.cognition.scale_diagram import ScaleDiagram, read_written_scale_comparison
from core.cognition.stochastic_choice_acquisition import StochasticChoiceWorld
from core.cognition.strict_comparisons import StrictComparisonProblem
from core.cognition.symbolic_strategy import SymbolicStrategyInput, SymbolicStrategyTransfer
from core.cognition.thermal_equilibration import ThermalEquilibration, read_thermal_request
from core.cognition.worked_apart import DeferredWork, Worked, worked_apart
from core.reasoning.what_changes_hands import is_a_change
from core.reasoning.what_is_said import is_a_statement

__all__ = ["Advised", "Form", "the_calculation_asked"]

class Form(BaseModel):
    """What an exact engine takes."""

    model_config = ConfigDict(extra="forbid", strict=True)


class _Mathematics(Form):
    do: Literal["value", "solve", "simplify", "differentiate", "integrate", "sum"]
    expression: str = Field(description="The expression, or for solve the equation, every product written with *: 2*x**2 - 3 = 0")
    unknown: str = Field("x", description="The unknown to solve for, or to differentiate, integrate or add up by.")
    first: int = Field(0, description="For sum, the whole number the unknown starts at.")
    last: str = Field("", description="For sum, where the unknown ends: a whole number, or a name such as n.")


class _Follows(Form):
    premises: list[str]
    goal: str


class _Inequalities(_Follows):
    premises: list[str] = Field(description="What is given, each a linear equation or inequality: 2*x + y <= 10")
    goal: str = Field(description="The linear inequality that may follow.")


class _Letter(Form):
    letter: str
    says: str = Field(description="What it stands for, as a statement that is true or false.")


class _Logic(_Follows):
    letters: list[_Letter] = Field(description="Each statement, with a letter of its own. One that denies another is ~ and its letter.")
    premises: list[str] = Field(description="What is given, each a formula of the letters with ~ & | ->: p -> q")
    goal: str = Field(description="The formula that may follow, in the same letters.")


class _Together(Form):
    letters: list[_Letter] = Field(description="Each statement, with a letter of its own. One that denies another is ~ and its letter.")
    claims: list[str] = Field(description="Each claim, a formula of the letters with ~ & | ->: p -> q")


class _Unknown(Form):
    name: str = Field(description="A name of letters, as the rules write it.")
    says: str = Field(description="What its number stands for: the seat Ana is in, counted from the left")
    values: list[int] = Field(description="Every whole number it could be.")


class _Arrangement(Form):
    unknowns: list[_Unknown]
    rules: list[str] = Field(description="Each rule, written of the names with + - * == != < <= > >= and or not abs: abs(ana - ben) == 1")
    all_different: list[list[str]] = Field(default_factory=list, description="Each group of names no two of which are the same number.")


class _AskedOfOne(Form):
    name: str = Field("", description="Who or what this part is about, where a question is about several.")
    statement: list[Any] | None = Field(None, description="The statement that may have to hold.")
    who: str = Field("", description="Whoever's place is asked, where that is what is asked.")

    @model_validator(mode="after")
    def one_thing_asked(self) -> _AskedOfOne:
        if bool(self.who) == (self.statement is not None) or self.statement is not None and not is_a_statement(self.statement):
            raise ValueError("a part of a question asks whether one statement holds, or where one of them stands")
        return self


class _AskedOfThem(Form):
    words: str
    parts: list[_AskedOfOne] = Field(min_length=1)


class _Statements(Form):
    places: int = Field(0, ge=0, le=64, description="How many places there are in the order they stand in, 0 where there is none.")
    ring: bool = Field(False, description="Whether the last place is beside the first.")
    apart: list[list[str]] = Field(default_factory=list, description="Each list of descriptions no two of which are of one of them.")
    claims: list[list[Any]] = Field(min_length=1, description="What is said, each a statement as core/reasoning/what_is_said.py has it.")
    asked: list[_AskedOfThem] = Field(min_length=1)
    all_read: bool = Field(True, description="Whether every statement there was is among them.")

    @model_validator(mode="after")
    def each_is_a_statement(self) -> _Statements:
        if not all(map(is_a_statement, self.claims)):
            raise ValueError("what is said is given as statements")
        return self


class _Case(Form):
    when: str = Field("", description="The condition, as mathematics, or empty for what holds otherwise.")
    then: str


class _Definition(Form):
    written: str = Field(description="What is defined, with its own letters: a # b, f(x, y), or a name such as A.")
    cases: list[_Case] = Field(min_length=1, description="What it comes to, the last under no condition.")


class _Definitions(Form):
    definitions: list[_Definition] = Field(min_length=1)
    examples: list[list[str]] = Field(default_factory=list, description="Pairs of lines given as equal, which have to come out so.")
    asked: list[str] = Field(min_length=1, description="Each line whose value is wanted.")


class _Holds(Form):
    who: str
    what: list[str] = Field(description="Each thing this one holds before anything changes.")


class _WhoOrWhat(Form):
    who: str = Field("", description="Whose things are asked for, or empty where it is asked who has the thing.")
    what: str = Field("", description="The thing asked after, or empty where it is asked what one holds.")
    when: Literal["start", "end"] = "end"


class _ChangesOfHands(Form):
    held: list[_Holds] = Field(min_length=1)
    changes: list[list[Any]] = Field(min_length=1, description="In order, each a change as core/reasoning/what_changes_hands.py has it.")
    asked: list[_WhoOrWhat] = Field(min_length=1)

    @model_validator(mode="after")
    def each_is_a_change(self) -> _ChangesOfHands:
        if not all(map(is_a_change, self.changes)) or not all(one.who or one.what for one in self.asked):
            raise ValueError("what happened is given as changes, and a question names somebody or something")
        return self


class _Piece(Form):
    name: str
    size: int
    at_most: int | None = Field(None, description="How many of it there are, where it can run out.")


class _Total(Form):
    total: int
    pieces: list[_Piece] = Field(description="Each kind of piece a total can be made from.")
    in_order: bool = Field(False, description="Whether the same pieces in another order are another way.")
    remainder_by: int = Field(0, description="Where only the count's remainder is wanted, what it is divided by: 1000 for its last three digits.")


class _Sequence(Form):
    first_terms: list[int] = Field(description="As many of its first terms as each later one is worked out from.")
    times_those_before: list[int] = Field(description="How many times each of the terms before it a term is, the nearest first: [1, 1] where it is the sum of the last two.")
    plus: int = Field(0, description="What is added to that every time.")
    numbered_from: int = Field(1, description="The number its first term has.")
    wanted: int = Field(description="The number of the term wanted.")
    remainder_by: int = Field(0, description="Where only the term's remainder is wanted, what it is divided by: 1000 for its last three digits.")


class _HowMany(Form):
    name: str = Field("n", description="What the rule calls the number.")
    rule: str = Field(description="The rule, written with the name and + - * % ** == != < <= > >= and or not: n % 3 == 0 and n % 5 != 0")
    first: int
    last: int


class _Input(Form):
    name: str = Field(description="A name of letters, as the expression writes it.")
    value: float
    plus_or_minus: float = Field(description="Its standard uncertainty.")


class _HowSure(Form):
    expression: str = Field(description="How the result is worked out from the inputs: mass * speed**2 / 2")
    inputs: list[_Input]


class _Quantity(Form):
    value: int | float
    unit: str = Field(description="The unit it is in: km/h")
    to: str = Field(description="The unit it is wanted in: m/s")


class _Grid(Form):
    rows: list[list[int]] = Field(min_length=4, max_length=9)


class _GameVariable(Form):
    name: str
    starts: int
    least: int
    most: int


class _GameChange(Form):
    number: str
    by: int


class _GameMove(Form):
    name: str
    changes: list[_GameChange]
    fewest: int
    most: int


class _Game(Form):
    numbers: list[_GameVariable]
    moves: list[_GameMove]
    stuck_loses: bool


class _BoundedInput(Form):
    lower: int | str
    upper: int | str
    unit: str


class _QuantityGuarantee(Form):
    relation: Literal["<", "<=", "=", "!=", ">=", ">"]
    value: int | str
    unit: str


class _QuantityBounds(Form):
    expression: str
    inputs: dict[str, _BoundedInput] = Field(min_length=1, max_length=64)
    to: str
    guarantee: _QuantityGuarantee | None = None


class _PythonSyntax(Form):
    source: str = Field(min_length=1)


class _ObservedExample(Form):
    inputs: list[int | list[int]] = Field(min_length=1, max_length=8)
    output: int | list[int]


class _ObservationChoice(Form):
    support: list[_ObservedExample] = Field(max_length=23)
    probes: list[list[int | list[int]]] = Field(min_length=1, max_length=24)
    depth: int = Field(default=2, ge=1, le=3)
    observations_left: int = Field(default=1, ge=1, le=24)
    probe_costs: list[int] | None = Field(default=None, min_length=1, max_length=24)
    observation_budget: int | None = Field(default=None, ge=0, le=2**31 - 1)


class _FiniteAbstractionInput(FiniteObservationWorld):
    outcome_only: bool = False
    show_certificate: bool = False


class _FiniteAbstractionTransfer(Form):
    source: FiniteObservationWorld | None = None
    receipt: dict[str, Any] | None = None
    sources: list[FiniteOutcomeSource] | None = Field(default=None, min_length=2, max_length=8)
    composition_receipt: dict[str, Any] | None = None
    target: FiniteObservationWorld
    states: dict[str, str] | None = Field(default=None, min_length=1, max_length=FINITE_STATE_LIMIT)
    actions: dict[str, str] = Field(default_factory=dict, max_length=128)
    observations: dict[str, str] = Field(default_factory=dict, max_length=FINITE_STATE_LIMIT)
    discover_actions: bool = False
    discover_observations: bool = False
    composition: FiniteCompositionCheck | None = None
    outcome_only: bool = False
    repair_changed: bool = False
    show_certificate: bool = False

    @model_validator(mode="after")
    def one_source_form(self) -> _FiniteAbstractionTransfer:
        if self.sources is None:
            if self.composition_receipt is not None:
                raise ValueError("composition replay needs its source proofs")
            if self.source is None or self.receipt is None:
                raise ValueError("supply a source and its proof")
        elif self.source is not None or self.receipt is not None or not (self.outcome_only and self.repair_changed):
            raise ValueError("multiple source proofs require outcome repair and replace the single source and receipt")
        return self


def _written_as_mathematics(text: str) -> dict[str, Any] | None:
    """``text`` as a problem of mathematics, where the whole of it is one and says what is to be done with it: a
    calculation to work out, or an equation in one unknown to solve. None where it is words, or leaves that open."""
    from core.reasoning.read_as_mathematics import (
        NonRationalExpressionError,
        read_expression,
        read_rational_expression,
    )

    left, equals, right = text.partition("=")
    terms = (left, right) if equals else (left,)
    try:
        try:
            unknowns = set().union(*(read_rational_expression(term).symbols for term in terms))
        except NonRationalExpressionError:
            unknowns = set().union(*(read_expression(term).free_symbols for term in terms))
    # not a failure: what cannot be read as mathematics is not mathematics.
    except (ValueError, AttributeError):
        return None
    if equals and len(unknowns) == 1:
        return {"do": "solve", "expression": text, "unknown": str(unknowns.pop())}
    # A number by itself asks nothing.
    if not equals and not unknowns and any(mark in text for mark in "+-*/^%("):
        return {"do": "value", "expression": text}
    return None


def the_calculation_asked(text: str) -> dict[str, Any] | None:
    """The calculation one sentence of ``text`` asks her for, in the form her mathematics engine takes, read in its own
    notation and with no model: where exactly one of the sentences that put something to her is a calculation written
    out ("Compute 317 * 220.", "What is 12 + 5?"). None where none is, or two are: which of two is asked is not read here.

    The other sentences are not read. One may say only how the answer is to be given ("Answer with just the integer."),
    and one may change what is wanted ("Then add 5."), so what it comes to answers its own sentence, not the whole of
    ``text``. Whoever asked judges whether that answers them. Until 15 December 2026 the curriculum she sets herself
    put "Compute 317 * 220. Answer with just the integer." to her model: no way of hers read it whole, and her
    arithmetic reader read neither sentence with the other beside it."""
    from core.conversation.computable_math import complete_arithmetic_term
    from core.language.what_she_is_asked_to_do import the_sentences_that_ask_her

    found = [term for sentence in the_sentences_that_ask_her(text) or ()
             if (term := complete_arithmetic_term(sentence)) is not None]
    if len(found) != 1:
        return None
    return {"do": "value", "expression": found[0][0]}


def _problem(engine: str, form: type[BaseModel], concern: Concern) -> dict[str, Any] | None:
    given: Mapping[str, Any] | None = concern.problems.get(engine)
    if given is None and engine == "mathematics":
        given = _written_as_mathematics(concern.what.strip())
    if given is None and engine == "grid":
        from core.reasoning.grid_puzzles import parse_grid_puzzle

        puzzle = parse_grid_puzzle(concern.what)
        if puzzle is not None:
            given = {"rows": [list(puzzle.cells[start:start + puzzle.side])
                              for start in range(0, len(puzzle.cells), puzzle.side)]}
    if given is None and (reads := _NATIVE_SURFACES.get(engine)) is not None:
        given = reads(concern.what)
    if given is None and engine == "integer list function":
        from core.cognition.integer_list_function import read_integer_list_function

        given = read_integer_list_function(concern.what)
    if given is None:
        return None
    try:
        return form.model_validate(given).model_dump()
    except ValidationError:
        return None


async def _put_to(engine: str, form: type[BaseModel], concern: Concern) -> Worked | DeferredWork | None:
    given = await asyncio.to_thread(_problem, engine, form, concern)
    if given is None:
        return None
    return await worked_apart(engine, given, within_s=concern.has_s)


_NATIVE_FORMS: dict[str, tuple[str, type[BaseModel]]] = {}
_NATIVE_SURFACES: dict[str, Callable[[str], dict[str, Any] | None]] = {}
_READ_WORDS: dict[str, ReadsWords] = {}


def native_problem_form(backend: str) -> tuple[str, type[BaseModel]] | None:
    """Look up a worker problem contract registered by the cognitive faculty."""
    return _NATIVE_FORMS.get(backend)


def native_surface_readings(said: str) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Only a registered specialist may bind its own complete public input."""
    return tuple((backend, inputs) for backend, reader in _NATIVE_SURFACES.items()
                 if (inputs := reader(said)) is not None)


def ways_that_read_words() -> tuple[ReadsWords, ...]:
    """The ways of hers that read a problem from words, each by the name it is registered by."""
    return tuple(_READ_WORDS.values())


def _reads_words(reader: ReadsWords) -> ReadsWords:
    """Say that the way ``reader`` names can read a problem from words."""
    _READ_WORDS[reader.producer] = reader
    return reader


def _statements_read(said: str) -> dict[str, Any] | None:
    """The statements of ``said`` and what it asks of them, where that is all it asks and all of it was read."""
    from core.cognition.settled_from_the_words import asks_nothing_else
    from core.cognition.what_follows_from_it import what_is_said

    read = what_is_said(said)
    if read is None or read.unread:
        return None
    return read.problem(said) if asks_nothing_else(said, read.asked) else None


def _definitions_read(said: str) -> dict[str, Any] | None:
    """What ``said`` defines and the value it asks for, where that is all it asks."""
    from core.cognition.settled_from_the_words import asks_nothing_else
    from core.cognition.what_is_defined import what_is_defined

    read = what_is_defined(said)
    return read.problem() if read is not None and asks_nothing_else(said, BY_DEFINITION.parts(said)) else None


def _changes_read(said: str) -> dict[str, Any] | None:
    """What ``said`` tells of things changing hands, where it asks nothing but who has what."""
    from core.cognition.settled_from_the_words import asks_nothing_else
    from core.cognition.what_changes import what_happened

    told = what_happened(said)
    return told.problem() if told is not None and asks_nothing_else(said, CHANGED_HANDS.parts(said)) else None


def _comparisons_read(said: str) -> dict[str, Any] | None:
    from core.cognition.strict_comparisons import read_strict_comparisons

    return read_strict_comparisons(said)


def _exact_way(
    engine: str, form: type[BaseModel], name: str, purpose: str, *,
    read_surface: Callable[[str], dict[str, Any] | None] | None = None,
) -> Callable:
    _NATIVE_FORMS[engine] = name, form
    if read_surface is not None:
        _NATIVE_SURFACES[engine] = read_surface
    return a_way_she_can(name, purpose, exact_input=True, input_form=form, backend=engine,
                         available=lambda concern: _problem(engine, form, concern) is not None)


def _floor_problem(concern: Concern) -> ObservedFloorProblem | None:
    packet = concern.problems.get(FLOOR_PROBLEM, {})
    observation = packet.get("observation") if isinstance(packet, Mapping) else None
    return observation if isinstance(observation, ObservedFloorProblem) else None


@a_way_she_can(FLOOR_WAY, "proves policies, values, and possible outcomes from an observed integer model",
              available=lambda concern: _floor_problem(concern) is not None, exact_input=True,
              input_form=FloorProblemRequest, backend=FLOOR_PROBLEM)
async def integer_decision_proof(concern: Concern) -> dict[str, Any] | DeferredWork | None:
    from core.cognition.floor_problem import floor_proof_outcome, floor_receipt_matches
    from core.cognition.floor_procedure import register_floor_analysis
    from core.cognition.procedure import get_procedure_registry
    from core.verify.turn_receipt import record_floor_problem_outcome

    observed = _floor_problem(concern)
    if observed is None:
        return None
    request = observed.request
    register_floor_analysis(get_procedure_registry())
    result = await worked_apart(
        FLOOR_PROBLEM, {"request": request.model_dump(mode="json", by_alias=True),
                        "roots": sorted(observed.roots)}, within_s=concern.has_s,
    )
    receipt = result.evidence if isinstance(result, Worked) else None
    if receipt is None or not floor_receipt_matches(receipt, request):
        outcome = floor_proof_outcome(request, {"status": "unavailable"})
        record_floor_problem_outcome(kind=request.problem.kind, status=outcome.status, subproofs=outcome.subproofs)
        return result if isinstance(result, DeferredWork) else None
    outcome = floor_proof_outcome(request, receipt)
    record_floor_problem_outcome(kind=receipt["kind"], status=outcome.status, work=receipt.get("work"),
                                 reused=receipt.get("proof_source") in {"reverified_prior_policy", "reverified_analogue"},
                                 receipt_sha256=receipt["receipt_sha256"], complete=outcome.complete,
                                 subproofs=outcome.subproofs)
    return receipt


@_exact_way("mathematics", _Mathematics, "working out mathematics exactly",
               "works out an expression exactly, solves an equation, simplifies, differentiates, integrates, or finds what a long sum comes to by a formula")
async def mathematics(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("mathematics", _Mathematics, concern)


@_exact_way("inequalities", _Inequalities, "proving an inequality", "proves whether a limit or bound on quantities follows from other limits on them")
async def inequalities(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("inequalities", _Inequalities, concern)


@_exact_way("strict comparison order", StrictComparisonProblem, "proving an order from comparisons",
            "checks inconsistent comparisons and proves a unique greatest or least item when the clues determine one",
            read_surface=_comparisons_read)
async def strict_comparison_order(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("strict comparison order", StrictComparisonProblem, concern)


@_exact_way("integer list function", IntegerListFunction, "constructing a pure Python list reduction",
            "emits a Python function that implements a fully specified operation on a finite list of integers")
async def integer_list_function(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("integer list function", IntegerListFunction, concern)


@_exact_way("logic", _Logic, "checking whether it follows",
               "checks whether the conclusion of an argument follows from its reasons, and where it does not, finds a case that shows it")
async def logic(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("logic", _Logic, concern)


@_exact_way("together", _Together, "checking that claims hold together", "finds whether several claims or beliefs contradict one another")
async def together(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("together", _Together, concern)


@_exact_way("arrangement", _Arrangement, "working out what fits every rule",
               "works out an arrangement, schedule, seating or assignment that keeps a set of rules, and says whether it is the only one or none does")
async def arrangement(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("arrangement", _Arrangement, concern)


@_exact_way("statements", _Statements, PUT_TOGETHER.producer,
            "works out what has to be so, who is who and who stands where from statements about people or things, and says "
            "where the statements leave it open", read_surface=_statements_read)
async def what_follows_from_them(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("statements", _Statements, concern)


@_exact_way("definitions", _Definitions, BY_DEFINITION.producer,
            "works out exactly the value of an expression from operations, functions and names that have just been defined",
            read_surface=_definitions_read)
async def what_a_definition_gives(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("definitions", _Definitions, concern)


@_exact_way("changes of hands", _ChangesOfHands, CHANGED_HANDS.producer,
            "follows things as they are swapped, given, taken and lent, and says who has what at the end", read_surface=_changes_read)
async def what_changes_hands(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("changes of hands", _ChangesOfHands, concern)


async def _read_and_settled(reader: Reader, concern: Concern) -> Worked | None:
    """What ``reader`` makes of a concern put in words, for a way whose engine keeps what it learns and so runs here."""
    parts = await asyncio.to_thread(reader.parts, concern.what)
    if not parts:
        return None
    return Worked(reader.producer, "; ".join(part.asked for part in parts), "\n\n".join(part.answer for part in parts), parts[0].scope)


@a_way_she_can(RULE_OF_EXAMPLES.producer, "finds the rule that turns each example into the next from a few of them, and applies it to another",
               available=lambda concern: RULE_OF_EXAMPLES.reads(concern.what) is not None, exact_input=True)
async def rule_of_examples(concern: Concern) -> Worked | None:
    return await _read_and_settled(RULE_OF_EXAMPLES, concern)


@a_way_she_can(SEATED.producer, "goes through every way people can sit or stand that the clues allow, and says what is the same in all of them",
               available=lambda concern: SEATED.reads(concern.what) is not None, exact_input=True)
async def every_seating(concern: Concern) -> Worked | None:
    return await _read_and_settled(SEATED, concern)


for _reader in (RULE_OF_EXAMPLES, SEATED, FILLING_IN, PUT_TOGETHER, BY_DEFINITION, CHANGED_HANDS):
    _reads_words(_reader)


@_exact_way("grid", _Grid, FILLING_IN.producer,
               "solves a square number grid and checks the uniqueness of the solution")
async def grid(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("grid", _Grid, concern)


@_exact_way("how sure", _HowSure, "working out how sure a result is", "works out how uncertain a result is from how uncertain each measurement in it is, and which matters most")
async def how_sure(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("how sure", _HowSure, concern)


@_exact_way("quantity", _Quantity, "converting a quantity", "converts a physical quantity from one unit to another, and says where the two measure different things")
async def quantity(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("quantity", _Quantity, concern)


@_exact_way("quantity bounds", _QuantityBounds, "bounding a quantity",
               "encloses a formula's result under supplied input ranges and compatible physical dimensions")
async def quantity_bounds(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("quantity bounds", _QuantityBounds, concern)


@_exact_way("lattice path", LatticePathSpec, "proving positions along a path",
            "finds the exact reachable prefix of a translated integer path under boundaries and blocked regions")
async def lattice_path(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("lattice path", LatticePathSpec, concern)


@_exact_way("procedure observation", _ObservationChoice, "choosing a discriminating observation",
            "uses measured examples to choose a supplied probe that best separates exact procedure behaviors")
async def procedure_observation(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("procedure observation", _ObservationChoice, concern)


@_exact_way("finite state abstraction", _FiniteAbstractionInput, "deriving a finite state abstraction",
            "finds exactly interchangeable states from a complete observed transition model")
async def finite_state_abstraction(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite state abstraction", _FiniteAbstractionInput, concern)


@_exact_way("finite outcome refinement", FiniteOutcomeRefinement, "refining a proposed game abstraction",
            "finds counterexamples to a coarse state model and proves the resulting outcome and policy classes")
async def finite_outcome_refinement(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite outcome refinement", FiniteOutcomeRefinement, concern)


@_exact_way("finite consequence query", FiniteConsequenceQuery, "checking whether the current observations suffice",
            "replays scoped outcome evidence and computes the least costly next observation when consequences still differ")
async def finite_consequence_query(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite consequence query", FiniteConsequenceQuery, concern)


@_exact_way("finite consequence transfer", FiniteConsequenceTransfer, "checking a feature readout after a change",
            "reuses unaffected outcomes and verifies where a prior consequence readout still applies")
async def finite_consequence_transfer(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite consequence transfer", FiniteConsequenceTransfer, concern)


@_exact_way("finite history game", FiniteHistoryGame, "solving a history-dependent game",
            "checks outcomes with optional or automatic draws based on move clocks and repeated states")
async def finite_history_game(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite history game", FiniteHistoryGame, concern)


@_exact_way("finite non-loss", FiniteNonLoss, "proving a defensive strategy",
            "checks that a legal strategy avoids defeat against every response in a supplied finite game")
async def finite_nonloss(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite non-loss", FiniteNonLoss, concern)


@_exact_way("finite outcome law", FiniteOutcomeLaw, "checking an outcome across whole families",
            "proves whether an outcome is possible, inevitable, forceable or avoidable under declared rules")
async def finite_outcome_law(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite outcome law", FiniteOutcomeLaw, concern)


@_exact_way("finite strategy repair", FiniteStrategyRepair, "testing and repairing an adversarial strategy",
            "finds a forcing counterstrategy and preserves preferred choices inside a checked safety invariant")
async def finite_strategy_repair(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite strategy repair", FiniteStrategyRepair, concern)


@_exact_way("finite impossibility", FiniteImpossibility, "checking which rules prevent an outcome",
            "adds declared possibilities, proves what stays impossible, and finds paths each retained rule excludes")
async def finite_impossibility(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite impossibility", FiniteImpossibility, concern)


@_exact_way("finite outcome bounds", FiniteOutcomeBounds, "proving how well either side can do",
            "checks one or both non-loss guarantees without calculating distances to terminal states")
async def finite_outcome_bounds(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite outcome bounds", FiniteOutcomeBounds, concern)


@_exact_way("finite outcome transfer", FiniteOutcomeTransfer, "transferring a checked outcome between rule sets",
            "checks which choices, responses and targets preserve an earlier conclusion")
async def finite_outcome_transfer(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite outcome transfer", FiniteOutcomeTransfer, concern)


@_exact_way("ranked threshold game", RankedThresholdGame, "solving alternating progress toward a linear target",
            "derives an exact optimal stopping time from globally legal shifts and a linear stopping condition")
async def ranked_threshold_game(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("ranked threshold game", RankedThresholdGame, concern)


@_exact_way("finite subgoals", FiniteSubgoal, "discovering and checking necessary waypoints",
            "finds intermediate states common to all successful paths and checks strategic bypasses")
async def finite_subgoals(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite subgoals", FiniteSubgoal, concern)


@_exact_way("finite product comparison", FiniteProductComparison, "comparing changed rules across a population",
            "counts exactly where the same starting positions get different outcomes under two rule sets")
async def finite_product_comparison(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite product comparison", FiniteProductComparison, concern)


@_exact_way("finite product barrier", FiniteProductBarrier, "checking whether invariants exclude a whole target family",
            "combines conserved affine forms and verifies that every target coordinate has a different residue")
async def finite_product_barrier(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite product barrier", FiniteProductBarrier, concern)


@_exact_way("finite strategic progress", FiniteProgress, "discovering a measure of strategic progress",
            "tests signed combinations of state measurements and proves a strategy that strictly improves one")
async def finite_strategic_progress(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite strategic progress", FiniteProgress, concern)


@_exact_way("symbolic strategy", SymbolicStrategyInput, "proving a strategy across an integer region",
            "checks guarded actions, opposing replies and progress over entire families without state enumeration")
async def symbolic_strategy(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("symbolic strategy", SymbolicStrategyInput, concern)


@_exact_way("symbolic strategy transfer", SymbolicStrategyTransfer, "reusing a strategy in different coordinates",
            "transports and rechecks the original algebraic witnesses under a declared coordinate correspondence")
async def symbolic_strategy_transfer(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("symbolic strategy transfer", SymbolicStrategyTransfer, concern)


@_exact_way("finite time", FiniteTime, "working out possibilities across many steps",
            "composes the declared transition relation to find all possible destinations at or within a horizon")
async def finite_time(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite time", FiniteTime, concern)


@_exact_way("distinct placements", DistinctPlacementInput, "addressing collision-free placements",
            "counts and addresses placements of exchangeable items and counts classes under checked slot symmetries")
async def distinct_placements(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("distinct placements", DistinctPlacementInput, concern)


@_exact_way("finite product game", FiniteProductGame, "solving an addressed product game",
            "lifts a checked finite game's policies through exact modular coordinate maps")
async def finite_product_game(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite product game", FiniteProductGame, concern)


@_exact_way("grounded finite trace", GroundedFiniteTrace, "grounding a transition model in captured measurements",
            "derives or checks state identities and verifies repeated action results before solving")
async def grounded_finite_trace(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("grounded finite trace", GroundedFiniteTrace, concern)


@_exact_way("finite trace model", FiniteTraceSpec, "learning a finite transition model",
            "derives legal choices, behavior classes and a policy from observed action trials and a bounded inventory")
async def finite_trace_model(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite trace model", FiniteTraceSpec, concern)


@_exact_way("observed task evaluation", ObservedTaskEvaluation, "learning an evaluator from an observed task",
            "fits empirical outcome estimates after independently replaying the source certificate")
async def observed_task_evaluation(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("observed task evaluation", ObservedTaskEvaluation, concern)


@_exact_way("finite trace acquisition", FiniteTraceAcquisitionSpec, "exploring a bounded simulated world",
            "chooses and collects missing observations through a simulator, then checks reachable behavior and policy")
async def finite_trace_acquisition(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite trace acquisition", FiniteTraceAcquisitionSpec, concern)


@_exact_way("motion investigation", MotionInvestigation, "investigating how motion responds to a control",
            "experiments in the local simulator, then checks its fitted transition law on new measurements")
async def motion_investigation(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("motion investigation", MotionInvestigation, concern)


@_exact_way("stochastic choice acquisition", StochasticChoiceWorld, "testing choices whose results vary",
            "runs bounded reset trials and compares their success rates with simultaneous confidence bounds")
async def stochastic_choice_acquisition(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("stochastic choice acquisition", StochasticChoiceWorld, concern)


@_exact_way("finite abstraction transfer", _FiniteAbstractionTransfer, "checking a transferred state abstraction",
            "checks a retained finite policy and can derive state and action correspondences from observed behavior")
async def finite_abstraction_transfer(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite abstraction transfer", _FiniteAbstractionTransfer, concern)


@_exact_way("lattice tiles", LatticeTilesSpec, "proving what a tile permutation preserves",
            "transports tile-local positions and checks which permutations preserve unit adjacency")
async def lattice_tiles(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("lattice tiles", LatticeTilesSpec, concern)


@_exact_way("integer function plot", IntegerFunctionPlot, "plotting a function on integer inputs",
            "samples a declared function over an integer interval and renders the settled values")
async def integer_function_plot(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("integer function plot", IntegerFunctionPlot, concern)


@_exact_way("scale diagram", ScaleDiagram, "drawing two discs at the same scale",
            "computes exact gaps and diameter ratios from supplied measurements and draws them",
            read_surface=read_written_scale_comparison)
async def scale_diagram(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("scale diagram", ScaleDiagram, concern)


@_exact_way("thermal equilibration", ThermalEquilibration, "checking a thermal relaxation model",
            "cross-checks a closed form against exact heat exchange and plots the temperature gap closing",
            read_surface=read_thermal_request)
async def thermal_equilibration(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("thermal equilibration", ThermalEquilibration, concern)


@_exact_way("numeric scale", NumericScale, "checking the reach of exact arithmetic",
            "demonstrates exact large integers and checks whether factorial output fits the calculation budget",
            read_surface=read_numeric_scale_request)
async def numeric_scale(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("numeric scale", NumericScale, concern)


@_exact_way("python syntax", _PythonSyntax, "checking Python syntax",
               "reads Python source into a syntax tree and reports whether the parser accepts it")
async def python_syntax(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("python syntax", _PythonSyntax, concern)


@_exact_way("game", _Game, "solving a game of moves",
               "works out who can force a win in a finite alternating game under the supplied rules")
async def game(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("game", _Game, concern)


@_exact_way("total", _Total, "counting the ways to make a total",
               "counts the ways to make a total from pieces of given sizes, however large it is, without going through them")
async def total(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("total", _Total, concern)


@_exact_way("sequence", _Sequence, "working out a far term of a sequence",
               "works out any term, however far on, or its last digits, where each term follows from the few before it")
async def sequence(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("sequence", _Sequence, concern)


@_exact_way("how many", _HowMany, "counting the numbers that fit a rule",
               "counts the whole numbers in a range, however long, that fit a rule, such as being divisible by one number and not by another")
async def how_many(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("how many", _HowMany, concern)


@dataclass(frozen=True)
class Advised:
    """What her model says of something: a view of a consultant's, to be weighed. Nothing here worked it out."""

    says: str

    def __str__(self) -> str:
        return f"advice from her model: {self.says}"


async def reasoned_through(concern: Concern) -> Advised:
    from core.agency.her_reasoning import her_reasoning

    think = her_reasoning(time_budget_s=concern.has_s, origin="invoking_herself")
    return Advised(await think(concern.what, [f"What she is doing: {concern.task}"]))


async def deliberated(concern: Concern) -> Advised | None:
    from core.brain.deep_deliberation import get_deep_deliberation

    # Her own thinking gives way to somebody waiting for a reply.
    came = await get_deep_deliberation().deliberate(concern.what, {"task": concern.task}, timeout_s=concern.has_s,
                                                    foreground_request=False)
    says = str(came.answer or "").strip()
    return Advised(says) if says else None
