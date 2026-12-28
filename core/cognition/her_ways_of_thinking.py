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
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError, model_validator

from core.cognition import forms_her_engines_take as takes
from core.cognition.boolean_expression import BooleanExpression, read_boolean_expression
from core.cognition.boolean_law import BooleanLaw, BooleanLawApplication
from core.cognition.count_relations import CountProblem, read_count_relations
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
from core.cognition.floor_problem import FloorProblemRequest
from core.cognition.floor_procedure import FLOOR_PROBLEM, FLOOR_WAY, ObservedFloorProblem
from core.cognition.forms_her_engines_take import Form
from core.cognition.grounded_finite_trace import GroundedFiniteTrace
from core.cognition.integer_list_function import IntegerListFunction
from core.cognition.invoking_herself import Concern, a_way_she_can
from core.cognition.lattice_paths import LatticePathSpec
from core.cognition.lattice_tiles import LatticeTilesSpec
from core.cognition.numeric_scale import NumericScale, read_numeric_scale_request
from core.cognition.observation_prediction import ObservationPrediction, read_prediction_or_inquiry
from core.cognition.mathematics_asked import MathematicsAsked, read_mathematics
from core.cognition.observed_dynamics import MotionInvestigation
from core.cognition.observed_task_learning import ObservedTaskEvaluation
from core.cognition.paired_delimiters import PairedDelimiters, read_paired_delimiters
from core.cognition.plot_integer_function import IntegerFunctionPlot
from core.cognition.predicate_reading import PredicateQuestion, read_predicate_question
from core.cognition.ranked_threshold_game import RankedThresholdGame
from core.cognition.scale_diagram import ScaleDiagram, read_written_scale_comparison
from core.cognition.settled_from_the_words import (
    ARGUED,
    BY_DEFINITION,
    CHANGED_HANDS,
    COUNTED,
    DATED,
    DESCRIBED,
    DRAWN,
    EVENT_ORDER,
    GOT_TO,
    KIN,
    FILLING_IN,
    FREED,
    GATHERED,
    GONE_OVER,
    HELD_LONGEST,
    MAPPED,
    MARKED,
    PLANNED,
    RULED,
    AMOUNTS,
    CHANCED,
    PUT_RIGHT,
    PUT_TOGETHER,
    LABELLED,
    RELATED_QUANTITIES,
    ROUTED,
    RULE_OF_EXAMPLES,
    SEATED,
    SPELLED,
    STRINGS,
    TABLED,
    WALKED,
    ReadsWords,
)
from core.cognition.stochastic_choice_acquisition import StochasticChoiceWorld
from core.cognition.strict_comparisons import FiniteOrderProblem, OrderPositionProblem, StrictComparisonProblem
from core.cognition.symbolic_strategy import SymbolicStrategyInput, SymbolicStrategyTransfer
from core.cognition.thermal_equilibration import ThermalEquilibration, read_thermal_request
from core.cognition.transition_account import TransitionAccount, transition_account_source
from core.cognition.whole_question_problem import WholeQuestionProblem, read_whole_question
from core.cognition.finite_relational_problem import FiniteRelationalInduction, FiniteRelationalProblem, FiniteRelationalTransfer
from core.cognition.worked_apart import DeferredWork, Worked, worked_apart

__all__ = ["Advised", "Form", "the_calculation_asked"]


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
_OF_A_WHOLE_FIELD: set[str] = set()
_READ_WORDS: dict[str, ReadsWords] = {}


def native_problem_form(backend: str) -> tuple[str, type[BaseModel]] | None:
    """Look up a worker problem contract registered by the cognitive faculty."""
    return _NATIVE_FORMS.get(backend)


def native_surface_readings(said: str, *, of_a_whole_field: bool = False) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Only a registered specialist may bind its own complete public input. The ones that read any question of a whole field are asked by
    themselves, by whoever has found that nothing made for the request takes it."""
    return tuple((backend, inputs) for backend, reader in _NATIVE_SURFACES.items()
                 if (backend in _OF_A_WHOLE_FIELD) is of_a_whole_field and (inputs := reader(said)) is not None)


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


def _argument_read(said: str) -> dict[str, Any] | None:
    """What ``said`` states of everybody, somebody and nobody, where it asks only what follows from it and that is settled."""
    from core.cognition.settled_from_the_words import asks_nothing_else
    from core.cognition.what_plain_statements_come_to import what_is_put

    read = what_is_put(said)
    return read.problem(said) if read is not None and asks_nothing_else(said, ARGUED.parts(said)) else None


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


def _counts_read(said: str) -> dict[str, Any] | None:
    """What ``said`` tells each one has, where it asks nothing but how many of a kind there are."""
    from core.cognition.how_many_of_a_kind import come_to, what_each_has
    from core.cognition.settled_from_the_words import asks_nothing_else

    told = what_each_has(said)
    if told is None or not asks_nothing_else(said, COUNTED.parts(said)):
        return None
    problem = told.problem()
    come_to(problem)
    return problem


def _comparisons_read(said: str) -> dict[str, Any] | None:
    from core.cognition.strict_comparisons import read_strict_comparisons

    return read_strict_comparisons(said)


def _exact_way(
    engine: str, form: type[BaseModel], name: str, purpose: str, *,
    read_surface: Callable[[str], dict[str, Any] | None] | None = None, of_a_whole_field: bool = False,
) -> Callable:
    _NATIVE_FORMS[engine] = name, form
    if of_a_whole_field:
        _OF_A_WHOLE_FIELD.add(engine)
    if read_surface is not None:
        _NATIVE_SURFACES[engine] = read_surface
    return a_way_she_can(name, purpose, exact_input=True, input_form=form, backend=engine, of_a_whole_field=of_a_whole_field,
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
    from core.cognition.floor_procedure import register_floor_procedures
    from core.cognition.procedure import get_procedure_registry
    from core.verify.turn_receipt import record_floor_problem_outcome

    observed = _floor_problem(concern)
    if observed is None:
        return None
    request = observed.request
    register_floor_procedures(get_procedure_registry())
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


@_exact_way("mathematics", takes.Mathematics, "working out mathematics exactly",
               "works out an expression exactly, solves an equation, simplifies, differentiates, integrates, or finds what a long sum comes to by a formula")
async def mathematics(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("mathematics", takes.Mathematics, concern)


@_exact_way("mathematics in words", MathematicsAsked, "working out a question of mathematics",
            "works out what a question of mathematics asked in words comes to: values, counts, equations, primes, digits, divisors, functions",
            read_surface=read_mathematics, of_a_whole_field=True)
async def mathematics_in_words(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("mathematics in words", MathematicsAsked, concern)


@_exact_way("inequalities", takes.Inequalities, "proving an inequality", "proves whether a limit or bound on quantities follows from other limits on them")
async def inequalities(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("inequalities", takes.Inequalities, concern)


@_exact_way("strict comparison order", StrictComparisonProblem, "proving an order from comparisons",
            "checks inconsistent comparisons and proves a unique greatest or least item when the clues determine one",
            read_surface=_comparisons_read)
async def strict_comparison_order(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("strict comparison order", StrictComparisonProblem, concern)


@_exact_way("finite order position", OrderPositionProblem, "checking possible positions in an order",
            "produces the exact range of positions and checks complete orders at its endpoints")
async def finite_order_position(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite order position", OrderPositionProblem, concern)


@_exact_way("finite order count", FiniteOrderProblem, "counting every valid ordering",
            "counts allowed sequences by decomposing and checking a supplied precedence graph")
async def finite_order_count(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite order count", FiniteOrderProblem, concern)


@_exact_way("integer list function", IntegerListFunction, "constructing a pure Python list reduction",
            "emits a Python function that implements a fully specified operation on a finite list of integers")
async def integer_list_function(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("integer list function", IntegerListFunction, concern)


@_exact_way("logic", takes.Logic, "checking whether it follows",
               "checks whether the conclusion of an argument follows from its reasons, and where it does not, finds a case that shows it")
async def logic(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("logic", takes.Logic, concern)


@_exact_way("together", takes.Together, "checking that claims hold together", "finds whether several claims or beliefs contradict one another")
async def together(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("together", takes.Together, concern)


@_exact_way("arrangement", takes.Arrangement, "working out what fits every rule",
               "works out an arrangement, schedule, seating or assignment that keeps a set of rules, and says whether it is the only one or none does")
async def arrangement(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("arrangement", takes.Arrangement, concern)


@_exact_way("statements", takes.Statements, PUT_TOGETHER.producer,
            "works out what has to be so, who is who and who stands where from statements about people or things, and says "
            "where the statements leave it open", read_surface=_statements_read)
async def what_follows_from_them(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("statements", takes.Statements, concern)


@_exact_way("plain statements", takes.PlainStatements, ARGUED.producer,
            "finds whether a conclusion follows from what everybody, somebody or nobody is said to be, and which of several has to be so",
            read_surface=_argument_read)
async def an_argument(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("plain statements", takes.PlainStatements, concern)


@_exact_way("definitions", takes.Definitions, BY_DEFINITION.producer,
            "works out exactly the value of an expression from operations, functions and names that have just been defined",
            read_surface=_definitions_read)
async def what_a_definition_gives(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("definitions", takes.Definitions, concern)


@_exact_way("changes of hands", takes.ChangesOfHands, CHANGED_HANDS.producer,
            "follows things as they are swapped, given, taken and lent, and says who has what at the end", read_surface=_changes_read)
async def what_changes_hands(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("changes of hands", takes.ChangesOfHands, concern)


@_exact_way("count of a kind", takes.CountOfAKind, COUNTED.producer,
            "adds up how many of a kind somebody has, from what each one is said to have", read_surface=_counts_read)
async def how_many_of_a_kind(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("count of a kind", takes.CountOfAKind, concern)


async def _read_and_settled(reader: ReadsWords, concern: Concern) -> Worked | None:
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


@a_way_she_can(WALKED.producer, "follows the way somebody goes, step by step and turn by turn, and says where they end and which way they face",
               available=lambda concern: bool(WALKED.parts(concern.what)), exact_input=True)
async def where_a_way_leads(concern: Concern) -> Worked | None:
    return await _read_and_settled(WALKED, concern)


@a_way_she_can(DESCRIBED.producer, "keeps things as they are described and where they stand, and picks out, counts or describes those a question is about",
               available=lambda concern: bool(DESCRIBED.parts(concern.what)), exact_input=True)
async def what_was_described(concern: Concern) -> Worked | None:
    return await _read_and_settled(DESCRIBED, concern)


@a_way_she_can(MARKED.producer, "works out what an expression of true and false comes to, and what closes the brackets left open in a row of them",
               available=lambda concern: bool(MARKED.parts(concern.what)), exact_input=True)
async def what_the_marks_come_to(concern: Concern) -> Worked | None:
    return await _read_and_settled(MARKED, concern)


@a_way_she_can(DATED.producer, "works out dates, days of the week and how long it is from one day to another, from what is said of them or from her own clock",
               available=lambda concern: bool(DATED.parts(concern.what)), exact_input=True)
async def which_day_it_is(concern: Concern) -> Worked | None:
    return await _read_and_settled(DATED, concern)


@a_way_she_can(FREED.producer, "finds when somebody or something is free, from what they are at, when a place is open, and what hours are asked about",
               available=lambda concern: bool(FREED.parts(concern.what)), exact_input=True)
async def when_it_is_free(concern: Concern) -> Worked | None:
    return await _read_and_settled(FREED, concern)


@a_way_she_can(DRAWN.producer, "measures a shape drawn as a path or given by its corners, and says what shape it is",
               available=lambda concern: bool(DRAWN.parts(concern.what)), exact_input=True)
async def what_shape_it_is(concern: Concern) -> Worked | None:
    return await _read_and_settled(DRAWN, concern)


@a_way_she_can(KIN.producer, "works out who is whose kin from who is told to be whose child, parent, sibling or spouse",
               available=lambda concern: bool(KIN.parts(concern.what)), exact_input=True)
async def who_is_kin_to_whom(concern: Concern) -> Worked | None:
    return await _read_and_settled(KIN, concern)


@a_way_she_can(GOT_TO.producer, "follows where each thing has got to",
               available=lambda concern: bool(GOT_TO.parts(concern.what)), exact_input=True)
async def where_each_thing_is_now(concern: Concern) -> Worked | None:
    return await _read_and_settled(GOT_TO, concern)


@a_way_she_can(EVENT_ORDER.producer, "checks what the stated order of events entails",
               available=lambda concern: bool(EVENT_ORDER.parts(concern.what)), exact_input=True)
async def when_one_event_was_before_another(concern: Concern) -> Worked | None:
    return await _read_and_settled(EVENT_ORDER, concern)


@a_way_she_can(SPELLED.producer, "puts words in order, turns them round, and counts or picks out their letters, by how they are written",
               available=lambda concern: bool(SPELLED.parts(concern.what)), exact_input=True)
async def how_words_are_written(concern: Concern) -> Worked | None:
    return await _read_and_settled(SPELLED, concern)


@a_way_she_can(GONE_OVER.producer, "goes over somebody's working step by step and names the first step that does not follow from the task and the steps before it",
               available=lambda concern: bool(GONE_OVER.parts(concern.what)), exact_input=True)
async def the_first_mistake(concern: Concern) -> Worked | None:
    return await _read_and_settled(GONE_OVER, concern)


@a_way_she_can(GATHERED.producer, "follows a collection of things through everything a text tells was done with it, and counts what is asked for at the end",
               available=lambda concern: bool(GATHERED.parts(concern.what)), exact_input=True)
async def what_became_of_the_collection(concern: Concern) -> Worked | None:
    return await _read_and_settled(GATHERED, concern)


@a_way_she_can(HELD_LONGEST.producer, "finds the longest meeting everybody can be at, from their diaries and what each allows or asks, and how many such there are",
               available=lambda concern: bool(HELD_LONGEST.parts(concern.what)), exact_input=True)
async def the_longest_they_all_have(concern: Concern) -> Worked | None:
    return await _read_and_settled(HELD_LONGEST, concern)


@a_way_she_can(PUT_RIGHT.producer, "puts a table right from what is told of how it was written down wrongly, and works out what is asked of it",
               available=lambda concern: bool(PUT_RIGHT.parts(concern.what)), exact_input=True)
async def what_the_table_should_have_said(concern: Concern) -> Worked | None:
    return await _read_and_settled(PUT_RIGHT, concern)


@a_way_she_can(AMOUNTS.producer, "writes the amounts a story tells of as equations, who has how much more or how many times as much, and works out the one that is asked for",
               available=lambda concern: bool(AMOUNTS.parts(concern.what)), exact_input=True)
async def what_the_amounts_come_to(concern: Concern) -> Worked | None:
    return await _read_and_settled(AMOUNTS, concern)


@a_way_she_can(CHANCED.producer, "counts every way of drawing some things from others at random, and in how many of them what is hoped for comes about",
               available=lambda concern: bool(CHANCED.parts(concern.what)), exact_input=True)
async def what_the_chance_is(concern: Concern) -> Worked | None:
    return await _read_and_settled(CHANCED, concern)


@a_way_she_can(MAPPED.producer, "goes from point to point over a map or round a ring as a text tells and says what was met where the way ends",
               available=lambda concern: bool(MAPPED.parts(concern.what)), exact_input=True)
async def what_the_map_has_there(concern: Concern) -> Worked | None:
    return await _read_and_settled(MAPPED, concern)


@a_way_she_can(PLANNED.producer, "plans whom to see and which places to be at, in what order and when, from who is where, how long things take and how far apart they are",
               available=lambda concern: bool(PLANNED.parts(concern.what)), exact_input=True)
async def where_to_be_and_when(concern: Concern) -> Worked | None:
    return await _read_and_settled(PLANNED, concern)


def _whole_way(reader: ReadsWords, description: str) -> Callable[[Concern], Awaitable[Worked | None]]:
    @a_way_she_can(reader.producer, description, available=lambda concern: bool(reader.parts(concern.what)), exact_input=True)
    async def solve(concern: Concern) -> Worked | None:
        return await _read_and_settled(reader, concern)

    return solve


find_fastest_route = _whole_way(ROUTED, "finds and checks the fastest route from a supplied network of connections")
infer_membership = _whole_way(LABELLED, "checks whether every fitting conjunction of relationships agrees on a new example")
count_strings = _whole_way(STRINGS, "counts sequences with inventory, adjacency and occurrence constraints")
solve_related_quantities = _whole_way(RELATED_QUANTITIES, "checks what exact linear or polynomial relations imply about a quantity")
what_the_rules_come_to = _whole_way(RULED, "puts rules to the facts of a text, says which rule gives way where two clash, and finds what follows")
what_a_table_told = _whole_way(TABLED, "reads a table and works out what is asked of its rows and columns from the cells")


for _reader in (RULE_OF_EXAMPLES, LABELLED, SEATED, FILLING_IN, PUT_TOGETHER, ARGUED, BY_DEFINITION, CHANGED_HANDS, COUNTED,
                WALKED, DESCRIBED, TABLED, MARKED, SPELLED, DATED, FREED, DRAWN, GONE_OVER, GATHERED, HELD_LONGEST, PUT_RIGHT, MAPPED, PLANNED, ROUTED, AMOUNTS, CHANCED, RELATED_QUANTITIES,
                EVENT_ORDER, GOT_TO, KIN, STRINGS, RULED):
    _reads_words(_reader)


@_exact_way("whole question reasoning", WholeQuestionProblem, "checking a complete stated problem",
            "checks a complete question against stated facts, example labels, quantities, events, routes, dialogue or schedules",
            read_surface=read_whole_question)
async def check_whole_question(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("whole question reasoning", WholeQuestionProblem, concern)


@_exact_way("finite relational question", FiniteRelationalProblem, "matching stated relationships",
            "finds every binding that satisfies the supplied relations and checks the supporting fact rows")
async def matching_relations(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite relational question", FiniteRelationalProblem, concern)


@_exact_way("finite relational transfer", FiniteRelationalTransfer, "carrying a question across renamed worlds",
            "discovers complete relation correspondences and rechecks the transported question in the target")
async def transferring_relations(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite relational transfer", FiniteRelationalTransfer, concern)


@_exact_way("finite relational induction", FiniteRelationalInduction, "reasoning from labeled relation examples",
            "checks whether conjunctive rules fitting the supplied facts agree about a new example")
async def inducing_relations(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite relational induction", FiniteRelationalInduction, concern)


@_exact_way("grid", takes.Grid, FILLING_IN.producer,
               "solves a square number grid and checks the uniqueness of the solution")
async def grid(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("grid", takes.Grid, concern)


@_exact_way("how sure", takes.HowSure, "working out how sure a result is", "works out how uncertain a result is from how uncertain each measurement in it is, and which matters most")
async def how_sure(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("how sure", takes.HowSure, concern)


@_exact_way("quantity", takes.Quantity, "converting a quantity", "converts a physical quantity from one unit to another, and says where the two measure different things")
async def quantity(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("quantity", takes.Quantity, concern)


@_exact_way("quantity bounds", takes.QuantityBounds, "bounding a quantity",
               "encloses a formula's result under supplied input ranges and compatible physical dimensions")
async def quantity_bounds(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("quantity bounds", takes.QuantityBounds, concern)


@_exact_way("lattice path", LatticePathSpec, "proving positions along a path",
            "finds the exact reachable prefix of a translated integer path under boundaries and blocked regions")
async def lattice_path(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("lattice path", LatticePathSpec, concern)


@_exact_way("procedure observation", takes.ObservationChoice, "choosing a discriminating observation",
            "uses measured examples to choose a supplied probe that best separates exact procedure behaviors")
async def procedure_observation(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("procedure observation", takes.ObservationChoice, concern)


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


@_exact_way("finite transition account", TransitionAccount, "checking a policy against described trials",
            "reads the choices and outcomes of complete trial statements and checks a finite policy",
            read_surface=transition_account_source)
async def finite_transition_account(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite transition account", TransitionAccount, concern)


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


@_exact_way("boolean law", BooleanLaw, "inferring a Boolean polynomial from observations",
            "fits a uniquely determined low-degree relation and checks it on separate observed assignments")
async def boolean_law(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("boolean law", BooleanLaw, concern)


@_exact_way("boolean law application", BooleanLawApplication, "applying a retained Boolean polynomial",
            "replays a previously checked law and evaluates independently supplied assignments")
async def boolean_law_application(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("boolean law application", BooleanLawApplication, concern)


@_exact_way("finite predicate reading", PredicateQuestion, "checking each reading of a finite count",
            "compares the members selected by every admitted interpretation on the supplied interval",
            read_surface=read_predicate_question)
async def finite_predicate_reading(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("finite predicate reading", PredicateQuestion, concern)


@_exact_way("count relations", CountProblem, "deriving counts from related quantities",
            "checks a shared assignment to the counts and proves the requested quantity from both sides",
            read_surface=read_count_relations)
async def count_relations(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("count relations", CountProblem, concern)


@_exact_way("prediction from observations", ObservationPrediction, "predicting an outcome from observed cases",
            "induces a bounded family of rules from named observations and checks whether they agree on the new case",
            read_surface=read_prediction_or_inquiry)
async def prediction_from_observations(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("prediction from observations", ObservationPrediction, concern)


@_exact_way("boolean expression", BooleanExpression, "deriving possible values of a Boolean expression",
            "evaluates the supplied formula for its known inputs and all assignments to its unspecified ones",
            read_surface=read_boolean_expression)
async def boolean_expression(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("boolean expression", BooleanExpression, concern)


@_exact_way("paired delimiters", PairedDelimiters, "completing nested delimiters",
            "checks the nesting and derives the required closing sequence",
            read_surface=read_paired_delimiters)
async def paired_delimiters(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("paired delimiters", PairedDelimiters, concern)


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


@_exact_way("python syntax", takes.PythonSyntax, "checking Python syntax",
               "reads Python source into a syntax tree and reports whether the parser accepts it")
async def python_syntax(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("python syntax", takes.PythonSyntax, concern)


@_exact_way("game", takes.Game, "solving a game of moves",
               "works out who can force a win in a finite alternating game under the supplied rules")
async def game(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("game", takes.Game, concern)


@_exact_way("total", takes.Total, "counting the ways to make a total",
               "counts the ways to make a total from pieces of given sizes, however large it is, without going through them")
async def total(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("total", takes.Total, concern)


@_exact_way("sequence", takes.Sequence, "working out a far term of a sequence",
               "works out any term, however far on, or its last digits, where each term follows from the few before it")
async def sequence(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("sequence", takes.Sequence, concern)


@_exact_way("how many", takes.HowMany, "counting the numbers that fit a rule",
               "counts the whole numbers in a range, however long, that fit a rule, such as being divisible by one number and not by another")
async def how_many(concern: Concern) -> Worked | DeferredWork | None:
    return await _put_to("how many", takes.HowMany, concern)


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
