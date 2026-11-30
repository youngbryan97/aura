"""Her ways of thinking, each one she can turn to in the middle of anything (core/cognition/invoking_herself.py).

She could turn to her skills, and to what the task she was in offered. On 29 November 2026 no way of thinking was
registered at all, so nothing she was doing could turn to her exact reasoning, or to the reasoning that answers her
hard questions, unless a skill happened to use it. Bryan: "any intellectual thinking and pursuits should also be able
to invoke anything".

Each way says what it is for, and which she turns to is a decision of her whole mind. There are two sorts:

- Exact ones. An engine works the problem out, in a process of its own (core/cognition/worked_apart.py), and says what
  it was asked, so a problem put to it wrongly can be seen to be. What theory settles is not counted case by case,
  except to check that the two agree (core/reasoning/counting.py, core/reasoning/pile_games.py). As little of this as
  can be is her model's. Bryan: "the less we can put on the model the better as a general rule". What the task holds in
  the engine's form is given to it as it is. What she is thinking about, where the whole of it is written as
  mathematics or as a grid, is read by that grammar. Only what there is in words alone is put into form by her model,
  which may say it is not that kind of thing.
- Her model as a consultant, taken further than one answer: several lines checked against each other, or the question
  sharpened first. What it says comes back as advice (``Advised``), never as something worked out. Bryan: "the model
  should be a consultant ... but if something can be exact and general and reliable, we should build that".

Left out:

- simulating her own actions (core/simulation/internal_simulator.py): it gives every choice the same cost and risk
  unless told otherwise, and reads her values by matching words, so what it says would look like foresight;
- the audit of inferences (core/reasoning/inference_audit.py), the reading of sentences into logic beside it, and the
  readings of seating puzzles and of games (core/reasoning/positional_constraints.py, game_planner.py): they find a
  problem by its wording. The first read none of five plain arguments of several sentences, and the third neither of
  two plain puzzles. Her model puts an argument into logic here, and an arrangement into unknowns and rules. It says
  what each letter and unknown stands for, and that is worked out.

Running code and designing physical things are skills she has, and are turned to as those.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.cognition.invoking_herself import Concern, a_way_she_can
from core.cognition.worked_apart import Worked, worked_apart

__all__ = ["Advised", "Form"]

#: How long what is put into an engine's form may be, in tokens, as a skill's is (core/cognition/invoking_herself.py).
_FORM_TOKENS = 600


class Form(BaseModel):
    """What an exact engine takes."""

    fits: bool = Field(description="Whether what she is thinking about holds a problem of this kind, with all it takes to put it.")


class _Mathematics(Form):
    do: Literal["value", "solve", "simplify", "differentiate", "integrate", "sum"] = "value"
    expression: str = Field("", description="The expression, or for solve the equation, every product written with *: 2*x**2 - 3 = 0")
    unknown: str = Field("x", description="The unknown to solve for, or to differentiate, integrate or add up by.")
    first: int = Field(0, description="For sum, the whole number the unknown starts at.")
    last: str = Field("", description="For sum, where the unknown ends: a whole number, or a name such as n.")


class _Follows(Form):
    premises: list[str] = Field(default_factory=list)
    goal: str = ""


class _Inequalities(_Follows):
    premises: list[str] = Field(default_factory=list, description="What is given, each a linear equation or inequality: 2*x + y <= 10")
    goal: str = Field("", description="The linear inequality that may follow.")


class _Letter(BaseModel):
    letter: str
    says: str = Field(description="What it stands for, as a statement that is true or false.")


class _Logic(_Follows):
    letters: list[_Letter] = Field(default_factory=list, description="Each statement, with a letter of its own. One that denies another is ~ and its letter.")
    premises: list[str] = Field(default_factory=list, description="What is given, each a formula of the letters with ~ & | ->: p -> q")
    goal: str = Field("", description="The formula that may follow, in the same letters.")


class _Together(Form):
    letters: list[_Letter] = Field(default_factory=list, description="Each statement, with a letter of its own. One that denies another is ~ and its letter.")
    claims: list[str] = Field(default_factory=list, description="Each claim, a formula of the letters with ~ & | ->: p -> q")


class _Unknown(BaseModel):
    name: str = Field(description="A name of letters, as the rules write it.")
    says: str = Field(description="What its number stands for: the seat Ana is in, counted from the left")
    values: list[int] = Field(description="Every whole number it could be.")


class _Arrangement(Form):
    unknowns: list[_Unknown] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list, description="Each rule, written of the names with + - * == != < <= > >= and or not abs: abs(ana - ben) == 1")
    all_different: list[list[str]] = Field(default_factory=list, description="Each group of names no two of which are the same number.")


class _Number(BaseModel):
    name: str
    starts: int
    least: int
    most: int


class _Change(BaseModel):
    number: str
    by: int = Field(description="How much one step of the move changes it: -1 takes one away.")


class _GameMove(BaseModel):
    name: str
    changes: list[_Change]
    fewest: int = Field(1, description="The fewest steps of it that may be taken at once.")
    most: int = Field(1, description="The most steps of it that may be taken at once.")


class _Game(Form):
    numbers: list[_Number] = Field(default_factory=list, description="The numbers that say where the game stands, and what each stays between.")
    moves: list[_GameMove] = Field(default_factory=list)
    stuck_loses: bool = Field(True, description="Whether a player who cannot move loses, rather than wins.")


class _Piece(BaseModel):
    name: str
    size: int
    at_most: int | None = Field(None, description="How many of it there are, where it can run out.")


class _Total(Form):
    total: int = 0
    pieces: list[_Piece] = Field(default_factory=list, description="Each kind of piece a total can be made from.")
    in_order: bool = Field(False, description="Whether the same pieces in another order are another way.")
    remainder_by: int = Field(0, description="Where only the count's remainder is wanted, what it is divided by: 1000 for its last three digits.")


class _Sequence(Form):
    first_terms: list[int] = Field(default_factory=list, description="As many of its first terms as each later one is worked out from.")
    times_those_before: list[int] = Field(default_factory=list, description="How many times each of the terms before it a term is, the nearest first: [1, 1] where it is the sum of the last two.")
    plus: int = Field(0, description="What is added to that every time.")
    numbered_from: int = Field(1, description="The number its first term has.")
    wanted: int = Field(1, description="The number of the term wanted.")
    remainder_by: int = Field(0, description="Where only the term's remainder is wanted, what it is divided by: 1000 for its last three digits.")


class _HowMany(Form):
    name: str = Field("n", description="What the rule calls the number.")
    rule: str = Field("", description="The rule, written with the name and + - * % ** == != < <= > >= and or not: n % 3 == 0 and n % 5 != 0")
    first: int = 0
    last: int = 0


class _Input(BaseModel):
    name: str = Field(description="A name of letters, as the expression writes it.")
    value: float
    plus_or_minus: float = Field(description="Its standard uncertainty.")


class _HowSure(Form):
    expression: str = Field("", description="How the result is worked out from the inputs: mass * speed**2 / 2")
    inputs: list[_Input] = Field(default_factory=list)


class _Quantity(Form):
    value: float = 0.0
    unit: str = Field("", description="The unit it is in: km/h")
    to: str = Field("", description="The unit it is wanted in: m/s")


def _written_as_mathematics(text: str) -> dict[str, Any] | None:
    """``text`` as a problem of mathematics, where the whole of it is one and says what is to be done with it: a
    calculation to work out, or an equation in one unknown to solve. None where it is words, or leaves that open."""
    from core.reasoning.read_as_mathematics import read_expression

    left, equals, right = text.partition("=")
    try:
        sides = [read_expression(side) for side in ((left, right) if equals else (left,))]
        unknowns = set().union(*(side.free_symbols for side in sides))
    # not a failure: what cannot be read as mathematics is not mathematics.
    except (ValueError, AttributeError):
        return None
    if equals and len(unknowns) == 1:
        return {"do": "solve", "expression": text, "unknown": str(unknowns.pop())}
    # A number by itself asks nothing.
    if not equals and not unknowns and any(mark in text for mark in "+-*/^%("):
        return {"do": "value", "expression": text}
    return None


async def _put_to(engine: str, form: type[Form], concern: Concern) -> Worked | None:
    """What she is thinking about, as a problem for an engine, worked out; None where it is not one. Her model is asked
    to put it only where it is neither held in form already nor written in one."""
    given: Mapping[str, Any] | None = concern.problems.get(engine)
    if given is None and engine == "mathematics":
        given = await asyncio.to_thread(_written_as_mathematics, concern.what.strip())
    if given is not None:
        return await worked_apart(engine, given, within_s=concern.has_s)
    from core.rebuilding.her_model import ask_her_model

    put = await ask_her_model(f"What she is doing: {concern.task}\nWhat she is thinking about: {concern.what}\n"
                              "What the engine is to be given:", form, _FORM_TOKENS)
    if not isinstance(put, Form) or not put.fits:
        return None
    return await worked_apart(engine, put.model_dump(exclude={"fits"}), within_s=concern.has_s)


async def _as_it_is(engine: str, concern: Concern) -> Worked | None:
    """What she is thinking about, given to an engine that reads it as it is."""
    return await worked_apart(engine, {"text": concern.what}, within_s=concern.has_s)


@a_way_she_can("working out mathematics exactly",
               "works out an expression exactly, solves an equation, simplifies, differentiates, integrates, or finds what a long sum comes to by a formula")
async def mathematics(concern: Concern) -> Worked | None:
    return await _put_to("mathematics", _Mathematics, concern)


@a_way_she_can("proving an inequality", "proves whether a limit or bound on quantities follows from other limits on them")
async def inequalities(concern: Concern) -> Worked | None:
    return await _put_to("inequalities", _Inequalities, concern)


@a_way_she_can("checking whether it follows",
               "checks whether the conclusion of an argument follows from its reasons, and where it does not, finds a case that shows it")
async def logic(concern: Concern) -> Worked | None:
    return await _put_to("logic", _Logic, concern)


@a_way_she_can("checking that claims hold together", "finds whether several claims or beliefs contradict one another")
async def together(concern: Concern) -> Worked | None:
    return await _put_to("together", _Together, concern)


@a_way_she_can("working out what fits every rule",
               "works out an arrangement, schedule, seating or assignment that keeps a set of rules, and says whether it is the only one or none does")
async def arrangement(concern: Concern) -> Worked | None:
    return await _put_to("arrangement", _Arrangement, concern)


@a_way_she_can("filling in a grid puzzle", "solves a number grid with blanks, such as a Sudoku, and says whether its answer is the only one")
async def grid(concern: Concern) -> Worked | None:
    return await _as_it_is("grid", concern)


@a_way_she_can("working out how sure a result is", "works out how uncertain a result is from how uncertain each measurement in it is, and which matters most")
async def how_sure(concern: Concern) -> Worked | None:
    return await _put_to("how sure", _HowSure, concern)


@a_way_she_can("converting a quantity", "converts a physical quantity from one unit to another, and says where the two measure different things")
async def quantity(concern: Concern) -> Worked | None:
    return await _put_to("quantity", _Quantity, concern)


@a_way_she_can("solving a game of moves",
               "works out who wins a game two players take turns at, from its rules, and how, or that neither can force a win")
async def game(concern: Concern) -> Worked | None:
    return await _put_to("game", _Game, concern)


@a_way_she_can("counting the ways to make a total",
               "counts the ways to make a total from pieces of given sizes, however large it is, without going through them")
async def total(concern: Concern) -> Worked | None:
    return await _put_to("total", _Total, concern)


@a_way_she_can("working out a far term of a sequence",
               "works out any term, however far on, or its last digits, where each term follows from the few before it")
async def sequence(concern: Concern) -> Worked | None:
    return await _put_to("sequence", _Sequence, concern)


@a_way_she_can("counting the numbers that fit a rule",
               "counts the whole numbers in a range, however long, that fit a rule, such as being divisible by one number and not by another")
async def how_many(concern: Concern) -> Worked | None:
    return await _put_to("how many", _HowMany, concern)


@dataclass(frozen=True)
class Advised:
    """What her model says of something: a view of a consultant's, to be weighed. Nothing here worked it out."""

    says: str

    def __str__(self) -> str:
        return f"advice from her model: {self.says}"


@a_way_she_can("reasoning it through and checking it", "thinks a hard question through several ways and keeps the answer that stands up to checking")
async def reasoned_through(concern: Concern) -> Advised:
    from core.agency.her_reasoning import her_reasoning

    think = her_reasoning(time_budget_s=concern.has_s, origin="invoking_herself")
    return Advised(await think(concern.what, [f"What she is doing: {concern.task}"]))


@a_way_she_can("deliberating on it", "works out what a deep or unclear question is really asking, then thinks it through slowly")
async def deliberated(concern: Concern) -> Advised | None:
    from core.brain.deep_deliberation import get_deep_deliberation

    # Her own thinking gives way to somebody waiting for a reply.
    came = await get_deep_deliberation().deliberate(concern.what, {"task": concern.task}, timeout_s=concern.has_s,
                                                    foreground_request=False)
    says = str(came.answer or "").strip()
    return Advised(says) if says else None
