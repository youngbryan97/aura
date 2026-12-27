"""What each of her exact engines takes, as data: every field of a problem, and what makes one well formed.

A way of hers that works a problem out (core/cognition/her_ways_of_thinking.py) is offered with the form its problem has. Whatever fills
it in, a reader of words or something that already holds the parts, has it checked here before an engine is started.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.reasoning.said_of_all import is_said_of_all
from core.reasoning.what_changes_hands import is_a_change
from core.reasoning.what_is_said import is_a_statement


class Form(BaseModel):
    """What an exact engine takes."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Mathematics(Form):
    do: Literal["value", "solve", "simplify", "differentiate", "integrate", "sum"]
    expression: str = Field(description="The expression, or for solve the equation, every product written with *: 2*x**2 - 3 = 0")
    unknown: str = Field("x", description="The unknown to solve for, or to differentiate, integrate or add up by.")
    first: int = Field(0, description="For sum, the whole number the unknown starts at.")
    last: str = Field("", description="For sum, where the unknown ends: a whole number, or a name such as n.")


class Follows(Form):
    premises: list[str]
    goal: str


class Inequalities(Follows):
    premises: list[str] = Field(description="What is given, each a linear equation or inequality: 2*x + y <= 10")
    goal: str = Field(description="The linear inequality that may follow.")


class Letter(Form):
    letter: str
    says: str = Field(description="What it stands for, as a statement that is true or false.")


class Logic(Follows):
    letters: list[Letter] = Field(description="Each statement, with a letter of its own. One that denies another is ~ and its letter.")
    premises: list[str] = Field(description="What is given, each a formula of the letters with ~ & | ->: p -> q")
    goal: str = Field(description="The formula that may follow, in the same letters.")


class Together(Form):
    letters: list[Letter] = Field(description="Each statement, with a letter of its own. One that denies another is ~ and its letter.")
    claims: list[str] = Field(description="Each claim, a formula of the letters with ~ & | ->: p -> q")


class Unknown(Form):
    name: str = Field(description="A name of letters, as the rules write it.")
    says: str = Field(description="What its number stands for: the seat Ana is in, counted from the left")
    values: list[int] = Field(description="Every whole number it could be.")


class Arrangement(Form):
    unknowns: list[Unknown]
    rules: list[str] = Field(description="Each rule, written of the names with + - * == != < <= > >= and or not abs: abs(ana - ben) == 1")
    all_different: list[list[str]] = Field(default_factory=list, description="Each group of names no two of which are the same number.")


class AskedOfOne(Form):
    name: str = Field("", description="Who or what this part is about, where a question is about several.")
    statement: list[Any] | None = Field(None, description="The statement that may have to hold.")
    who: str = Field("", description="Whoever's place is asked, where that is what is asked.")

    @model_validator(mode="after")
    def one_thing_asked(self) -> AskedOfOne:
        if bool(self.who) == (self.statement is not None) or self.statement is not None and not is_a_statement(self.statement):
            raise ValueError("a part of a question asks whether one statement holds, or where one of them stands")
        return self


class AskedOfThem(Form):
    words: str
    parts: list[AskedOfOne] = Field(min_length=1)


class Statements(Form):
    places: int = Field(0, ge=0, le=64, description="How many places there are in the order they stand in, 0 where there is none.")
    ring: bool = Field(False, description="Whether the last place is beside the first.")
    apart: list[list[str]] = Field(default_factory=list, description="Each list of descriptions no two of which are of one of them.")
    claims: list[list[Any]] = Field(min_length=1, description="What is said, each a statement as core/reasoning/what_is_said.py has it.")
    asked: list[AskedOfThem] = Field(min_length=1)
    all_read: bool = Field(True, description="Whether every statement there was is among them.")

    @model_validator(mode="after")
    def each_is_a_statement(self) -> Statements:
        if not all(map(is_a_statement, self.claims)):
            raise ValueError("what is said is given as statements")
        return self


class AskedPlainly(Form):
    words: str
    answers: dict[str, str] = Field(description="How each answer is said: for yes and for no, or for the place of each option from 1.")
    kind: Literal["follows", "whether", "of them all", "must", "cannot", "may"] = Field(description="Whether an argument holds, whether something is so, or so of a whole kind, or "
                                                                         "which option has to be so, cannot be so or may be so.")
    goals: list[list[list[Any]]] = Field(min_length=1, description="What has to be so for a yes, in each way it can be taken; one such list for each option.")


class PlainStatements(Form):
    line: list[str] = Field(default_factory=list, description="Everyone who stands in the order the statements give places in.")
    stated: list[list[list[Any]]] = Field(min_length=1, description="Each statement in every way it can be taken, as core/reasoning/said_of_all.py has it.")
    asked: list[AskedPlainly] = Field(min_length=1)
    all_read: bool = Field(True, description="Whether every statement there was is among them.")

    @model_validator(mode="after")
    def each_is_a_statement(self) -> PlainStatements:
        taken = [*self.stated, *(ways for one in self.asked for ways in one.goals)]
        if not all(ways and all(map(is_said_of_all, ways)) for ways in taken):
            raise ValueError("what is said is given as statements")
        return self


class Case(Form):
    when: str = Field("", description="The condition, as mathematics, or empty for what holds otherwise.")
    then: str


class Definition(Form):
    written: str = Field(description="What is defined, with its own letters: a # b, f(x, y), or a name such as A.")
    cases: list[Case] = Field(min_length=1, description="What it comes to, the last under no condition.")


class Definitions(Form):
    definitions: list[Definition] = Field(min_length=1)
    examples: list[list[str]] = Field(default_factory=list, description="Pairs of lines given as equal, which have to come out so.")
    asked: list[str] = Field(min_length=1, description="Each line whose value is wanted.")


class Holds(Form):
    who: str
    what: list[str] = Field(description="Each thing this one holds before anything changes.")


class WhoOrWhat(Form):
    who: str = Field("", description="Whose things are asked for, or empty where it is asked who has the thing.")
    what: str = Field("", description="The thing asked after, or empty where it is asked what one holds.")
    when: Literal["start", "end"] | Annotated[int, Field(strict=True, ge=0)] = "end"


class ChangesOfHands(Form):
    held: list[Holds] = Field(min_length=1)
    changes: list[list[Any]] = Field(min_length=1, description="In order, each a change as core/reasoning/what_changes_hands.py has it.")
    asked: list[WhoOrWhat] = Field(min_length=1)

    @model_validator(mode="after")
    def each_is_a_change(self) -> ChangesOfHands:
        if not all(map(is_a_change, self.changes)) or not all(one.who or one.what for one in self.asked):
            raise ValueError("what happened is given as changes, and a question names somebody or something")
        if any(type(one.when) is int and one.when > len(self.changes) for one in self.asked):
            raise ValueError("The question names a point outside the stated changes.")
        return self


class HeldThings(Form):
    who: str
    what: str = Field(description="What it is, in the plural.")
    count: int = Field(ge=0)


class KindsAsked(Form):
    who: str = Field("", description="Whose things are counted, or empty for everybody's.")
    kinds: list[list[str]] = Field(min_length=1, description="Each kind counted, by any of its names.")
    by_its_article: dict[str, int] = Field({}, description="Where in the kinds an article of her library puts a thing whose word is in no dictionary, or means two things.")
    how: Literal["together", "apart"] = "together"

    @model_validator(mode="after")
    def two_are_told_apart(self) -> KindsAsked:
        if not all(self.kinds) or self.how == "apart" and len(self.kinds) != 2:
            raise ValueError("a kind has a name, and a difference is between two of them")
        return self


class CountOfAKind(Form):
    held: list[HeldThings] = Field(min_length=1)
    asked: list[KindsAsked] = Field(min_length=1)


class Piece(Form):
    name: str
    size: int
    at_most: int | None = Field(None, description="How many of it there are, where it can run out.")


class Total(Form):
    total: int
    pieces: list[Piece] = Field(description="Each kind of piece a total can be made from.")
    in_order: bool = Field(False, description="Whether the same pieces in another order are another way.")
    remainder_by: int = Field(0, description="Where only the count's remainder is wanted, what it is divided by: 1000 for its last three digits.")


class Sequence(Form):
    first_terms: list[int] = Field(description="As many of its first terms as each later one is worked out from.")
    times_those_before: list[int] = Field(description="How many times each of the terms before it a term is, the nearest first: [1, 1] where it is the sum of the last two.")
    plus: int = Field(0, description="What is added to that every time.")
    numbered_from: int = Field(1, description="The number its first term has.")
    wanted: int = Field(description="The number of the term wanted.")
    remainder_by: int = Field(0, description="Where only the term's remainder is wanted, what it is divided by: 1000 for its last three digits.")


class HowMany(Form):
    name: str = Field("n", description="What the rule calls the number.")
    rule: str = Field(description="The rule, written with the name and + - * % ** == != < <= > >= and or not: n % 3 == 0 and n % 5 != 0")
    first: int
    last: int


class Input(Form):
    name: str = Field(description="A name of letters, as the expression writes it.")
    value: float
    plus_or_minus: float = Field(description="Its standard uncertainty.")


class HowSure(Form):
    expression: str = Field(description="How the result is worked out from the inputs: mass * speed**2 / 2")
    inputs: list[Input]


class Quantity(Form):
    value: int | float
    unit: str = Field(description="The unit it is in: km/h")
    to: str = Field(description="The unit it is wanted in: m/s")


class Grid(Form):
    rows: list[list[int]] = Field(min_length=4, max_length=9)


class GameVariable(Form):
    name: str
    starts: int
    least: int
    most: int


class GameChange(Form):
    number: str
    by: int


class GameMove(Form):
    name: str
    changes: list[GameChange]
    fewest: int
    most: int


class Game(Form):
    numbers: list[GameVariable]
    moves: list[GameMove]
    stuck_loses: bool


class BoundedInput(Form):
    lower: int | str
    upper: int | str
    unit: str


class QuantityGuarantee(Form):
    relation: Literal["<", "<=", "=", "!=", ">=", ">"]
    value: int | str
    unit: str


class QuantityBounds(Form):
    expression: str
    inputs: dict[str, BoundedInput] = Field(min_length=1, max_length=64)
    to: str
    guarantee: QuantityGuarantee | None = None


class PythonSyntax(Form):
    source: str = Field(min_length=1)


class ObservedExample(Form):
    inputs: list[int | list[int]] = Field(min_length=1, max_length=8)
    output: int | list[int]


class ObservationChoice(Form):
    support: list[ObservedExample] = Field(max_length=23)
    probes: list[list[int | list[int]]] = Field(min_length=1, max_length=24)
    depth: int = Field(default=2, ge=1, le=3)
    observations_left: int = Field(default=1, ge=1, le=24)
    probe_costs: list[int] | None = Field(default=None, min_length=1, max_length=24)
    observation_budget: int | None = Field(default=None, ge=0, le=2**31 - 1)
