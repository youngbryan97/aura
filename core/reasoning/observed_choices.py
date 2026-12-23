"""Recover a perfect-information problem from separately stated facts.

A choice, its objective and the expression being scored may occur in any
order. Recover the order from the named inputs available at each choice.
Only a complete chain of observed prefixes licenses a sequential proof.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.formal_clauses import formal_clauses

_NAME = r"[A-Za-z][A-Za-z0-9_]{0,31}"
# An indefinite or quantified noun phrase needs its own binding and
# scope. Treating it as an identifier can reverse a negative assertion.
_QUANTIFIED = r"(?:(?:some|any|every|no)(?:one|body|thing)?|neither|either|none|each|both|all|whoever|who)"
_AGENT = rf"(?P<agent>(?!{_QUANTIFIED}\b){_NAME})"
_TARGET = rf"(?:the )?(?P<target>{_NAME})"
_OP = r"(?P<direction>max|min)imi[sz]e"
_LIST = rf"{_NAME}(?:(?:, |,? and ){_NAME})*"
_OBSERVATION = r"(?:after seeing|after observing|knowing)"
_CHOOSE = rf"{_AGENT} (?:chooses|picks|selects) (?:an |the )?integer (?P<variable>{_NAME})"
_BOUNDS = r"from (?P<low>-?\d{1,24}) (?:to|through) (?P<high>-?\d{1,24})(?:,? inclusive)?"
_GOAL = rf"to {_OP} {_TARGET}"
_MOVE = re.compile(
    rf"(?:{_OBSERVATION} (?P<prior>{_LIST}),? )?{_CHOOSE} {_BOUNDS}"
    rf"(?: {_OBSERVATION} (?P<later>{_LIST}))?(?: {_GOAL})?", re.I | re.ASCII,
)
_PURPOSE = re.compile(rf"{_AGENT} (?:(?:aims|wants|tries) to {_OP}|(?P<verb>max|min)imi[sz]es) {_TARGET}", re.I | re.ASCII)
_DEFINITION = re.compile(rf"{_TARGET} (?:is|equals|=) (?P<expression>.+)", re.I | re.ASCII)
_ASK = re.compile(
    rf"what(?: is|['’]s) (?:the value of )?{_TARGET} (?:under|with|assuming) optimal play", re.I | re.ASCII,
)
_OPERATION = {"plus": "+", "minus": "-", "times": "*"}
_WORD_OPERATOR = re.compile(r"\b(?:plus|minus|times)\b", re.I)


@dataclass(frozen=True, slots=True)
class Choice:
    participant: str
    name: str
    low: int
    high: int
    sees: frozenset[str]
    span: tuple[int, int]


@dataclass(frozen=True, slots=True)
class ChoiceReading:
    order: tuple[Choice, ...]
    directions: tuple[str, ...]
    target: str
    repairs: tuple[tuple[int, int, int], ...]
    expression: str
    # Each obligation is traceable back to the original message.
    sources: tuple[tuple[str, int, int], ...]

    def explain_order(self) -> str:
        rows = []
        for item, direction in zip(self.order, self.directions, strict=True):
            objective = "maximizes" if direction == "max" else "minimizes"
            rows.append(f"{item.participant} chooses `{item.name}` ({item.low} to {item.high}) and {objective} the {self.target}")
        return " → ".join(rows) + "."

    def notation(self) -> str:
        prefix = " ".join(
            f"{direction} {item.name} in [{item.low}, {item.high}]"
            for item, direction in zip(self.order, self.directions, strict=True)
        )
        return f"{prefix}: {self.expression}"


def could_describe_choices(text: str) -> bool:
    """Cheap scheduling only. Every clause still has to be consumed."""
    return len(text) <= 4096 and "?" in text and bool(re.search(r"\boptimal\s+play\b", text, re.I))


def _expression(text: str, names: set[str]) -> str | None:
    if not re.fullmatch(r"[A-Za-z0-9_ ()*+×−^-]+", text):
        return None
    if any(name.lower() in _OPERATION for name in names):
        return None
    if _WORD_OPERATOR.search(text):
        # Avoid imposing symbolic precedence on spoken grouping.
        if any(text[match.start()-1:match.start()] != " " or text[match.end():match.end()+1] != " "
               for match in _WORD_OPERATOR.finditer(text)):
            return None
        text = _WORD_OPERATOR.sub(lambda m: _OPERATION[m[0].lower()], text)
        if re.search(r"[*×^]", text) and re.search(r"[+−-]", text):
            return None
    # Converting two adjacent multiplication signs would turn them
    # into a power in the notation compiler. Do not merge operators.
    if re.search(r"[+*×^−-] *[+*×^−-]", text):
        return None
    # Numeric prefixes such as 0xff must never stand in for a variable.
    if re.search(r"(?<![A-Za-z0-9_])[0-9]+[a-zA-Z_]", text):
        return None
    symbols = set(re.findall(_NAME, text))
    if symbols != names:
        return None
    return text


def read_choices(text: str) -> ChoiceReading | None:
    if not could_describe_choices(text):
        return None
    repairs = []
    goals: dict[str, str] = {}
    moves: dict[str, Choice] = {}
    targets = set()
    sources = []
    expression = None
    asked = False
    for clause in formal_clauses(text, limit=100):
        words, span = clause.words, clause.span
        if clause.ending == "!" or (clause.repairs and not _MOVE.fullmatch(words)):
            return None
        repairs.extend(clause.repairs)
        if clause.ending == "?":
            question = _ASK.fullmatch(words)
            if asked or not question:
                return None
            targets.add(question["target"].casefold())
            sources.append(("question", *span))
            asked = True
            continue
        move = _MOVE.fullmatch(words)
        if move:
            earlier, later = move["prior"], move["later"]
            if earlier and later:
                return None
            observed = re.split(r",? and |, ", earlier or later, flags=re.I) if earlier or later else []
            name = move["variable"]
            low, high = int(move["low"]), int(move["high"])
            if low > high or name in moves or len(set(observed)) != len(observed):
                return None
            moves[name] = Choice(move["agent"], name, low, high, frozenset(observed), span)
            sources.append(("choice", *span))
            if not move["direction"]:
                continue
        purpose = move or _PURPOSE.fullmatch(words)
        if purpose:
            person = purpose["agent"].casefold()
            if person in goals:
                return None
            goals[person] = (purpose["direction"] or purpose["verb"]).lower()
            targets.add(purpose["target"].casefold())
            sources.append(("objective", *span))
            continue
        definition = _DEFINITION.fullmatch(words)
        if not definition or expression is not None:
            return None
        expression = definition["expression"]
        targets.add(definition["target"].casefold())
        sources.append(("payoff", *span))

    if not asked or not expression or len(targets) != 1 or not 1 <= len(moves) <= 48:
        return None
    if {item.participant.casefold() for item in moves.values()} != goals.keys():
        return None
    target, = targets
    if len({key.casefold() for key in moves}) != len(moves) or target in {key.casefold() for key in moves}:
        return None
    order = tuple(sorted(moves.values(), key=lambda item: len(item.sees)))
    earlier_names: set[str] = set()
    for item in order:
        if item.sees != earlier_names:
            return None
        earlier_names.add(item.name)
    payoff = _expression(expression, earlier_names)
    if not payoff:
        return None
    directions = tuple(goals[item.participant.casefold()] for item in order)
    return ChoiceReading(order, directions, target, tuple(repairs), payoff, tuple(sources))
