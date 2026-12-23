"""Definitions a text gives and the value it asks for, read from its words for the engine that works them out.

"$a # b$ equals $a*b$ if $a > b$, and $b$ otherwise", "let f(x) = 2x + 3", "we use $a <p><q> b$ to denote $(a p b) q b$" and "let
A = 3 # 4" are definitions (core/reasoning/defined_operations.py says what may be defined). "What is f(A)?" asks for a value.

- A sentence is read to its last word or it is not read. One that was not, and that could change what something means, leaves the
  whole of it to somebody else.
- A line between numbers that a text gives as an example ("$4 # 5$ means $4 * 5$") defines nothing. It has to come out true by the
  definitions as they were read, and where it does not they were misread.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.reasoning.defined_operations import FUNCTIONS, Defined, UnreadError

__all__ = ["Definitions", "value_text", "what_is_defined"]

_MATHEMATICS = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.DOTALL)
_PIECES = re.compile(r"\n|[A-Za-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\sA-Za-z0-9]")
_NAMED = re.compile(r"\s*(?:let|define|set)\s+([A-Za-z](?:_\d+)?(?:\([a-z](?:\s*,\s*[a-z])*\))?)\s*(?:=|be|as|equal)\s+(?=\S)", re.IGNORECASE)
#: Words that say something is given its meaning, those that lead up to it, those that ask for a value, and those that only say
#: that definitions follow. A sentence with any other word in it says more than this reads.
_MEANS = frozenset({"equals", "equal", "is", "are", "be", "means", "mean", "denotes", "denote", "to", "as", "by", "defined", "given",
                    "represents", "represent", "stands", "for"})
_LEADS = frozenset({
    "define", "let", "if", "suppose", "given", "that", "the", "a", "an", "new", "operation", "operator", "function", "binary", "for",
    "brevity", "short", "we", "use", "write", "example", "instance", "and", "all", "any", "every", "each", "real", "number", "numbers",
    "integers", "here", "where", "symbol", "notation", "also", "then",
})
_ASKS = frozenset({"compute", "find", "evaluate", "calculate", "determine", "what", "whats", "is", "are", "the", "value", "of", "result",
                   "please", "then", "now", "and", "give", "me", "work", "out", "does", "equal"})
_ASKING = frozenset({"compute", "find", "evaluate", "calculate", "determine", "what", "whats", "work", "give"})
_INTRODUCES = frozenset({"consider", "following", "new", "operation", "operations", "definition", "definitions", "function", "functions",
                         "below", "these", "the", "are", "is", "given", "defined", "as", "follows", "here", "some", "with", "use", "using"})
_BETWEEN_CASES = frozenset({",", ";", "and", "it", "else", "or"})
#: What the short names of functions stand for, where a text says so.
_STANDS_FOR = {"gcd": "greatest common divisor", "lcm": "least common multiple", "min": "minimum", "max": "maximum"}


@dataclass(slots=True)
class Definitions:
    """What a text defines, the examples it gives of it, what it asks and where, and the sentences these were read from."""

    definitions: list[dict[str, Any]] = field(default_factory=list)
    examples: list[list[str]] = field(default_factory=list)
    asked: list[tuple[tuple[int, int], str]] = field(default_factory=list)
    premises: list[str] = field(default_factory=list)

    def problem(self) -> dict[str, Any]:
        return {"definitions": self.definitions, "examples": self.examples, "asked": [written for _, written in self.asked]}


@dataclass(frozen=True, slots=True)
class _Piece:
    text: str
    start: int
    stop: int
    mathematics: bool = False

    @property
    def low(self) -> str:
        return "" if self.mathematics else self.text.lower()


def _in_figures(written: str) -> str:
    """``written`` with its numbers in figures: "three" is 3."""
    from core.voice.duplex.spoken_form import two_digit_cardinal

    def figures(hit: re.Match[str]) -> str:
        number = None if hit[0].lower() in FUNCTIONS else two_digit_cardinal(hit[0])
        return hit[0] if number is None else str(number)

    return re.sub(r"(?<![\\A-Za-z])[A-Za-z]{3,}", figures, written).strip()


def _pieces(text: str, start: int, stop: int) -> list[_Piece]:
    found, at = [], start
    for hit in (*_MATHEMATICS.finditer(text, start, stop), None):
        until = hit.start() if hit is not None else stop
        found.extend(_Piece(one[0], one.start(), one.end()) for one in _PIECES.finditer(text, at, until))
        if hit is None:
            break
        inside = next(group for group in hit.groups() if group is not None)
        found.append(_Piece(_in_figures(inside.strip().rstrip(".,")), hit.start(), hit.end(), True))
        at = hit.end()
    return found


def _sentences(text: str) -> Iterator[tuple[str | None, int, int]]:
    """The sentences of ``text``, and for one that gives a name a value in plain marks ("Let A = (3 ! 4) # 2.") the name. Its own
    marks may be ends of sentences elsewhere, so it runs to the end of its line."""
    for line in re.finditer(r"[^\n]+", text):
        if "$" not in line[0] and (named := _NAMED.match(line[0])) is not None:
            yield named[1], line.start() + named.end(), line.end()
            continue
        pieces, first = _pieces(text, line.start(), line.end()), 0
        for at, piece in enumerate(pieces):
            if piece.text in (".", "?", "!") and not piece.mathematics or at + 1 == len(pieces):
                yield None, pieces[first].start, piece.stop
                first = at + 1


def _condition(pieces: Sequence[_Piece]) -> str | None:
    """"$a > b$", "$a$ is even", "either $a$ or $b$ is prime", as one line of mathematics."""
    pieces = [piece for piece in pieces if piece.low not in (",", "either", "both", "a", "an")]
    if len(pieces) == 1 and pieces[0].mathematics:
        return pieces[0].text
    is_at = next((at for at, piece in enumerate(pieces) if piece.low in ("is", "are")), None)
    if is_at is None or len(pieces) < is_at + 2:
        return None
    denied = pieces[is_at + 1].low == "not"
    said = [piece.low for piece in pieces[is_at + 1 + denied:] if piece.low != "number"]
    whom, joints = pieces[:is_at:2], [piece.low for piece in pieces[1:is_at:2]]
    if len(said) != 1 or FUNCTIONS.get(said[0], (0,))[0] != 1 or said[0] == "abs" or not whom or not all(one.mathematics for one in whom):
        return None
    if len(whom) != len(joints) + 1 or len(set(joints)) > 1 or not set(joints) <= {"and", "or"} or denied and joints:
        return None
    return f" {joints[0] if joints else 'and'} ".join(f"{'not ' if denied else ''}{said[0]}({one.text})" for one in whom)


def _cases(pieces: Sequence[_Piece]) -> tuple[list[dict[str, str]], int] | None:
    """"$x$ if $a > b$; otherwise, it equals $y$", and how many pieces it took."""
    cases: list[dict[str, str]] = []
    at = 0
    while at < len(pieces):
        begins = at
        otherwise = False
        while at < len(pieces) and not pieces[at].mathematics and cases and (
                pieces[at].low in _BETWEEN_CASES or pieces[at].low == "otherwise" or pieces[at].low in _MEANS):
            otherwise |= pieces[at].low == "otherwise"
            at += 1
        if at >= len(pieces) or not pieces[at].mathematics or cases and not cases[-1]["when"]:
            return (cases, begins) if cases else None
        value = pieces[at].text
        at += 1
        if at < len(pieces) and pieces[at].low == "otherwise":
            otherwise = True
            at += 1
        if not otherwise and at + 1 < len(pieces) and pieces[at].low in ("if", "when", "where") and (
                pieces[at + 1].low not in _STANDS_FOR):
            # The condition ends at what comes next: a mark, "and" before the next value, or the end.
            for stop in range(at + 2, len(pieces) + 1):
                whole = _condition(pieces[at + 1:stop])
                if whole is not None and (stop == len(pieces) or pieces[stop].low in _BETWEEN_CASES and not (
                        pieces[stop].low in ("or", "and") and _condition(pieces[at + 1:stop + 1 + _to_the_end(pieces[stop + 1:])]))):
                    cases.append({"when": whole, "then": value})
                    at = stop
                    break
            else:
                return None
        elif cases and not otherwise:
            return cases, begins
        else:
            cases.append({"when": "", "then": value})
    return (cases, at) if cases else None


def _to_the_end(pieces: Sequence[_Piece]) -> int:
    """How far a list of values that share one condition may still run: to the word after its "is"."""
    is_at = next((at for at, piece in enumerate(pieces[:4]) if piece.low in ("is", "are")), None)
    return 0 if is_at is None else is_at + 2


def _divided(written: str) -> tuple[str, str] | None:
    """The two sides of a line with one equals sign outside every bracket."""
    depth, found = 0, []
    for at, mark in enumerate(written):
        depth += (mark in "({") - (mark in ")}")
        if mark == "=" and depth == 0 and written[at - 1:at] not in ("<", ">", "!", "=") and written[at + 1:at + 2] != "=":
            found.append(at)
    return (written[:found[0]].strip(), written[found[0] + 1:].strip()) if len(found) == 1 else None


def _means(pieces: Sequence[_Piece], said: Definitions) -> int | None:
    """Reads "X means Y" from the start of ``pieces`` into ``said``, and says how many it took."""
    at = 0
    while at < len(pieces) and (pieces[at].low in _LEADS | _INTRODUCES or pieces[at].low in (",", ":")):
        at += 1
    if at >= len(pieces) or not pieces[at].mathematics:
        return None
    what = pieces[at].text
    at += 1
    if (sides := _divided(what)) is not None and (at == len(pieces) or pieces[at].low not in _MEANS):
        what, cases = sides[0], [{"when": "", "then": sides[1]}]
    else:
        began = at
        while at < len(pieces) and pieces[at].low in _MEANS:
            at += 1
        read = _cases(pieces[at:]) if at > began else None
        if read is None:
            return None
        cases, took = read
        # "f(x) is defined by f(x) = 2x" says f(x) again before what it is. Read as it stands, f(x) would be defined by itself.
        cases = [{**case, "then": again[1]} if (again := _divided(case["then"])) is not None and again[0] == what.strip() else case
                 for case in cases]
        at += took
    if re.search(r"\d", re.sub(r"_\d+|<\w+>", "", what)) or not re.search("[A-Za-z]", what):
        if len(cases) > 1:
            return None
        said.examples.append([what, cases[0]["then"]])
    else:
        said.definitions.append({"written": what, "cases": cases})
    return at


def _a_gloss(pieces: Sequence[_Piece]) -> bool:
    """Whether ``pieces`` only say what a known short name stands for: "where gcd stands for greatest common divisor"."""
    words = [piece.low for piece in pieces if piece.text != ","]
    words = words[1:] if words[:1] == ["where"] else words
    return len(words) > 3 and words[0] in _STANDS_FOR and set(words[1:3]) <= _MEANS and " ".join(
        word for word in words[1:] if word not in _MEANS and word != "the") == _STANDS_FOR[words[0]]


def _asked(text: str, pieces: Sequence[_Piece], stop: int) -> tuple[tuple[int, int], str] | None:
    """What a sentence asks the value of, where it asks for that and nothing else."""
    at = 0
    while at < len(pieces) and pieces[at].low in _ASKS:
        at += 1
    if at == 0 or at == len(pieces) or not {piece.low for piece in pieces[:at]} & _ASKING:
        return None
    if pieces[at].mathematics:
        written = pieces[at].text if at + 1 == len(pieces) else ""
    else:
        written = "" if any(piece.mathematics for piece in pieces[at:]) else _in_figures(text[pieces[at].start:pieces[-1].stop])
    return ((pieces[0].start, stop), written) if written else None


@functools.lru_cache(maxsize=8)
def what_is_defined(request: str) -> Definitions | None:
    """The definitions in ``request`` and the value asked by them; None where it has none, or says more of them than was read."""
    if not re.search(r"=|\b(?:equals|means|denotes?|defined?|let)\b", request, re.IGNORECASE):
        return None
    said, left = Definitions(), []
    for name, start, stop in _sentences(request):
        words = request[start:stop].strip()
        if name is not None:
            said.definitions.append({"written": name, "cases": [{"when": "", "then": _in_figures(words.rstrip("."))}]})
            said.premises.append(request[request.rfind("\n", 0, start) + 1:stop].strip())
            continue
        pieces = [piece for piece in _pieces(request, start, stop) if piece.text not in (".", "?", "!") or piece.mathematics]
        if not pieces:
            continue
        before, at = (len(said.definitions), len(said.examples)), 0
        while at < len(pieces) and (took := _means(pieces[at:], said)) is not None:
            at += took
        while at < len(pieces) and pieces[at].low in (",", ";"):
            at += 1
        if at == len(pieces) or _a_gloss(pieces[at:]):
            said.premises.append(words)
        elif (asked := _asked(request, pieces[at:], pieces[-1].stop)) is not None:
            said.asked.append(asked)
        else:
            del said.definitions[before[0]:], said.examples[before[1]:]
            left.append((words, pieces))
    if not said.definitions or not said.asked or any(_could_matter(words, pieces, said) for words, pieces in left):
        return None
    return said


def _could_matter(words: str, pieces: Sequence[_Piece], said: Definitions) -> bool:
    """Whether a sentence that was not read could change what something means. One about the form of the answer cannot, nor can
    one that says only that definitions follow."""
    lows = {piece.low for piece in pieces if piece.text[0].isalnum()}
    if any(piece.mathematics for piece in pieces):
        return True
    return not (lows & {"answer", "answers"} and not lows & {"operation", "operations", "modulo"} or lows <= _INTRODUCES)


def value_text(value: Any) -> str:
    """A value as it is written: a whole number, a fraction in its lowest terms, or whether something is so."""
    return ("true" if value else "false") if isinstance(value, bool) else str(value)


def worked_out(given: dict[str, Any]) -> list[str]:
    """The value of each line ``given`` asks for. ``UnreadError`` where an example it gives does not come out as it says, and where
    what it defines never comes to an end."""
    defined = Defined(given["definitions"])
    try:
        for one, other in given["examples"]:
            if defined.value(one) != defined.value(other):
                raise UnreadError(f"the example {one!r} does not come out as it is given")
        return [value_text(defined.value(_in_figures(written))) for written in given["asked"]]
    except RecursionError as why:
        raise UnreadError("a definition goes round and round") from why
