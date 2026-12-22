"""Values worked out from operations, functions and names that somebody has defined.

"Let a # b be a*b + 1", "f(x) = 2x + 3 when x is even, and x otherwise" and "let A = (3 # 4) - 2" each give a meaning to something
that has none of its own. What a text defines it may use in the next definition, and what is asked is worked out from them all.

A definition is plain data, so that it can be put to a process of its own: ``written`` is what is defined, with its own letters
("a # b", "f(x, y)", "A"), and ``cases`` is what it comes to, each under its condition and the last one under none.
``a <p><q> b`` defines what two operations written one after the other come to, whatever they are.

- Every number is an exact fraction.
- What a line means where it could be read two ways ("2 # 3 + 1": which first?) is not guessed. ``UnreadError`` is raised.
- Work is bounded by ``STEPS``, so a definition that goes round in a circle ends.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

__all__ = ["Defined", "UnreadError"]

#: How much is worked out before it is given up, in operations. The largest of 180 public problems of this kind takes 6,000.
STEPS = 400_000
#: The most digits a number may come to.
DIGITS = 4000
_NAME = re.compile(r"[A-Za-z]+(?:_\d+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_COMMAND = re.compile(r"\\[A-Za-z]+")
_SUMS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b}
_PRODUCTS = {"*": lambda a, b: a * b, "/": lambda a, b: a / b, "×": lambda a, b: a * b, "÷": lambda a, b: a / b,
             "·": lambda a, b: a * b, "%": lambda a, b: a % b}
_ORDER: dict[str, Callable[[Any, Any], bool]] = {
    "<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "≤": lambda a, b: a <= b,
    "≥": lambda a, b: a >= b, "=": lambda a, b: a == b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b, "≠": lambda a, b: a != b,
}
_COMMANDS = {r"\cdot": "*", r"\times": "*", r"\div": "/", r"\le": "<=", r"\leq": "<=", r"\ge": ">=", r"\geq": ">=", r"\ne": "!=",
             r"\neq": "!=", r"\left": "", r"\right": "", r"\dfrac": r"\frac", r"\tfrac": r"\frac", r"\min": "min", r"\max": "max",
             r"\gcd": "gcd", r"\text": "", r"\,": "", r"\!": "", r"\ ": " "}


_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
_CERTAIN_BELOW = 3_317_044_064_679_887_385_961_981


class UnreadError(ValueError):
    """What is written has no one meaning here."""


def _whole(*values: Any) -> tuple[int, ...]:
    if any(not isinstance(value, Fraction) or value.denominator != 1 for value in values):
        raise UnreadError("this is defined for whole numbers")
    return tuple(int(value) for value in values)


def _is_prime(value: Fraction) -> bool:
    if value.denominator != 1 or value < 2:
        return False
    number = int(value)
    if number in _WITNESSES:
        return True
    if any(number % small == 0 for small in _WITNESSES):
        return False
    if number >= _CERTAIN_BELOW:
        raise UnreadError("too large a number to be sure of")
    # Miller and Rabin's test, which is certain below this bound with these witnesses (Sorenson and Webster, 2017).
    odd, halved = number - 1, 0
    while odd % 2 == 0:
        odd, halved = odd // 2, halved + 1
    for witness in _WITNESSES:
        seen = pow(witness, odd, number)
        if seen in (1, number - 1):
            continue
        for _ in range(halved - 1):
            seen = seen * seen % number
            if seen == number - 1:
                break
        else:
            return False
    return True


#: Functions every reader of mathematics knows, and how many values each takes (None for any number of them).
FUNCTIONS: dict[str, tuple[int | None, Callable[..., Any]]] = {
    "min": (None, min), "max": (None, max), "abs": (1, abs), "gcd": (None, lambda *v: Fraction(math.gcd(*_whole(*v)))),
    "lcm": (None, lambda *v: Fraction(math.lcm(*_whole(*v)))), "prime": (1, _is_prime),
    "even": (1, lambda v: v.denominator == 1 and v % 2 == 0), "odd": (1, lambda v: v.denominator == 1 and v % 2 == 1),
    "integer": (1, lambda v: v.denominator == 1), "positive": (1, lambda v: v > 0), "negative": (1, lambda v: v < 0),
}


def _plain(text: str) -> str:
    """``text`` with the marks of typeset mathematics written as ordinary ones."""
    for command, plain in sorted(_COMMANDS.items(), key=lambda one: -len(one[0])):
        text = re.sub(re.escape(command) + (r"(?![A-Za-z])" if command[-1].isalpha() else ""), lambda _hit, plain=plain: plain, text)
    fraction = re.compile(r"\\frac\s*(\{(?:[^{}]|\{[^{}]*\})*\})\s*(\{(?:[^{}]|\{[^{}]*\})*\})")
    while (hit := fraction.search(text)) is not None:
        text = f"{text[:hit.start()]}(({hit[1][1:-1]})/({hit[2][1:-1]})){text[hit.end():]}"
    if "\\" in text or "^{" in text:
        # In plain marks "**" may be two operations written together, so only typeset lines have it for a power.
        text = text.replace("{", "(").replace("}", ")").replace("**", "^")
    return text.replace("−", "-")


class _Written:
    """One line of mathematics, read by descent into a tree of tuples."""

    def __init__(self, text: str, symbols: Sequence[str], letters: Sequence[str], joined: bool) -> None:
        self.text, self.letters, self.joined = text, frozenset(letters), joined
        self.symbols = tuple(sorted(symbols, key=len, reverse=True))
        self.at, self.bars = 0, 0

    def read(self) -> Any:
        tree = self._either()
        self._space()
        if self.at < len(self.text):
            raise UnreadError(f"nothing reads {self.text[self.at:self.at + 12]!r}")
        return tree

    def _space(self) -> None:
        while self.at < len(self.text) and self.text[self.at].isspace():
            self.at += 1

    def _word(self, word: str) -> bool:
        self._space()
        hit = _NAME.match(self.text, self.at)
        if hit is None or hit[0].lower() != word:
            return False
        self.at = hit.end()
        return True

    def _either(self) -> Any:
        parts = [self._both()]
        while self._word("or"):
            parts.append(self._both())
        return parts[0] if len(parts) == 1 else ("or", parts)

    def _both(self) -> Any:
        parts = [self._not()]
        while self._word("and"):
            parts.append(self._not())
        return parts[0] if len(parts) == 1 else ("and", parts)

    def _not(self) -> Any:
        return ("not", self._not()) if self._word("not") else self._compared()

    def _compared(self) -> Any:
        terms, marks = [self._chain()], []
        while (mark := self._mark(_ORDER)) is not None:
            marks.append(mark)
            terms.append(self._chain())
        return terms[0] if not marks else ("order", marks, terms)

    def _mark(self, among: Mapping[str, Any]) -> str | None:
        run = self._run()
        if run in among and run not in self.symbols:
            self.at += len(run)
            return run
        return None

    def _run(self) -> str:
        """The marks written together after a value, up to a space, a letter, a digit or a bracket."""
        self._space()
        if (command := _COMMAND.match(self.text, self.at)) is not None:
            return command[0]
        stop = self.at
        while stop < len(self.text) and not (self.text[stop].isalnum() or self.text[stop].isspace() or self.text[stop] in "(),\\"):
            stop += 1
        run = self.text[self.at:stop]
        return run[:run.index("|")] if self.bars and "|" in run and not any("|" in symbol for symbol in self.symbols) else run

    def _operations(self, run: str) -> list[str] | None:
        """The operations ``run`` is made of, in the one way that takes fewest; None where there is none, or two such ways."""
        known = {*self.symbols, *_SUMS, *_PRODUCTS, "^"}
        ways: list[list[list[str]]] = [[[]]] + [[] for _ in run]
        for stop in range(1, len(run) + 1):
            found = [[*way, run[start:stop]] for start in range(stop) if run[start:stop] in known for way in ways[start]]
            fewest = min(map(len, found), default=0)
            ways[stop] = [way for way in found if len(way) == fewest][:2]
        return ways[-1][0] if len(ways[-1]) == 1 and run else None

    def _operation(self) -> str | None:
        """The operation written here, or None where a value ends the line, a bracket or a comparison."""
        before = self.at
        run = self._run()
        if not run or run in _ORDER and run not in self.symbols:
            self.at = before
            return None
        close = self.at + len(run)
        # In "3*-2" the last mark belongs to the number after it.
        signed = close < len(self.text) and not self.text[close].isspace() and run[-1] == "-" and len(run) > 1
        if signed and run not in self.symbols:
            without = self._operations(run[:-1])
            if self.joined and self._operations(run) is not None and without is not None:
                raise UnreadError(f"{run!r} before a number is two operations or one and a sign")
            if without is not None:
                run, close = run[:-1], close - 1
        found = [run] if run in self.symbols else self._operations(run)
        if found is None or len(found) > 1 and not self.joined:
            raise UnreadError(f"no operation is written {run!r}")
        self.at = close
        return "".join(found) if len(found) == 1 else "\0".join(found)

    def _chain(self) -> Any:
        terms, marks = [self._signed()], []
        while True:
            self._space()
            if self.at >= len(self.text) or self.text[self.at] in "),":
                break
            before = self.at
            if self.text[self.at] == "|" and self.bars:
                break
            if self.text[self.at] == "(" or self.text[self.at].isalnum():
                hit = _NAME.match(self.text, self.at)
                if hit is not None and hit[0].lower() in ("and", "or", "not"):
                    break
                # Two values side by side are multiplied: "2x", "3(a + b)".
                marks.append("*")
                terms.append(self._raised())
                continue
            mark = self._operation()
            if mark is None:
                self.at = before
                break
            marks.append(mark)
            terms.append(self._signed())
        return self._grouped(terms, marks)

    def _grouped(self, terms: list[Any], marks: list[str]) -> Any:
        if any(mark not in _SUMS and mark not in _PRODUCTS or mark in self.symbols for mark in marks) and len(marks) > 1:
            raise UnreadError("which of these is done first is not said")
        for among in (_PRODUCTS, _SUMS):
            at = 0
            while at < len(marks):
                if marks[at] in among:
                    terms[at:at + 2] = [("done", marks.pop(at), terms[at], terms[at + 1])]
                else:
                    at += 1
        return ("done", marks[0], *terms) if marks else terms[0]

    def _signed(self) -> Any:
        self._space()
        if self.at < len(self.text) and self.text[self.at] in "-+":
            sign = self.text[self.at]
            self.at += 1
            value = self._signed()
            return ("less", value) if sign == "-" else value
        return self._raised()

    def _raised(self) -> Any:
        value = self._value()
        self._space()
        if self.at < len(self.text) and self.text[self.at] == "^" and "^" not in self.symbols and self._run() in ("^", "^-"):
            self.at += 1
            return ("done", "^", value, self._signed())
        return value

    def _value(self) -> Any:
        self._space()
        if self.at >= len(self.text):
            raise UnreadError("a value is missing")
        here = self.text[self.at]
        if here in "(|":
            self.at += 1
            self.bars += here == "|"
            inside = self._either()
            self._space()
            if self.at >= len(self.text) or self.text[self.at] != (")" if here == "(" else "|"):
                raise UnreadError("a bracket is not closed")
            self.at += 1
            self.bars -= here == "|"
            return ("call", "abs", [inside]) if here == "|" else inside
        if (number := _NUMBER.match(self.text, self.at)) is not None:
            self.at = number.end()
            return Fraction(number[0])
        name = _NAME.match(self.text, self.at)
        if name is None:
            raise UnreadError(f"no value is written {self.text[self.at:self.at + 8]!r}")
        word = name[0]
        if word in self.letters:
            self.at = name.end()
            return ("letter", word) if self.text[self.at:self.at + 1] != "(" or word not in FUNCTIONS else self._called(word)
        if self.text[name.end():name.end() + 1] == "(" and (len(word) == 1 or word in FUNCTIONS):
            self.at = name.end()
            return self._called(word)
        if all(letter in self.letters for letter in word):
            # "ab" is a times b, and each of them is read in its turn.
            self.at += 1
            return ("letter", word[0])
        raise UnreadError(f"{word!r} is not defined")

    def _called(self, name: str) -> Any:
        self.at += 1
        given = [self._either()]
        self._space()
        while self.text[self.at:self.at + 1] == ",":
            self.at += 1
            given.append(self._either())
            self._space()
        if self.text[self.at:self.at + 1] != ")":
            raise UnreadError("a bracket is not closed")
        self.at += 1
        return ("call", name, given)


class Defined:
    """What has been defined, and the values it gives."""

    def __init__(self, definitions: Sequence[Mapping[str, Any]]) -> None:
        self.operations: dict[str, tuple[tuple[str, ...], Sequence[Mapping[str, str]]]] = {}
        self.functions: dict[str, tuple[tuple[str, ...], Sequence[Mapping[str, str]]]] = {}
        self.names: dict[str, Sequence[Mapping[str, str]]] = {}
        self.joined: tuple[tuple[str, str], tuple[str, str], str] | None = None
        self.steps = 0
        self._read: dict[tuple[str, tuple[str, ...]], Any] = {}
        self._worked: dict[Any, Any] = {}
        for one in definitions:
            self._define(_plain(str(one["written"])).strip(), one["cases"])

    def _define(self, written: str, cases: Sequence[Mapping[str, str]]) -> None:
        if not cases or any(not case["when"] for case in cases[:-1]) or cases[-1]["when"]:
            raise UnreadError("a definition says what holds otherwise, once and last")
        if (two := re.fullmatch(r"([A-Za-z])\s*<(\w+)>\s*<(\w+)>\s*([A-Za-z])", written)) is not None:
            if len(cases) > 1 or self.joined is not None:
                raise UnreadError("what two operations together come to is defined once")
            self.joined = (two[1], two[4]), (two[2], two[3]), cases[0]["then"]
        elif (called := re.fullmatch(r"([A-Za-z]+)\(\s*([A-Za-z](?:\s*,\s*[A-Za-z])*)\s*\)", written)) is not None:
            letters = tuple(re.findall(r"[A-Za-z]", called[2]))
            self._once(self.functions, called[1], letters, cases)
        elif _NAME.fullmatch(written):
            if written in self.names:
                raise UnreadError(f"{written!r} is defined twice")
            self.names[written] = cases
        elif (between := re.fullmatch(r"([A-Za-z])\s*(\\[A-Za-z]+|[^\sA-Za-z0-9(),]+)\s*([A-Za-z])", written)) is not None:
            self._once(self.operations, between[2], (between[1], between[3]), cases)
        else:
            raise UnreadError(f"{written!r} is not something that can be defined")

    def _once(self, among: dict[str, Any], name: str, letters: tuple[str, ...], cases: Sequence[Mapping[str, str]]) -> None:
        if name in among or len(set(letters)) < len(letters):
            raise UnreadError(f"{name!r} is defined twice, or one letter stands for two values")
        among[name] = letters, cases

    def value(self, written: str, given: Mapping[str, Any] | None = None) -> Any:
        """What ``written`` comes to: a fraction, or whether it is so. ``given`` holds the values of its letters."""
        given = dict(given or {})
        key = written, tuple(sorted(given))
        if key not in self._read:
            self._read[key] = _Written(_plain(written), tuple(self.operations), (*given, *self.names), self.joined is not None).read()
        return self._of(self._read[key], given)

    def _cases(self, cases: Sequence[Mapping[str, str]], given: Mapping[str, Any]) -> Any:
        for case in cases:
            if not case["when"] or self.value(case["when"], given) is True:
                return self.value(case["then"], given)
        raise UnreadError("no case of a definition fits")

    def _done(self, mark: str, left: Any, right: Any) -> Any:
        known = (mark, left, right)
        if known not in self._worked:
            self._worked[known] = self._do(mark, left, right)
        return self._worked[known]

    def _do(self, mark: str, left: Any, right: Any) -> Any:
        if mark in self.operations:
            (first, second), cases = self.operations[mark]
            return self._cases(cases, {first: left, second: right})
        if "\0" in mark:
            assert self.joined is not None
            (first, second), (one, other), body = self.joined
            before, after = mark.split("\0", 1)
            written = re.sub(rf"\b{re.escape(one)}\b", lambda _hit: before, body)
            written = re.sub(rf"\b{re.escape(other)}\b", lambda _hit: after.replace("\0", ""), written)
            return self.value(written, {first: left, second: right})
        if not isinstance(left, Fraction) or not isinstance(right, Fraction):
            raise UnreadError("only numbers are worked with")
        if mark in ("/", "÷", "%") and right == 0:
            raise UnreadError("nothing is divided by nought")
        if mark == "^":
            if right.denominator != 1 or left == 0 and right < 0:
                raise UnreadError("this power has no exact value")
            if left and abs(right) * math.log10(max(abs(left.numerator), left.denominator)) > DIGITS:
                raise UnreadError("a power too large to write out")
            return left**int(right)
        came_to = (_SUMS.get(mark) or _PRODUCTS[mark])(left, right)
        if came_to and math.log10(max(abs(came_to.numerator), came_to.denominator)) > DIGITS:
            raise UnreadError("a number too large to write out")
        return came_to

    def _of(self, tree: Any, given: Mapping[str, Any]) -> Any:
        self.steps += 1
        if self.steps > STEPS:
            raise UnreadError("this goes on too long")
        if isinstance(tree, Fraction):
            return tree
        kind = tree[0]
        if kind == "letter":
            return given[tree[1]] if tree[1] in given else self._cases(self.names[tree[1]], {})
        if kind == "less":
            return -self._number(tree[1], given)
        if kind == "done":
            return self._done(tree[1], self._number(tree[2], given), self._number(tree[3], given))
        if kind == "order":
            values = [self._number(term, given) for term in tree[2]]
            return all(_ORDER[mark](a, b) for mark, a, b in zip(tree[1], values, values[1:], strict=False))
        if kind == "not":
            return not self._truth(tree[1], given)
        if kind in ("and", "or"):
            held = [self._truth(one, given) for one in tree[1]]
            return all(held) if kind == "and" else any(held)
        _, name, asked = tree
        values = [self._number(one, given) for one in asked]
        if name in self.functions:
            letters, cases = self.functions[name]
            if len(letters) != len(values):
                raise UnreadError(f"{name!r} is defined for {len(letters)} values")
            return self._cases(cases, dict(zip(letters, values, strict=True)))
        many, function = FUNCTIONS.get(name, (0, None))
        if function is None or many is not None and many != len(values):
            raise UnreadError(f"{name!r} is not defined")
        return function(*values)

    def _number(self, tree: Any, given: Mapping[str, Any]) -> Fraction:
        value = self._of(tree, given)
        if not isinstance(value, Fraction):
            raise UnreadError("a number is wanted here")
        return value

    def _truth(self, tree: Any, given: Mapping[str, Any]) -> bool:
        value = self._of(tree, given)
        if not isinstance(value, bool):
            raise UnreadError("something that is so or not is wanted here")
        return value
