"""A bounded English grammar for counting on an integer interval.

The chart stores every admitted scope, not a priority order. Each leaf
has two meanings: a formal predicate for the Floor, and concrete instances
from a boundary table or a progression. Reject on disagreement.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from core.language.source_wordings import Wording, wordings

# Direction of truth immediately below, at, above the stated boundary.
_RELATIONS = {
    "at least": (">=", "011"), "no less than": (">=", "011"),
    "at most": ("<=", "110"), "no more than": ("<=", "110"), "no greater than": ("<=", "110"),
    "more than": (">", "001"), "greater than": (">", "001"), "above": (">", "001"), "over": (">", "001"),
    "less than": ("<", "100"), "below": ("<", "100"), "under": ("<", "100"),
    "exactly": ("==", "010"), "equal to": ("==", "010"),
}
_MULTIPLE = ("divisible by", "multiples of")
_WORDS = frozenset(("how many count the of em them are is do we get from through thru to between and or not "
                    "but integers ints numbers in range inclusive including both endpoints among take consider "
                    "even odd neither nor either also that which those please gimme give me tell you can could "
                    "would what if all exactly only no greater at least most a just than by").split()) | frozenset(
    word for phrase in (*_RELATIONS, *_MULTIPLE) for word in phrase.split()
)
# No edit may invent a number, negation, connective or inequality.
_EDITABLE = frozenset("integers numbers divisible multiples through inclusive many count".split())
_NUM = re.compile(r"[+-]?[0-9]{1,12}")


@dataclass(frozen=True, slots=True)
class Reading:
    formula: str
    members: frozenset[int]
    spans: tuple[tuple[int, int], ...]
    words: str

    def opposite(self, domain: frozenset[int], span: tuple[int, int]) -> Reading:
        return Reading(f"(not {self.formula})", domain - self.members, (span, *self.spans), f"not ({self.words})")

    def combine(self, other: Reading, junction: str, span: tuple[int, int]) -> Reading:
        members = self.members & other.members if junction == "and" else self.members | other.members
        return Reading(f"({self.formula} {junction} {other.formula})", members, (*self.spans, span, *other.spans),
                       f"({self.words} {junction} {other.words})")


@dataclass(frozen=True, slots=True)
class Interpretation:
    low: int
    high: int
    wording: Wording
    header_end: int
    readings: tuple[Reading, ...]
    gap: str = ""


def _predicate(source: Wording, start: int, end: int, domain: frozenset[int]) -> tuple[Reading, ...]:
    tokens = source.words
    if end - start > 42:
        raise ValueError("Predicate exceeds the chart budget.")

    def atomic(a: int, b: int, *, inherited: str = "") -> Reading | None:
        if a >= b:
            return None
        phrase = " ".join(tokens[a:b])
        spans = (source.span(a, b),)
        if phrase in ("odd", "even"):
            residue = int(phrase == "odd")
            values = frozenset(n for n in domain if (n & 1) == residue)
            return Reading(f"(x % 2 == {residue})", values, spans, phrase)
        if not _NUM.fullmatch(tokens[b - 1]):
            return None
        k = int(tokens[b - 1])
        relation = " ".join(tokens[a:b - 1])
        if inherited and relation in ("", inherited.split()[-1]):
            relation = inherited
            phrase = f"{inherited} {k}"
        if relation in _RELATIONS:
            sign, truth = _RELATIONS[relation]
            values = frozenset(n for n in domain if truth[0 if n < k else 2 if n > k else 1] == "1")
            return Reading(f"(x {sign} {k})", values, spans, phrase)
        if relation in _MULTIPLE and k > 0:
            low, high = min(domain), max(domain)
            values = frozenset(range(-(-low // k) * k, high + 1, k))
            return Reading(f"(x % {k} == 0)", values, spans, phrase)
        return None

    @lru_cache(maxsize=None)
    def parse(a: int, b: int) -> tuple[Reading, ...]:
        if a >= b:
            return ()
        if item := atomic(a, b):
            return (item,)
        options = []
        if tokens[a] == "not":
            options.extend(r.opposite(domain, source.spans[a]) for r in parse(a + 1, b))
        depth = 0
        for i in range(a, b):
            token = tokens[i]
            if token == "(":
                depth += 1
            elif token == ")":
                depth -= 1
                if depth < 0:
                    return ()
                if depth == 0 and i == b - 1 and tokens[a] == "(":
                    options.extend(parse(a + 1, b - 1))
            if depth or token not in ("and", "or", "but"):
                continue
            operator = "or" if token == "or" else "and"
            left, right = parse(a, i), parse(i + 1, b)
            if not right:
                # Coordinate elision shares the governing relation only.
                # Negation can attach to the group or to both omitted verbs.
                head = a + int(tokens[a] == "not")
                relation = " ".join(tokens[head:i - 1])
                if relation in _MULTIPLE and (tail := atomic(i + 1, b, inherited=relation)):
                    right = (tail.opposite(domain, source.spans[a]) if head != a else tail,)
            options.extend(l.combine(r, operator, source.spans[i]) for l in left for r in right)
            if len(options) > 16:
                raise ValueError("Too many competing scopes to check.")
        if depth:
            return ()
        return tuple(dict.fromkeys(options))

    return parse(start, end)


_INTERVAL = r"(?P<low>[+-]?[0-9]{1,12}) (?P<link>through|thru|to|and) (?P<high>[+-]?[0-9]{1,12})(?P<inclusive> inclusive)?"
_RANGE = r"(?P<lead>from|between|in the range) " + _INTERVAL
_ITEMS = r"(?:integers|ints)"
_ASK = r"(?:(?:can|could|would) you tell me )?how many"
_HEADERS = tuple(re.compile(prefix) for prefix in (
    _ASK + r" (?:of the )?" + _ITEMS + " " + _RANGE + r" (?:are |are there that are )?",
    _RANGE + r" (?:, )?" + _ASK + " " + _ITEMS + r" (?:are )?",
    r"(?:(?:of|among|consider|take) the )?" + _ITEMS + " " + _RANGE
    + r" (?:, |\. |: )?" + _ASK + r" (?:of (?:em|them) )?(?:are )?",
    r"(?:(?:gimme|give me) the count of |count (?:the )?)" + _ITEMS + " " + _RANGE + r" (?:that are |which are )?",
))


def _interpret(source: Wording) -> Interpretation | None:
    tokens = source.words
    end = len(tokens)
    if end and tokens[end - 1] in (".", "?"):
        end -= 1
    if end and tokens[end - 1] == "please":
        end -= 1
        if end and tokens[end - 1] == ",":
            end -= 1
    line = " ".join(tokens[:end]) + " "
    match = next((m for entry in _HEADERS if (m := entry.match(line))), None)
    if not match or (match["lead"] == "between") != (match["link"] == "and"):
        return None
    low, high = int(match["low"]), int(match["high"])
    if not 1 <= high - low + 1 <= 512:
        return None
    start = len(match[0].split())
    phrase = " ".join(tokens[start:end])
    if phrase in _MULTIPLE or phrase in _RELATIONS:
        gap = f"What number should follow “{phrase}”?"
        return Interpretation(low, high, source, start, (), gap)
    if not phrase:
        return None
    domain = frozenset(range(low, high + 1))
    options = _predicate(source, start, end, domain)
    if not options:
        return None
    if match["link"] in {"and", "to"} and not match["inclusive"]:
        interior = Reading(f"({low} < x < {high})", domain - {low, high}, (), "strictly inside the endpoints")
        options += tuple(r.combine(interior, "and", source.span(0, start)) for r in options)
    return Interpretation(low, high, source, start, options)


def interpretations(text: str) -> tuple[Interpretation, ...]:
    if not 0 < len(text) <= 1024 or not any(d.isdigit() for d in text):
        return ()
    phrases = wordings(text, _WORDS, editable=_EDITABLE)
    return tuple(reading for phrase in phrases if (reading := _interpret(phrase)) is not None)
