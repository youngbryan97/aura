"""What a page says is worked out, and how: its formulas, what each of their letters stands for, and the worked examples
that bear each one out.

A page that teaches a formula writes it (``PV = FV / (1 + i)^n``), says what its letters are (``FV = Future Value``,
``n = Number of periods``), and often works one through (``PV = 2,000 / (1.03)^1 = 1,941.75``). The formula is read in
every way it could be written (core/reasoning/mathematics_as_written.py). A side of words alone is what a letter stands
for. A worked example bears a formula out where the formula, given the example's numbers, comes to the example's answer:
written in the same chain (``A = (a + b) × h / 2 = (4 + 1.675) × 6 / 2 = 17.026``), where its numbers stand where the
letters stood, or line by line (``PMT = 250``, ``n = 48``, then the answer). Nothing here knows what a page is about.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from core.reasoning.mathematics_as_written import _KEPT, PHRASES, chains_read, equations_in, typed

__all__ = ["Formula", "Page", "read_page"]

#: How near an answer must come to a worked example's to bear it out: as near as a page rounds, to three figures.
NEAR = 5e-3


@dataclass
class Formula:
    """One quantity worked out from others, as one page writes it."""

    target: Any
    expression: Any
    written: str
    reading: str
    source: str
    #: The worked examples it comes to: each one's numbers by the letters they stand for, and its answer.
    shown: list[tuple[dict[str, float], float]] = field(default_factory=list)

    @property
    def inputs(self) -> list[str]:
        return sorted(s.name for s in self.expression.free_symbols)

    def value(self, given: dict[str, float]) -> float | None:
        """What it comes to, given a number for each input; None where it is no number."""
        import sympy as sp

        try:
            got = complex(self.expression.evalf(subs={sp.Symbol(k): v for k, v in given.items()}))
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return None
        return got.real if abs(got.imag) < 1e-9 * max(1.0, abs(got.real)) and math.isfinite(got.real) else None


@dataclass
class Page:
    """What one page says is worked out."""

    source: str
    formulas: list[Formula] = field(default_factory=list)
    #: What each letter or name stands for, in the page's words.
    meanings: dict[str, str] = field(default_factory=dict)


def near(got: float | None, said: float) -> bool:
    """Whether ``got`` is ``said`` as a page would round it, or the same as a percentage of a hundred."""
    if got is None:
        return False
    return any(abs(g - said) <= NEAR * max(abs(said), 1e-9) or abs(g - said) < 5e-3 for g in (got, got * 100, got / 100))


def _number(side: Any) -> float | None:
    if getattr(side, "free_symbols", None):
        return None
    try:
        got = complex(side.evalf())
    except (TypeError, ValueError, AttributeError):
        return None
    return got.real if abs(got.imag) < 1e-12 and math.isfinite(got.real) else None


def _worded(symbol: Any, reading: str) -> str:
    """The words a name is, where it is words: a phrase of plain type or of TeX's text (``Price per gallon``), one long word
    (``momentum``), or letters a reader says as a word (``MPG``). A letter, with or without what is written under it
    (``V_p``), says nothing of what it is."""
    from core.reasoning.mathematics_as_written import _GREEK, TEX

    name = getattr(symbol, "name", "")
    if not name or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name in _GREEK or name == "lamda":
        return ""
    words = [w for w in name.split("_") if w]
    if len(words) == 1 and len(name) >= 3 and name.isalpha() and name.isupper():
        return name
    if reading not in (PHRASES, TEX):
        return ""
    if len(words) > 1 and sum(len(w) > 1 and w.isalpha() for w in words) >= 2:
        return " ".join(words)
    if len(words) == 1 and len(name) >= 3 and name.isalpha() and not name.isupper():
        return name
    return ""


def _aligned(symbolic: str, numeric: str) -> dict[str, float] | None:
    """The numbers a worked side gives each letter of a formula's side, where the two are written alike but for that."""
    token = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d*)?(?:e[-+]?\d+)?|\.\d+|\*\*|\S")
    a, b = token.findall(symbolic), token.findall(numeric)
    if len(a) != len(b):
        return None
    given: dict[str, float] = {}
    for x, y in zip(a, b, strict=True):
        if x == y:
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", x) and re.fullmatch(r"[\d.]+(?:e[-+]?\d+)?", y):
            x = _KEPT.get(x, x)
            if given.setdefault(x, float(y)) != float(y):
                return None
            continue
        return None
    return given or None


def read_page(text: str, source: str = "") -> Page:
    """What ``text`` says is worked out, and how."""
    import sympy as sp

    page = Page(source)
    told: list[tuple[str, float]] = []  # each letter set to a number, in the order the page says so
    answers: list[float] = []
    for written in equations_in(text):
        for reading, sides in chains_read(written):
            first = sides[0]
            numbers = [_number(s) for s in sides]
            if isinstance(first, sp.Symbol):
                for side in sides[1:]:
                    words = _worded(side, reading)
                    if words and first.name not in page.meanings and not _worded(first, reading):
                        page.meanings[first.name] = words
                words = _worded(first, reading)
                if words:
                    page.meanings.setdefault(first.name, words)
                if numbers[-1] is not None and len(sides) == 2:
                    told.append((first.name, numbers[-1]))
            if numbers[-1] is not None:
                answers.append(numbers[-1])
            if not isinstance(first, sp.Symbol):
                continue
            texts = None
            for k, side in enumerate(sides[1:], start=1):
                if numbers[k] is not None or _worded(side, reading) or isinstance(side, sp.Symbol) and side == first:
                    continue
                if not side.free_symbols or first in side.free_symbols:
                    continue
                formula = Formula(first, side, written, reading, source)
                if numbers[-1] is not None:
                    # A worked example in the same chain: a later side written as this one is, with numbers for letters.
                    if texts is None:
                        texts = _sides_typed(written, reading)
                    for later in range(k + 1, len(sides) - 1 if texts else 0):
                        given = _aligned(texts[k], texts[later]) if texts else None
                        if given and set(given) >= set(formula.inputs) and near(formula.value(given), numbers[-1]):
                            formula.shown.append((given, numbers[-1]))
                            break
                page.formulas.append(formula)
    unsaid = {s for f in page.formulas for s in [f.target.name, *f.inputs] if s not in page.meanings and not _worded(sp.Symbol(s), f.reading)}
    page.meanings.update(said_in_words(text, unsaid))
    # A worked example bears out the relation it works, wherever else on the page that relation is written.
    for formula in page.formulas:
        if not formula.shown:
            formula.shown = next((other.shown for other in page.formulas if other.shown and other.target == formula.target
                                  and other.expression == formula.expression), [])
    # Worked line by line: each letter of a formula set to a number somewhere on the page, and the formula coming to one
    # of the answers the page gives.
    numbers_told: dict[str, list[float]] = {}
    for name, value in told:
        numbers_told.setdefault(name, []).append(value)
    for formula in page.formulas:
        if formula.shown or not formula.inputs or any(n not in numbers_told for n in formula.inputs):
            continue
        for choice in _choices(formula.inputs, numbers_told):
            got = formula.value(choice)
            said = next((a for a in [*numbers_told.get(formula.target.name, []), *answers] if near(got, a)), None)
            if said is not None and got not in choice.values():
                formula.shown.append((choice, said))
                break
    return page


#: The most sentences read for what letters stand for, of one page.
MOST_READ = 60


def said_in_words(text: str, letters: set[str]) -> dict[str, str]:
    """What each letter stands for, where a page says so in words: a noun phrase with the letter in brackets after it
    ("Voltage (V)"), a line that is the letter, a dash or colon, and a noun phrase ("I - Current"), or a clause whose
    subject is the letter ("where r is the yearly rate"): the noun phrase said of it, by the grammar of English. Where a
    page says it more than once, what it says most often, and the shortest of those."""
    from collections import Counter

    from core.language.english_grammar import parse

    said: dict[str, Counter[str]] = {}
    wanted = {s for s in letters if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,5}", s)}
    if not wanted:
        return {}
    names = "|".join(sorted(map(re.escape, wanted), key=len, reverse=True))
    mention = re.compile(r"(?<![\w])(?:" + names + r")(?![\w])")
    bracketed = re.compile(r"\(\s*(" + names + r")\s*\)")
    lined = re.compile(r"(" + names + r")\s*[-–—:]\s+(\S.*)")
    read = 0
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text or ""):
        if read >= MOST_READ:
            break
        sentence = sentence.strip().lstrip("#*- ").strip()
        if not sentence or len(sentence) > 300 or not mention.search(sentence):
            continue
        read += 1
        for m in bracketed.finditer(sentence):
            before = sentence[:m.start()].rstrip()
            doc = parse(before)
            chunks = [c for c in getattr(doc, "noun_chunks", []) if c.end_char >= len(before) - 1]
            if chunks:
                # The whole of what the bracket follows: "Area of a trapezoid (A)", not "a trapezoid".
                root = chunks[-1].root
                while root.dep_ == "pobj" and root.head.dep_ == "prep" and root.head.head.pos_ in {"NOUN", "PROPN"}:
                    root = root.head.head
                said.setdefault(m.group(1), Counter())[_without_a_leading_verb(_noun_phrase(root))] += 1
        if (line := lined.fullmatch(sentence)) is not None:
            doc = parse(line.group(2))
            chunks = list(getattr(doc, "noun_chunks", []))
            rest = re.sub(r"\s*\(.*$", "", line.group(2)).strip(" .;,")
            if chunks and chunks[0].start == 0:
                said.setdefault(line.group(1), Counter())[_noun_phrase(chunks[0].root)] += 1
            elif rest and len(rest.split()) <= 4:
                # A line of the letter and a few words names it, whatever the grammar makes of a word alone: "I - Current".
                said.setdefault(line.group(1), Counter())[rest] += 1
        # In a sentence, "=" between a letter and words says what the letter is: "where V = volume and r = radius".
        doc = parse(re.sub(r"(?<![\w])(" + names + r")\s*=\s*(?=[A-Za-z]{2})", r"\1 is ", sentence))
        for token in doc or []:
            # The letter and the verb said of it, and what that verb says it is: "and n is the number of years".
            if token.text not in wanted or token.pos_ in {"PRON", "DET"} or token.i + 1 >= len(doc):
                continue
            verb = doc[token.i + 1]
            if verb.pos_ not in {"AUX", "VERB"}:
                continue
            chunks = [c for c in doc.noun_chunks if c.start > verb.i and c.root.head.i == verb.i]
            if chunks:
                said.setdefault(token.text, Counter())[_noun_phrase(chunks[0].root)] += 1
    out: dict[str, str] = {}
    for letter, counted in said.items():
        options = [(-n, len(words), words) for words, n in counted.items() if words and words != letter]
        if options:
            out[letter] = min(options)[2]
    return out


def _without_a_leading_verb(words: str) -> str:
    """A heading's words without the verb it begins with ("Calculate Power" is power), read as a sentence would be."""
    from core.language.english_grammar import parse

    parts = words.split()
    if len(parts) < 2:
        return words
    doc = parse(words[:1].lower() + words[1:])
    return " ".join(parts[1:]) if doc is not None and len(doc) and doc[0].pos_ == "VERB" else words


def _noun_phrase(root: Any, within: Any = None) -> str:
    """A noun phrase whole, with what it is of ("number of years"), and without what only points at it or goes on to
    another thing; within a span, where one is given."""
    skip = {t.i for child in root.children if child.dep_ in {"conj", "cc", "punct", "relcl", "appos", "advcl", "acl", "det", "poss"}
            for t in child.subtree}
    words = [t for t in root.subtree if t.i not in skip and (within is None or within.start <= t.i < within.end)]
    # A word that only says to do something is not part of what is named: "Calculate Power".
    while words and words[0].i != root.i and words[0].pos_ in {"VERB", "AUX", "PRON", "DET"}:
        words = words[1:]
    return " ".join(t.text for t in words).strip()


def _choices(inputs: Sequence[str], told: dict[str, list[float]], most: int = 64) -> list[dict[str, float]]:
    """Each way of giving every input one of the numbers the page set it to, at most ``most`` of them."""
    out: list[dict[str, float]] = [{}]
    for name in inputs:
        out = [{**o, name: v} for o in out for v in dict.fromkeys(told[name])][:most]
    return out


def _sides_typed(written: str, reading: str) -> list[str] | None:
    from core.reasoning.mathematics_as_written import NotWrittenError, _sides

    try:
        return [typed(side, reading=reading) for side in _sides(written)]
    except (NotWrittenError, ValueError):
        return None
