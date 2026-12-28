"""Transcribe connected mathematical notation, retaining source boundaries.

Plain text and TeX disagree about token width (x^12 has one numeric
exponent in plain text). Scan the source once before handing a complete
expression to the TeX grammar. An explicitly marked formula owns its
interior. Only atomic marked operands can join a surrounding expression.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from core.reasoning.mathematics_as_written import _ABOVE
from core.reasoning.tex_and_its_words import _split, proportion_layout

type Span = tuple[int, int, str]

# Lexical symbols only. Words and identifiers longer than one letter
# are opaque to the single-letter algebra grammar.
_PIECES = re.compile(
    r"(?P<number>[0-9]*\.[0-9]+|[0-9]+)|(?P<group>(?<=\^)\{(?:[^{}$\\A-Za-z]|(?<![A-Za-z])[A-Za-z](?![A-Za-z]))+\})|(?P<raised>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
    r"|(?P<name>[A-Za-z]+)|(?P<open>\()|(?P<close>\))"
    r"|(?P<operator><=|>=|!=|[+*/^=<>:×·⋅∙÷−≤≥≠-])|(?P<factorial>!)|(?P<comma>,)|(?P<other>\S)"
)
_SIGNS = {"×": "*", "·": "*", "⋅": "*", "∙": "*", "÷": "/", "−": "-",
          "≤": r"\le", "≥": r"\ge", "≠": r"\ne", "<=": r"\le", ">=": r"\ge", "!=": r"\ne"}
_CONTINUATION = frozenset("+-*/^=<>%|\\{}[]()!×·⋅∙÷−≤≥≠⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_RELATIONS = frozenset(("=", "<", ">", r"\le", r"\ge", r"\ne"))
_THOUSANDS = re.compile(r"[0-9],[0-9]{3}(?![0-9])")
_ATOM = re.compile(r"[A-Za-z]|[0-9]+(?:\.[0-9]+)?")


@dataclass(frozen=True, slots=True)
class _Piece:
    start: int
    stop: int
    kind: str
    text: str
    marked: bool = False


def whole_formula(text: str, low: int, high: int) -> bool:
    """Do not accept a prefix or suffix while an operator remains unread."""
    before, after = text[:low].rstrip(), text[high:].lstrip()
    return not (before and before[-1] in _CONTINUATION or after and after[0] in _CONTINUATION
                or re.match(r"[.,]\d", text[high:]))


def _pieces(source: str, marked: Sequence[Span]) -> Iterator[_Piece]:
    previous = 0
    for low, high, tex in (*marked, (len(source), len(source), "")):
        for match in _PIECES.finditer(source, previous, low):
            kind, raw = match.lastgroup or "other", match[0]
            if kind == "name" and len(raw) > 1:
                kind = "other"
            yield _Piece(match.start(), match.end(), kind, _SIGNS.get(raw, raw))
        if low != high:
            raw = tex.strip()
            kind = ("name" if raw.isalpha() else "number") if _ATOM.fullmatch(raw) else "other"
            yield _Piece(low, high, kind, tex, True)
        previous = high


def _connected(source: str, marked: Sequence[Span]) -> Iterator[list[_Piece]]:
    run: list[_Piece] = []
    depth = 0
    for part in _pieces(source, marked):
        if part.text == ":" and not run:
            continue  # punctuation introducing an expression
        if part.kind == "comma" and (not depth or run[-1].stop != part.start or _THOUSANDS.match(source, max(0, part.start - 1))):
            # It parts the coordinates of one bracket. Outside one it is the sentence's, and "1,234" may be one number.
            part = _Piece(part.start, part.stop, "other", part.text)
        if run and (part.kind == "other" or
                    part.kind in ("name", "number") and run[-1].kind in ("name", "number", "raised", "close", "factorial")
                    and not (run[-1].kind == "number" and part.kind == "name" and part.start == run[-1].stop)):
            yield run
            run, depth = [], 0
        if part.kind != "other" or part.marked:
            if part.kind == "other":
                yield [part]
            else:
                run.append(part)
                depth = max(0, depth + (part.kind == "open") - (part.kind == "close"))
    if run:
        yield run


def _power(exponent: str) -> str:
    """A single digit already means the same in TeX and in a physical unit."""
    return "^" + (exponent if len(exponent) == 1 else "{" + exponent + "}")


def _is_a_point(parts: Sequence[_Piece]) -> bool:
    """One bracket round the whole of it, with its coordinates parted by commas: "(2, 5)", "(a, b + 1)"."""
    depth, parted = 0, False
    for i, part in enumerate(parts):
        depth += (part.kind == "open") - (part.kind == "close")
        if depth < 1 and i + 1 < len(parts) or part.text in _RELATIONS or part.text == ":":
            return False
        parted = parted or part.kind == "comma" and depth == 1
    return parted and parts[0].kind == "open" and parts[-1].kind == "close"


def _is_applied_twice(parts: Sequence[_Piece]) -> bool:
    """A letter's bracket opens with another letter's: "f(f(2))", "g(h(x))". One bracket alone may be a remark beside a name."""
    kinds = [part.kind for part in parts]
    return any(kinds[i:i+4] == ["name", "open", "name", "open"] and all(parts[k].stop == parts[k+1].start for k in range(i, i+3))
               for i in range(len(parts) - 3))


def _named_first(parts: Sequence[_Piece], text: str) -> int:
    """How many pieces name what is asked for before the formula: two in "Solve for x: 3x + 5 = 20". The colon belongs to the sentence."""
    return 2 if (len(parts) > 2 and parts[0].kind == "name" and parts[1].text == ":" and parts[0].stop == parts[1].start
                 and text[parts[1].stop].isspace()) else 0


def _transcribed(parts: Sequence[_Piece]) -> str | None:
    """Preserve grouping and exponent width. Reject ambiguous adjacency."""
    if len(parts) > 192:
        return None
    point = _is_a_point(parts)
    if not point and not any(p.kind in ("operator", "raised") for p in parts) and not _is_applied_twice(parts):
        return None
    if not point and not any(p.kind in ("name", "raised", "factorial") or p.marked or p.text in ("+", "*", "^", "=") for p in parts):
        return None
    tokens = []
    depth = 0
    powers: set[int] = set()
    division: set[int] = set()
    exponent = False
    for i, part in enumerate(parts):
        token = part.text.strip()
        previous = parts[i-1] if i else None
        if part.kind == "factorial":
            # A bare exclamation can end a sentence. Only read postfix
            # notation attached to an operand in a connected calculation.
            if (not previous or part.start != previous.stop or previous.kind not in ("number", "close")
                    or depth in powers or exponent or not any(p.kind == "operator" for p in parts)):
                return None
        elif token == "^" or part.kind == "raised":
            if depth in powers or not previous or previous.kind not in ("name", "number", "close"):
                return None
            powers.add(depth)
            if part.kind == "raised":
                token = _power(token.translate(_ABOVE).removeprefix("+"))
            else:
                exponent = True
        elif token == "(":
            if exponent and previous and previous.text != "^":
                return None
            if previous and previous.kind in ("number", "close", "raised") and depth in division:
                return None
            depth += 1
            exponent = False
        elif token == ")":
            if depth <= 0:
                return None
            powers.discard(depth)
            division.discard(depth)
            depth -= 1
        elif exponent:
            if token in ("+", "-") and previous and previous.text == "^":
                continue
            if part.kind not in ("number", "name", "group") or part.kind == "group" and previous and previous.text != "^":
                return None
            token = "^" + token if part.kind == "group" else _power(("-" if previous and previous.text == "-" else "") + token)
            tokens.pop()  # the bare caret
            exponent = False
        elif part.kind in ("operator", "comma"):
            powers.discard(depth)
            if token == "/":
                division.add(depth)
            else:
                division.discard(depth)
        elif previous and previous.kind == "number" and depth in division:
            return None
        tokens.append(token)
    if depth or exponent:
        return None
    # Keep adjacency for unit expressions and for signed literal operands.
    # A control word needs a boundary before any following letter.
    written = "".join(t + " " if t.startswith("\\") else t for t in tokens)
    if ":" in tokens and not proportion_layout(_split(written)):
        return None
    return written


def inline_formulas(text: str, marked: Sequence[Span], *, valid: Callable[[str], bool]) -> Iterator[Span]:
    """A failed candidate cannot be split to salvage an easier expression."""
    for run in _connected(text, marked):
        if (named := _named_first(run, text)) and _transcribed(run) is None and _transcribed(run[named:]) is not None:
            yield run[0].start, run[0].stop, run[0].text
            run = run[named:]
        low, high = run[0].start, run[-1].stop
        if (whole_formula(text, low, high) and
                (low == 0 or not (text[low-1].isalnum() or text[low-1] in "_$'.")) and
                (high == len(text) or not (text[high].isalnum() or text[high] in "_$'")) and
                (tex := _transcribed(run)) is not None and valid(tex)):
            yield low, high, tex
        else:
            for part in run:
                if part.marked:
                    yield part.start, part.stop, part.text
