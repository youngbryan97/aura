"""Ground a requested invariant in named measurements or written algebra.

The grammar builds Floor programs, including a product of differences for
a stated finite choice. A distinct parse must normalize to the same program
polynomial. The proof below is over all solutions of the resulting system.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from itertools import product
from typing import Any

from core.cognition.floor_polynomial import polynomial_in_scope
from core.cognition.polynomial_explanation import explain_identity
from core.cognition.stated_quantities import _at_surface, _expression, _number
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck, _Meter
from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression
from core.reasoning.defined_quotient import prove_quotient_value, quotient_system
from core.reasoning.polynomial_consequence import Polynomial, prove_polynomial_value
from core.reasoning.polynomial_proof_transfer import PolynomialDerivation, transfer_polynomial_proof

_CLAUSE = re.compile(r"(?:[^\n.!?;]|\.(?=\d))+[.!?;]?")
_REQUEST = re.compile(r"(?:what (?:is|would be)|how much is|find|calculate|evaluate|determine)\s+(?:the value of )?(.+)", re.I)
_EQUALITY = re.compile(r"(.+?)(?:\s*=\s*|\s+(?:is|equals?|comes? to)\s+)(.+)", re.I)
_COMBINE = re.compile(r"\s+(plus|minus|times)\s+")
_AGGREGATE = re.compile(r"(sum|product|difference) of (?:the )?(?:(squares|cubes) of )?(.+)")
_POWER = re.compile(r"(square|cube) of (.+)")
_DENIED = frozenset("square squares squared cube cubes cubed power value find determine calculate evaluate approximately roughly".split())
_JOINT = re.compile(r",\s*(?:and\s+)?|\s+and\s+|\s+then\s+", re.I)
_INTRO = re.compile(r"(?:(?:suppose|assume|given)(?: that)?|if|let)\s+", re.I)
_MATH = re.compile(r"[A-Za-z0-9+*^()\-\s]+")
_SYMBOL = re.compile(r"[A-Za-z]|[0-9]+|[+*^()\-]")
_SPLIT = re.compile(r",\s*(?:and\s+)?|\s+and\s+")
_TRANSLATE = str.maketrans({"−": "-", "×": "*", "·": "*", "²": "^2", "³": "^3"})


@dataclass(frozen=True, slots=True)
class PolynomialReading:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    certificate: dict[str, Any]
    resolved: bool = True
    derivation: PolynomialDerivation | None = None


@dataclass(frozen=True, slots=True)
class _Term:
    program: str
    divisor: int = 1

    def combine(self, sign: str, other: _Term) -> _Term:
        if sign == "*":
            expr = f"({self.program})*({other.program})"
        elif self.divisor == other.divisor == 1:
            expr = f"({self.program}){sign}({other.program})"
        else:
            expr = f"({self.program})*{other.divisor}{sign}({other.program})*{self.divisor}"
        if len(expr) > 2048:
            raise ValueError("expression too large")
        return _Term(expr, self.divisor * other.divisor)

    def power(self, n: int) -> _Term:
        return _Term(f"({self.program})**{n}", self.divisor**n)


class _Chart:
    def __init__(self) -> None:
        self.labels: dict[str, str] = {}
        self.left = 1024
        self.meter = _Meter(50_000, integer_bits=256)
        self.read = cache(self._read)

    def name(self, label: str) -> str:
        if len(self.labels) >= 10 and label not in self.labels:
            raise ValueError("too many quantities")
        return self.labels.setdefault(label, f"q{len(self.labels)}")

    def charge(self) -> None:
        self.left -= 1
        if self.left < 0:
            raise ValueError("too many readings")

    def symbolic(self, raw: str, *, typeset: bool) -> _Term:
        written = re.sub(r"\^\{([0-9]+)\}", r"^\1", raw.replace(r"\cdot", "*").replace(r"\times", "*"))
        if not _MATH.fullmatch(written) or "**" in written or re.search(r"[a-zA-Z]{4}", written):
            raise ValueError("unread notation")
        out = []
        prev = ""
        for token in _SYMBOL.findall(written):
            if prev == "^" and (not token.isdigit() or not 1 <= int(token) <= 8):
                raise ValueError("unbound or unsupported exponent")
            if token.isdigit() and len(token) > 10:
                raise ValueError("literal too long")
            if prev.isalpha() and token.isalpha() and not typeset:
                raise ValueError("ambiguous juxtaposition")
            if (prev.isalnum() or prev == ")") and (token.isalpha() or token == "("):
                if prev.isalpha() and token == "(":
                    raise ValueError("possible function application")
                out.append("*")
            if (prev.isalnum() or prev == ")") and token.isdigit():
                raise ValueError("ambiguous number boundary")
            out.append(self.name(token) if token.isalpha() else "**" if token == "^" else token)
            prev = token
        return _Term("".join(out))

    def _read(self, phrase: str) -> frozenset[_Term]:
        self.charge()
        phrase = phrase.strip().translate(_TRANSLATE)
        if not phrase or len(phrase) > 256 or len(phrase.split()) > 32:
            return frozenset()
        if phrase.startswith("$") and phrase.endswith("$") and phrase.count("$") == 2:
            return frozenset({self.symbolic(phrase[1:-1], typeset=True)})
        if phrase.count("$") % 2:
            return frozenset()
        if re.fullmatch("[A-Za-z]", phrase):
            return frozenset({_Term(self.name(phrase))})
        if _MATH.fullmatch(phrase) and re.search(r"[+*^-]", phrase):
            if not re.search("[A-Za-z]{2}", phrase):
                return frozenset({self.symbolic(phrase, typeset=False)})
        bare = re.sub(r"^the\s+", "", phrase, flags=re.I)
        surface = _at_surface(bare)
        if bare.startswith("(") and bare.endswith(")") and surface == {0}:
            return self.read(bare[1:-1])
        if re.match(r"(?:twice|half of)\s+", bare, re.I) and any(
                m.start() in surface for m in _COMBINE.finditer(bare.lower())):
            return frozenset()
        readings = set()
        if not _DENIED.intersection(bare.lower().split()):
            try:
                coefficients, offset = _expression(bare)
            except ValueError:
                pass
            else:
                term = _Term(str(offset.numerator), offset.denominator)
                for name, scale in coefficients.items():
                    if len(name) == 1 and re.search(rf"\b{name.upper()}\b", bare):
                        if re.search(rf"\b{name}\b", bare):
                            raise ValueError("a letter has two distinct cases")
                        name = name.upper()
                    word = self.name(name)
                    term = term.combine("+", _Term(f"{scale.numerator}*{word}", scale.denominator))
                readings.add(term)
        if match := _POWER.fullmatch(bare.lower()):
            readings.update(t.power(2 if match[1] == "square" else 3) for t in self.read(bare[match.start(2):]))
        if match := _AGGREGATE.fullmatch(bare.lower()):
            items = bare[match.start(3):]
            positions = _at_surface(items)
            cuts = [m for m in _SPLIT.finditer(items) if m.start() in positions]
            op = {"sum": "+", "product": "*", "difference": "-"}[match[1]]
            if 1 <= len(cuts) <= (1 if op == "-" else 7):
                pieces = [self.read(items[i:j]) for i, j in zip([0, *(m.end() for m in cuts)],
                                                               [*(m.start() for m in cuts), len(items)], strict=True)]
                for terms in product(*pieces):
                    self.charge()
                    if match[2]:
                        terms = tuple(t.power(2 if match[2] == "squares" else 3) for t in terms)
                    total = terms[0]
                    for part in terms[1:]:
                        total = total.combine(op, part)
                    readings.add(total)
        for match in _COMBINE.finditer(bare.lower()):
            if match.start() in surface:
                op = {"plus": "+", "minus": "-", "times": "*"}[match[1]]
                for a, b in product(self.read(bare[:match.start()]), self.read(bare[match.end():])):
                    self.charge()
                    readings.add(a.combine(op, b))
        return frozenset(readings)

    def normalize(self, ways: frozenset[_Term]) -> tuple[dict[tuple[int, ...], int], int]:
        if not ways:
            raise ValueError("no reading")
        agreed = None
        scope = tuple(self.labels.values())
        for term in sorted(ways, key=lambda t: (t.divisor, t.program)):
            program = compile_open_integer_expression(term.program, scope=scope)
            if not program or term.divisor.bit_length() > 256:
                raise ValueError("no compiled expression")
            form = polynomial_in_scope(program.code, program.scope, meter=self.meter)
            if form is None:
                raise ValueError("no polynomial")
            if agreed is not None:
                first, divisor = agreed
                if first.keys() != form.keys() or any(first[p] * term.divisor != c * divisor for p, c in form.items()):
                    raise ValueError("different polynomial meanings")
            else:
                agreed = form, term.divisor
        assert agreed is not None
        return agreed

    def equation(self, clause: str) -> frozenset[_Term]:
        if clause.startswith("$") and clause.endswith("$") and clause.count("$") == 2 and clause.count("=") == 1:
            left, right = clause[1:-1].split("=")
            clause = f"${left}$=${right}$"
        match = _EQUALITY.fullmatch(clause)
        if not match:
            raise ValueError("unbound premise")
        left = self.read(match[1])
        choices = re.fullmatch(r"either (.+) or (.+)", match[2], re.I)
        result = set()
        if choices:
            a, b = _number(choices[1]), _number(choices[2])
            if a is None or b is None:
                raise ValueError("unbound alternative")
            for t in left:
                u = t.combine("-", _Term(str(a.numerator), a.denominator))
                v = t.combine("-", _Term(str(b.numerator), b.denominator))
                result.add(u.combine("*", v))
        else:
            for x, y in product(left, self.read(match[2])):
                self.charge()
                result.add(x.combine("-", y))
        return frozenset(result)


def _record(row: Polynomial) -> list[list[Any]]:
    return [[list(p), c] for p, c in sorted(row.items())]


def _ratio(phrase: str) -> tuple[str, str] | None:
    """Read one quotient only where both operand boundaries are explicit."""
    if match := re.fullmatch(r"(?:the )?ratio of (.+?) to (.+)", phrase, re.I):
        return match[1], match[2]
    math = phrase.startswith("$") and phrase.endswith("$") and phrase.count("$") == 2
    raw = phrase[1:-1].strip() if math else phrase
    if math and (fraction := re.fullmatch(r"\\(?:d|t)?frac\{((?:[^{}]|\{\d+\})+)\}\{((?:[^{}]|\{\d+\})+)\}", raw)):
        return f"$ {fraction[1]} $", f"$ {fraction[2]} $"
    if raw.count("/") != 1 or not re.search("[a-zA-Z]", raw):
        return None
    left, right = (part.strip() for part in raw.split("/"))
    for operand in (left, right):
        if not (re.fullmatch(r"(?:[a-zA-Z](?:\^[1-8])?|\d+)", operand) or
                operand.startswith("(") and operand.endswith(")") and _at_surface(operand) == {0}):
            return None
    return (f"$ {left} $", f"$ {right} $") if math else (left, right)


def _quotient_reading(chart: _Chart, span: tuple[int, int], premises: tuple[Polynomial, ...],
                      target: Polynomial, divisor: int, bottom: frozenset[_Term],
                      certificate: dict[str, Any]) -> PolynomialReading | None:
    denominator, scale = chart.normalize(bottom)
    upper = {p: c * scale for p, c in target.items()}
    lower = {p: c * divisor for p, c in denominator.items()}
    width = len(chart.labels)
    proof = prove_quotient_value(premises, upper, lower, width)
    if proof is None:
        return None
    base, kernel, equation, coordinate = quotient_system(premises, upper, lower, width)
    auxiliary = next(name for name in ("z", "t", "u", "v", "w", "k", "j", "b", "c", "d") if name not in chart.labels)
    labels = (*chart.labels, auxiliary)
    defined = explain_identity(labels, (*base, kernel), coordinate, 1, proof.defined)
    value = explain_identity(labels, (*base, equation), coordinate, 1, proof.result)
    how = (f"First, suppose the denominator times {auxiliary} is zero. The equations force {auxiliary} to be zero. "
           f"If the denominator could vanish, {auxiliary} could instead be 1. " + defined +
           f"\n\nNow set the product equal to the numerator. Then {auxiliary} is the requested ratio. " + value)
    certificate.update(denominator=_record(denominator), denominator_divisor=scale,
                       defined=proof.defined.as_dict(), quotient=proof.result.as_dict())
    return PolynomialReading(((span, str(proof.result.value)),), how, certificate)


def _clauses(text: str) -> list[tuple[str, tuple[int, int]]]:
    """Split coordinated relations only between complete predicates."""
    result = []
    cursor = 0
    for clause in _CLAUSE.finditer(text):
        if text[cursor:clause.start()].strip():
            raise ValueError("unread punctuation")
        cursor = clause.end()
        raw = clause[0]
        words = raw.strip().rstrip(".!?;")
        if not words:
            if raw.strip():
                raise ValueError("unattached punctuation")
            continue
        start = clause.start() + len(raw) - len(raw.lstrip())
        intro = _INTRO.match(words)
        offset = intro.end() if intro else 0
        surface = _at_surface(words)
        for joint in _JOINT.finditer(words):
            if joint.start() not in surface or words[:joint.start()].count("$") % 2:
                continue
            before, after = words[offset:joint.start()], words[joint.end():]
            if _EQUALITY.fullmatch(before) and (_REQUEST.fullmatch(after) or _EQUALITY.fullmatch(after)):
                result.append((before, (start + offset, start + joint.start())))
                offset = joint.end()
        rest = words[offset:]
        if (intro and offset == intro.end() and _REQUEST.fullmatch(rest)) or (raw.endswith("?") and not _REQUEST.fullmatch(rest)):
            raise ValueError("unread conditional or question")
        result.append((rest, (start + offset, clause.end())))
    if text[cursor:].strip():
        raise ValueError("unread suffix")
    return result


def asked_about_polynomials(text: str, *, prior: PolynomialDerivation | None = None) -> PolynomialReading | None:
    """Read complete clauses, then prove the requested value over all solutions."""
    if not 0 < len(text) <= 2048 or text.count("?") > 1:
        return None
    statements, spans = [], []
    query = None
    bottom = None
    try:
        clauses = _clauses(text)
        if not 2 <= len(clauses) <= 17 or sum(bool(_REQUEST.fullmatch(words)) for words, _ in clauses) != 1:
            return None
        chart = _Chart()
        for words, span in clauses:
            if ask := _REQUEST.fullmatch(words):
                if ratio := _ratio(ask[1]):
                    query = span, chart.read(ratio[0])
                    bottom = chart.read(ratio[1])
                else:
                    query = span, chart.read(ask[1])
            else:
                statements.append(chart.equation(words))
                spans.append(span)
        if not query:
            return None
        premises = tuple(chart.normalize(ways)[0] for ways in statements)
        target, divisor = chart.normalize(query[1])
        if not target or not chart.labels:
            return None
        if bottom is None and all(sum(p) <= 1 for row in (*premises, target) for p in row) and "=" not in text:
            return None
        if any(not any(p[i] for row in premises for p in row) for i in range(len(chart.labels))):
            return None
        certificate = {
            "variables": list(chart.labels), "premise_spans": [list(pair) for pair in spans],
            "equations": [_record(row) for row in premises], "target": _record(target),
            "divisor": divisor,
        }
        if bottom is not None:
            return _quotient_reading(chart, query[0], premises, target, divisor, bottom, certificate)
        transferred = transfer_polynomial_proof(prior, premises, target) if prior is not None else None
        if transferred is not None:
            certificate["correspondence"] = {"axes": list(transferred.axes), "premises": list(transferred.premises)}
            proof = transferred.proof
        else:
            proof = prove_polynomial_value(premises, target, len(chart.labels))
    except (ValueError, ArithmeticError, FloorResourceLimit, OutOfFuel, Stuck, RecursionError):
        return None
    if proof is None:
        return None
    certificate.update(proof.as_dict())
    return PolynomialReading(
        ((query[0], str(proof.value / divisor)),),
        explain_identity(tuple(chart.labels), premises, target, divisor, proof),
        certificate,
        derivation=PolynomialDerivation(premises, target, proof),
    )
