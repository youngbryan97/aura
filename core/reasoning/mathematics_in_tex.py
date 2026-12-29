"""Mathematics written in TeX, read by its grammar into what it stands for.

``read_tex`` takes what stands between two dollar signs and gives its statements in order: an expression, a relation, a chain of them
(``1 < x < 5``), a point, a set, an interval, a matrix. A letter before a bracket is a function where the text has it as one and a factor
where it has not. "1 + 3 + 5 + \\cdots + 99" is worked out from its shape: what changes from one term to the next has to change evenly, or
by one factor, up to the last. What does not fit the grammar to its last mark is not read.

Everything is built part by part. Nothing here is run as code, and a power too long to write out is kept as a power.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.reasoning.tex_and_its_words import (
    _SPACE,
    _TERMS,
    _TOKEN,
    ArraySumError,
    Named,
    NotReadError,
    _base_of,
    _gone_on,
    _pow,
    _related,
    _split,
    proportion_layout,
)
from core.reasoning.turned_and_projected import onto

__all__ = ["Named", "NotReadError", "Written", "read_tex", "read_with_occurrences"]


_RELATIONS = {"=": "==", "<": "<", ">": ">", "\\le": "<=", "\\leq": "<=", "\\ge": ">=", "\\geq": ">=", "\\leqslant": "<=", "\\geqslant": ">=", "\\ne": "!=", "\\neq": "!=",
              "\\lt": "<", "\\gt": ">", "\\equiv": "mod", "\\in": "in"}
_MANY = {"\\cdots", "\\dots", "\\ldots", "\\dotsb", "\\dotsc", "\\dotsm", "\\dotso", "…"}
_LETTERS = {f"\\{one}" for one in ("alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau",
                                    "phi", "varphi", "chi", "psi", "omega", "ell", "Delta", "Gamma", "Omega", "Theta", "Lambda", "Phi", "Psi", "Sigma")}
_OF_ONE = {"sin": "sin", "cos": "cos", "tan": "tan", "cot": "cot", "sec": "sec", "csc": "csc", "arcsin": "asin", "arccos": "acos", "arctan": "atan", "sinh": "sinh",
           "cosh": "cosh", "tanh": "tanh", "ln": "log", "exp": "exp"}
_OF_MANY = {"gcd": "gcd", "lcm": "lcm", "max": "Max", "min": "Min"}
_CONNECTIVE = re.compile(r"\\(?:text|mbox|textrm|mathrm)\s*\{\s*(and|or|,)\s*\}")


def _connective(token: str) -> str | None:
    if token in (r"\lor", r"\vee"):
        return "or"
    if token in (r"\land", r"\wedge"):
        return "and"
    match = _CONNECTIVE.fullmatch(token)
    return match[1] if match is not None else None


def _logical_rows(rows: Sequence[Any]) -> tuple[Any, ...]:
    """Comparison chains and nested conditions are propositions."""
    import sympy as sp

    atoms = tuple(child for row in rows for child in (row if isinstance(row, tuple) else (row,)))
    if not atoms or not all(isinstance(row, (sp.Rel, sp.And, sp.Or, sp.Not)) or row in (sp.true, sp.false)
                            for row in atoms):
        raise NotReadError("expected a complete condition")
    return atoms


def _parenthesized_condition(reader: _Reader) -> bool:
    """Parentheses with a relation are parsed as a proposition, never as a scalar."""
    if reader.peek() != "(":
        return False
    depth = 0
    opaque = 0
    for token in reader.tokens[reader.at:]:
        if token in ("{", "[", "\\begin"):
            opaque += 1
        elif token in ("}", "]", "\\end"):
            opaque -= 1
        elif opaque:
            continue
        elif token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if not depth:
                return False
        elif token in _RELATIONS or _connective(token) in ("and", "or"):
            return True
    return False

def _logical_group(reader: _Reader) -> Any:
    import sympy as sp

    reader.need("(")
    groups = []
    conjunction = [reader.chain()]
    while (connector := _connective(reader.peek())) in ("and", "or", ",") or reader.peek() == ",":
        reader.take()
        if connector == "or":
            groups.append(sp.And(*_logical_rows(conjunction)))
            conjunction.clear()
        conjunction.append(reader.chain())
    reader.need(")")
    groups.append(sp.And(*_logical_rows(conjunction)))
    return sp.Or(*groups)


@dataclass(slots=True)
class Written:
    """What a piece of mathematics states: each statement as an expression, a relation, a tuple, a set or a name; what it was said to be in
    (degrees, a base), and the units that stood with it."""

    statements: list[Any] = field(default_factory=list)
    in_degrees: bool = False
    base: int = 0
    units: list[str] = field(default_factory=list)
    listed: bool = False
    denominators: list[Any] = field(default_factory=list)
    function_calls: list[Any] = field(default_factory=list)

    def require_nonzero(self, divisor: Any, *, limit: int = 16) -> None:
        if getattr(divisor, "is_Matrix", False):
            raise NotReadError("a denominator must be scalar")
        if divisor == 0:
            raise NotReadError("a division by nothing")
        if getattr(divisor, "free_symbols", None) and divisor not in self.denominators:
            if len(self.denominators) >= limit:
                raise NotReadError("too many symbolic divisors")
            self.denominators.append(divisor)

    def cancelled_divisors(self) -> tuple[Any, ...]:
        """Return domain restrictions that simplification may have erased.

        x⁴ is nothing where x is, and √(x − 1) where x − 1 is. So a divisor that still stands under a line in some other power has not
        been erased: "x⁴ + 1/x⁴ = 23" says by itself that x is not nothing.
        """
        if not self.denominators:
            return ()
        import sympy as sp

        visible = {term.base for statement in self.statements for term in sp.preorder_traversal(statement)
                   if isinstance(term, sp.Pow) and term.exp.is_negative}

        def stands(factor: Any) -> bool:
            while isinstance(factor, sp.Pow) and factor.exp.is_positive:
                factor = factor.base
            return factor in visible or -factor in visible

        return tuple(d for d in self.denominators if any(not stands(f) for f in sp.Mul.make_args(d) if f.free_symbols))


def _goes_on(token: str, bars: Any) -> bool:
    # A bar opens where none is open yet: "3|x|". Inside a bar it shuts.
    return token == "|" and not bars or bool(token) and (token in ("(", "[", "\\frac", "\\sqrt", "\\binom", "\\lfloor", "\\lceil", "\\pi", "|", "\\lvert", "\\sum", "\\prod", "\\log", "\\begin", "\\{") and token not in ("|", "\\{")
                            or token in _LETTERS or re.fullmatch(r"[A-Za-z]|\d[\d.,{}\\!]*", token) is not None or token.lstrip("\\") in _OF_ONE or token.lstrip("\\") in _OF_MANY
                            or token.startswith(("\\mathbf", "\\bold", "\\mathcal")))


class _Reader:
    def __init__(self, text: str, functions: Collection[str], defined: dict[str, Callable[..., Any]]) -> None:
        text = re.sub(r"\\(?:hspace|vspace|label|phantom)\*?\{[^{}]*\}", " ", text)
        text = re.sub(r"\\(?:dfrac|tfrac|cfrac)", r"\\frac", text)
        self.tokens = [one for one in _TOKEN.findall(text) if not one.isspace() and one not in _SPACE]
        self.has_colon = ":" in self.tokens or "\\colon" in self.tokens
        self.at = 0
        self.functions = functions
        self.defined = defined
        self.arrays: Mapping[str, Any] = {}
        self.scalar_factors: Collection[str] = ()
        self.surface_operations: dict[tuple[int, int], str] | None = None
        self.out = Written()
        #: The greatest digit written in each base that is only a letter.
        self.over: dict[Any, int] = {}
        #: How many bars stand open.
        self.bars = 0

    # ---- marks

    def peek(self, ahead: int = 0) -> str:
        return self.tokens[self.at + ahead] if self.at + ahead < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        self.at += 1
        return token

    def need(self, token: str) -> None:
        if self.take() != token:
            raise NotReadError(f"{token} is missing")

    def group(self) -> Any:
        """What stands in braces, or the one mark that stands for it: ``\\frac12``."""
        if self.peek() == "{":
            self.take()
            value = self.sum()
            if self.peek() == "\\choose":
                import sympy as sp

                self.take()
                value = sp.binomial(value, self.sum())
            self.need("}")
            return value
        token = self.peek()
        if re.fullmatch(r"\d{2,}", token):
            self.tokens[self.at:self.at + 1] = [token[0], token[1:]]
        return self.atom()

    def raw_group(self) -> str:
        if self.peek() != "{":
            return self.take()
        self.take()
        depth, kept = 1, []
        while depth:
            token = self.take()
            if not token:
                raise NotReadError("a brace that is never shut")
            depth += (token == "{") - (token == "}")
            if depth:
                kept.append(token)
        return "".join(kept)

    # ---- statements

    def statements(self) -> Written:
        import sympy as sp

        alternatives = []
        pending = False
        while self.peek():
            connector = _connective(self.peek())
            if connector == "or":
                if pending or not self.out.statements:
                    raise NotReadError("the left alternative is missing")
                alternatives.append(tuple(self.out.statements))
                self.out.statements.clear()
                self.take()
                pending = True
                continue
            if self.peek() in (",", ";", "\\\\", ".") or connector is not None:
                if connector == "and":
                    if pending or not self.out.statements:
                        raise NotReadError("the left conjunction is missing")
                    pending = True
                elif pending:
                    raise NotReadError("an operand is missing after a connective")
                if self.peek() != "," and self.out.statements and isinstance(self.out.statements[-1], sp.Symbol):
                    # An explicit statement boundary cannot extend a list
                    # of variables into a later domain declaration.
                    if "\\in" in self.tokens[self.at + 1:]:
                        raise NotReadError("unqualified symbol before a domain declaration")
                self.out.listed = self.out.listed or self.peek() != "."
                self.take()
                continue
            if self.peek() in _MANY and self.out.statements:
                if pending:
                    raise NotReadError("an operand is missing after a connective")
                self.take()
                self.out.statements.append(...)
                continue
            self.out.statements.append(self.chain())
            pending = False
            if self.peek() and self.peek() not in (",", ";", ".", "\\\\") and self.peek() not in _MANY and _connective(self.peek()) is None and not self.peek().startswith(("\\text", "\\mbox")):
                raise NotReadError(f"{self.peek()} is left over")
            while self.peek().startswith(("\\text", "\\mbox", "\\mathrm")) and _connective(self.peek()) is None:
                self.out.units.append(re.sub(r"^\\\w+\s*\{|\}$", "", self.take()).strip())
        if pending:
            raise NotReadError("an operand is missing after a connective")
        if alternatives:
            groups = (*alternatives, tuple(self.out.statements))
            self.out.statements[:] = [sp.Or(*(sp.And(*_logical_rows(group)) for group in groups))]
            self.out.listed = False
        return self.out

    def chain(self) -> Any:
        import sympy as sp

        if self.peek() in ("\\neg", "\\lnot"):
            self.take()
            return sp.Not(sp.And(*_logical_rows((self.chain(),))))
        if _parenthesized_condition(self):
            return _logical_group(self)
        if self.has_colon and (layout := proportion_layout(self.tokens[self.at:])) is not None:
            return self.proportion(*layout)
        sides, ties = [self.side()], []
        while self.peek() in _RELATIONS:
            ties.append(_RELATIONS[self.take()])
            if ties[-1] == "in":
                if len(ties) != 1:
                    raise NotReadError("membership in a comparison chain")
                if self.peek() == "\\mathbb":
                    self.take()
                    field = {"R": sp.S.Reals, "Z": sp.S.Integers, "Q": sp.S.Rationals}.get(self.raw_group())
                    if field is None:
                        raise NotReadError("unknown or ambiguous number domain")
                    sides.append(field)
                else:
                    region = self.side()
                    if isinstance(region, tuple) and len(region) == 2 and all(
                        isinstance(bound, sp.Expr) and bound.is_extended_real for bound in region
                    ):
                        region = sp.Interval.open(*region)
                    sides.append(region)
                if self.peek() in _RELATIONS:
                    raise NotReadError("another comparison after set membership")
                break
            sides.append(self.side())
        if not ties and self.peek() in ("\\pmod", "\\bmod", "\\mod"):
            self.take()
            return "residue", sides[0], self.group()  # "congruent to 15 (mod 22)"
        if not ties:
            return sides[0]
        if "mod" in ties:
            if ties.count("mod") != len(ties) or self.peek() not in ("\\pmod", "\\bmod", "\\mod", "("):
                raise NotReadError("alike by what remainder is not said")
            if self.take() == "(":
                self.need("\\bmod" if self.peek() == "\\bmod" else "\\mod")
                by = self.sum()
                self.need(")")
            else:
                by = self.group()
            return tuple(("mod", one, other, by) for one, other in zip(sides, sides[1:], strict=False)) if len(sides) > 2 else ("mod", sides[0], sides[1], by)
        if "in" in ties:
            return "in", sides[0], sides[1]
        if self.over:
            # A digit is always less than the base it is written in.
            made = [_related({"==": sp.Eq, "<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge, "!=": sp.Ne}[tie], one, other)
                    for tie, one, other in zip(ties, sides, sides[1:], strict=False)]
            made += [sp.Gt(letter, digit) for letter, digit in self.over.items()]
            self.over = {}
            return tuple(made)
        relation = {"==": sp.Eq, "<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge, "!=": sp.Ne}
        made = [_related(relation[tie], one, other) for tie, one, other in zip(ties, sides, sides[1:], strict=False)]
        return made[0] if len(made) == 1 else tuple(made)

    def proportion(self, left: list[list[str]], right: list[list[str]], size: int) -> tuple[Any, ...]:
        from core.reasoning.proportions import proportional_rows

        def terms(parts: list[list[str]]) -> tuple[Any, ...]:
            values = []
            for part in parts:
                read = type(self)(" ".join(part), self.functions, self.defined).statements()
                if len(read.statements) != 1 or read.units or read.listed or read.base or read.in_degrees:
                    raise NotReadError("a ratio coordinate needs one scalar expression")
                values.append(read.statements[0])
                for divisor in read.denominators:
                    self.out.require_nonzero(divisor)
                self.out.function_calls.extend(read.function_calls)
            return tuple(values)

        if len(left) != len(right) or not 2 <= len(left) <= 16:
            raise NotReadError("a proportion needs the same number of terms on both sides")
        try:
            rows = proportional_rows(terms(left), terms(right))
        except ValueError as why:
            raise NotReadError(str(why)) from why
        self.at += size
        return rows

    def side(self) -> Any:
        """One side of a relation. A bracket that opens on an interval or a point is read as one."""
        if self.peek() in ("(", "[", "\\{", "\\langle", "\\lbrace"):
            kept = self.at
            try:
                found = self.bracketed()
                if self.peek() in ("", ",", ";", ".", "\\\\", "}", ")") or self.peek() in _RELATIONS or self.peek().startswith("\\text"):
                    return found
            except NotReadError:
                pass
            self.at = kept
        return self.sum()

    def bracketed(self) -> Any:
        import sympy as sp

        opens = self.take()
        shuts = {"(": (")", "]"), "[": ("]", ")"), "\\{": ("\\}",), "\\lbrace": ("\\rbrace",), "\\langle": ("\\rangle",)}[opens]
        inside = [self.side()]
        many = None
        while self.peek() == ",":
            self.take()
            if self.peek() in _MANY:
                self.take()
                many = len(inside)
                if self.peek() in shuts:
                    break
                continue
            inside.append(self.side())
        shut = self.take()
        if shut not in shuts or len(inside) < 2 and not opens.startswith("\\"):
            raise NotReadError("a bracket round one thing is only a bracket")
        if opens in ("\\{", "\\lbrace"):
            return sp.FiniteSet(*(_gone_on(inside, many) if many is not None else inside))
        if opens == "[" or shut == "]":
            if len(inside) != 2:
                raise NotReadError("an interval has two ends")
            return sp.Interval(inside[0], inside[1], opens == "(", shut == ")")
        return tuple(inside)

    # ---- sums and products

    def sum(self) -> Any:
        import sympy as sp

        terms: list[Any] = []
        cut: list[tuple[int, int]] = []
        gaps: list[int] = []
        start = self.at
        operations: set[str] = set()
        sign = self.sign()
        while True:
            if self.peek() in _MANY:
                self.take()
                gaps.append(len(terms))
                if self.peek() in ("", ",", ".", ";", ")", "]", "}", "\\\\") or self.peek() in _RELATIONS:
                    return self.for_ever(terms, cut, gaps)
                sign = self.sign(needed=True)
                continue
            begins = self.at
            term = self.product()
            cut.append((begins, self.at))
            terms.append(-term if sign < 0 else term)
            if self.peek() not in ("+", "-", "\\pm"):
                break
            if self.peek() == "\\pm":
                raise NotReadError("two values at once")
            if self.surface_operations is not None:
                operations.add(self.peek())
            sign = self.sign(needed=True)
        if self.surface_operations is not None and not gaps and len(operations) == 1:
            self.surface_operations[start, self.at] = "add" if "+" in operations else "subtract"
        if not gaps:
            if any(isinstance(t, sp.MatrixBase) for t in terms):
                if not all(isinstance(t, sp.MatrixBase) and t.shape == terms[0].shape for t in terms):
                    raise ArraySumError("addition needs arrays of the same shape")
                return sum(terms[1:], terms[0])
            return sp.Add(*terms) if len(terms) > 1 else terms[0]
        return self.gone_on(terms, cut, gaps, sp.Add)

    def sign(self, *, needed: bool = False) -> int:
        sign, found = 1, False
        while self.peek() in ("+", "-"):
            sign = -sign if self.take() == "-" else sign
            found = True
        if needed and not found:
            raise NotReadError("a sign is missing")
        return sign

    def gone_on(self, terms: Sequence[Any], cut: Sequence[tuple[int, int]], gaps: Sequence[int], put: Any) -> Any:
        """All of "a + b + ... + z", where the dots stand after so many terms as ``gaps`` says."""
        import sympy as sp

        gap = gaps[0]
        if gap < 2 or len(terms) <= gaps[-1]:
            raise NotReadError("too little is written to go on from")
        if len(gaps) > 1 or len(terms) > gap + 1:
            return put(*self.every_term(terms, cut, gaps))
        by_shape = self.by_shape(cut, gap)
        if by_shape is not None:
            if not all(_alike(abs(one), abs(other)) for one, other in zip(by_shape[:gap], terms, strict=False)):
                raise NotReadError("the terms do not go on as they begin")
            signs = _signs_that_repeat([_same_way(one, other) for one, other in zip(terms[:gap], by_shape, strict=False)])
            if not _alike(terms[-1], signs[(len(by_shape) - 1) % len(signs)] * by_shape[-1]):
                raise NotReadError("the last does not have the sign its place gives it")
            return put(*[signs[at % len(signs)] * one for at, one in enumerate(by_shape)])
        terms, powers = _powers_as_names(terms)
        first, second, last = terms[0], terms[1], terms[-1]
        step = sp.simplify(second - first)
        if all(sp.simplify(terms[at + 1] - terms[at] - step) == 0 for at in range(gap - 1)) and step != 0:
            many = sp.simplify((last - first) / step + 1)
            if many.is_Integer and not gap < many or many.is_number and not many.is_Integer or many.free_symbols & powers.keys():
                raise NotReadError("the last does not follow from the first")
            if put is sp.Add:
                return (sp.factor(many * (first + last) / 2) if not many.is_number else many * (first + last) / 2).xreplace(powers)
            if many.is_Integer and many <= _TERMS:
                return sp.Mul(*[first + step * at for at in range(int(many))]).xreplace(powers)
            if step == 1 and first in (1, 2):
                return sp.factorial(last)
            raise NotReadError("a product that is not written out")
        if first == 0 or step == 0 or put is not sp.Add:
            raise NotReadError("terms that do not go on evenly")
        ratio = sp.radsimp(sp.simplify(second / first))
        if any(sp.simplify(terms[at + 1] - terms[at] * ratio) != 0 for at in range(gap - 1)) or not (last.is_number and ratio.is_number):
            raise NotReadError("terms that do not go on evenly")
        many = sp.log(abs(last / first)) / sp.log(abs(ratio)) + 1
        count = sp.Integer(round(float(many)))
        if first * sp.Pow(ratio, count - 1) != last and sp.simplify(first * ratio ** (count - 1) - last) != 0:
            raise NotReadError("the last does not follow from the first")
        return first * (ratio ** count - 1) / (ratio - 1)

    def every_term(self, terms: Sequence[Any], cut: Sequence[tuple[int, int]], gaps: Sequence[int]) -> list[Any]:
        """Each term of "1 - 2 + 3 - 4 + ... - 98 + 99", and that every term written stands in its place among them."""
        import sympy as sp

        gap = gaps[0]
        plain = self.by_shape([*cut[:gap], cut[-1]], gap)
        if plain is not None:
            signs = _signs_that_repeat([_same_way(one, other) for one, other in zip(terms[:gap], plain, strict=False)])
        else:
            short, powers = _powers_as_names(terms)
            turns = all(sp.simplify(one / other).is_negative for one, other in zip(short[:gap], short[1:gap], strict=False))
            signs, first = (1, -1) if turns else (1,), short[0]
            step = sp.simplify((-short[1] if turns else short[1]) - first)
            last = max((short[-1], -short[-1]), key=lambda one: bool(sp.simplify((one - first) / step).is_nonnegative)) if step != 0 else first
            many = sp.simplify((last - first) / step + 1) if step != 0 else sp.S.Zero
            if not many.is_Integer or not gap < many <= _TERMS:
                raise NotReadError("the terms do not go on evenly")
            plain = [(first + step * at).xreplace(powers) for at in range(int(many))]
        every = [signs[at % len(signs)] * one for at, one in enumerate(plain)]
        at = 0
        for low, high in zip((0, *gaps), (*gaps, len(terms)), strict=True):
            part = terms[low:high]
            starts = [len(every) - len(part)] if high == len(terms) else range(at, len(every) - len(part) + 1)
            at = next((begins + len(part) for begins in starts if begins >= at
                       and all(_alike(one, other) for one, other in zip(part, every[begins:], strict=False))), -1)
            if at < 0 or low == 0 and at != len(part):
                raise NotReadError("a term that is not among the others")
        return every

    def for_ever(self, terms: Sequence[Any], cut: Sequence[tuple[int, int]], gaps: Sequence[int]) -> Any:
        """What "a + b + c + ..." comes to, where nothing stands after the dots: three terms and more that all follow one rule."""
        from core.reasoning.sums_without_end import sum_without_end

        if len(gaps) != 1 or len(terms) < 3 or any(one.free_symbols for one in terms):
            raise NotReadError("too little is written to go on from")
        came = sum_without_end(terms, self.by_number(cut))
        if came is None:
            raise NotReadError("what the terms come to is not settled")
        return came

    def by_number(self, cut: Sequence[tuple[int, int]]) -> Any | None:
        """The term in place k as an expression in k, counted from nought, where the marks differ only in numbers that change evenly."""
        import sympy as sp

        shapes = [_with_whole_numbers(self.tokens[low:high]) for low, high in cut]
        if len({len(one) for one in shapes}) != 1:
            return None
        place, marks = sp.Symbol("k", integer=True, nonnegative=True), []
        for column in zip(*shapes, strict=True):
            if len(set(column)) == 1:
                marks += _as_marks(column[0])
                continue
            steps = {b - a for a, b in zip(column, column[1:], strict=False)} if all(isinstance(one, int) for one in column) else set()
            if len(steps) != 1:
                return None
            marks += ["(", *_as_marks(column[0]), "+", *_as_marks(steps.pop()), "k", ")"]
        inner = _Reader("", self.functions, self.defined)
        inner.tokens = marks
        term = inner.product()
        return None if inner.peek() else term.subs(sp.Symbol("k"), place)

    def by_shape(self, cut: Sequence[tuple[int, int]], gap: int) -> list[Any] | None:
        """Every term, where the marks of the terms are the same but for numbers that change evenly. None where they are not."""
        shapes = [_with_whole_numbers(self.tokens[low:high]) for low, high in cut]
        if len({len(one) for one in shapes}) != 1:
            return None
        places = [at for at in range(len(shapes[0])) if len({one[at] for one in shapes}) > 1]
        if not places or any(not isinstance(one[at], int) for one in shapes for at in places):
            return None
        many = None
        steps: dict[int, tuple[int, int]] = {}
        for at in places:
            numbers = [one[at] for one in shapes]
            step = numbers[1] - numbers[0]
            if step == 0 or any(numbers[k + 1] - numbers[k] != step for k in range(gap - 1)) or (numbers[-1] - numbers[0]) % step:
                return None
            count = (numbers[-1] - numbers[0]) // step + 1
            if many not in (None, count) or count <= gap:
                return None
            many = count
            steps[at] = numbers[0], step
        if many is None or many > _TERMS:
            return None
        out = []
        for number in range(many):
            marks = [each for at, mark in enumerate(shapes[0]) for each in _as_marks(steps[at][0] + steps[at][1] * number if at in steps else mark)]
            inner = _Reader("", self.functions, self.defined)
            inner.tokens = marks
            term = inner.product()
            if inner.peek():
                raise NotReadError("a generated term was not read in full")
            out.append(term)
            for divisor in inner.out.denominators:
                self.out.require_nonzero(divisor, limit=128)
            self.out.function_calls.extend(inner.out.function_calls)
        return out

    def product(self) -> Any:
        import sympy as sp

        begins = self.at
        start = begins
        operations: list[str] = []
        value = self.power()
        cut, factors, gap = [(begins, self.at)], [value], None
        while True:
            token = self.peek()
            if token in _MANY and (self.peek(1) in ("\\cdot", "\\times", "*") or self.tokens[self.at - 1:self.at] in (["\\cdot"], ["\\times"]) or factors and token == "\\cdots" and self.peek(1) not in ("+", "-", "")):
                self.take()
                gap = len(factors)
                if self.peek() in ("\\cdot", "\\times", "*"):
                    self.take()
            elif token in ("\\cdot", "\\times", "*"):
                self.take()
                if self.peek() in _MANY:
                    continue
            elif token in ("/", "\\div", ":"):
                self.take()
                if self.surface_operations is not None:
                    operations.append("divide")
                other = self.power()
                self.out.require_nonzero(other)
                value = value / other
                factors.append(1 / other)
                cut.append((self.at, self.at))
                continue
            elif token in ("\\bmod", "\\mod"):
                self.take()
                return sp.Mod(value, self.power())
            elif self.is_made_up(token) and self.peek(1) not in ("", ",", ")", "="):
                self.take()
                other = self.power()
                if len(factors) != 1:
                    raise NotReadError("which comes first is not said")
                value = sp.Function(f"op {token}")(value, other)
                factors, cut = [value], [(begins, self.at)]
                continue
            elif not _goes_on(token, self.bars):
                break
            begins = self.at
            other = self.power()
            if isinstance(value, tuple) or isinstance(other, tuple):
                raise NotReadError("a point in a product")
            if token in ("\\cdot", "\\times") and all(getattr(one, "is_Matrix", False) and one.shape[1] == 1 for one in (value, other)):
                if value.shape != other.shape or token == "\\times" and value.shape[0] != 3:
                    raise NotReadError("columns that are not alike")
                value = value.dot(other) if token == "\\cdot" else value.cross(other)
                factors, cut = [value], [(begins, self.at)]
                continue
            if self.surface_operations is not None:
                operations.append("multiply")
            value = value * other
            factors.append(other)
            cut.append((begins, self.at))
        if self.surface_operations is not None and gap is None and operations and len(set(operations)) == 1:
            self.surface_operations[start, self.at] = operations[0]
        return self.gone_on(factors, cut, [gap], sp.Mul) if gap is not None else value

    @staticmethod
    def is_made_up(token: str) -> bool:
        """Whether a mark is none of arithmetic's own, so that only the text can say what it does."""
        return token in ("@", "#", "\\#", "\\&", "\\star", "\\oslash", "\\otimes", "\\oplus", "\\ominus", "\\odot", "\\diamond", "\\diamondsuit", "\\heartsuit", "\\spadesuit",
                         "\\clubsuit", "\\circ", "\\bullet", "\\triangle", "\\Box", "\\square", "\\nabla", "\\bowtie", "\\dagger", "\\ast", "\\wedge", "\\vee", "\\bigstar", "\\clubsuit")

    # ---- powers and what they are of

    def power(self) -> Any:
        import sympy as sp

        if self.peek() == "-":
            self.take()
            return -self.power()
        value = self.atom()
        while True:
            token = self.peek()
            if token == "!":
                self.take()
                value = sp.factorial(value) if not value.is_Integer or value < 2000 else sp.factorial(value, evaluate=False)
            elif token in ("%", "\\%"):
                self.take()
                value = value / 100
            elif token == "^":
                self.take()
                if self.peek() in ("\\circ", "\\degree") or self.peek() == "{" and self.peek(1) == "\\circ":
                    self.raw_group()
                    self.out.in_degrees = True
                    value = value * sp.pi / 180
                    continue
                if self.peek() in ("\\prime", "'"):
                    raise NotReadError("a mark for a derivative")
                exponent = self.group()
                if isinstance(value, tuple) or isinstance(exponent, tuple):
                    raise NotReadError("a power of a point")
                if exponent.is_nonpositive and not getattr(value, "is_Matrix", False):
                    self.out.require_nonzero(value)
                if getattr(value, "is_Matrix", False):
                    from core.reasoning.matrix_conditions import matrix_power

                    value = matrix_power(value, exponent)
                else:
                    value = _pow(value, exponent)
            elif token in ("\\degree",):
                self.take()
                self.out.in_degrees = True
                value = value * sp.pi / 180
            else:
                return value

    def atom(self) -> Any:  # noqa: PLR0911, PLR0912
        import sympy as sp

        token = self.take()
        if not token:
            raise NotReadError("something is missing")
        if self.arrays and (key := "".join(token.split())) in self.arrays:
            return self.arrays[key]
        if re.fullmatch(r"\d[\d,{}\\!]*(?:\.\d*)?|\.\d+", token):
            return self.number(token)
        if token in ("(", "[", "{"):
            value = self.sum()
            if self.peek() == "\\choose" and token == "{":
                self.take()
                value = sp.binomial(value, self.sum())
            if self.peek() in _RELATIONS or self.peek() == ",":
                raise NotReadError("more than a value in brackets")
            self.need({"(": ")", "[": "]", "{": "}"}[token])
            return value
        if token == "\\det":
            of = self.atom()
            if getattr(of, "is_Matrix", False) and of.is_square:
                return of.det()
            # The determinant of a power is the power of the determinant.
            return sp.Function("det")(of.base) ** of.exp if of.is_Pow and of.base.is_Symbol and of.exp.is_Integer else sp.Function("det")(of)
        if re.fullmatch(r"\\(?:operatorname|text|mathrm)\*?\s*\{\s*proj\s*\}", token) and self.peek() == "_":
            self.take()
            line, of = self.group(), self.power()
            if not all(getattr(one, "is_Matrix", False) for one in (line, of)) or line.shape != of.shape or (made := onto(line)) is None:
                raise NotReadError("a projection of what is no column")
            return made * of
        if token in ("|", "\\lvert", "\\vert", "\\|"):
            self.bars += token == "|"
            value = self.sum()
            self.bars -= token == "|"
            self.need({"\\lvert": "\\rvert"}.get(token, token))
            return value.norm() if getattr(value, "is_Matrix", False) else sp.Abs(value) if token != "\\|" else _no_length()
        if token in ("\\lfloor", "\\lceil"):
            value = self.sum()
            self.need("\\rfloor" if token == "\\lfloor" else "\\rceil")
            return sp.floor(value) if token == "\\lfloor" else sp.ceiling(value)
        if token == "\\frac":
            above, below = self.group(), self.group()
            self.out.require_nonzero(below)
            return above / below
        if token == "\\sqrt":
            index = sp.Integer(2)
            if self.peek() == "[":
                self.take()
                index = self.sum()
                self.need("]")
            value = self.group()
            return sp.real_root(value, index) if index != 2 and value.is_number and value.is_real else sp.root(value, index)
        if token in ("\\binom", "\\dbinom", "\\tbinom"):
            return sp.binomial(self.group(), self.group())
        if token == "\\pi":
            return sp.pi
        if token == "\\infty":
            return sp.oo
        if token in ("\\sum", "\\prod"):
            return self.added_up(token)
        if token == "\\log":
            base = self.lowered()
            value = self.argument()
            return sp.log(value) / sp.log(base if base is not None else 10)
        name = token.lstrip("\\")
        if token.startswith("\\") and name in _OF_ONE:
            return self.of_one(name)
        if token.startswith("\\") and name in _OF_MANY or (match := re.fullmatch(r"\\(?:text|operatorname|mathrm)\*?\s*\{\s*(\w+)\s*\}", token)) and match[1].lower() in _OF_MANY:
            name = name if name in _OF_MANY else match[1].lower()  # type: ignore[index]
            inside = self.arguments()
            return getattr(sp, _OF_MANY[name])(*inside)
        if token == "\\begin":
            return self.set_out()
        if self.is_made_up(token) and self.peek() == "(":
            return sp.Function(f"op {token}")(*self.arguments())
        if token in ("\\angle", "\\triangle", "\\overline", "\\overrightarrow", "\\overleftrightarrow", "\\widehat", "\\odot"):
            letters = self.raw_group() if self.peek() == "{" else "".join(iter(lambda: self.take() if re.fullmatch(r"[A-Z]", self.peek()) else "", ""))
            if token == "\\overline" and re.fullmatch(r"[a-z\d]+", letters) and not letters.isdigit():
                raise NotReadError("digits written side by side")
            return Named(token[1:], letters)
        if token.startswith(("\\mathbf", "\\bold", "\\mathcal", "\\mathrm")):
            inner = re.sub(r"^\\\w+\s*\{|\}$", "", token).strip()
            if not re.fullmatch(r"[A-Za-z]", inner):
                raise NotReadError("a word among the marks")
            return sp.Symbol(inner)
        if token in _LETTERS or re.fullmatch(r"[A-Za-z]", token):
            return self.letter(name)
        raise NotReadError(f"{token} is not known")

    def number(self, token: str) -> Any:
        import sympy as sp

        plain = re.sub(r"[,{}\\!]", "", token)
        # "2A_{16}", "73B_a": the letters before the base are digits too.
        on = self.at
        while on < len(self.tokens) and re.fullmatch(r"[A-Z]|\d+", self.tokens[on]):
            on += 1
        if on > self.at and on < len(self.tokens) and self.tokens[on] == "_" and plain.isdigit():
            plain += "".join(self.tokens[self.at:on])
            self.at = on
        if self.peek() == "\\overline" and "." in plain:
            self.take()
            again = self.raw_group()
            if not again.isdigit():
                raise NotReadError("what is said over again is no number")
            whole, _, after = plain.partition(".")
            shift = sp.Integer(10) ** len(after)
            return (sp.Integer((whole + after) or "0") + sp.Rational(int(again), 10 ** len(again) - 1)) / shift
        if self.peek() == "_":
            self.take()
            written = self.raw_group()
            base = _base_of(written)
            if base is None and re.fullmatch(r"[a-z]", written) and plain.isalnum():
                # In a base that is not known, a number is a sum of the powers of it.
                letter = sp.Symbol(written)
                self.over[letter] = max(self.over.get(letter, 1), *(int(one, 36) for one in plain))
                return sp.Add(*(int(one, 36) * letter ** at for at, one in enumerate(reversed(plain))))
            if base is None or any(int(one, 36) >= base for one in plain):
                raise NotReadError("a number in a base that is not read")
            self.out.base = base
            return sp.Integer(int(plain, base))
        value = sp.Rational(plain)
        # "3\frac{1}{2}" is three and a half.
        if value.is_Integer and self.peek() == "\\frac" and re.fullmatch(r"\{?\d+\}?\{?\d+\}?", "".join(self.tokens[self.at + 1:self.at + 7]).split("}}")[0] or "x"):
            kept = self.at
            part = self.atom()
            if part.is_Rational and 0 < part < 1:
                return value + part
            self.at = kept
        return value

    def letter(self, name: str) -> Any:
        import sympy as sp

        low = self.peek() == "_"
        if low:
            self.take()
            name = f"{name}_{self.raw_group()}"
        if name in self.functions and (self.peek() == "(" or self.peek() == "^" and "".join(self.tokens[self.at:self.at + 6]) == "^{-1}("):
            back = self.peek() == "^"
            if back:
                self.at += 5
            inside = self.arguments()
            if not back and name in self.defined:
                return self.defined[name](*inside)
            called = sp.Function(f"{name}^-1" if back else name)(*inside)
            self.out.function_calls.append(called)
            return called
        # A capital beside a capital is a segment or a shape by its corners.
        if not low and re.fullmatch(r"[A-Z]", name) and re.fullmatch(r"[A-Z]", self.peek() or "-"):
            stop = self.at
            while stop < len(self.tokens) and re.fullmatch(r"[A-Z]", self.tokens[stop]):
                stop += 1
            if name in self.scalar_factors and all(token in self.scalar_factors for token in self.tokens[self.at:stop]):
                return sp.Symbol(name)
            letters = name
            while re.fullmatch(r"[A-Z]", self.peek() or "-"):
                letters += self.take()
            return Named("corners", letters) if len(letters) != 2 else sp.Symbol(letters, positive=True)
        if name == "i":
            return sp.I
        if name == "e":
            return sp.E
        return sp.Symbol(name)

    def lowered(self) -> Any | None:
        if self.peek() != "_":
            return None
        self.take()
        return self.group()

    def arguments(self) -> list[Any]:
        self.need("(")
        inside = [self.sum()]
        while self.peek() == ",":
            self.take()
            inside.append(self.sum())
        self.need(")")
        return inside

    def argument(self) -> Any:
        """What a function named by a word is of: a bracket, or the factors up to the next sign, bracket or function."""
        import sympy as sp

        if self.peek() in ("(", "[", "{"):
            value = self.atom()
            while self.peek() == "!":  # the logarithm of (n − 1)!, and not the factorial of a logarithm
                self.take()
                value = sp.factorial(value)
            return value
        value = self.power()
        while _goes_on(self.peek(), self.bars) and self.peek() not in ("(", "[") and self.peek().lstrip("\\") not in _OF_ONE and self.peek() != "\\log":
            value = sp.Mul(value, self.power())
        return value

    def of_one(self, name: str) -> Any:
        import sympy as sp

        raised = None
        if self.peek() == "^":
            self.take()
            raised = self.group()
        function = getattr(sp, _OF_ONE[name])
        value = self.argument()
        if raised == -1 and (back := getattr(sp, "a" + _OF_ONE[name], None)) is not None:
            return back(value)  # cot⁻¹ 3 is the angle whose cotangent is 3
        return function(value) ** raised if raised is not None else function(value)

    def added_up(self, token: str) -> Any:
        import sympy as sp

        self.need("_")
        low = _Reader("", self.functions, self.defined)
        low.tokens = _split(self.raw_group())
        first = low.chain()
        self.need("^")
        last = self.group()
        if not isinstance(first, sp.Eq) or not first.lhs.is_Symbol and first.lhs is not sp.I:
            raise NotReadError("what it is added up over is not said")
        index = sp.Symbol("i") if first.lhs is sp.I else first.lhs
        body = self.product()
        if first.lhs is sp.I:
            body = body.subs(sp.I, index)
        if token == "\\prod":
            return sp.Product(body, (index, first.rhs, last))
        return sp.Sum(body, (index, first.rhs, last))  # worked out when it is asked for: a long one takes its time

    def set_out(self) -> Any:
        """A matrix or a function with cases written on separate lines."""
        import sympy as sp

        kind = self.raw_group().rstrip("*")
        if kind == "cases":
            return self.cases()
        if kind not in ("pmatrix", "bmatrix", "vmatrix", "matrix"):
            raise NotReadError(f"{kind} is not read")
        rows: list[list[Any]] = [[]]
        # The marks between cells were taken out with the spaces, so cells are told apart by the text they stand in.
        while not (self.peek() == "\\end"):
            if not self.peek():
                raise NotReadError("a matrix that is never shut")
            if self.peek() == "\\\\":
                self.take()
                rows.append([])
                continue
            if self.peek() == "\\nextcell":
                self.take()
                continue
            cell = self.sum()
            if isinstance(cell, sp.MatrixBase):
                raise NotReadError("an array entry must be scalar")
            rows[-1].append(cell)
            if self.arrays and (len(rows) > 4 or len(rows[-1]) > 4):
                raise NotReadError("array outside the supported dimensions")
        self.take()
        if self.raw_group().rstrip("*") != kind:
            raise NotReadError("the matrix closes a different environment")
        rows = [one for one in rows if one]
        if len({len(one) for one in rows}) != 1:
            raise NotReadError("rows of different lengths")
        made = sp.Matrix(rows)
        return made.det() if kind == "vmatrix" else made

    def cases(self) -> Any:
        """Read expressions and ordered conditions in two separate columns."""
        import sympy as sp

        branches = []
        outer = self.out
        self.out = Written()
        try:
            while self.peek() != r"\end":
                if len(branches) >= 12:
                    raise NotReadError("too many cases")
                value = self.sum()
                self.need(r"\nextcell")
                marker = re.fullmatch(r"\\(?:text|mbox|textrm)\s*\{\s*(if|otherwise)\s*\}", self.peek())
                if marker is not None:
                    self.take()
                if marker is not None and marker[1] == "otherwise":
                    condition = sp.true
                    if self.peek() not in (r"\\", r"\end"):
                        raise NotReadError("the default case has another condition")
                else:
                    groups = []
                    current = []
                    while True:
                        part = self.chain()
                        atoms = part if isinstance(part, tuple) else (part,)
                        if not all(isinstance(row, sp.Rel) for row in atoms):
                            raise NotReadError("a case has no complete condition")
                        current.extend(atoms)
                        connector = _connective(self.peek())
                        if connector is None:
                            break
                        self.take()
                        if connector == "or":
                            groups.append(sp.And(*current))
                            current = []
                    condition = sp.Or(*groups, sp.And(*current))
                if not isinstance(value, sp.Expr):
                    raise NotReadError("a case must give one number")
                branches.append((value, condition))
                if self.peek() in (",", ";", ".") and self.peek(1) in (r"\\", r"\end"):
                    self.take()  # a line of cases may end in a comma, and the last in a full stop
                if self.peek() == r"\\":
                    self.take()
                elif self.peek() != r"\end":
                    raise NotReadError("a case is missing its row separator")
                if condition is sp.true and self.peek() != r"\end":
                    raise NotReadError("the default case must be last")
            self.take()
            if self.raw_group() != "cases" or not branches:
                raise NotReadError("the cases are incomplete")
            if self.out.denominators:
                raise NotReadError("a case has an unresolved domain restriction")
        finally:
            self.out = outer
        return sp.Piecewise(*branches, evaluate=False)


def _powers_as_names(terms: Sequence[Any]) -> tuple[list[Any], dict[Any, Any]]:
    """The terms with a name in place of each power of a sum, and what each name stands for.

    28 December 2026: "(x-1)^{2007} + 2(x-2)^{2006} + ..." had its powers multiplied out to see whether its terms go on evenly. The
    question was given up after its ten seconds, the work went on behind it, and the four questions after it were lost. Terms that go on
    evenly hold the same powers, and under a name each is as short as a letter.
    """
    import sympy as sp

    found = sorted({one for term in terms for one in term.atoms(sp.Pow) if one.base.is_Add and one.exp != -1}, key=sp.default_sort_key)
    named = {one: sp.Dummy(f"power_{at}") for at, one in enumerate(found)}
    return [one.xreplace(named) for one in terms], {name: one for one, name in named.items()}


def _alike(one: Any, other: Any) -> bool:
    """Whether two terms are the same, with no power of a sum multiplied out to tell."""
    import sympy as sp

    if one == other:
        return True
    (short,), _ = _powers_as_names([one - other])
    return sp.simplify(short) == 0


def _same_way(one: Any, other: Any) -> int:
    """1 where a term is the same as ``other``, and -1 where it is the same with the other sign."""
    return 1 if _alike(one, other) else -1


def _signs_that_repeat(signs: Sequence[int]) -> Sequence[int]:
    """The shortest run of signs that the written ones repeat. One longer than plus and minus in turn has to be seen twice.

    "1 + 2 - 3 + 4 + 5 - 6 + ... - 99" came to 4950 before 28 December 2026: any signs but "+ -" were taken for all plus.
    """
    for many in range(1, len(signs) + 1):
        if all(one == signs[at % many] for at, one in enumerate(signs)) and (many <= 2 or 2 * many <= len(signs)):
            return signs[:many]
    raise NotReadError("the signs do not repeat")


def _with_whole_numbers(tokens: Sequence[str]) -> list[str | int]:
    """The marks of a term with every whole number as one, whether it stands in braces or not: i^2 is written as i^{-2} is."""
    out: list[str | int] = []
    at = 0
    while at < len(tokens):
        braced = re.match(r"\{ (-)? ?(\d+) \}", " ".join(tokens[at:at + 4]))
        if braced:
            out.append(int((braced[1] or "") + braced[2]))
            at += 4 if braced[1] else 3
        else:
            out.append(int(tokens[at]) if tokens[at].isdigit() else tokens[at])
            at += 1
    return out


def _as_marks(one: str | int) -> list[str]:
    return [one] if isinstance(one, str) else ["{", *(["-"] if one < 0 else []), str(abs(one)), "}"]


def _no_length() -> Any:
    raise NotReadError("the length of something that is not given by its parts")


def read_with_occurrences(text: str) -> tuple[Written, dict[Any, Any]]:
    """Preserve the source operands through simplification for a separate type check.

    Each occurrence of a scalar gets a different identity so e.g. adding a
    time to a mass and then subtracting that time is still visible. Callers
    use the original grammar for values and this reading for types only.
    """
    import sympy as sp

    bindings: dict[Any, Any] = {}

    class Occurrences(_Reader):
        def letter(self, name: str) -> Any:
            result = super().letter(name)
            if isinstance(result, sp.Symbol):
                alias = sp.Dummy()
                bindings[alias] = result
                return alias
            return result

    found = Occurrences(text, (), {}).statements()
    return found, bindings


def read_tex(text: str, *, functions: Collection[str] = (), defined: dict[str, Callable[..., Any]] | None = None,
             arrays: Mapping[str, Any] | None = None, scalar_factors: Collection[str] = (),
             requested_operation: str = "") -> Written:
    """What ``text`` states. NotReadError where some of it is not read."""
    import sympy as sp

    if re.search(r"[a-z]{2,}\s+[a-z]{2,}", re.sub(r"\\[A-Za-z]+(?:\s*\{[a-z]+\})?", " ", text)):
        raise NotReadError("words, and no mathematics")
    # What lines a matrix up stands between its cells; elsewhere it only lines things up.
    text = re.sub(r"(\\begin\{(?P<grid>[pbv]?matrix|cases)\})(.*?)(\\end\{(?P=grid)\})",
                  lambda one: one[1] + one[3].replace("&", " \\nextcell ") + one[4], text, flags=re.DOTALL)
    text = re.sub(r"\\(?:begin|end)\{(?:align|aligned|equation|gather|gathered|split|array|eqnarray)\*?\}(?:\{[lcr|]*\})?", " ", text)
    try:
        reader = _Reader(text.replace("\\rm ", " "), functions, defined or {})
        reader.arrays = arrays or {}
        reader.scalar_factors = scalar_factors
        if requested_operation:
            reader.surface_operations = {}
        result = reader.statements()
        if (reader.surface_operations is not None
                and reader.surface_operations.get((0, len(reader.tokens))) != requested_operation):
            raise NotReadError("the written operation disagrees with the request")
        return result
    except (TypeError, AttributeError, OverflowError, ZeroDivisionError, RecursionError, sp.SympifyError,
            sp.matrices.exceptions.ShapeError) as why:
        raise NotReadError(f"it could not be built: {type(why).__name__}") from why
