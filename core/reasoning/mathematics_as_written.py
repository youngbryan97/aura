"""Mathematics as pages write it, in TeX or in plain type, read as ``read_expression`` reads it.

A page gives a formula as ``\\frac{C}{(1+i)^n}``, as ``P [ i(1 + i)^n ] / [ (1 + i)^n - 1]`` or as ``V × I``, and a
worked example beside it as ``\\frac{\\$1000}{(1+0.10)^{5}} = \\$620.92``. Each is turned into the one plain form that
core/reasoning/read_as_mathematics.py builds safely, and read there; nothing here evaluates anything.

Two things a page leaves to its reader are read both ways where they could be either. Letters side by side are a
product in TeX (``rP``), and a name in plain type (``BMI``); a name the page itself gives a meaning to stays whole in
either. Which reading is right is for what reads it to settle, by a worked example or another source.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterator
from typing import Any

__all__ = ["LETTERS", "PHRASES", "TEX", "chains_read", "displayed_equations", "equations_in", "read_written", "restored", "typed", "ways_of_reading"]

#: TeX commands that only space or size what follows.
_SPACING = {",", ";", ":", "!", " ", "quad", "qquad", "left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr",
            "Bigl", "Bigr", "displaystyle", "textstyle", "limits", "nolimits", "mathstrut", "$", "{", "}"}
#: TeX commands whose argument is a word: a name, written out.
_WORDED = {"text", "textrm", "textit", "textbf", "textsf", "mathrm", "mathit", "mathbf", "mathsf", "boldsymbol",
           "operatorname", "rm", "it", "bf", "mbox"}
#: TeX commands that are an operation.
_OPERATIONS = {"cdot": "*", "times": "*", "ast": "*", "div": "/", "over": "/", "%": "%", "pm": "+", "lbrack": "(",
               "rbrack": ")", "lparen": "(", "rparen": ")", "lbrace": "(", "rbrace": ")", "langle": "(", "rangle": ")"}
#: The functions ``read_expression`` builds, as TeX and plain type name them.
FUNCTIONS = {"sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "sqrt", "ln", "log", "exp", "abs",
             "floor", "ceiling", "max", "min"}
_TEX_FUNCTIONS = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "lg": "log", **{f: f for f in FUNCTIONS}}
_GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta", "iota", "kappa",
          "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega", "Gamma",
          "Delta", "Theta", "Lambda", "Xi", "Sigma", "Upsilon", "Phi", "Psi", "Omega", "wp", "ell"}
#: Plain type's own signs.
_PLAIN = str.maketrans({"×": "*", "·": "*", "⋅": "*", "∙": "*", "÷": "/", "−": "-", "–": "-", "—": "-", "√": " sqrt ",
                        "π": " pi ", "[": "(", "]": ")", "{": "(", "}": ")", "$": "", "£": "",
                        "€": "", "¥": "", " ": " ", " ": " ", " ": " "})
#: Type set above and below the line, as the signs it raises or lowers.
_ABOVE = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ", "0123456789+-=()ni")
_BELOW = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₙₘₖₚₛₜₕᵢⱼₗᵣᵤᵥ", "0123456789+-=()aeoxnmkpsthijlruv")
#: A whole name, kept whole: written ⟨name⟩ between the two stages.
_WHOLE = re.compile(r"⟨([A-Za-z0-9_]+)⟩")
_TOKEN = re.compile(r"⟨[A-Za-z0-9_]+⟩|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+|[A-Za-z]+[0-9]*(?:_[A-Za-z0-9]+)*|\*\*|[-+*/(),%]|\S")


class NotWrittenError(ValueError):
    """Text that is not mathematics as it is written."""


def _group(s: str, i: int) -> tuple[str, int]:
    """The text inside the braces opening at ``s[i]``, and where it ends."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "\\":
            continue
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise NotWrittenError("a brace left open")


def _argument(s: str, i: int) -> tuple[str, int]:
    """One argument of a TeX command at ``s[i]``: a group, a command, or one character."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        raise NotWrittenError("a command with nothing after it")
    if s[i] == "{":
        return _group(s, i)
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        if m is None:
            raise NotWrittenError("TeX that ends in the middle of a command")
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _word(text: str) -> str:
    """A worded argument as one whole name, or as the number it is."""
    words = re.findall(r"[A-Za-z0-9]+", text)
    if not words:
        return ""
    joined = "_".join(words)
    return joined if re.fullmatch(r"\d+(?:_\d+)?", joined) is None else joined.replace("_", ".", 1)


def _tex(s: str) -> str:
    """TeX as plain type, with each whole name written ⟨name⟩."""
    out: list[str] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            if m is None:
                raise NotWrittenError("TeX that ends in the middle of a command")
            name, i = m.group(1), i + len(m.group(0))
            if name in ("frac", "dfrac", "tfrac", "cfrac"):
                top, i = _argument(s, i)
                bottom, i = _argument(s, i)
                out.append(f"(({_tex(top)})/({_tex(bottom)}))")
            elif name == "sqrt":
                root = None
                if s[i:i + 1] == "[":
                    end = s.find("]", i)
                    if end < 0:
                        raise NotWrittenError("a root whose degree is never closed")
                    root, i = s[i + 1:end], end + 1
                inside, i = _argument(s, i)
                out.append(f"sqrt({_tex(inside)})" if root is None else f"(({_tex(inside)})^(1/({_tex(root)})))")
            elif name in _WORDED:
                inside, i = _argument(s, i)
                word = _word(inside)
                out.append(f"⟨{word}⟩" if word and not word[0].isdigit() else word)
            elif name in _TEX_FUNCTIONS:
                out.append(f" {_TEX_FUNCTIONS[name]} ")
            elif name in _OPERATIONS:
                out.append(_OPERATIONS[name])
            elif name in _GREEK:
                out.append(f"⟨{name}⟩")
            elif name == "pi":
                out.append(" pi ")
            elif name in _SPACING or name in ("[", "]", "(", ")"):
                out.append({"[": "(", "]": ")", "{": "(", "}": ")"}.get(name, " "))
            else:
                raise NotWrittenError(f"a command that is not arithmetic: {name}")
        elif c == "{":
            inside, i = _group(s, i)
            if re.search(r"\\over(?![A-Za-z])", inside):
                top, bottom = re.split(r"\\over(?![A-Za-z])", inside, maxsplit=1)
                out.append(f"(({_tex(top)})/({_tex(bottom)}))")
            else:
                out.append(f"({_tex(inside)})")
        elif c in "^_":
            inside, i = _argument(s, i + 1)
            if c == "^":
                out.append(f"^({_tex(inside)})")
            else:
                sub = _word(_tex(inside).replace("⟨", "").replace("⟩", ""))
                # A subscript joins the name before it into one name: V_{rms}, x_1.
                before = out.pop() if out else ""
                head = _WHOLE.fullmatch(before.strip())
                stem = head.group(1) if head else before.strip()
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", stem or "") or not sub:
                    raise NotWrittenError("a subscript on nothing that is named")
                out.append(f"⟨{stem}_{sub}⟩")
        elif c in "$&":
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _is_tex(text: str) -> bool:
    return "\\" in text or bool(re.search(r"[\^_]\{", text))


#: The ways written mathematics is read: TeX; plain type whose letters side by side are a product (``mv``); and plain
#: type whose words side by side are one quantity (``Price per gallon``).
TEX, LETTERS, PHRASES = "tex", "letters", "phrases"
#: Names ``read_expression`` takes for its constants, and names Python keeps for itself, each kept a name of the page's.
_TAKEN = {"E": "E_0", "I": "I_0", "oo": "oo_0", "lambda": "lamda", "in": "in_0", "is": "is_0", "if": "if_0",
          "or": "or_0", "and": "and_0", "not": "not_0", "for": "for_0", "as": "as_0", "at": "at_0"}
_KEPT = {v: k for k, v in _TAKEN.items()}
_PLAIN_TOKEN = re.compile(r"⟨[A-Za-z0-9_]+⟩|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\.\d+|[A-Za-z][A-Za-z0-9_']*|\*\*|[-+*/^(),]|\S")


def ways_of_reading(written: str) -> tuple[str, ...]:
    """How ``written`` may be read: TeX as TeX, plain type by its letters and by its phrases."""
    return (TEX,) if _is_tex(written) else (LETTERS, PHRASES)


def typed(written: str, *, names: Collection[str] = (), reading: str | None = None) -> str:
    """``written`` as the plain form ``read_expression`` reads, read the way ``reading`` says (TeX's own way for TeX, and
    by letters for plain type, where none is said). A name in ``names`` stays whole in any way of reading."""
    text = str(written)
    reading = reading or ways_of_reading(text)[0]
    if reading == TEX:
        text = _tex(text.replace("\\$", ""))
    text = _raised_and_lowered(text).translate(_PLAIN).replace("**", "^")
    # Thousands written with commas, and a percentage as the part of a hundred it is.
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = text.replace("%", "/100")
    if reading == PHRASES:
        tokens = _phrased(text)
    else:
        tokens = _lettered(text, set(names), split=True)
    return _joined([(kind, _TAKEN.get(t, t) if kind == "name" else t) for kind, t in tokens])


def _raised_and_lowered(text: str) -> str:
    """Type set above or below the line as plain type: a fraction ("⁴⁄₃", "½") in brackets, what is lowered after a letter
    as part of its name ("m₁" is m_1), and what is raised as a power ("r³", "10⁻¹¹")."""
    import unicodedata
    from fractions import Fraction

    text = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)⁄([₀₁₂₃₄₅₆₇₈₉]+)",
                  lambda m: f"(({m.group(1).translate(_ABOVE)})/({m.group(2).translate(_BELOW)}))", text)
    text = "".join(f"({Fraction(unicodedata.numeric(c)).limit_denominator(1000)})"
                   if unicodedata.name(c, "").startswith("VULGAR FRACTION") else c for c in text)
    text = re.sub(r"([A-Za-z])([₀₁₂₃₄₅₆₇₈₉ₐₑₒₓₙₘₖₚₛₜₕᵢⱼₗᵣᵤᵥ]+)", lambda m: f"⟨{m.group(1)}_{m.group(2).translate(_BELOW)}⟩",
                  text)
    # A power of digits alone is written bare ("cm²" is cm^2), so what a number is counted in is still read as that.
    return re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿⁱ]+", lambda m: "^" + (m.group(0).translate(_ABOVE) if m.group(0).isdigit()
                                                         else f"({m.group(0).translate(_ABOVE)})"), text)


def _classed(t: str) -> tuple[str, str]:
    if m := _WHOLE.fullmatch(t):
        return "name", m.group(1)
    if t[0].isdigit() or (t[0] == "." and len(t) > 1):
        return "number", t
    if t[0].isalpha():
        return ("function", t) if t in FUNCTIONS else ("word", t.replace("'", ""))
    if t == "^":
        return "op", "**"
    if t in "-+*/(),":
        return "op", t
    raise NotWrittenError(f"not arithmetic: {t!r}")


def _lettered(text: str, whole: set[str], *, split: bool) -> list[tuple[str, str]]:
    """Plain type and TeX read by letters: letters side by side are a product, but for a name kept whole."""
    out: list[tuple[str, str]] = []
    for t in _PLAIN_TOKEN.findall(text):
        kind, t = _classed(t)
        if kind != "word":
            out.append((kind, t))
        elif t == "pi" or t in whole or not split or not t.isalpha() or len(t) == 1:
            out.append(("name", t))
        else:
            out.extend(("name", ch) for ch in t)
    return out


def _phrased(text: str) -> list[tuple[str, str]]:
    """Plain type read by phrases: words side by side are one quantity, a lone x between two quantities is the times sign,
    and words just after a number, or in brackets just after a quantity, are what it is counted in."""
    text = re.sub(r"(?<=[\w)]) [xX] (?=[\w(.$])", " * ", text)
    tokens = [_classed(t) for t in _PLAIN_TOKEN.findall(text)]
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        kind, t = tokens[i]
        if t == "pi":
            # π is a number written as a letter, and joins no phrase: "πr²" is pi times r squared, not "pi_r".
            out.append(("name", t))
            i += 1
            continue
        if kind == "word" or (kind == "name"):
            words = [t]
            i += 1
            # A number just after a word, and before what is not one, names it further: Triangle 1.
            while i < len(tokens) and tokens[i][1] != "pi" and (
                    tokens[i][0] in ("word", "name")
                    or (tokens[i][0] == "number" and re.fullmatch(r"\d+", tokens[i][1])
                        and (i + 1 >= len(tokens) or tokens[i + 1][0] != "word"))):
                words.append(tokens[i][1])
                i += 1
            out.append(("name", "_".join(words)))
            i = _counted_in(tokens, i)
            continue
        out.append((kind, t))
        i += 1
        if kind == "number" and i < len(tokens) and tokens[i][0] == "word" and tokens[i][1] != "pi":
            # What a number is counted in: cm, kg m/s, cm²; and no more than that.
            while i < len(tokens) and tokens[i][0] == "word" and tokens[i][1] != "pi":
                i += 1
                while i + 1 < len(tokens) and ((tokens[i] == ("op", "**") and tokens[i + 1][0] == "number")
                                               or (tokens[i] == ("op", "/") and tokens[i + 1][0] == "word")):
                    i += 2 if tokens[i] == ("op", "**") else 1
        if kind == "number":
            i = _counted_in(tokens, i)
    return out


def _counted_in(tokens: list[tuple[str, str]], i: int) -> int:
    """Past a bracket of what a quantity is counted in (miles, m/s, per gallon), where one is at ``i``."""
    if i < len(tokens) and tokens[i] == ("op", "("):
        j = i + 1
        while j < len(tokens) and (tokens[j][0] in ("word", "number") or tokens[j] == ("op", "/")):
            j += 1
        if j < len(tokens) and tokens[j] == ("op", ")") and any(k == "word" for k, _ in tokens[i + 1:j]):
            return j + 1
    return i


def _joined(tokens: list[tuple[str, str]]) -> str:
    """Tokens with the products a page leaves unwritten written in, and a function's argument in brackets."""
    out: list[str] = []
    i = 0
    prior = ""
    while i < len(tokens):
        kind, t = tokens[i]
        operand = kind in ("name", "number", "function") or t == "("
        if operand and prior in ("name", "number", ")"):
            out.append("*")
        if kind == "function" and (i + 1 >= len(tokens) or tokens[i + 1][1] != "("):
            # ln x, sin 2x: the function of what follows, up to its power.
            j = i + 1
            arg: list[tuple[str, str]] = []
            while j < len(tokens) and tokens[j][0] in ("name", "number"):
                arg.append(tokens[j])
                j += 1
            if not arg:
                raise NotWrittenError(f"{t} of nothing")
            out.append(f"{t}({_joined(arg)})")
            i, prior = j, ")"
            continue
        out.append(t)
        prior = "function" if kind == "function" else kind if kind != "op" else (")" if t == ")" else "op")
        i += 1
    return "".join(out)


def restored(expression: Any) -> Any:
    """An expression with each name of the page's that was kept apart from a constant or a keyword given back."""
    import sympy as sp

    taken = {s: sp.Symbol(_KEPT[s.name]) for s in getattr(expression, "free_symbols", ()) if s.name in _KEPT}
    return expression.xreplace(taken) if taken else expression


def chains_read(written: str, *, names: Collection[str] = ()) -> list[tuple[str, list[Any]]]:
    """For each way ``written`` may be read, each side of it as a SymPy expression: an equation's sides, a chain
    ``a = b = c`` with all three, an expression alone with one. A way it is not mathematics is left out; a reading the
    same as one before it, too."""
    from core.reasoning.read_as_mathematics import read_expression

    out: list[tuple[str, list[Any]]] = []
    seen: set[str] = set()
    try:
        sides = _sides(written)
    except NotWrittenError:
        return out
    for reading in ways_of_reading(written):
        try:
            built = [restored(read_expression(typed(side, names=names, reading=reading))) for side in sides]
        except (NotWrittenError, ValueError, IndexError, KeyError):
            continue
        key = " = ".join(map(str, built))
        if key not in seen:
            seen.add(key)
            out.append((reading, built))
    return out


def read_written(written: str, *, names: Collection[str] = ()) -> list[Any]:
    """Each reading of ``written`` as a SymPy expression or equation (``Eq``) of its first and last sides; [] where it is
    not mathematics."""
    import sympy as sp

    return [built[0] if len(built) == 1 else sp.Eq(built[0], built[-1], evaluate=False)
            for _, built in chains_read(written, names=names)]


def _sides(written: str) -> list[str]:
    """The sides of an equation, or the one expression."""
    sides = [s.strip() for s in re.split(r"(?<![<>!=])=(?!=)", written)]
    if any(not s for s in sides):
        raise NotWrittenError("an equation with an empty side")
    return sides


#: Where a page sets mathematics apart: TeX's displays and inline spans, and the wiki's indented lines.
_DISPLAYED = re.compile(r"\\\[(.+?)\\\]|\\\((.+?)\\\)|\$\$(.+?)\$\$|^\s*:+\s*(.+?)\s*$"
                        r"|\\begin\{[A-Za-z]+\*?\}(.+?)\\end\{[A-Za-z]+\*?\}", re.S | re.M)


def displayed_equations(text: str) -> Iterator[tuple[int, int, tuple[str, ...]]]:
    """Yield each displayed math span and its equality rows."""
    for m in _DISPLAYED.finditer(text or ""):
        shown = next(g for g in m.groups() if g is not None)
        # Lines set out together (TeX's aligned and its kin) are each an equation; "&" only lines them up.
        rows = []
        for row in re.split(r"\\\\", re.sub(r"\\(?:begin|end)\{[A-Za-z]+\*?\}", " ", shown)):
            written = row.replace("&", " ").strip().rstrip(",.;\\ ")
            if "=" in written:
                rows.append(written)
        yield m.start(), m.end(), tuple(rows)


def equations_in(text: str) -> list[str]:
    """Read both displayed equations and lines that stand on their own as equations."""
    found: list[str] = []
    for _, _, rows in displayed_equations(text):
        found.extend(row for row in rows if row not in found)
    for line in (text or "").splitlines():
        line = line.strip().rstrip(",.;")
        # What a line says before a colon is a label of what follows it: "Example: A = ...".
        if ":" in line.split("=", 1)[0]:
            line = line.split("=", 1)[0].rsplit(":", 1)[1] + "=" + line.split("=", 1)[1] if "=" in line else line
            line = line.strip()
        if "=" in line and len(line) <= 240 and line not in found and not _DISPLAYED.search(line) and chains_read(line):
            found.append(line)
    return found

