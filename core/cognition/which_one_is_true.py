"""Which of several statements is true, each put together from comparisons of numbers, plain facts and "not", "and" and "or".

A comparison is worked out exactly. A fact of the shape "the capital of Peru is Lima" is looked up in WordNet, which says of Lima that it is
the capital of Peru. What cannot be looked up is left open, and is carried through as open: "true or open" is true all the same. Where the
text says that one of them is true and all the others are false, the only one that is left is it.
"""
from __future__ import annotations

import ast
import functools
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from core.language.quantity_relations import RELATIONS

__all__ = ["OneOfThem", "asked_which_is_true", "truth_of"]

_HOLDS: dict[str, Callable[[Fraction, Fraction], bool]] = {"<=": operator.le, ">=": operator.ge, "==": operator.eq, "!=": operator.ne, "<": operator.lt, ">": operator.gt}
_DOES: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_OF_MANY: dict[str, Callable[..., Fraction]] = {"max": max, "min": min, "abs": abs}
_SAID = re.compile(r"\b(?:is|are|=)?\s*\b(" + "|".join(re.escape(one) for one in sorted(RELATIONS, key=len, reverse=True)) + r")\b(\s+or\s+equal\s+to\b)?", re.IGNORECASE)
_FACT = re.compile(r"(?:the\s+)?(?P<what>[a-z][a-z ]*?)\s+of\s+(?:the\s+)?(?P<whose>[A-Z][\w .'’-]*?)\s+is\s+(?:the\s+)?(?P<which>[A-Z][\w .'’-]*?)\s*\.?", re.IGNORECASE)


#: Verbs that say what a statement comes to, or ask for one to be named.
_COMES_TO = frozenset({"be", "evaluate", "come", "turn", "hold", "choose", "pick", "say", "tell"})


class _NotReadError(Exception):
    """A piece of a statement that is neither a comparison nor a fact of a known shape."""


@dataclass(frozen=True, slots=True)
class OneOfThem:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


# ── numbers ───────────────────────────────────────────────────────────


def _amount(said: str) -> Fraction:
    try:
        return _worked(ast.parse(said.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-"), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, RecursionError, ValueError) as wrong:
        raise _NotReadError(said) from wrong


def _worked(node: ast.expr) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        return -_worked(node.operand) if isinstance(node.op, ast.USub) else _worked(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _DOES:
        return _DOES[type(node.op)](_worked(node.left), _worked(node.right))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and (power := _worked(node.right)).denominator == 1 and abs(power) <= 64:
        return _worked(node.left) ** int(power)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _OF_MANY and node.args and not node.keywords:
        return _OF_MANY[node.func.id](*map(_worked, node.args))
    raise _NotReadError(ast.dump(node)[:80])


# ── facts ─────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=512)
def _said_to_be(what: str, whose: str) -> frozenset[int] | None:
    """The senses WordNet defines as the ``what`` of ``whose``. None where it has no such words."""
    from core.language.what_a_word_names import _nouns

    if (nouns := _nouns()) is None or not (owners := nouns.senses(whose.lower().replace(" ", "_"))) or not nouns.senses(what.lower().replace(" ", "_")):
        return None
    names = {name.replace("_", " ") for sense in owners for name in nouns.words_at(sense) if len(name) > 2}
    said = re.compile(r"(?<!former )\b" + re.escape(what.lower()) + r"\b[^;]*? of (?:the )?(?:" + "|".join(map(re.escape, names)) + r")\b", re.IGNORECASE)
    found = {sense: hit.start() for name in names for sense in nouns.that_say(name) if (hit := said.search(nouns.definition_at(sense)))}
    # Paris is "the capital of France". Vichy is a town that is "noted as the capital of a part of France", which comes later in what is said of it.
    return frozenset(sense for sense, at in found.items() if at == min(found.values())) if found else None


def _fact(what: str, whose: str, which: str) -> bool | None:
    """Whether ``which`` is the ``what`` of ``whose``; None where WordNet does not settle it."""
    from core.language.what_a_word_names import _nouns

    if not (known := _said_to_be(what, whose)):
        return None
    nouns = _nouns()
    named = set(nouns.senses(which.lower().replace(" ", "_"))) if nouns else set()
    return True if known <= named else None if named & known else False


# ── a whole statement ───────────────────────────────────────────────────


def _outside(said: str) -> list[tuple[int, str]]:
    """The words of ``said`` that stand in no brackets, each with its place."""
    depth, out = 0, []
    for one in re.finditer(r"[()]|[^\W\d_]+", said):
        if one[0] == "(":
            depth += 1
        elif one[0] == ")":
            depth -= 1
            if depth < 0:
                raise _NotReadError("a bracket that closes nothing")
        elif not depth:
            out.append((one.start(), one[0].lower()))
    if depth:
        raise _NotReadError("a bracket that is not closed")
    return out


def _all_in_brackets(said: str) -> bool:
    if not (said.startswith("(") and said.endswith(")")):
        return False
    depth = 0
    for at, one in enumerate(said):
        depth += (one == "(") - (one == ")")
        if not depth:
            return at == len(said) - 1
    return False


def truth_of(said: str) -> bool | None:
    """Whether what ``said`` states is so, by "not" before "and" before "or"; None where a part of it that counts is not known."""
    said = said.strip()
    if (fact := _FACT.fullmatch(said)) is not None and fact["which"].lower() not in ("true", "false"):
        known = _fact(fact["what"], fact["whose"], fact["which"])
        if known is not None or not {"and", "or"} & {word for _, word in _outside(fact["which"])}:
            return known
        # "The capital of France is Paris or 7 < 3" states two things.
    said = _SAID.sub(lambda one: f" {_sign(one[1], bool(one[2]))} ", said)
    words = _outside(said)
    for joint in ("or", "and"):
        if places := [at for at, word in words if word == joint]:
            stops = [-len(joint), *places, len(said)]
            parts = [truth_of(said[before + len(joint):after]) for before, after in zip(stops, stops[1:], strict=False)]
            settles = joint == "or"
            return settles if settles in parts else None if None in parts else not settles
    if words and words[0][1] == "not" and not said[:words[0][0]].strip():
        inner = truth_of(said[words[0][0] + 3:])
        return None if inner is None else not inner
    if said.lower() in ("true", "false"):
        return said.lower() == "true"
    if _all_in_brackets(said):
        return truth_of(said[1:-1])
    if (compared := re.fullmatch(r"([^<>=!]+)(<=|>=|==|!=|=|<|>)([^<>=!]+)", said)) is not None:
        return _HOLDS["==" if compared[2] == "=" else compared[2]](_amount(compared[1]), _amount(compared[3]))
    raise _NotReadError(said)


def _sign(relation: str, or_equal: bool) -> str:
    sign = RELATIONS[relation.lower()][0]
    return sign if not or_equal or sign.endswith("=") else f"{sign}="


# ── what is asked ──────────────────────────────────────────────────────


def _asks_for(asking: str) -> tuple[bool, bool] | None:
    """Whether the true one is asked for or the false one, and whether the text says there is only one; None where it asks something else."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import names_a_kind_of

    read = parse(" ".join(asking.split()))
    if read is None:
        return None
    said = {one.lower_ for one in read}
    if "which" not in said or len(wanted := said & {"true", "false"}) != 1 or any(one.dep_ == "neg" for one in read):
        return None
    for one in read:
        if (about := one.lemma_.lower()) in _COMES_TO:
            continue  # her grammar takes "one evaluates" for a noun
        if one.pos_ in ("NOUN", "PROPN") and about != "one" and not any(names_a_kind_of(about, kind) for kind in ("statement", "expression", "choice", "option", "claim", "sentence", "letter", "answer")):
            return None
        if one.pos_ == "VERB" and one.dep_ != "amod":
            return None
    return wanted == {"true"}, "only" in said or "exactly" in said


def asked_which_is_true(text: str) -> OneOfThem | None:
    """Which of the statements a text offers is the true one, or the false one, where that is what it asks."""
    from core.language.options_offered import options_offered

    if not re.search(r"\bwhich\b", text, re.IGNORECASE) or (offered := options_offered(text)) is None:
        return None
    asking = (text[:offered.span[0]] + " " + text[offered.span[1]:]).strip()
    if len(asking) > 600 or (asks := _asks_for(asking)) is None:
        return None
    wanted, only_one = asks
    try:
        found = {one.label: truth_of(one.says) for one in offered.options}
    except (_NotReadError, RecursionError):
        return None
    sure = [label for label, truth in found.items() if truth is wanted]
    if only_one and not sure:
        sure = [label for label, truth in found.items() if truth is None]
    if len(sure) != 1 or not only_one and None in found.values():
        return None
    start = text.lower().index("which")
    stop = text.index("?", start) + 1 if "?" in text[start:] else len(text)
    return OneOfThem((((start, stop), f"({sure[0]})"),), "Each was worked out from the inside, and that is the one.")
