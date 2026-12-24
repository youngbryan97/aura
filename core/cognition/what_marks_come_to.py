"""A question about something written in marks and not in words: "not (True and False) is", "What does 'False or not False' come to?",
"Close the brackets in ( [ {".

Two of her engines work such marks out (core/cognition/boolean_expression.py and core/cognition/paired_delimiters.py), and each knew one
way of being asked. Here the marks are found by what they are made of, and the words that are left are read for what is wanted of them.
Every word is put down as what it does in such a request, one letter each, and the letters have to make a request that is known.
WordNet says which verbs find a thing out and which bring it to an end, and which nouns name what a thing comes to. A word that does none
of it leaves the question open: "the negation of not True" and "every way of closing ( [" want something else.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Callable
from dataclasses import dataclass

from core.language.words_of_a_sentence import ARTICLES, can_be_done, words_of

__all__ = ["Marks", "asked_of_brackets", "asked_of_truth_values"]

_TRUTH = re.compile(
    r"(?<!\w)(?:[(~¬!]\s*|not\b\s*)*(?:true|false)\b(?:\s*(?:[()&|~¬!∧∨→]|->|(?:and|or|not|implies|true|false)\b))*", re.IGNORECASE)
_ENDS_OPEN = re.compile(r"(?:\s*(?:[(&|~¬!∧∨→]|->|\b(?:and|or|not|implies)))+$", re.IGNORECASE)
_EITHER = re.compile(r"(?:true or false|false or true)", re.IGNORECASE)
_BRACKETS = re.compile(r"[()\[\]{}<>](?:[ \t]*[()\[\]{}<>])*")
#: These change nothing in a request for one thing.
_SMALL = ARTICLES | {"this", "that", "these", "following", "below", "above", "given", "in", "for", "me", "please", "here", "to", "you", "can", "could", "would",
                     "it", "its", "and", "so", "by", "with", "from", "up", "out", ".", ",", ":", ";", "?", "!", "-", "=", "properly", "correctly", "all"}
_WORDS = {"of": "o", "whether": "i", "if": "i", "what": "w", "which": "w", "be": "b", "do": "d", "come": "q", "make": "m", "sure": "m", "ensure": "m"}
#: What each verb does here: the verb it is met in, and which of its senses.
_ACTS = {"g": {"give": 0, "tell": 0, "state": 0, "say": 0}, "f": {"calculate": 0, "determine": 0, "solve": 0, "find": 1}, "e": {"evaluate": 0, "simplify": 0},
         "q": {"equal": 0, "amount": 0}, "c": {"complete": 0, "close": 0, "balance": 0, "match": 2}, "a": {"add": 0, "append": 0}, "l": {"miss": 6, "need": 0, "necessitate": 0}}
#: A name for what stands there: "the boolean expression".
_NAMED = "(?:j*n)*"
_ITS_VALUE = re.compile(f"#[bq]|[fe]{_NAMED}#|wb{_NAMED}#|wd{_NAMED}#[eqg]|(?:wb|[fg])[jn]*vo?{_NAMED}#")
_WHICH_OF_TWO = re.compile(f"{_ITS_VALUE.pattern}|b{_NAMED}#|[feg]i{_NAMED}#b")
_ITS_END = re.compile(f"c(?:ro)?(?:[np]o?)*(?:m*pbc)?{_NAMED}#|alp{_NAMED}#|wp(?:b?l|c){_NAMED}#")
_WHETHER_ENDED = re.compile(f"b(?:po?)?{_NAMED}#cn?|[feg]i(?:po?)?{_NAMED}#bcn?")


@dataclass(frozen=True, slots=True)
class Marks:
    """``answers`` holds the one question's place and what it comes to."""

    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@functools.lru_cache(maxsize=1024)
def _does(root: str, pos: str) -> str:
    """What a word does in a request about marks, as a letter; "x" where it does nothing that is known."""
    from core.language.what_a_word_names import an_act_of, name_one_thing, names_a_kind_of

    if (known := _WORDS.get(root)) is not None:
        return known
    if pos in ("VERB", "AUX", "ADJ", "PROPN"):
        # What has been balanced is "balanced", and the grammar has that for an adjective.
        verbs = [root, root[:-1], root[:-2]] if pos == "ADJ" and root.endswith("ed") else [root]
        for letter, senses in _ACTS.items():
            if any(an_act_of(one, most=0, **{verb: at}) for one in verbs for verb, at in senses.items()):
                return letter
    if pos in ("NOUN", "PROPN", "ADJ", "VERB"):
        if names_a_kind_of(root, "punctuation"):
            return "p"
        if any(name_one_thing(root, one) for one in ("value", "result", "answer")):
            return "v"
        if name_one_thing(root, "remainder") or root == "ending":
            return "r"
        if pos != "ADJ" and any(names_a_kind_of(root, kind) for kind in ("mathematical_statement", "statement", "sequence", "string", "input")):
            return "n"
        if pos == "ADJ" or root in ("boolean", "truth"):
            return "j"
    return "x"


def _request(text: str, start: int, stop: int) -> str | None:
    """What is said round the marks that stand from ``start`` to ``stop``, a letter for each word and "#" for the marks."""
    from core.language.english_grammar import parse

    before, after = text[:start].rstrip(" \t\n`\"'“‘"), text[stop:].lstrip(" \t`\"'”’")
    document = parse(f"{before} this {after}".strip())
    if document is None:
        return None
    here = len(before) + 1 if before else 0
    words = words_of([one for one in document if not one.is_space])
    # The grammar takes a command at the head of a sentence for a name now and then: "Solve: true and false".
    letters = ["#" if one.start == here else _does(one.root, "VERB" if one.start == 0 and can_be_done(one.root) else one.pos)
               for one in words if one.start == here or one.low not in _SMALL]
    said = "".join(letters)
    if said == "#" and not before:
        said += "b" if re.fullmatch(r"\s*=?\s*\?+\s*|\s*=\s*", after) else ""
    return said


def _the_expression(text: str) -> tuple[int, int, bool] | None:
    """Where the one expression of truth values in ``text`` stands, and whether "true or false" is said beside it."""
    found = []
    for one in _TRUTH.finditer(text):
        start, stop = one.span()
        stop -= len(match[0]) if (match := _ENDS_OPEN.search(one[0])) else 0
        while text[start:stop].endswith(")") and text[start:stop].count(")") > text[start:stop].count("("):
            stop = start + len(text[start:stop - 1].rstrip())
        found.append((start, stop))
    offered = [one for one in found if _EITHER.fullmatch(text[slice(*one)])]
    others = [one for one in found if one not in offered]
    if len(others) == 1 and len(offered) < 2:
        return *others[0], bool(offered)
    # Alone it is an expression only where something shows it for one.
    return (*offered[0], False) if len(offered) == 1 and not others and text[:offered[0][0]].rstrip()[-1:] in ("`", '"', "'", "“", "‘", ":") else None


_VALUE = "(True|False)"
#: What is worked out first in an expression, by the order "not", "and", "or". An "or" waits for the "and" beside it.
_STEPS: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], bool]], ...] = (
    (re.compile(rf"\( {_VALUE} \)"), lambda one: one[1] == "True"),
    (re.compile(rf"not {_VALUE}"), lambda one: one[1] == "False"),
    (re.compile(rf"{_VALUE} and {_VALUE}"), lambda one: one[1] == one[2] == "True"),
    (re.compile(rf"(?<!and ){_VALUE} or {_VALUE}(?! and)"), lambda one: "True" in (one[1], one[2])),
)


def _step_by_step(expression: str) -> list[str]:
    """``expression`` and what is left of it after each step, down to one value. Nothing where it has another word in it."""
    for mark, word in (("&", " and "), ("|", " or "), ("~", " not "), ("∧", " and "), ("∨", " or "), ("¬", " not ")):
        expression = expression.replace(mark, word)
    for one in "()":
        expression = expression.replace(one, f" {one} ")
    steps = [" ".join(word.capitalize() if word.lower() in ("true", "false") else word.lower() for word in expression.split())]
    while (does := next(((shape, comes) for shape, comes in _STEPS if shape.search(steps[-1])), None)) is not None:
        steps.append(does[0].sub(lambda one, comes=does[1]: str(comes(one)), steps[-1]))
    return steps if steps[-1] in ("True", "False") else []


def asked_of_truth_values(text: str) -> Marks | None:
    """What an expression of truth values comes to, where that is all ``text`` asks."""
    from core.cognition.boolean_expression import BooleanExpression, evaluate_boolean_expression

    if (placed := _the_expression(text)) is None:
        return None
    start, stop, offered = placed
    expression = text[start:stop]
    if re.fullmatch(r"[(\s]*(?:true|false)[)\s]*", expression, re.IGNORECASE):
        return None
    round_it = text
    if offered:
        # "Is it true or false?" names the two answers.
        round_it = _EITHER.sub(lambda one: one[0] if start <= one.start() < stop else " " * len(one[0]), text)
    said = _request(round_it, start, stop)
    if said is None or (_WHICH_OF_TWO if offered else _ITS_VALUE).fullmatch(said) is None:
        return None
    for mark, meant in (("&&", "&"), ("||", "|"), ("!", "~")):
        expression = expression.replace(mark, meant)
    try:
        _, answer, _, proof = evaluate_boolean_expression(BooleanExpression(expression=expression).model_dump(mode="json"))
    except ValueError:
        return None
    steps = _step_by_step(expression)
    # The engine and the working have to come to the same.
    if proof["unknown"] or steps and steps[-1].lower() != answer:
        return None
    return Marks((((start, stop), f"{answer.capitalize()}."),), " = ".join(steps))


def asked_of_brackets(text: str) -> Marks | None:
    """What closes the brackets left open in ``text``, or whether any are, where that is all it asks."""
    from core.cognition.paired_delimiters import (
        WRITTEN_PAIRS,
        PairedDelimiters,
        complete_delimiter_prefix,
    )

    found = [one.span() for one in _BRACKETS.finditer(text)]
    if len(found) != 1:
        return None
    (start, stop), = found
    said = _request(text, start, stop)
    if said is None or not (_ITS_END.fullmatch(said) or _WHETHER_ENDED.fullmatch(said)):
        return None
    tokens = re.findall(r"\S", text[start:stop])
    _, _, how, proof = complete_delimiter_prefix(PairedDelimiters(tokens=tokens, pairs=dict(WRITTEN_PAIRS)).model_dump(mode="json"))
    if _WHETHER_ENDED.fullmatch(said):
        return Marks((((start, stop), "Yes." if proof["status"] == "proved" and not proof["suffix"] else "No."),), how)
    if proof["status"] != "proved" or not proof["suffix"]:
        return None
    return Marks((((start, stop), " ".join(proof["suffix"])),), f"Each bracket left open is closed, the last one opened first: {' '.join([*tokens, *proof['suffix']])}")
