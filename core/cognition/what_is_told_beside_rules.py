"""Whether what a text tells of somebody meets a condition of its rules: "has more money than the clerk", beside "has 58 dollars".

What is told and what is asked are both put as what they are a matter of: how many of something, a name, an age, a size, a color, a
place, a year. Two of one kind are compared, and what is told in one kind says nothing of another. The rest is asked of the dictionary:
whether a cello is a musical instrument, whether Nairobi lies in Africa, whether stealing is taking. Where the dictionary does not
settle it either, the answer is None, and nothing is guessed.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = ["compared"]

Words = tuple[str, ...]
#: Days to each, as somebody's age is told.
_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_NUMBER = r"(?:\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)?)(?: and a half)?"
_AGED = re.compile(rf"(?:is|was born|turned|turn|turns|has turned) ({_NUMBER}) (day|week|month|year)s? (?:old|ago)")
_AGE_ASKED = re.compile(rf"is (more|less) than ({_NUMBER}) (day|week|month|year)s? old")
_NAMED = re.compile(r"is (?:named|called) (\w+)")
_SAME_LETTER = re.compile(r"has a name whose first letter is the same as the first letter of the (.+?) 's name")
_MANY_ASKED = re.compile(rf"has (more|fewer|less) than ({_NUMBER}) ([a-z]+)")
_MORE_THAN_THEY = re.compile(r"has (more|fewer|less) ([a-z]+) than the (.+?)(?: and the (.+?) combined)?")
_BOX = re.compile(r"has an? ([a-z]+) that fits in an? ([\d. x]+?) ([a-z]+) box")
_ROUND = re.compile(r"has an? ([a-z]+) with a (radius|diameter) of ([\d.]+) ([a-z]+)")
_FLAT = re.compile(r"has an? ([\d.]+(?: x [\d.]+)+) ([a-z]+) ([a-z]+)")
_COLORED = re.compile(r"has an? ([a-z]+) that is ([a-z]+) in colou?r")
_COLOR_ASKED = re.compile(r"has an? ([a-z]+) (?:whose colou?r|with an? [a-z]+ colou?r).*")
_COLOR_LETTER = re.compile(r"has an? ([a-z]+) whose colou?r starts with the letter ([a-z])")
_PLACE = re.compile(r"is in (.+)")
_YEAR = re.compile(r"(.*?) (?:from|of|in) (\d{4})")
_DATED = re.compile(r"(.*?) that was [a-z]+ (before|after) (.+)")
#: Words that carry no matter of their own in a condition.
_LIGHT = frozenset({"a", "an", "the", "is", "are", "has", "have", "some", "to", "of", "in", "from", "for", "her", "his", "their", "its", "something", "device", "object", "with", "on", "and", "one"})


@dataclass(frozen=True, slots=True)
class _Told:
    """What a phrase is a matter of, and what it says of it."""

    matter: str
    value: Any


def compared(who: str, asked: Words, has: Mapping[str, list[Words]]) -> bool | None:
    """True or False where what is told settles whether ``asked`` is so of ``who``; None where it does not."""
    told = [" ".join(one) for one in has.get(who, ())]
    if not told:
        return False
    wanted, facts = " ".join(asked), [_told(one) for one in told]
    matter, met = _asked(wanted, facts, has)
    if met is not None:
        return met
    # What is told of another matter does not bear on it. Of the same one, or of one not known, it may.
    left = [one for one, fact in zip(told, facts, strict=True) if fact is None or fact.matter == matter]
    if matter is not None and matter not in ("place", "color", "year") or not left:
        return False
    if matter in ("place", "color", "year"):
        return None if any(fact is not None and fact.matter == matter for fact in facts) else False
    return True if any(_says_as_much(one, wanted) for one in left) else None


def _told(said: str) -> _Told | None:
    if match := _NAMED.fullmatch(said):
        return _Told("name", match[1])
    if (match := _AGED.match(said)) and (many := _number(match[1])) is not None:
        return _Told("age", many * _DAYS[match[2]])
    if match := _ROUND.fullmatch(said):
        across = Fraction(match[3]) * (2 if match[2] == "radius" else 1)
        return _Told("size", (match[1], (across,) * 3, match[4]))
    if match := _FLAT.fullmatch(said):
        return _Told("size", (match[3], tuple(sorted(map(Fraction, match[1].split(" x ")))), match[2]))
    if match := _COLORED.fullmatch(said):
        return _Told("color", (match[1], match[2]))
    if (match := _PLACE.fullmatch(said)) and _lies_in(match[1], match[1]) is not None:
        return _Told("place", match[1])
    if match := _YEAR.fullmatch(said):
        return _Told("year", (match[1], int(match[2])))
    if said.startswith("has ") and (many := _counted(said[4:])) is not None:
        return _Told("many", many)
    return None


def _asked(said: str, facts: list[_Told | None], has: Mapping[str, list[Words]]) -> tuple[str | None, bool | None]:
    """What a condition is a matter of, and whether it is met by ``facts``."""
    of = {fact.matter: fact.value for fact in facts if fact is not None}
    if match := _SAME_LETTER.fullmatch(said):
        other = next((told.value for one in has.get(match[1], ()) if (told := _told(" ".join(one))) is not None and told.matter == "name"), None)
        return "name", "name" in of and other is not None and of["name"][0] == other[0]
    if (match := _AGE_ASKED.fullmatch(said)) and (many := _number(match[2])) is not None:
        limit = many * _DAYS[match[3]]
        return "age", "age" in of and (of["age"] > limit if match[1] == "more" else of["age"] < limit)
    if (match := _MANY_ASKED.fullmatch(said)) and (many := _number(match[2])) is not None:
        had = _of_kind(facts, match[3])
        return "many", had is not None and (had > many if match[1] == "more" else had < many)
    if match := _MORE_THAN_THEY.fullmatch(said):
        mine = _of_kind(facts, match[2])
        theirs = [_of_kind([_told(" ".join(one)) for one in has.get(other, ())], match[2]) for other in match.groups()[2:] if other]
        if mine is None or None in theirs:
            return "many", False
        return "many", mine > sum(theirs) if match[1] == "more" else mine < sum(theirs)
    if match := _BOX.fullmatch(said):
        room = tuple(sorted(map(Fraction, match[2].split(" x "))))
        sizes = [fact.value for fact in facts if fact is not None and fact.matter == "size" and fact.value[0] == match[1] and fact.value[2] == match[3]]
        return "size", any(all(a <= b for a, b in zip(sorted(size)[-len(room):], room[-len(size):], strict=True)) for _, size, _ in sizes)
    if match := _COLOR_LETTER.fullmatch(said):
        return "color", any(fact is not None and fact.matter == "color" and fact.value[0] == match[1] and fact.value[1][0] == match[2] for fact in facts)
    if _COLOR_ASKED.fullmatch(said):
        return "color", None
    if match := _PLACE.fullmatch(said):
        return "place", _lies_in(of["place"], match[1]) if "place" in of else None
    if match := _DATED.fullmatch(said):
        return "year", None
    return None, None


def _number(said: str) -> Fraction | None:
    from core.utils.english_cardinals import read_spoken_integer

    half = said.endswith(" and a half")
    plain = said.removesuffix(" and a half")
    try:
        whole = Fraction(plain) if plain[:1].isdigit() else read_spoken_integer(plain)
    except ValueError:
        return None
    return None if whole is None else Fraction(whole) + Fraction(int(half), 2)


def _counted(said: str) -> tuple[Fraction, str] | None:
    """"four friends that are kind and 5 friends that are not" is nine friends."""
    total, unit = Fraction(), None
    for part in said.split(" and "):
        words = part.split()
        many = _number(words[0]) if words else None
        if many is None or len(words) < 2:
            return None
        one = re.sub(r"s$", "", words[1])
        if unit not in (None, one) or len(words) > 2 and words[2] != "that":
            return None
        total, unit = total + many, one
    return None if unit is None else (total, unit)


def _of_kind(facts: list[_Told | None], unit: str) -> Fraction | None:
    from core.language.what_a_word_names import comes_under, names_a_kind_of

    one = re.sub(r"s$", "", unit)
    return next((fact.value[0] for fact in facts if fact is not None and fact.matter == "many" and (fact.value[1] == one or names_a_kind_of(fact.value[1], one) or comes_under(fact.value[1], (one,)))), None)


def _lies_in(place: str, region: str) -> bool | None:
    from core.language.what_a_word_names import lies_in

    return lies_in(place, region)


def _says_as_much(told: str, asked: str) -> bool:
    """Whether the dictionary makes what is told a case of what is asked: a cello of a musical instrument, stealing a bike of taking one."""
    from core.language.what_a_word_names import comes_under, names_a_kind_of

    if told == asked:
        return True
    mine, theirs = told.split(), asked.split()
    if mine[0] == theirs[0] == "has" or mine[0] == "is" and theirs[0] == "works":
        thing = " ".join(word for word in mine[1:] if word not in ("a", "an", "some"))
        rest = [word for word in theirs[1:] if word not in _LIGHT]
        if names_a_kind_of(thing, " ".join(rest)) or theirs[1:3] == ["an", "object"] and names_a_kind_of(thing, rest[0]):
            return True
        return bool(set(rest) & set(thing.split())) or bool(rest) and comes_under(thing, tuple(rest))
    return mine[1:] == theirs[1:] and _an_act_of(told, asked)


def _an_act_of(told: str, asked: str) -> bool:
    """Whether to have done the one is to have done the other: who stole a bike took it."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import an_act_of

    done, wanted = (parse(f"They {said}.") for said in (told, asked))
    return done is not None and wanted is not None and any(an_act_of(done[1].lemma_, most=2, usually=True, **{wanted[1].lemma_: sense}) for sense in range(60))
