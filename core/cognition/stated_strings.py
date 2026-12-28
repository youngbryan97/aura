"""Compile explicit finite-alphabet and inventory questions into one count problem."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from core.reasoning.finite_strings import Occurrences, StringSpace, count_strings, reverse_space
from core.utils.english_cardinals import read_spoken_integer

_AMT = r"(?:\d{1,4}|[a-z]+(?:[ -][a-z]+){0,3}?)"
_WORD = r'(?:[A-Za-z0-9]{1,256}|"[A-Za-z0-9]{1,256}"|“[A-Za-z0-9]{1,256}”|\$[A-Za-z0-9]{1,256}\$)'
_ARRANGE = re.compile(
    rf"(?:in )?how many (?:distinct |different )?(?:"
    rf"(?:permutations|arrangements|rearrangements) of (?:the letters (?:of|in) )?(?:the word )?({_WORD})"
    rf"|ways can (?:all )?the letters (?:of|in) (?:the word )?({_WORD}) be (?:re)?arranged)(?: (.+))?", re.I)
_STRINGS = re.compile(
    rf"how many (?:different |distinct )?(?:"
    rf"(binary|bit|decimal|ternary) (?:strings|sequences) of length ({_AMT})"
    rf"|(?:strings|sequences|codes|words) of length ({_AMT}) (?:over|from|using) "
    rf"(?:the alphabet )?(\{{[a-z0-9](?:, *[a-z0-9]){{1,35}}\}}|{_WORD}))"
    rf"(?: (.+))?", re.I)
_COINS = re.compile(
    rf"(?:if )?(?:a fair coin is (?:flipped|tossed) ({_AMT}) times|"
    rf"({_AMT}) fair coins are (?:flipped|tossed))(?:, |\. )what is the probability (?:of |that )(.+)", re.I)
_LIMIT = re.compile(rf"(exactly|at least|at most|more than|fewer than) ({_AMT}) (?:occurrences? of |copies of )?({_WORD})", re.I)


@dataclass(frozen=True, slots=True)
class StringReading:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    certificate: dict[str, Any]


def _amount(raw: str) -> int:
    n = int(raw) if raw.isascii() and raw.isdigit() else read_spoken_integer(raw.casefold())
    if type(n) is not int or n < 0:
        raise ValueError("A finite count is required.")
    return n


def _word(raw: str) -> str:
    return raw.strip('"“”$')


def _parse(text: str) -> tuple[StringSpace, bool]:
    stock = None
    probability = False
    if match := _ARRANGE.fullmatch(text):
        letters = _word(match[1] or match[2])
        if (match[1] == letters and not letters.isupper()
                and not re.search(r"\b(?:letters (?:of|in)|the word) $", text[:match.start(1)], re.I)):
            raise ValueError("The objects might be individuals rather than letters.")
        if not letters.isalpha() or not (letters.isupper() or letters.islower()):
            raise ValueError("Specify the exact letters to be arranged.")
        amounts = Counter(letters)
        alphabet, size, tail = "".join(amounts), len(letters), match[3]
        stock = tuple(amounts.values())
    elif match := _STRINGS.fullmatch(text):
        size = _amount(match[2] or match[3])
        if match[1]:
            alphabet = {"binary": "01", "bit": "01", "decimal": "0123456789", "ternary": "012"}[match[1].lower()]
        else:
            if (match[4].isalnum() and not match[4].isdigit()
                    and not text[:match.start(4)].lower().endswith("alphabet ")):
                raise ValueError("Specify a literal alphabet.")
            alphabet = _word(match[4]).strip("{}").replace(",", "").replace(" ", "")
        tail = match[5]
    elif match := _COINS.fullmatch(text):
        size = _amount(match[1] or match[2])
        alphabet, probability = "HT", True
        tail = re.sub(r"^(?:getting |obtaining |we get )", "", match[3], flags=re.I)
        tail = re.sub(r"\bheads?\b", "H", tail, flags=re.I)
        tail = re.sub(r"\btails?\b", "T", tail, flags=re.I)
        tail = re.sub(r"\bno (?:two )?consecutive ([HT])\b", lambda m: "no " + 2*m[1], tail, flags=re.I)
    else:
        raise ValueError("No complete finite space.")

    requirements = []
    start = end = ""
    distinct = False
    if tail and tail.lower() not in {"are there", "are possible", "can be made"}:
        for clause in re.split(r"(?:, ?(?:and )?| and )", tail, flags=re.I):
            clause = re.sub(r"^(?:(?:are there |are possible )?(?:if |that |such that |with |where ))",
                            "", clause, flags=re.I)
            if re.fullmatch(r"no two (?:identical|equal) (?:letters|digits|symbols) are (?:adjacent|next to each other)|"
                            r"no two (?:adjacent|consecutive) (?:letters|digits|symbols) are (?:equal|the same)|"
                            r"no (?:adjacent|consecutive) (?:equal|identical) (?:letters|digits|symbols)", clause, re.I):
                distinct = True
                continue
            if match := re.fullmatch(rf"(start(?:s|ing)?|begin(?:s|ning)?|end(?:s|ing)?) with ({_WORD})", clause, re.I):
                word = _word(match[2])
                if match[1].lower().startswith("end") and not end:
                    end = word
                elif not match[1].lower().startswith("end") and not start:
                    start = word
                else:
                    raise ValueError("Repeated boundary.")
                continue
            clause = re.sub(r"^(?:contain(?:s|ing)? |have |has |include |there are )", "", clause, flags=re.I)
            if match := _LIMIT.fullmatch(clause):
                n = _amount(match[2])
                lower, upper = {"exactly": (n, n), "at least": (n, None), "more than": (n+1, None),
                                "at most": (0, n), "fewer than": (0, n-1)}[match[1].lower()]
                requirements.append(Occurrences(_word(match[3]), lower, upper))
            elif match := re.fullmatch(rf"(?:no |without |avoid |do not contain |never contain )"
                                       rf"(?:the (?:substring|pattern) )?({_WORD})", clause, re.I):
                requirements.append(Occurrences(_word(match[1]), 0, 0))
            elif match := re.fullmatch(rf"(?:the )?(?:substring|pattern) ({_WORD})", clause, re.I):
                requirements.append(Occurrences(_word(match[1]), 1))
            else:
                raise ValueError("An event has no complete interpretation.")
    if probability and not (requirements or start or end or distinct):
        raise ValueError("Missing event.")
    if probability and not re.search(r"\btimes\b", text, re.I) and (
        start or end or distinct or any(len(rule.pattern) != 1 for rule in requirements)
    ):
        raise ValueError("The order of different coins was not stated.")
    return StringSpace(alphabet, size, stock, start, end, distinct, tuple(requirements)), probability


def asked_about_strings(text: str) -> StringReading | None:
    if not 0 < len(text) <= 1200:
        return None
    try:
        from core.cognition.sequence_constraints_in_words import sequence_space

        space = sequence_space(text)
        probability = False
        if space is None:
            if not text.strip().endswith("?") or text.count("?") != 1:
                return None
            space, probability = _parse(" ".join(text.strip()[:-1].split()))
        proof = count_strings(space)
        reverse = count_strings(reverse_space(space))
        if (proof.accepted, proof.total) != (reverse.accepted, reverse.total) or not 0 <= proof.accepted <= proof.total:
            return None
    except (ArithmeticError, ValueError):
        return None
    answer = str(Fraction(proof.accepted, proof.total) if probability else proof.accepted)
    how = (f"Of {proof.total:,} equally likely outcomes, {proof.accepted:,} satisfy the conditions."
           if probability else f"The count agrees in both directions over {proof.total:,} possible strings.")
    if any(len(rule.pattern) > 1 for rule in space.counts):
        how += " Overlapping occurrences count separately."
    description = asdict(space)
    description["stock"] = list(space.stock) if space.stock else None
    description["counts"] = list(description["counts"])
    return StringReading((((0, len(text)), answer),), how, {
        "space": description, "probability": probability,
        "forward": {**asdict(proof), "widths": list(proof.widths)},
        "reverse": {**asdict(reverse), "widths": list(reverse.widths)},
    })
