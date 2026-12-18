"""Interpret terminal window observations using settled outcomes.

Full statements can transfer across participants and grammatical inflection.
Two displayed quantities can transfer through an exact ordering calculation.
Prior observations identify what a statement or quantity means in a given
application. Conflicting interpretations leave its outcome open.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.WhatAWindowSaysAtAnEnd")

__all__ = ["KEPT", "ENDS", "noted", "numbers_of_two", "said", "statements_of_a_side"]

#: The record she keeps, per application, of the words newly shown at each ending her rules settled.
KEPT = "what-a-window-says-at-an-end"
#: How a game ended, by side: the side that moved first won, the side that moved second won, or neither.
ENDS = ("first won", "second won", "drawn")
#: Endings a run of words must have been seen at, all of one kind, before it is read as saying that kind: once could be
#: a button that happened to come up.
SEEN_AT_LEAST = 2
#: How seldom words would be missing from every ending of the other kinds by chance, were they shown at those as often as
#: at their own, for their absence to say anything: the level conventional for one test.
BY_CHANCE = 0.05
#: Runs of words kept for one application, those seen at most endings: a window's worth.
KEPT_AT_MOST = 200


def _plain(text: str) -> str:
    return " ".join(str(text or "").split())


def by_side(result: str, first_is_hers: bool) -> str:
    """Her result ("won", "lost", "drawn") as which side won."""
    if result == "drawn":
        return "drawn"
    if result not in ("won", "lost"):
        return ""
    return "first won" if (result == "won") == bool(first_is_hers) else "second won"


def for_her(end: str, first_is_hers: bool) -> str:
    """Which side won, as her result."""
    if end == "drawn":
        return "drawn"
    if end not in ("first won", "second won"):
        return ""
    return "won" if (end == "first won") == bool(first_is_hers) else "lost"


def noted(application: str, shown: Iterable[str], end: str) -> None:
    """The words newly shown when a game in ``application`` ended as ``end``, an ending her rules settled."""
    from core.runtime.what_she_learned import change

    app = _plain(application)
    words = [w for w in dict.fromkeys(_plain(t) for t in shown) if w]
    if not app or not words or end not in ENDS:
        return

    def counted(kept: dict[str, Any]) -> dict[str, Any]:
        runs = dict(kept.get(app) or {})
        for run in words:
            seen = dict(runs.get(run) or {})
            seen[end] = int(seen.get(end, 0)) + 1
            runs[run] = seen
        top = sorted(runs.items(), key=lambda kv: -sum(int(n) for n in kv[1].values()))[:KEPT_AT_MOST]
        kept[app] = dict(top)
        return kept

    change(KEPT, counted)


def said(application: str, shown: Iterable[str], *, named: Iterable[str] = ()) -> tuple[str, str]:
    """How the game ended by side, as the newly shown words say it where she has learned them: ("first won", the
    words) and so on, or ("", "") where none she has seen says, or those that do disagree. ``named`` are the words the
    window showed as the game began, where its sides are named."""
    from core.runtime.what_she_learned import recall

    runs = dict((recall(KEPT) or {}).get(_plain(application)) or {})
    shown, named = list(shown), list(named)
    labels = _labels_of(named)
    readings = [
        *_said_of_a_side(runs, shown, labels),
        *_said_by_numbers(runs, shown, labels),
    ]
    # A repeated literal can distinguish outcomes once the application has
    # shown more than one kind. Compare it with all other evidence.
    if len({end for seen in runs.values() for end, n in seen.items() if int(n) > 0}) >= 2:
        endings = _endings_noted(runs)
        for run in dict.fromkeys(_plain(t) for t in shown):
            kind = _says_one_kind(runs.get(run) or {}, endings)
            if kind:
                readings.append((kind, run))
    if len({end for end, _run in readings}) != 1:
        if readings:
            logger.info("Conflicting terminal observations in %r: %s", application, readings)
        return "", ""
    return readings[0]


def _endings_noted(runs: dict[str, Any]) -> dict[str, int]:
    """How many endings of each kind she has noted in an application, at least: no run of words is newly shown at more
    endings of a kind than there were."""
    endings: dict[str, int] = {}
    for seen in runs.values():
        for end, n in seen.items():
            endings[end] = max(endings.get(end, 0), int(n))
    return endings


def _says_one_kind(seen: dict[str, Any], endings: dict[str, int]) -> str:
    """The kind of ending a run of words says, where it was seen at endings of that kind alone, and shown at the others as
    often as at its own it would be missing from all of them less often than ``BY_CHANCE``. "" otherwise.

    LIVE 14 December 2026 a draw against Stockfish read "1/2-1/2" beside "+ New Game". The button had been read at 4 of
    her 11 losses and at none of her 2 draws, which at 4 in 11 is what chance gives, and was read as a loss: the two
    readings disagreed, and she waited on a finished game for a quarter of an hour. LIVE 17 December 2026 it had been
    read at 10 of 18 losses and neither of 2 draws, which one time in five is luck, and a third draw went unread."""
    kinds = [end for end, n in seen.items() if int(n) > 0]
    if len(kinds) != 1 or int(seen[kinds[0]]) < SEEN_AT_LEAST:
        return ""
    kind = kinds[0]
    rate = int(seen[kind]) / max(endings.get(kind, 0), int(seen[kind]))
    others = sum(n for end, n in endings.items() if end != kind)
    return kind if (1.0 - rate) ** others <= BY_CHANCE else ""


#: The ending of the other side, where one side's win is said of the other.
_THE_OTHER = {"first won": "second won", "second won": "first won"}


def statements_of_a_side(run: str) -> list[tuple[tuple, str, bool]]:
    """Read a finite statement with one explicit subject and complete relations."""
    from core.cognition.what_a_text_says_toward import _SUBJECTS, states_something
    from core.language.english_grammar import LARGE, parse
    from core.language.typography import quotation_spans
    from core.runtime.named_referents import name_key

    run = _plain(run)
    if not run or quotation_spans(run) or run.endswith("?"):
        return []
    for words in dict.fromkeys((run, run.rstrip(".!"))):
        doc = parse(words, LARGE)
        sentences = tuple(doc.sents) if doc is not None else ()
        if len(sentences) != 1:
            continue
        sentence, = sentences
        if not states_something(sentence):
            continue
        root = sentence.root
        subjects = [word for word in root.children if word.dep_ in _SUBJECTS]
        if len(subjects) != 1 or any(word.tag_ == "MD" or word.dep_ in {
            "advcl", "ccomp", "xcomp", "relcl", "parataxis", "mark", "conj", "cc",
        } for word in sentence):
            continue
        subject, = subjects
        subject_words = tuple(subject.subtree)
        if any(word.pos_ in {"VERB", "AUX"} or word.is_punct for word in subject_words):
            continue
        inside = {word.i for word in subject_words}
        outside = tuple(word for word in sentence if word.i not in inside and not word.is_punct)
        positions = {word.i: index for index, word in enumerate(outside)}
        shape = tuple((word.dep_, word.lemma_.casefold() if word.i == root.i else word.lower_,
                       positions.get(word.head.i, -1)) for word in outside)
        identity = name_key(" ".join(word.text for word in subject_words if word.pos_ != "DET"))
        return [(shape + ((subject.dep_, "", positions[subject.head.i]),), identity,
                 "2" in subject.morph.get("Person"))]
    return []


def _labels_of(named: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Each thing a window named, by the name it goes by bare, with every name it was shown by."""
    from core.runtime.named_referents import name_key

    labels: dict[str, tuple[str, ...]] = {}
    for run in named:
        run = name_key(_plain(run))
        if not run:
            continue
        bare = " ".join(word for word in run.split() if not (word.startswith("(") or word.endswith(")")))
        while bare and any(ch.isdigit() for ch in bare.split()[-1]):
            bare = " ".join(bare.split()[:-1])
        bare = bare or run
        labels[bare] = tuple(dict.fromkeys((*labels.get(bare, ()), bare, run)))
    return labels


def _said_of_a_side(
    runs: dict[str, Any], shown: list[str], labels: dict[str, tuple[str, ...]],
) -> list[tuple[str, str]]:
    """Transfer a full observed assertion between named participants."""
    aliases = {alias: name for name, values in labels.items() for alias in values}
    learned: dict[tuple, list[tuple[str, str]]] = {}
    for run, seen in runs.items():
        kinds = [end for end, n in seen.items() if int(n) > 0]
        if len(kinds) != 1 or int(seen[kinds[0]]) < SEEN_AT_LEAST:
            continue
        for shape, whom, reader in statements_of_a_side(run):
            participant = aliases.get(whom, whom)
            if reader or participant in labels:
                learned.setdefault(shape, []).append((participant, kinds[0]))
    readings: list[tuple[str, str]] = []
    for run in dict.fromkeys(_plain(t) for t in shown):
        for shape, whom, reader in statements_of_a_side(run):
            participant = aliases.get(whom, whom)
            if not reader and participant not in labels:
                continue
            for prior, end in learned.get(shape, ()):
                if prior == participant:
                    readings.append((end, run))
                elif end in _THE_OTHER:
                    readings.append((_THE_OTHER[end], run))
    return readings


# ── numbers shown for each side, compared on her floor ──────────────────────────────────────────────────────────────
#
# A window can end with a number for each side and no statement at all ("0-1", "Final: Home 101, Away 95"). A run gives
# a number to each of two things where its parts, between the marks that divide it, each hold one number: the number is
# the thing's that part names, or where no part names one, the number's place in the run. Which is more is worked out
# on her floor (core/cognition/the_floor_she_stands_on.py). Whether more means the one who won is not assumed: her record
# says what came with one thing's number being more in a run of the same shape.


def _value(text: str) -> Any:
    from fractions import Fraction

    try:
        return Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None


def _which_is_more(one: Any, other: Any) -> int:
    """1 where ``one`` is more, -1 where ``other`` is, 0 where they are the same: worked out on her floor."""
    from core.cognition.the_floor_she_stands_on import BELOW, IF, SAME, N, build, run

    a, b = one.numerator * other.denominator, other.numerator * one.denominator
    return int(run(build(IF(SAME(N(a), N(b)), N(0), IF(BELOW(N(a), N(b)), N(-1), N(1))))))


def numbers_of_two(run: str, labels: dict[str, tuple[str, ...]]) -> tuple[str, tuple[str, str], tuple[Any, Any]] | None:
    """A run's two numbers, each with whose it is (the thing its part names, or its place: "#1", "#2"), and the run's
    shape with the numbers and those things taken out. None where it does not give one number to each of two things."""
    from core.language.english_grammar import LARGE, parse
    from core.runtime.named_referents import name_by_role, named_referents

    doc = parse(_plain(run), LARGE) if _plain(run) else None
    if doc is None:
        return None
    parts: list[list[Any]] = [[]]
    for word in doc:
        if word.is_punct:
            parts.append([])
        else:
            parts[-1].append(word)
    numbered = []
    for part in parts:
        numbers = [word for word in part if word.like_num and _value(word.text) is not None]
        if numbers:
            numbered.append((part, numbers))
    if len(numbered) != 2 or any(len(numbers) != 1 for _part, numbers in numbered):
        return None
    references = [named_referents(" ".join(word.text for word in part if word not in numbers), labels)
                  for part, numbers in numbered]
    if any(references) and (any(len(matches) != 1 for matches in references) or references[0] == references[1]):
        return None
    numbers_at = {numbers[0].i for _part, numbers in numbered}
    shape = "".join(("#" if word.i in numbers_at else word.text) + word.whitespace_ for word in doc).strip()
    if all(references):
        keys = (references[0][0], references[1][0])
        for one in keys:
            for name in sorted(labels.get(one, (one,)), key=len, reverse=True):
                shape = name_by_role(shape, name=name, role="{}")
    else:
        keys = ("#1", "#2")
    return shape.casefold(), keys, (_value(numbered[0][1][0].text), _value(numbered[1][1][0].text))


def _said_by_numbers(
    runs: dict[str, Any], shown: list[str], labels: dict[str, tuple[str, ...]],
) -> list[tuple[str, str]]:
    """Transfer an observed score ordering to scores displayed in the same roles."""
    learned: dict[str, dict[str, set[str]]] = {}
    for run, seen in runs.items():
        kinds = [end for end, n in dict(seen or {}).items() if int(n) > 0]
        if len(kinds) != 1 or int(seen[kinds[0]]) < SEEN_AT_LEAST:
            continue
        two = numbers_of_two(run, labels)
        if two is None:
            continue
        shape, keys, values = two
        more = _which_is_more(*values)
        learned.setdefault(shape, {}).setdefault(keys[0] if more > 0 else keys[1] if more < 0 else "", set()).add(kinds[0])
    readings: list[tuple[str, str]] = []
    for run in dict.fromkeys(_plain(t) for t in shown):
        two = numbers_of_two(run, labels)
        if two is None or two[0] not in learned:
            continue
        shape, keys, values = two
        came = {key: ends for key, ends in learned[shape].items() if len(ends) == 1}
        ahead_came = [next(iter(ends)) for key, ends in came.items() if key]
        if len(ahead_came) != len(set(ahead_came)):
            # Either thing's number more came with the same ending: numbers of this shape (a running score, a clock)
            # do not tell the sides apart.
            continue
        more = _which_is_more(*values)
        if more == 0:
            if "" in came:
                readings.append((next(iter(came[""])), run))
            elif came and all(next(iter(ends)) in _THE_OTHER for ends in came.values()):
                # Where one thing's number being more has only ever come with a win, the same numbers say neither won.
                readings.append(("drawn", run))
            continue
        ahead = keys[0] if more > 0 else keys[1]
        if ahead in came:
            readings.append((next(iter(came[ahead])), run))
        else:
            # The other thing's number more, where one thing's being more came with one side's win, is the other's.
            others = {next(iter(ends)) for key, ends in came.items() if key and key != ahead}
            if len(others) == 1 and (end := next(iter(others))) in _THE_OTHER:
                readings.append((_THE_OTHER[end], run))
    return readings
