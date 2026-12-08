"""What an application's window says when a game ends, learned from the games whose end her own rules settled.

A game can end in ways the board does not show: one side gives up, or its time runs out. Then only the window's words
say how it ended. Which words say what is learned the way a person learns an application. When a game ends where her
rules settle how (a side left no move with the piece it keeps safe attacked, a position counted out), the words the
window newly shows are kept with that ending, by which side won rather than by whether she did, so what she learns as
one side holds when she plays the other. When a game ends where her rules cannot say, words the window has shown only
at one kind of ending, every time, are read as saying that one, once endings of more than one kind have been seen: words
that come up at every ending, a button's, tell none of them apart.

Her model used to read the words and say who won, and her encoder cannot: it puts "Stockfish wins by resignation"
nearer "Stockfish lost the game" than "Stockfish won the game" (measured 30 November 2026), for winning and losing differ
by a word it barely weighs. Where nothing below can say, the ending is left unknown rather than guessed. Bryan, 30
November 2026: a model that reads and decides for her suppresses what she can do.

Nothing here knows a game or an application: words are what a window showed, a side the first to move or the second.

Words that say something of one side can be read before endings of two kinds have been seen, in three ways, and where
two of them say different endings none is taken. LIVE 7 December 2026 every ending her rules had settled was a loss, and
"0-1" and "Black wins" went unread when she lost again.

As a statement like one in her record. A run that states something (a clause with a subject and a finite verb, as her
grammar reads it) of a side the window named as the game began, or of the one reading it ("you"), is about that side: a
button's words state nothing, and words shown at every ending name nobody in particular. What the run says of that side
is the rest of it, the side taken out ("{} wins", "{} resigned"), and her record of endings says which ending each such
statement came with. The same statement of the other side says the other ending, as a person who has only ever seen one
side win reads the other's win.

As a number for each side. Where a run gives two numbers, each in a part of its own, a number is the side's that its
part names, or the number's place in the run where no part names one. Which is more is worked out on her floor, and
what one side's number being more came with is her record's: it is not assumed that more wins.

By what it means. Which of the things the window named a run names is found the way her binder finds a named thing in
words, and her inference reader reads whether the run bears out that it won, that it lost, or that nobody won. Her record
says which side each named thing is, and how sure the reader must be: surer than it ever was of a reading her record shows
wrong, a button's words read as an ending among them.

Measured 7 December 2026 (two-sided worlds of games, matches, quizzes, duels and contests, each ending read after she
had lost three times, and again with one win among them; right, wrong and unread). On 22 worlds written before any of
this: 0, 0 and 112 losing every time, where it is now 97, 0 and 15; 44, 7 and 61 with a win, now 100, 0 and 12. Those 22
were looked at case by case while it was built. On 16 written afterwards and measured once before the changes that
followed it read 74, 2 and 6, and 76, 0 and 6; now 74, 0 and 8 in both, where it had been 0, 0 and 82, and 32, 0 and 50.
Where it does no better: draws said in words her reader cannot place ("Jigo", "Double K.O.", "Even stevens!"); a run
that names both sides ("North pulled South over the line"); a side that is never named ("The motion carries").
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.WhatAWindowSaysAtAnEnd")

__all__ = ["KEPT", "ENDS", "LOST", "NOBODY", "WON", "noted", "numbers_of_two", "said", "statements_of_a_side"]

#: The record she keeps, per application, of the words newly shown at each ending her rules settled.
KEPT = "what-a-window-says-at-an-end"
#: How a game ended, by side: the side that moved first won, the side that moved second won, or neither.
ENDS = ("first won", "second won", "drawn")
#: Endings a run of words must have been seen at, all of one kind, before it is read as saying that kind: once could be
#: a button that happened to come up.
SEEN_AT_LEAST = 2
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
    # What is said of a side is read first: it says which side, and words that only came up at one kind of ending may
    # have come up there by chance (a score, a move, seen twice at endings of one kind). It is read three ways: as a
    # statement like one in her record, as a number for each side, and by what it means. Where two of them say
    # different endings, none is taken.
    labels = _labels(named, runs, shown)
    readings = [reading for reading in (_said_of_a_side(application, runs, shown, named),
                                        _said_by_numbers(application, runs, shown, labels),
                                        _said_by_meaning(application, runs, shown, labels, named)) if reading[0]]
    if len({end for end, _run in readings}) > 1:
        logger.info("the window in %r is read as different endings (%s): none is taken", application,
                    "; ".join(f"{run[:40]!r}: {end}" for end, run in readings))
        return "", ""
    if readings:
        return readings[0]
    # Words say which ending it was only where they tell endings apart: until endings of two kinds have been seen, a
    # button that comes up at every ending is as pure as the words of the result.
    if len({end for seen in runs.values() for end, n in seen.items() if int(n) > 0}) < 2:
        return "", ""
    readings: list[tuple[int, str, str]] = []
    for run in dict.fromkeys(_plain(t) for t in shown):
        seen = runs.get(run) or {}
        kinds = [end for end, n in seen.items() if int(n) > 0]
        if len(kinds) == 1 and int(seen[kinds[0]]) >= SEEN_AT_LEAST:
            readings.append((int(seen[kinds[0]]), kinds[0], run))
    if not readings or len({end for _n, end, _run in readings}) > 1:
        return "", ""
    _n, end, run = max(readings)
    logger.info("the window in %r says %r, which she has seen only at endings where the %s", application, run[:60],
                end.replace("first", "side that moved first").replace("second", "side that moved second"))
    return end, run


#: The ending of the other side, where one side's win is said of the other.
_THE_OTHER = {"first won": "second won", "second won": "first won"}


def statements_of_a_side(run: str) -> list[tuple[str, str, bool]]:
    """What a run of words states, and of whom it may state it: for each part of its subject (a subject can be several
    things set side by side, "Checkmate • White"), the run with that part taken out ("{} is victorious"), the part's
    words as a name ("white"), and whether the part is the one reading it ("you"). Empty where the run states nothing,
    or her grammar cannot be had."""
    from core.cognition.what_a_text_says_toward import _SUBJECTS, states_something
    from core.language.english_grammar import LARGE, parse

    run = _plain(run)
    # A window's words are often a line with no sentence round it, and the mark that closes it changes how her grammar
    # reads it: "Red wins" is read as a statement, "Red wins!" as a kind of win. The words are read as shown, and
    # where they state nothing, without the mark that closes them.
    for words_read in dict.fromkeys((run, run.rstrip(".!"))):
        doc = parse(words_read, LARGE) if words_read else None
        if doc is None:
            return []
        for sentence in doc.sents:
            if not states_something(sentence):
                continue
            subject = next((child for child in sentence.root.children if child.dep_ in _SUBJECTS), None)
            if subject is None:
                continue
            parts: list[list] = [[]]
            for word in sorted(subject.subtree, key=lambda w: w.i):
                if word.is_punct:
                    parts.append([])
                else:
                    parts[-1].append(word)
            stated = []
            for part in (p for p in parts if p):
                inside = {word.i for word in part}
                said_of = []
                for token in doc:
                    if token.i == part[0].i:
                        said_of.append("{}" + part[-1].whitespace_)
                    elif token.i not in inside:
                        # A number in what is said of the side is a measure that differs from one ending to the next
                        # ("by 45 points", "by 12 points"): what is said is the same.
                        said_of.append(("#" if token.like_num else token.text) + token.whitespace_)
                stated.append(("".join(said_of).strip().casefold(),
                               " ".join(word.text for word in part if word.pos_ != "DET").casefold(),
                               any("2" in word.morph.get("Person") for word in part)))
            return stated
    return []


def _names(named: Iterable[str]) -> set[str]:
    """The names a window showed: each run of its words, and each with what is set beside a name to say more of it (a
    number after it, a part in brackets) left off. Keyed as her binder keys a recorded name and a mention of it
    (core/runtime/named_referents.py)."""
    return {name for names in _labels_of(named).values() for name in names}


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


def _said_of_a_side(application: str, runs: dict[str, Any], shown: list[str], named: Iterable[str]) -> tuple[str, str]:
    """How the game ended, as a statement newly shown says it of a side the window named (or of the one reading it),
    read by what the same statement of a side came with in her record of endings. ("", "") where none does."""
    names = _names(named)
    if not names:
        return "", ""
    learned: dict[str, list[tuple[str, bool, str, int]]] = {}
    for run, seen in runs.items():
        kinds = [end for end, n in dict(seen or {}).items() if int(n) > 0]
        if len(kinds) != 1 or int(seen[kinds[0]]) < SEEN_AT_LEAST:
            continue
        for says, whom, reader in statements_of_a_side(run):
            learned.setdefault(says, []).append((whom, reader, kinds[0], int(seen[kinds[0]])))
    readings: list[tuple[int, str, str]] = []
    for run in dict.fromkeys(_plain(t) for t in shown):
        for says, whom, reader in statements_of_a_side(run):
            if not reader and whom not in names:
                continue
            for was, was_reader, end, n in learned.get(says, ()):
                if (reader and was_reader) or (was == whom and reader == was_reader):
                    readings.append((n, end, run))
                elif end in _THE_OTHER and (was in names or was_reader) and (whom in names or reader):
                    # Of two sides, each named or the one reading: the same said of the other is the other ending.
                    readings.append((n, _THE_OTHER[end], run))
    if not readings or len({end for _n, end, _run in readings}) > 1:
        return "", ""
    _n, end, run = max(readings)
    logger.info("the window in %r says %r of a side it named, as she has read the same of a side at endings where the "
                "%s", application, run[:60], end.replace("first", "side that moved first").replace("second",
                                                                                                  "side that moved second"))
    return end, run


# ── what a run says, read by her inference reader ───────────────────────────────────────────────────────────────────
#
# A statement she has never seen at an ending ("White resigns", "Your fleet was destroyed", "It's a tie") has no
# statement like it in her record to be read by. Its meaning can still be read: which of the things the window named it
# names is found as her binder finds a named thing in words (core/runtime/named_referents.py), and her reader of what
# follows from what (core/epistemics/what_her_record_refutes.py) reads whether it bears out that the one it names won,
# that it lost, or that nobody won. Which side that one is, and how sure the reader must be, come from her record of
# endings: what the same reader made of the runs seen there, at endings her rules settled.

#: What the three endings say, of one named thing or of none: the sentences what is shown is read against.
WON, LOST, NOBODY = "{} won.", "{} lost.", "Nobody won."


def _the_other_side(side: str) -> str:
    return {"first": "second", "second": "first"}.get(side, "")


def _end_of(side: str, polarity: str) -> str:
    """The ending a reading says: the named one's side won, the other side did, or neither."""
    if polarity == "nobody":
        return "drawn"
    winner = side if polarity == "won" else _the_other_side(side)
    return f"{winner} won" if winner else ""


def _what_it_bears_out(run: str, labels: dict[str, tuple[str, ...]]) -> list[tuple[str, str, float]] | None:
    """For a run of words, how far it bears out each thing it names having won, having lost, and nobody having won: (the
    thing, "won" / "lost" / "nobody", how far, -1 to +1). None where her reader cannot be had."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows
    from core.runtime.named_referents import named_referents

    mentioned = list(named_referents(run, labels))
    asked = [(one, polarity, said.format(one[:1].upper() + one[1:]))
             for one in mentioned for polarity, said in (("won", WON), ("lost", LOST))]
    asked.append(("", "nobody", NOBODY))
    follows = _bears_out(run, tuple(sentence for _one, _polarity, sentence in asked), how_far_each_follows)
    if follows is None:
        return None
    return [(one, polarity, float(far)) for (one, polarity, _sentence), far in zip(asked, follows, strict=True)]


_BORNE_OUT: dict[tuple[Any, str, tuple[str, ...]], list[float]] = {}


def _bears_out(run: str, sentences: tuple[str, ...], read: Any) -> list[float] | None:
    """Her reader's reading of a run against sentences, kept: the runs of her record are read again at every ending."""
    key = (read, run, sentences)
    if key not in _BORNE_OUT:
        follows = read(run, list(sentences))
        if follows is None:
            return None
        if len(_BORNE_OUT) > 4 * KEPT_AT_MOST:
            _BORNE_OUT.clear()
        _BORNE_OUT[key] = [float(far) for far in follows]
    return _BORNE_OUT[key]


def _labels(named: Iterable[str], runs: dict[str, Any], shown: list[str]) -> dict[str, tuple[str, ...]]:
    """The things an ending's words could name: what the window named as the game began, what statements in her record
    and on the window now are made of, and the one reading them."""
    labels = dict(_labels_of(named))
    for run in [*runs, *shown]:
        for _says, whom, reader in statements_of_a_side(run):
            if whom and not reader:
                labels.setdefault(whom, (whom,))
    labels.setdefault("you", ("you",))
    return labels


def _said_by_meaning(application: str, runs: dict[str, Any], shown: list[str], labels: dict[str, tuple[str, ...]],
                     named: Iterable[str] = ()) -> tuple[str, str]:
    """How the game ended, as her inference reader reads a newly shown run, where her record says which side the thing it
    names is and how sure that reader must be. ("", "") where it does not say, or its readings disagree."""
    settled = [(run, kinds[0]) for run, seen in runs.items()
               if len(kinds := [end for end, n in dict(seen or {}).items() if int(n) > 0]) == 1
               and int(seen[kinds[0]]) >= SEEN_AT_LEAST]
    if not settled:
        return "", ""
    # Which side each named thing is: what the reader found surest in each run of her record seen at endings of one
    # kind, beside that ending. A thing found on both sides is on neither.
    sides: dict[str, set[str]] = {}
    for run, end in settled:
        bears = _what_it_bears_out(run, labels)
        if bears is None:
            return "", ""
        one, polarity, far = max(bears, key=lambda reading: reading[2])
        if far > 0 and one and end in _THE_OTHER:
            winner = end.split()[0]
            sides.setdefault(one, set()).add(winner if polarity == "won" else _the_other_side(winner))
    side_of = {one: next(iter(found)) for one, found in sides.items() if len(found) == 1}
    # What the window named as the game began, and the one reading it, can be a side. What an ending's statement is
    # made of and nothing more ("the game", "both wizards") is a side only where her record says which.
    can_be_a_side = {*_labels_of(named), "you"}

    def side(one: str) -> str:
        if one in side_of:
            return side_of[one]
        # Another thing named, where every one whose side is known is on one side, is on the other.
        known = set(side_of.values())
        return _the_other_side(next(iter(known))) if len(known) == 1 and one in can_be_a_side else ""

    # A run is read as what the reader is surest it bears out, and no more: two near nothing are no reading at all. It
    # must be surer than the reader ever was of a reading her record shows wrong.
    def surest(bears: list[tuple[str, str, float]]) -> tuple[str, float]:
        # Where what it is surest of is said of a thing whose side is not known, the run says nothing: a weaker reading
        # beside it is not taken instead.
        one, polarity, far = max(bears, key=lambda reading: reading[2])
        return _end_of(side(one) if one else "", polarity), far

    # Every run her record holds is read, those seen at endings of more than one kind among them: a button's words that
    # come up at every ending, read as one ending, are wrong at all the others.
    wrong = []
    for run, seen in runs.items():
        said, far = surest(_what_it_bears_out(run, labels) or [("", "", 0.0)])
        if said and far > 0 and any(end != said for end, n in dict(seen or {}).items() if int(n) > 0):
            wrong.append(far)
    bar = max(wrong, default=0.0)
    readings: list[tuple[float, str, str]] = []
    for run in dict.fromkeys(_plain(t) for t in shown):
        bears = _what_it_bears_out(run, labels)
        if not bears:
            continue
        said, far = surest(bears)
        if said and far > bar:
            readings.append((far, said, run))
    if not readings or len({end for _far, end, _run in readings}) > 1:
        return "", ""
    _far, end, run = max(readings)
    logger.info("the window in %r says %r, which her inference reader reads as an ending where the %s", application,
                run[:60], end.replace("first", "side that moved first").replace("second", "side that moved second"))
    return end, run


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
    whose = []
    for part, numbers in numbered:
        named = named_referents(" ".join(word.text for word in part if word not in numbers), labels)
        whose.append(named[0] if len(named) == 1 else "")
    numbers_at = {numbers[0].i for _part, numbers in numbered}
    shape = "".join(("#" if word.i in numbers_at else word.text) + word.whitespace_ for word in doc).strip()
    if all(whose) and whose[0] != whose[1]:
        for one in whose:
            for name in sorted(labels.get(one, (one,)), key=len, reverse=True):
                shape = name_by_role(shape, name=name, role="{}")
        keys = (whose[0], whose[1])
    else:
        keys = ("#1", "#2")
    return shape.casefold(), keys, (_value(numbered[0][1][0].text), _value(numbered[1][1][0].text))


def _said_by_numbers(application: str, runs: dict[str, Any], shown: list[str],
                     labels: dict[str, tuple[str, ...]]) -> tuple[str, str]:
    """How the game ended, as a number for each side newly shown says it, where runs of the same shape in her record say
    what one thing's number being more came with. ("", "") where none does, or they disagree."""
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
    if not readings or len({end for end, _run in readings}) > 1:
        return "", ""
    end, run = readings[0]
    logger.info("the window in %r shows %r, a number for each side, which her record reads as an ending where the %s",
                application, run[:60], end.replace("first", "side that moved first").replace("second",
                                                                                            "side that moved second"))
    return end, run
