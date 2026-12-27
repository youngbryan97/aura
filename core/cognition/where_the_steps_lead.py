"""Where somebody ends who goes the way a text tells: "Walk 3 blocks north, turn left and walk 2 more. How far are you from the start?".

Each sentence is read for what it does to where one stands and which way one faces. "Turn right" turns, "take 4 steps" goes, and "go 2
miles east" does both. Some words are plain about where one goes and say nothing about where one then faces: after "take 3 steps left"
a person may have turned, or stepped aside. Both are followed, and an answer is given only where every way of taking the words agrees.
The same goes for whoever sets out nobody knows which way and is then sent north.

A sentence that is not read to its last word leaves the whole of it open.
"""
from __future__ import annotations

import functools
import itertools
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from core.language.words_of_a_sentence import BESIDE, Word, names_in, words_of

__all__ = ["Asked", "Walk", "asked_of_a_walk"]

#: Quarter turns to the right: from the way one faces, and from north.
_ASIDE = {"forward": 0, "forwards": 0, "ahead": 0, "straight": 0, "onward": 0, "onwards": 0, "right": 1, "rightward": 1, "rightwards": 1,
          "backward": 2, "backwards": 2, "back": 2, "left": 3, "leftward": 3, "leftwards": 3}
_POINTS = ("north", "east", "south", "west")
_COMPASS = {name + ending: quarter for quarter, name in enumerate(_POINTS) for ending in ("", "ward", "wards")}
_TURNS = {"left": 3, "right": 1, "around": 2, "round": 2, "about": 2, "back": 2, "clockwise": 1, "anticlockwise": 3, "counterclockwise": 3}
_FROM_THE_START = ("the way {who} set out", "to the right of the way {who} set out", "the opposite way from the start", "to the left of the way {who} set out")
_JOINED = frozenset({",", ";", ":", "and", "then", "before"})
#: Beside a move these say nothing of where it goes.
_SAYS_NOTHING = BESIDE | {"next", "now", "first", "finally", "that", "-", ".", "please", "again", "another", "more", "the", "in", "direction", "to", "your",
                          "his", "her", "their", "my", "for", "of", "exactly", "further", "out", "off", "up"}
_WHO = frozenset({"you", "i", "he", "she", "they", "it", "we"})
#: So many ways of taking the words are followed, and past that the words are left to somebody else.
_WAYS = 1024

RETURNED, FAR, FACING = "returned", "far", "facing"


@dataclass(frozen=True, slots=True)
class Asked:
    span: tuple[int, int]
    what: str
    whom: str
    verb: str


@dataclass(slots=True)
class Walk:
    """What was told and is asked. ``moves`` are ("go", how far, quarter, by the compass, whether one turns that way: None for either),
    ("turn", quarters) and ("face", point)."""

    moves: list[tuple[Any, ...]] = field(default_factory=list)
    said: list[str] = field(default_factory=list)
    asked: list[Asked] = field(default_factory=list)
    who: set[str] = field(default_factory=set)
    starts: set[str] = field(default_factory=set)
    unit: str = ""
    keeps_facing: bool = False

    @property
    def by_compass(self) -> bool:
        return any(move[0] == "face" or move[0] == "go" and move[3] for move in self.moves)

    def ends(self) -> set[tuple[Fraction, Fraction, int]]:
        """Where one stands, across and ahead, and which way one faces at the end, by every way of taking the words."""
        either = [at for at, move in enumerate(self.moves) if move[0] == "go" and move[4] is None]
        starts = range(4) if self.by_compass else (0,)
        if 2 ** len(either) * len(starts) > _WAYS:
            return set()
        return {self._followed(dict(zip(either, turned, strict=True)), start)
                for turned in itertools.product((False, True), repeat=len(either)) for start in starts}

    def _followed(self, turned: dict[int, bool], facing: int) -> tuple[Fraction, Fraction, int]:
        across = ahead = Fraction(0)
        for at, move in enumerate(self.moves):
            if move[0] == "turn":
                facing = (facing + move[1]) % 4
            elif move[0] == "face":
                facing = move[1]
            else:
                _, far, quarter, by_compass, turns = move
                toward = quarter if by_compass else (facing + quarter) % 4
                across, ahead = across + far * (0, 1, 0, -1)[toward], ahead + far * (1, 0, -1, 0)[toward]
                facing = toward if (turned[at] if turns is None else turns) else facing
        return across, ahead, facing

    @property
    def answers(self) -> list[tuple[tuple[int, int], str]]:
        return [(asked.span, self.answer(asked)) for asked in self.asked]

    def answer(self, asked: Asked) -> str:
        """The answer to one question; "" where the ways of taking the words do not agree on it."""
        ends = self.ends()
        if asked.what == RETURNED:
            back = {across == ahead == 0 for across, ahead, _ in ends}
            return "" if len(back) != 1 else f"Yes, {asked.whom} {asked.verb}." if back == {True} else f"No, {asked.whom} {asked.verb} not."
        if asked.what == FAR:
            squares = {across ** 2 + ahead ** 2 for across, ahead, _ in ends}
            return "" if len(squares) != 1 else f"{self._much(squares.pop())}."
        ways = {facing for *_, facing in ends}
        if len(ways) != 1:
            return ""
        way = _POINTS[ways.pop()] if self.by_compass else _FROM_THE_START[ways.pop()].format(who=asked.whom)
        return f"{way[:1].upper()}{way[1:]}."

    def _much(self, square: Fraction) -> str:
        above, below = math.isqrt(square.numerator), math.isqrt(square.denominator)
        exact = above ** 2 == square.numerator and below ** 2 == square.denominator
        far = Fraction(above, below) if exact else None
        said = f"about {float(square) ** 0.5:.2f}" if far is None else str(far) if far.denominator == 1 else f"{float(far):g}"
        return f"{said} {self.unit if far == 1 else _more_than_one(self.unit)}"

    @property
    def how(self) -> str:
        """Where the way that was told ends, if it ends in one place however the words are taken."""
        ends = {(across, ahead) for across, ahead, _ in self.ends()}
        if len(ends) != 1:
            return "Every way of taking the words was followed, and they agree."
        (across, ahead), = ends
        words = ("north", "south", "east", "west") if self.by_compass else ("ahead", "back", "to the right", "to the left")
        parts = [f"{self._much(abs(far) ** 2)} {words[way + (far < 0)]}" for far, way in ((ahead, 0), (across, 2)) if far]
        return f"Every step was followed. They end {' and '.join(parts) if parts else 'where they began'}{' of the start' if parts and self.by_compass else ''}."


def _more_than_one(noun: str) -> str:
    return {"foot": "feet"}.get(noun, f"{noun}{'es' if noun.endswith(('s', 'x', 'ch', 'sh')) else 's'}")


def _number(word: Word) -> Fraction | None:
    from core.voice.duplex.spoken_form import two_digit_cardinal

    if re.fullmatch(r"\d{1,12}(?:\.\d{1,12})?", word.low):
        return Fraction(word.low)
    count = 1 if word.low in ("a", "an") else two_digit_cardinal(word.text) if word.pos == "NUM" else None
    return None if count is None else Fraction(count)


@functools.lru_cache(maxsize=1024)
def _may(verb: str, sort: str) -> bool:
    """Whether ``verb`` may be one of going, turning, setting out, coming to an end, or doing as one is told."""
    from core.language.what_a_word_names import an_act_of

    meant = {"go": {"travel": 0}, "turn": {"turn": 0}, "begin": {"begin": 0, "start": 0, "depart": 0, "leave": 0}, "end": {"end": 0, "arrive": 0, "finish": 0},
             "follow": {"follow": 2, "complete": 0, "perform": 0}}[sort]
    # "The starting point" has its verb inside it.
    bases = (verb, verb[:-3], f"{verb[:-3]}e", verb[:-4]) if verb.endswith("ing") and len(verb) > 5 else (verb,)
    return any(an_act_of(one, most=3 if sort == "go" else 1, **meant) for one in bases)


def _gone(words: Sequence[Word], walk: Walk) -> tuple[Any, ...] | None:
    """The move told by ``words`` after a verb of going: "3 blocks north", "4 steps", "2 paces to the right"."""
    far: Fraction | None = None
    toward: set[tuple[int, bool]] = set()
    at, kept, unit = 0, False, walk.unit
    while at < len(words):
        one, after = words[at], words[at + 1] if at + 1 < len(words) else None
        count = _number(one)
        if one.low in _COMPASS or one.low in _ASIDE:
            toward.add((_COMPASS[one.low], True) if one.low in _COMPASS else (_ASIDE[one.low], False))
            # "Backwards" keeps one's face where it was. "Back" may be round and off again.
            kept |= one.low in ("backward", "backwards")
        elif count is not None and after is not None and after.pos in ("NOUN", "PROPN") and after.low not in _COMPASS and after.low not in _ASIDE:
            # So many degrees are a turn.
            if far is not None or unit and unit != after.root or after.root == "degree":
                return None
            far, unit, at = count, after.root, at + 1
        elif count is not None and one.low not in ("a", "an") and unit and far is None:
            # "Walk 3 blocks north and 2 east."
            far = count
        elif one.low not in _SAYS_NOTHING:
            return None
        at += 1
    if far is None or len(toward) > 1:
        return None
    walk.unit = unit
    quarter, by_compass = next(iter(toward), (0, False))
    return "go", far, quarter, by_compass, by_compass and not kept or (False if kept or walk.keeps_facing or not quarter else None)


def _turned(words: Sequence[Word]) -> tuple[Any, ...] | None:
    """A turn: "left", "around", "90 degrees to the left", "clockwise", "to face north"."""
    said = [one for one in words if one.low not in _SAYS_NOTHING or one.low in _TURNS]
    points = [_COMPASS[one.low] for one in said if one.low in _COMPASS]
    if len(points) == 1 and all(one.low in _COMPASS or one.root == "face" for one in said):
        return "face", points[0]
    ways = [_TURNS[one.low] for one in said if one.low in _TURNS]
    degrees = [int(one.low) for one, after in itertools.pairwise(said) if one.low.isdigit() and after.root in ("degree", "°")]
    if len(ways) > 1 or len(degrees) > 1 or len(said) != len(ways) + 2 * len(degrees) or not said:
        return None
    if not degrees:
        return "turn", ways[0]
    quarters, rest = divmod(degrees[0], 90)
    # Half round is the same both ways. Nothing else is, and nothing else goes unsaid.
    return None if rest or ways == [2] or not ways and quarters % 4 != 2 else ("turn", quarters * (ways[0] if ways else 1) % 4)


def _parts(words: Sequence[Word]) -> Iterator[tuple[Word, ...]]:
    kept: list[Word] = []
    for one in words:
        if one.low in (".", "!"):
            continue
        if one.low not in _JOINED:
            kept.append(one)
            continue
        if any(word.low not in _SAYS_NOTHING for word in kept):
            yield tuple(kept)
        kept = []
    if any(word.low not in _SAYS_NOTHING for word in kept):
        yield tuple(kept)


def _subject(part: Sequence[Word], walk: Walk) -> int | None:
    """Where ``part`` goes on past whoever it is about; None where that is somebody else than before."""
    at = 0
    while at < len(part) and (part[at].low in _SAYS_NOTHING or part[at].low in ("a", "an") and part[at + 1:at + 2] and part[at + 1].pos == "NOUN"):
        at += 1
    if at < len(part) and part[at].low in _WHO:
        if part[at].low in ("you", "i", "we"):
            walk.who.add("you")
        return at + 1 if len(walk.who) <= 1 else None
    if at + 1 < len(part) and part[at].pos in ("PROPN", "NOUN") and part[at + 1].tag in ("VBZ", "VBD", "VBP", "MD"):
        walk.who.add(part[at].low)
        return at + 1 if len(walk.who) == 1 else None
    return at


def _told(words: Sequence[Word], walk: Walk) -> list[tuple[Any, ...]] | None:
    """What a sentence does to where somebody stands; None where it was not read to its last word."""
    found: list[tuple[Any, ...]] = []
    verb = ""
    for part in _parts(words):
        at = _subject(part, walk)
        if at is None:
            return None
        while at < len(part) and part[at].low in _SAYS_NOTHING:
            at += 1
        if at < len(part) and part[at].low not in _ASIDE and part[at].low not in _COMPASS and _number(part[at]) is None:
            verb, at = part[at].root, at + 1
        rest = part[at:]
        faces = verb == "face" or any(one.root == "face" for one in rest) and not _may(verb, "turn")
        if faces:
            points = [one.low for one in rest if one.low in _COMPASS or one.low in _ASIDE]
            others = [one for one in rest if one.low not in points and one.low not in _SAYS_NOTHING and one.root != "face"]
            if len(points) != 1 or others or not (verb in ("face", "be", "keep", "stand") or _may(verb, "begin")):
                return None
            if points[0] in _COMPASS:
                found.append(("face", _COMPASS[points[0]]))
            elif _ASIDE[points[0]] == 0 and (verb == "keep" or any(one.low == "always" for one in part)):
                walk.keeps_facing = True
            else:
                return None
        elif not found and not walk.moves and (_may(verb, "begin") or verb in ("be", "stand")) and (named := _place(rest)):
            walk.starts.add(named)
        elif _may(verb, "turn") and (again := _so_often(rest)) is not None and (move := _turned(rest[:again[0]])):
            found += [move] * again[1]
        elif (move := _gone(rest, walk) if _may(verb, "go") or verb == "take" else None) or _may(verb, "turn") and (move := _turned(rest)):
            found.append(move)
        else:
            return None
    return found


def _so_often(words: Sequence[Word]) -> tuple[int, int] | None:
    """Where "twice" or "three times" begins at the end of ``words``, and how often that is."""
    if words and words[-1].low in ("once", "twice", "thrice"):
        return len(words) - 1, ("once", "twice", "thrice").index(words[-1].low) + 1
    if len(words) > 1 and words[-1].low == "times" and (many := _number(words[-2])) is not None and many.denominator == 1:
        return len(words) - 2, int(many)
    return None


def _place(words: Sequence[Word]) -> str:
    """The place named by "at home", "from the old mill"; "" where the words are more than one place."""
    named = [one for one in words if one.low not in ("at", "from", "in", "on", "the", "a", "an", "out", "off", "his", "her", "your", "my", "their", "its")]
    whole = " ".join(one.low for one in named)
    return whole if whole == "home" or named and named[-1].pos in ("NOUN", "PROPN") and all(one.pos in ("NOUN", "PROPN", "ADJ") for one in named) else ""


def _is_the_start(words: Sequence[Word], walk: Walk) -> bool:
    """Whether ``words`` name where one set out: "the starting point", "where she began", "home" where that is where it was."""
    said = [one for one in words if one.low not in _SAYS_NOTHING and one.low not in ("at", "from", "back", "there")]
    if not said:
        return False
    if said[0].low == "where":
        return len(said) in (2, 3) and _may(said[-1].root, "begin") and all(_is_whom(one, walk) for one in said[1:-1])
    names_it = [one for one in said if _may(one.root, "begin") or one.root in ("origin", "original", "initial")]
    place = _place([one for one in said if one not in names_it])
    return bool(names_it) and (len(said) == len(names_it) or place in ("point", "place", "position", "spot", "location")) or _place(said) in walk.starts


def _is_whom(word: Word, walk: Walk) -> bool:
    return word.low in _WHO or word.low in walk.who


def _question(words: Sequence[Word], walk: Walk) -> Asked | None:
    words = [one for one in words if one.low != "?"]
    at = _past_the_condition(words)
    if at is None or at >= len(words):
        return None
    span, asks = (words[0].start, words[-1].stop + 1), words[at:]
    lows = [one.low for one in asks]
    whom = next((one.text for one in asks if _is_whom(one, walk)), "")
    if not whom:
        return None
    rest = [one for one in asks if not _is_whom(one, walk)]
    if lows[:2] == ["how", "far"] or lows[:2] == ["how", "many"] and len(asks) > 2 and asks[2].root == walk.unit:
        away = [one for one in rest[2 if lows[1] == "far" else 3:] if one.root not in ("be", "away") and not _may(one.root, "end")]
        return Asked(span, FAR, whom, "") if any(one.low == "from" for one in asks) and _is_the_start(away, walk) else None
    if lows[0] in ("which", "what") and len(asks) > 1 and asks[1].root in ("direction", "way"):
        said = [one for one in rest[2:] if one.root not in ("be", "do", "face", "look") and one.low not in _SAYS_NOTHING and not _may(one.root, "end")]
        return Asked(span, FACING, whom, "") if not said and any(one.root in ("face", "look") for one in rest) else None
    if asks[0].pos == "AUX" or asks[0].root in ("do", "be", "will", "have"):
        said = [one for one in rest[1:] if not (one.root in ("be", "return", "get", "come") or _may(one.root, "end") or one.low in ("back", "up", "again"))]
        came = any(one.root in ("return", "back") or _may(one.root, "end") for one in rest) or asks[0].root == "be"
        return Asked(span, RETURNED, whom.lower() if whom.lower() in _WHO else whom, asks[0].low) if came and _is_the_start(said, walk) else None
    return None


def _past_the_condition(words: Sequence[Word]) -> int | None:
    """Where the question begins, past "If you follow these instructions," or "In the end,". None where that says something more."""
    if words[0].low not in ("if", "after", "when", "once", "at", "in", "by", "so", "now", "having"):
        return 0
    comma = next((at for at, one in enumerate(words) if one.low == ","), None)
    if comma is None:
        return 0 if words[0].low in ("so", "now") else None
    opens = words[:comma]
    if any(one.low in _ASIDE or one.low in _COMPASS or one.low in _TURNS or _number(one) is not None and one.low not in ("a", "an") for one in opens):
        return None
    verbs = [one for one in opens if one.pos == "VERB"]
    return comma + 1 if all(_may(one.root, "follow") or _may(one.root, "end") for one in verbs) else None


@functools.lru_cache(maxsize=8)
def asked_of_a_walk(text: str) -> Walk | None:
    """The way ``text`` tells somebody goes and what it asks of it, where every sentence of it was read. What comes back is kept for the
    next that asks, and is not to be changed."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    lowered = text.lower()
    if "?" not in text or not any(re.search(rf"\b{word}", lowered) for word in (*_POINTS, "left", "right", "step", "forward", "backward", "around", "straight")):
        return None
    document = parse(text)
    if document is None:
        return None
    walk, names = Walk(), names_in(document)
    asked: list[tuple[int, tuple[Word, ...]]] = []
    for span in sentences_by_their_marks(document):
        body = [one for one in span if not one.is_space]
        said = text[span.start_char:span.end_char].strip()
        if not any(one.is_alpha for one in body):
            continue
        if asked and re.fullmatch(r"(?:\W*(?:options?|yes|no))+\W*", said, re.IGNORECASE):
            continue
        words = words_of(body, None, names)
        if any(one.text == "?" for one in body[-3:]):
            asked.append((len(walk.said), words))
        elif (moves := _told(words, walk)) is None:
            return None
        else:
            walk.moves += moves
            walk.said.append(said)
    # What is asked half way is asked of the way that far, and is left to somebody else.
    if any(before not in (0, len(walk.said)) for before, _ in asked) or not walk.moves:
        return None
    for _, words in asked:
        if (question := _question(words, walk)) is None:
            return None
        walk.asked.append(question)
    # Whoever only turns on the spot has not left it: which way they face is all there is to ask.
    return walk if walk.asked and (any(move[0] == "go" for move in walk.moves) or all(one.what == FACING for one in walk.asked)) else None
