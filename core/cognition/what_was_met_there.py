"""Going from point to point over a map a text tells of, and saying what is to be found where one ends: "You are at the top corner, where
you see a kite. You move down-left for two steps and see a bell. ... What will you find?".

Each sentence is read for what it does: puts somebody at a place, sends them on, tells what is there, or tells the ways of the map. One
that is not read to its last word leaves the whole of it open.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from core.language.words_of_a_sentence import ARTICLES, BESIDE, DENIES, EVERY, Word, words_of
from core.reasoning.a_map_walked import DoesNotFitError, MapWalked, Way

__all__ = ["Found", "asked_what_is_there"]

_UPWARD = {"up": 1, "north": 1, "upper": 1, "down": -1, "south": -1, "lower": -1}
_ACROSS = {"right": 1, "east": 1, "left": -1, "west": -1}
_LINKS = frozenset({"and", ",", ";", "then", "before", "where", "next", "after", "that", "now", "finally", "again", "."})
_BY = frozenset({"for", "by", "of", "in", "direction", "around", "round", "along", "to", "step", "further", "another", "more", "time", "back", "on", "exactly", "from"}) | ARTICLES
_SAYS_NOTHING = BESIDE | _LINKS | _BY | {"initially", "first", "currently", "previously", "you", "i", "we", "he", "she", "they", "it", "one", "yourself"}


class _NotReadError(Exception):
    """A sentence that was not read to its last word."""


@dataclass(frozen=True, slots=True)
class Found:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@dataclass(slots=True)
class _Told:
    """What is known of the map so far. ``slanted`` is True where straight ways and slanting ways meet at points as they do on three- and
    six-sided tiles, False where they do as on squares, None where nothing was said of it."""

    map: MapWalked = field(default_factory=MapWalked)
    slanted: bool | None = None
    begun: bool = False
    ways: set[str] = field(default_factory=set)
    things: dict[str, str] = field(default_factory=dict)
    points: int | None = None


# ── what words mean here ────────────────────────────────────────────────


@functools.lru_cache(maxsize=512)
def _is_going(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb, most=2, move=0, travel=0)) and not _is_seeing(verb)


@functools.lru_cache(maxsize=512)
def _is_seeing(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb, most=2, see=0, find=0, meet=0, encounter=0, notice=0))


@functools.lru_cache(maxsize=512)
def _is_standing(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return verb == "be" or bool(an_act_of(verb, most=1, put=0, stand=0, start=0, begin=0))


@functools.lru_cache(maxsize=512)
def _of_a_map(noun: str) -> bool:
    from core.language.what_a_word_names import names_a_kind_of

    return any(names_a_kind_of(noun, kind) for kind in ("map", "shape", "point", "way", "geometric_point", "part", "structure"))


@functools.lru_cache(maxsize=512)
def _shape_of(word: str) -> str:
    """ "three or six" for a triangle or a hexagon, "four" for a square, by the noun or by the adjective made from it; "" for no such shape."""
    from core.language.what_a_word_names import first_sense_is_a, names_a_kind_of

    root = f"{word[:-4]}le" if word.endswith("ular") else word.removesuffix("al")
    if not first_sense_is_a(root, "polygon"):
        return ""  # a place may be a square in a town, and is no shape
    if any(names_a_kind_of(root, kind) for kind in ("triangle", "hexagon")):
        return "three or six"
    return "four" if names_a_kind_of(root, "square") or names_a_kind_of(root, "rectangle") else ""


def _is_kind(word: Word, *kinds: str) -> bool:
    from core.language.what_a_word_names import names_a_kind_of

    return word.pos in ("NOUN", "PROPN") and any(names_a_kind_of(word.root, kind) for kind in kinds)


def _way_at(words: Sequence[Word], at: int) -> tuple[tuple[str, Way], int] | None:
    """The way said from ``at`` on, and how many words say it: ("plane", (across, up)) or ("ring", (points on, 0))."""
    low = [one.low for one in words[at:at + 3]]
    bare = [re.sub(r"wards?$", "", one) for one in low]
    if low[:2] == ["counter", "-"] and low[2:] == ["clockwise"]:
        return ("ring", (-1, 0)), 3
    if low and low[0] in ("clockwise", "counterclockwise", "anticlockwise", "anti-clockwise", "counter-clockwise"):
        return ("ring", (1 if low[0] == "clockwise" else -1, 0)), 1
    if bare and "-" in low[0] and len(both := bare[0].split("-")) == 2 and both[0] in _UPWARD and both[1] in _ACROSS:
        return ("plane", (_ACROSS[both[1]], _UPWARD[both[0]])), 1
    if bare and (joined := re.fullmatch(r"(north|south)(east|west)", bare[0])):
        return ("plane", (_ACROSS[joined[2]], _UPWARD[joined[1]])), 1
    if bare and bare[0] in _UPWARD:
        after = 2 if low[1:2] == ["-"] else 1
        if len(bare) > after and bare[after] in _ACROSS:
            return ("plane", (_ACROSS[bare[after]], _UPWARD[bare[0]])), after + 1
        return ("plane", (0, _UPWARD[bare[0]])), 1
    if bare and bare[0] in _ACROSS:
        return ("plane", (_ACROSS[bare[0]], 0)), 1
    return None


def _number(word: Word) -> int | None:
    from core.voice.duplex.spoken_form import two_digit_cardinal

    if word.low.isdigit():
        return int(word.low)
    said = {"once": 1, "twice": 2}.get(word.low) or (two_digit_cardinal(word.text) if word.pos == "NUM" else None)
    return None if said is None else int(said)


# ── one sentence ──────────────────────────────────────────────────────


def _what_is_named(words: Sequence[Word], text: str) -> str:
    """The thing ``words`` name, as it is written, without its article."""
    kept = list(words)
    while kept and (kept[-1].low in _LINKS or kept[-1].pos == "PUNCT" and kept[-1].low != ")"):
        kept.pop()
    if kept and kept[0].low in ARTICLES | {"some"}:
        kept = kept[1:]
    if not kept or any(one.low in _LINKS and one.low != "and" or one.low in DENIES or one.pos == "PRON" for one in kept):
        raise _NotReadError(text)
    return text[kept[0].start:kept[-1].stop]


def _does(words: Sequence[Word], at: int) -> str:
    """What the word at ``at`` says somebody does: goes, sees or is somewhere; "" where it is no such verb or only helps another."""
    one = words[at]
    if one.pos not in ("VERB", "AUX") or _way_at(words, at) is not None:
        return ""
    if one.pos == "AUX" and any(later.pos == "VERB" for later in words[at + 1:at + 3]):
        return ""
    if one.root == "be" and any(before.low == "there" for before in words[max(0, at - 2):at]):
        return "sees"
    if one.tag == "VBN" and any(before.root == "be" for before in words[max(0, at - 2):at]):
        return "is"  # "you are positioned", "that is located"
    return "goes" if _is_going(one.root) else "sees" if _is_seeing(one.root) else "is" if _is_standing(one.root) else ""


def _parts(words: Sequence[Word]) -> Iterator[list[Word]]:
    """A sentence taken apart before each verb of going, seeing or being somewhere, with the words that lead to it."""
    starts: list[int] = []
    for head in (at for at in range(len(words)) if _does(words, at)):
        start = head
        while start and (words[start - 1].pos in ("PRON", "AUX", "ADV", "SCONJ", "CCONJ") or words[start - 1].low in _LINKS | DENIES) and _way_at(words, start - 1) is None:
            start -= 1
        # "A moving van" is a thing that is seen: a verb that opens nothing belongs to what it stands in.
        if not starts or head > start:
            starts.append(max(start, starts[-1] + 1 if starts else 0))
    if not starts:
        yield list(words)
        return
    if starts[0]:
        yield list(words[:starts[0]])
    for start, stop in zip(starts, [*starts[1:], len(words)], strict=True):
        yield list(words[start:stop])


def _go(told: _Told, words: Sequence[Word]) -> None:
    """The ways ``words`` say, each with its number of steps; one step where they are a list."""
    said: list[tuple[tuple[str, Way], int | None]] = []
    count, at = None, 0
    while at < len(words):
        if (way := _way_at(words, at)) is not None:
            said.append((way[0], None))
            at += way[1]
            continue
        if (number := _number(words[at])) is not None:
            if count is not None:
                raise _NotReadError(words[at].text)
            count = number
        elif words[at].low not in _SAYS_NOTHING and words[at].root not in _SAYS_NOTHING and not _of_a_map(words[at].root) and words[at].low != ":":
            raise _NotReadError(words[at].text)
        at += 1
    if not said or count is not None and len(said) > 1:
        raise _NotReadError("no one way")
    for (on, way), _ in said:
        if (on == "ring") != (told.map.round is not None):
            if on != "ring" or told.map.met and told.map.sheets > 1 or told.points is None:
                raise _NotReadError(on)
            told.map.round = told.points
        if on == "plane":
            told.ways.add("straight" if 0 in way else "slanting")
            way = way if all(way) or told.slanted is False else (way[0] * 2, way[1] * 2)
        told.map.go(way, 1 if count is None else count)


def _place_named(told: _Told, words: Sequence[Word], text: str) -> bool:
    """Go to the place ``words`` name by a letter it was given or by the thing that is there."""
    letters = [one.text for one in words if len(one.text) == 1 and one.text.isupper() and one.text not in ("A", "I")]
    if len(letters) == 1:
        if letters[0] in told.map.named:
            told.map.here = told.map.named[letters[0]]
        else:
            told.map.put_down(letters[0])
        return True
    said = " ".join(text.split()).casefold()
    known = [thing for thing in told.things if re.search(rf"\b{re.escape(thing)}\b", said)]
    known = [one for one in known if not any(one != other and one in other for other in known)]
    if len(known) == 1 and (place := told.map.place_of(known[0])) is not None:
        told.map.here = place
        return True
    return False


def _sees(told: _Told, words: Sequence[Word], text: str) -> None:
    thing = _what_is_named(words, text)
    told.things.setdefault(thing.casefold(), thing)
    told.map.meets(thing.casefold())


def _in_a_row(told: _Told, words: Sequence[Word], text: str) -> bool:
    """ "Moving clockwise from the bell, the things on the path are a kite, a cup, and a spoon": each is one point further on."""
    head = next((at for at, one in enumerate(words) if one.root == "be" and at and words[at - 1].pos in ("NOUN", "PROPN")), None)
    ways = [way[0] for at in range(head or 0) if (way := _way_at(words, at)) is not None and not (at and words[at - 1].low == "-")]
    if head is None or len(ways) != 1 or not _place_named(told, words[:head], text[words[0].start:words[head].start]):
        return False
    row: list[list[Word]] = [[]]
    for one in words[head + 1:]:
        if one.low in (",", "and"):
            if row[-1]:
                row.append([])
        else:
            row[-1].append(one)
    if len(row) < 2:
        return False
    for named in (one for one in row if one):
        _go(told, [one for one in words[:head] if _way_at([one], 0) or one.low in ("counter", "-")])
        _sees(told, named, text)
    return True


def _follow(told: _Told, words: Sequence[Word], text: str) -> None:
    """Do what a sentence of the way says."""
    if _in_a_row(told, words, text):
        return
    begun = told.begun
    if (colon := next((at for at, one in enumerate(words) if one.low == ":"), None)) is not None:
        # "... and do the following moves: up, left, up" is one step each way that is listed.
        lead = max((at for at in range(colon) if words[at].low in ("and", "then", ",", ";")), default=-1) + 1
        if not lead or not _is_kind(words[colon - 1], "movement", "motion", "step", "direction"):
            raise _NotReadError(text)
        _follow(told, words[:lead], text)
        _go(told, words[colon + 1:])
        return
    for part in _parts(words):
        head = next((at for at in range(len(part)) if _does(part, at)), None)
        if head is None:
            if any(one.low not in _SAYS_NOTHING and one.pos not in ("PUNCT", "ADP") and not _is_kind(one, "beginning") for one in part):
                raise _NotReadError(text)
            continue
        does, before, after = _does(part, head), part[:head], part[head + 1:]
        if any(one.low not in _SAYS_NOTHING and one.pos not in ("AUX", "PRON", "PUNCT", "ADP") and one.low not in DENIES and not _is_kind(one, "beginning") for one in before):
            raise _NotReadError(text)
        if any(one.low in DENIES for one in part):
            if does != "goes":
                raise _NotReadError(text)
        elif does == "sees":
            _sees(told, after, text)
        elif any(_way_at(after, at) for at in range(len(after))) and does == "goes":
            _go(told, after)
        elif begun or does == "goes" and any(len(one.text) == 1 and one.text.isupper() for one in after):
            if not _place_named(told, after, text[after[0].start:after[-1].stop] if after else ""):
                raise _NotReadError(text)
        elif does != "is":
            raise _NotReadError(text)
        told.begun = True


# ── the whole of it ────────────────────────────────────────────────────


def _of_the_map(told: _Told, words: Sequence[Word]) -> bool:
    """Take what a sentence before the way tells of the map itself; False where it speaks of no map."""
    shapes = {shape for one in words if one.pos in ("NOUN", "ADJ", "PROPN", "VERB") and (shape := _shape_of(one.root))}
    if not shapes and not any(one.pos in ("NOUN", "PROPN") and _of_a_map(one.root) for one in words):
        return False
    if len(shapes & {"three or six", "four"}) == 1:
        told.slanted = "four" not in shapes
    counted = [number for at, one in enumerate(words) if (number := _number(one)) is not None and any(_of_a_map(later.root) or later.pos == "ADJ" for later in words[at + 1:at + 3])]
    if len(set(counted)) == 1 and told.points is None:
        told.points = counted[0]
    return True


def _is_asked(words: Sequence[Word]) -> bool:
    """Whether a question asks what is where one now is: "What will you find?"."""
    left = [one for one in words if one.pos not in ("AUX", "PUNCT") and one.low not in _SAYS_NOTHING]
    return len(left) == 2 and left[0].low == "what" and (_is_seeing(left[1].root)) or [one.low for one in left] in (["what"], ["what", "there"], ["what", "here"])


def _else_say(text: str) -> str | None:
    """What a text wants said where the thing is not known."""
    said = re.findall(r"\bif\b[^.?!\"]*\bnot\b[^.?!\"]*\"([^\"]+)\"", text, re.IGNORECASE)
    return said[0].rstrip(".") if len(said) == 1 else None


@functools.lru_cache(maxsize=2048)
def _read(sentence: str) -> tuple[Word, ...]:
    from core.language.english_grammar import parse

    document = parse(sentence)
    if document is None:
        raise _NotReadError(sentence)
    return words_of(list(document))


def asked_what_is_there(text: str) -> Found | None:
    """What is found where the way a text tells ends, where that is what it asks."""
    from core.language.how_a_reply_is_to_be_written import only_says_how_to_write_it
    from core.runtime.structured_input import literal_sentence_segments

    if "?" not in text or not re.search(r"\b(?:step|move|ring|vertex|corner|map|grid|path)", text, re.IGNORECASE):
        return None
    told, asked, at = _Told(), [], 0
    try:
        for sentence in literal_sentence_segments(text):
            at = text.index(sentence, at)
            span, at, sentence = (at, at + len(sentence)), at + len(sentence), " ".join(sentence.split())
            words = _read(sentence)
            if not words:
                continue
            if sentence.endswith("?"):
                if not _is_asked(words):
                    return None
                asked.append(span)
            elif asked:
                if not only_says_how_to_write_it(sentence):
                    return None
            elif told.begun:
                _follow(told, words, sentence)
            elif not any(one.low in EVERY or one.root == "will" for one in words) and {"is", "sees"} <= {_does(words, place) for place in range(len(words))}:
                _of_the_map(told, words)
                _follow(told, words, sentence)
            elif not _of_the_map(told, words):
                return None
        if len(asked) != 1 or len(told.map.met) < 2 or len(told.ways) == 2 and told.slanted is None:
            return None
    except (_NotReadError, DoesNotFitError):
        return None
    found = told.map.found()
    said = told.things[found] if found is not None else _else_say(text)
    how = "Every step was followed, and that point was passed before." if found is not None else "Every step was followed, and nothing was told of that point."
    return Found(((asked[0], said),), how) if said else None
