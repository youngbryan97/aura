"""Who can be where and when, how far it is from one place to another, and what plan or way comes of it.

A sentence about places and times is read by what kinds of things are in it and how its grammar ties them to each other. A person, a place
and a stretch of the day in one sentence say when that person can be found there, whether it is said with "will be at", "waits in" or "can
be found at". Two places and a length of time say how far apart they are, however the going is called. So no verb is looked for. What is
looked for in the words is what turns a statement round or makes it hang on something: a denial, a condition, a doubt. A sentence with one of
those, or with a mixture of things that is not known here, leaves the whole of it to somebody else.

Which name is a place and which a person is settled over the whole text: a name that something is "at", "in" or "to" is a place wherever it
stands. A line that ends in a colon says what the lines under it are, and lends them the unit it names.

What is asked is one of these, by what was told: the most visits that can be made, an order of stays that fits, or the shortest way.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any

from core.cognition.a_plan_taken_apart import (
    _MINUTES,
    _is_least,
    _is_led_by,
    _is_of_going,
    _is_turned,
    _Line,
    _lines,
    _NotFollowedError,
    _taken_apart,
    _Thing,
)

__all__ = ["Planned", "asked_of_places_and_times"]


#: Prepositions that put something at a place or lead there, and what may be written small inside a name.
_AT = frozenset({"at", "in", "to", "from", "near", "inside", "through", "via", "into", "towards", "toward", "outside"})
_NAME = re.compile(r"\b(?:[A-Z][a-z]?\.|[A-Z][\w’'-]*)(?: (?:(?:de|of|the|la|del|da|di|du|le|el|van|von|den) )*(?:[A-Z][a-z]?\.|[A-Z][\w’'-]*))*")
_AS_CAN_BE = re.compile(r"\bas\s+(?:many|much)\b.*\b(?:possible|can|could|able)\b", re.IGNORECASE)


@dataclass
class Planned:
    """What the question comes to, by where it stands, and the working."""

    answers: list[tuple[tuple[int, int], str]]
    how: str


def _plain(name: str) -> str:
    """A name without its article and without the mark of owning."""
    return re.sub(r"[’']s$", "", re.sub(r"^The\s+", "", name)).strip(" .")


def _names_of(text: str) -> dict[str, str]:
    """Each name in ``text`` and the one word that stands for it while a sentence is parsed. Every sentence begins with a word written
    large, so one that is written so nowhere else is a name only where her grammar takes it for the name of whoever the sentence is about."""
    from core.language.english_grammar import parse

    inside: set[str] = set()
    leading: dict[str, str] = {}
    for one in _NAME.finditer(text):
        words = one[0].rstrip(".")
        if re.fullmatch(r"[A-Z]{2,}|[AP]\.?M", words) or re.split(r"['’]", words)[0] in ("I", "You", "We", "They", "He", "She", "It"):
            continue
        if one.start() and re.search(r"(?:[.?!:]\s+|\n\s*|[\"“])$", text[:one.start()]) is None:
            inside.add(_plain(words))
        else:
            leading.setdefault(_plain(words), re.split(r"(?<=[.?!:])\s|\n", text[one.start():], maxsplit=1)[0])
    names = {one for one in inside if one}
    for one, sentence in leading.items():
        if not one or one in names or one.partition(" ")[2] in names:
            continue
        read = parse(sentence)
        first = next((word for word in read or () if word.text in one.split()), None)
        if first is not None and first.pos_ == "PROPN" and (" " in one or first.dep_ in ("nsubj", "nsubjpass", "poss")):
            names.add(one)
    return {one: re.sub(r"[^A-Za-z]", "", one.title()) or one for one in names}


@dataclass
class _Told:
    """What has been read of a text, by names' stand-ins."""

    places: set[str]
    link: dict[tuple[str, str], int | None] = field(default_factory=dict)
    both_ways: set[frozenset[str]] = field(default_factory=set)
    found_at: dict[str, tuple[str, int, int]] = field(default_factory=dict)
    least: dict[str, int] = field(default_factory=dict)
    begins: tuple[str, int] | None = None
    stay: dict[str, int] = field(default_factory=dict)
    pinned: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    whole: int = 0
    many: int = 0
    asks: tuple[int, int] | None = None
    as_many: bool = False
    between: tuple[str, str] | None = None

    last: str | None = None

    def says(self, book: dict[Any, Any], key: Any, what: Any) -> None:
        if book.setdefault(key, what) != what:
            raise _NotFollowedError("two things said of one")

    def tie(self, one: str, other: str, far: int | None, *, one_way: bool) -> None:
        self.places.update((one, other))
        self.says(self.link, (one, other), far)
        if not one_way:
            self.says(self.link, (other, one), far)
            self.both_ways.add(frozenset((one, other)))

    def whole_is(self, days: int, many: int) -> None:
        if self.whole not in (0, days) or self.many and many and self.many != many:
            raise _NotFollowedError("two lengths for the whole")
        self.whole, self.many = days, self.many or many

    def may_go_back(self) -> dict[tuple[str, str], int | None]:
        """The ways back that are not spoken of, where nothing says whether any way can be gone back."""
        back = {(other, one): far for (one, other), far in self.link.items() if (other, one) not in self.link}
        return back if back and len(back) == len(self.link) else {}


def _pairs(line: _Line) -> list[tuple[str, str, bool]] | None:
    """The pairs of places a line of a list ties to each other, and whether each is said one way only. None where its names do not come
    in pairs."""
    said = "".join(one.text_with_ws for one in line.read or ()).replace("so long", "")
    said = re.sub(r"\s*[:=]?\s*\d*(?:\.\d+)?\s*[.:]?\s*$", "", said).strip()
    found, names = [], line.of("name")
    for part in re.split(r"\s*[,;]\s*(?:and\s+(?=(?:from|between)\b))?|\s+and\s+(?=(?:from|between)\b)", said):
        pair = re.fullmatch(r"(from\s+)?(?:between\s+)?(\w+)\s*(to|and|-|–|—|->|→)\s*(\w+)", part.strip(" .:"), re.IGNORECASE)
        if pair is None or pair[2] not in names or pair[4] not in names:
            return None
        found.append((pair[2], pair[4], bool(pair[1]) or pair[3] in ("to", "->", "→")))
    return found


def _take_in_a_list_line(told: _Told, line: _Line, heading: _Line) -> bool:
    """A line of a list that says of places how far apart they are, or only that one can go from one to the other."""
    pairs, long, bare = _pairs(line), line.of("minutes"), line.of("number")
    if pairs is None or len(long) + len(bare) > 1 or (long or bare) and len(pairs) > 1 or not _is_of_going(heading) and not long:
        return False
    far = long[0] if long else None
    if bare:
        unit = next((one.lemma_.lower() for one in heading.read or () if one.lemma_.lower() in _MINUTES), None)
        if unit is None:
            return False
        far = bare[0] * _MINUTES[unit]
    for one, other, one_way in pairs:
        told.tie(one, other, far, one_way=one_way)
    return True


#: What a sentence can say by the kinds of things it names together, and what each such group says.
_SAYS = {
    ("hours", "where", "who"): "is there", ("hours", "where"): "is there", ("minutes", "where", "where"): "is so far", ("minutes", "who"): "is to last",
    ("time", "where"): "begins", ("length in days", "where"): "is stayed at", ("days", "where"): "is pinned", ("length in days",): "is the whole",
    ("length in days", "number"): "is the whole", ("minutes",): "is to last", ("where", "where"): "is linked",
}
_BREAKS = re.compile(r"[,;:]|\b(?:and|but|while|then)\b", re.IGNORECASE)


def _groups(told: _Told, line: _Line) -> list[tuple[str, list[_Thing]]]:
    """The things of a sentence in the groups that each say something, cut where the sentence joins one saying to the next. A cut that could
    be made in two ways is not made at all."""
    things = [_Thing("where" if one.kind == "name" and one.what in told.places else "who" if one.kind == "name" else one.kind, one.what, one.at, one.led_by) for one in line.things]

    def ways(at: int) -> list[list[tuple[str, list[_Thing]]]]:
        if at == len(things):
            return [[]]
        found = []
        for stop in range(at + 1, min(at + 4, len(things)) + 1):
            group = things[at:stop]
            says = _SAYS.get(tuple(sorted(one.kind for one in group)))
            if says is None or stop < len(things) and not _BREAKS.search(line.said[things[stop - 1].at[1]:things[stop].at[0]]):
                continue
            found += [[(says, group), *rest] for rest in ways(stop)]
        return found

    if len(things) > 60:
        raise _NotFollowedError("more in one sentence than is read")
    cuts = ways(0)
    fewest = [one for one in cuts if len(one) == min(map(len, cuts))] if cuts else []
    if len(fewest) != 1:
        raise _NotFollowedError("a mixture of things that is not known here")
    return fewest[0]


def _take_in(told: _Told, line: _Line, heading: _Line | None) -> None:
    """What one sentence says, by the kinds of things that are in it."""
    if not line.things:
        if _is_turned(line):
            raise _NotFollowedError("a denial of something that is not read")
        return
    if _is_turned(line):
        raise _NotFollowedError("not said outright")
    if heading is not None and _take_in_a_list_line(told, line, heading):
        return
    if len(line.things) == 1 and line.things[0].kind == "name":
        # A name nothing else is said of only says where all of it is.
        told.places.add(line.things[0].what)
        return
    them = any(one.pos_ == "PRON" and one.lower_ in ("him", "her", "them", "he", "she", "they") for one in line.read or ())
    for says, group in _groups(told, line):
        by = {one.kind: one for one in group}
        if says == "is linked":
            if not _is_of_going(line):
                raise _NotFollowedError("two places and nothing that ties them")
            told.tie(group[0].what, group[1].what, None, one_way=group[1].led_by == "to")
        elif says == "is so far":
            _is_least(line, by["minutes"])
            one, other = (each for each in group if each.kind == "where")
            if one.led_by == "to" and other.led_by == "from":
                one, other = other, one
                told.tie(one.what, other.what, by["minutes"].what, one_way=True)
            else:
                told.tie(one.what, other.what, by["minutes"].what, one_way=other.led_by == "to")
        elif says == "is there":
            who = by["who"].what if "who" in by else told.last
            if who is None:
                raise _NotFollowedError("a time and a place, and nobody")
            told.says(told.found_at, who, (by["where"].what, *by["hours"].what))
            told.last = who
        elif says == "is to last":
            _is_least(line, by["minutes"])
            who = by["who"].what if "who" in by else told.last if them else None
            if who is None:
                raise _NotFollowedError("a length of time, and not whose")
            told.says(told.least, who, by["minutes"].what)
            told.last = who
        elif says == "begins":
            if told.begins is not None:
                raise _NotFollowedError("two times to begin at")
            told.begins = by["where"].what, by["time"].what
        elif says == "is stayed at":
            _is_least(line, by["length in days"])
            told.says(told.stay, by["where"].what, by["length in days"].what)
        elif says == "is pinned":
            told.pinned.setdefault(by["where"].what, []).append(by["days"].what)
        else:
            told.whole_is(by["length in days"].what, by["number"].what if "number" in by else 0)


def _which_are_places(lines: list[_Line], headings: list[_Line | None]) -> set[str]:
    places: set[str] = set()
    joined: set[str] = set()
    acts: set[str] = set()
    for line, heading in zip(lines, headings, strict=True):
        if heading is not None and _pairs(line) is not None:
            places.update(line.of("name"))
        for word in line.read or ():
            if word.text in line.of("name") and _is_led_by(word) in _AT:
                (places if word.dep_ == "pobj" else joined).add(word.text)
            elif word.text in line.of("name") and word.dep_ in ("nsubj", "nsubjpass", "dobj", "pobj"):
                acts.add(word.text)
        # What goes between two names goes between two places.
        between = [one.what for one in line.things if one.kind == "name" and one.led_by == "between"]
        if len(between) > 1 and len(between) % 2 == 0:
            places.update(between)
        # "Hatch and Fenby are 10 minutes apart", "Fenby is 10 minutes past Hatch": how far one is from the other is said of places.
        named, root = [one for one in line.things if one.kind == "name"], next((one for one in line.read or () if one.dep_ == "ROOT"), None)
        if len(named) == 2 and root is not None and root.lemma_ == "be" and any(one.kind == "minutes" for one in line.things) and (
                any(one.lower_ == "apart" for one in line.read or ()) or any(one.led_by in ("from", "past", "beyond") for one in named)):
            places.update(one.what for one in named)
    # "He waits in Hythe and Leon waits in Deal": a name that is only joined to a place may be the next one spoken of.
    return places | joined - acts


def _asks(line: _Line, sentence: str) -> bool:
    """Whether a sentence asks, or tells her to do something."""
    root = next((one for one in line.read or () if one.dep_ == "ROOT"), None)
    return sentence.rstrip().endswith("?") or root is not None and root.tag_ == "VB" and not any(one.dep_ in ("nsubj", "aux") for one in root.children)


def _what_is_asked(told: _Told, line: _Line, sentence: str) -> bool:
    """Take in what a sentence asks for, where it does."""
    kinds = {one.kind for one in line.things}
    if _AS_CAN_BE.search(sentence) and not _is_turned(line):
        told.as_many = True
        told.asks = told.asks or line.span
        # "I am in Marlow at 9:00 and want to meet as many friends as I can" says where it begins too.
        return not kinds - {"name"} and len(line.things) < 2
    if not _asks(line, sentence):
        return False
    names = [one for one in line.things if one.kind == "name"]
    if len(names) == 2 and kinds == {"name"} and sentence.rstrip().endswith("?"):
        one, other = names
        turned = one.led_by == "to" and other.led_by != "to" or other.led_by == "from" and one.led_by != "from"
        told.between = (other.what, one.what) if turned else (one.what, other.what)
        told.places.update(told.between)
        told.asks = line.span
        return True
    if not names and kinds <= {"length in days", "number"}:
        if kinds:
            _take_in(told, line, None)
        told.asks = told.asks if told.as_many else line.span
        return True
    return False


def _clock(minute: int) -> str:
    hour, past = divmod(minute, 60)
    return f"{hour % 12 or 12}:{past:02d}{'AM' if hour % 24 < 12 else 'PM'}"


def _a_round(told: _Told, shown: dict[str, str]) -> str:
    from core.reasoning.a_round_of_visits import Visit, the_most_visits

    assert told.begins is not None
    start, at = told.begins
    if told.found_at.keys() != told.least.keys():
        raise _NotFollowedError("somebody of whom only half is said")
    visits = [Visit(who, *told.found_at[who], told.least[who]) for who in told.found_at]
    link = {key: far for key, far in told.link.items() if far is not None}
    made = the_most_visits(start, at, visits, link)
    back = {key: far for key, far in told.may_go_back().items() if far is not None}
    if back and len(the_most_visits(start, at, visits, link | back)) != len(made):
        raise _NotFollowedError("whether a way can be gone back is not said, and it matters")
    said = [f"You start at {shown[start]} at {_clock(at)}."]
    place = start
    for one in made:
        if one.visit.place != place:
            said.append(f"You travel to {shown[one.visit.place]} in {one.way} minutes and arrive at {_clock(one.there)}.")
        if one.begins > one.there:
            said.append(f"You wait until {_clock(one.begins)}.")
        said.append(f"You meet {shown[one.visit.name]} for {one.ends - one.begins} minutes from {_clock(one.begins)} to {_clock(one.ends)}.")
        place = one.visit.place
    missed = [shown[one.name] for one in visits if one.name not in {each.visit.name for each in made}]
    if missed:
        said.append(f"There is no way to meet more than {len(made)} of the {len(visits)}. Left out: {', '.join(missed)}.")
    return " ".join(said)


def _the_stays(told: _Told, shown: dict[str, str]) -> str:
    from core.reasoning.a_round_of_visits import an_order_of_stays

    if told.many and told.many != len(told.stay) or told.pinned.keys() - told.stay.keys():
        raise _NotFollowedError("a place of which only half is said")
    came = an_order_of_stays(told.stay, told.whole, told.pinned, set(told.link))
    if came is None and told.may_go_back():
        raise _NotFollowedError("whether a way can be gone back is not said, and it matters")
    if came is None:
        return "No order of the places fits everything that was said."
    said = []
    for at, one in enumerate(came):
        if at:
            said.append(f"Day {one.first}: Go from {shown[came[at - 1].place]} to {shown[one.place]}.")
        long = one.last - one.first + 1
        said.append(f"Day {one.first}-{one.last}: {'Arrive in' if not at else 'Visit'} {shown[one.place]}{' and visit it' if not at else ''} for {long} day{'s' * (long > 1)}.")
    return "\n".join(said)


def _the_way(told: _Told, shown: dict[str, str]) -> str:
    from core.reasoning.arrival_paths import Connection, earliest_arrival, verifies_arrival

    assert told.between is not None
    start, goal = told.between
    if any(far is None for far in told.link.values()):
        raise _NotFollowedError("a way whose length is not said")

    def shortest(link: dict[tuple[str, str], int]) -> tuple[int, tuple[str, ...]] | None:
        ways = tuple(Connection(one, other, far, None) for (one, other), far in link.items())
        route = earliest_arrival(ways, start, goal, 0)
        if not verifies_arrival(ways, start, goal, 0, route):
            raise AssertionError("the way found does not hold when it is gone through again")
        end = dict(route.labels).get(goal)
        return None if end is None else (end, (start, *(ways[leg].destination for leg in route.legs)))

    link = {key: far for key, far in told.link.items() if far is not None}
    there = shortest(link)
    back = {key: far for key, far in told.may_go_back().items() if far is not None}
    if there is None or shortest(back | link) != there:
        raise _NotFollowedError("whether a way can be gone back is not said, and it matters")
    far, path = there
    return f"{' → '.join(shown[one] for one in path)} takes {far} minute{'s' * (far != 1)}."


def _written_large(text: str) -> str | None:
    """``text`` with "the library" written as "The Library", where at least three places go by such words and none of the text moves; None otherwise."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import first_sense_is_a, names_a_kind_of

    read = parse(text)
    if read is None:
        return None
    found = []
    for one in read:
        if one.tag_ != "NN" or not one.i or read[one.i - 1].lower_ != "the" and read[one.i - 1].tag_ != "PRP$":
            continue
        noun = one.lemma_.lower()
        if first_sense_is_a(noun, "geological_formation", "body_of_water") or any(names_a_kind_of(noun, kind) for kind in ("structure", "location", "area", "facility", "institution")):
            found.append(one)
    if len({one.lower_ for one in found}) < 3:
        return None
    for one in found:
        the = read[one.i - 1]
        text = text[:the.idx] + the.text.title() + text[the.idx + len(the.text):one.idx] + one.text.title() + text[one.idx + len(one.text):]
    return text


@functools.lru_cache(maxsize=8)
def asked_of_places_and_times(text: str) -> Planned | None:
    """What ``text`` asks of who is where and when, or None where it asks something else or something in it was not read."""
    if (found := _asked_of(text)) is not None or not re.search(r"\bminute|\bhour", text) or len(text) > 2_000 or (large := _written_large(text)) is None:
        return found
    if (found := _asked_of(large)) is None:
        return None
    small = {word for one in re.findall(r"\b(?:The|My|Our|Your|His|Her|Their) [A-Z][a-z]+", large) if one.lower() in text.lower() and one not in text for word in one.split()}
    said = [(span, re.sub(r"\b[A-Z][a-z]+\b", lambda one: one[0].lower() if one[0] in small else one[0], answer)) for span, answer in found.answers]
    return Planned([(span, answer[:1].upper() + answer[1:]) for span, answer in said], found.how)


def _asked_of(text: str) -> Planned | None:
    if len(text) > 30_000 or not re.search(r"\d|\bhour|\bminute", text) or len(set(_NAME.findall(text))) < 3:
        return None
    try:
        names = _names_of(text)
        spans = list(_lines(text))
        lines = [_taken_apart(span, text[slice(*span)], names) for span in spans]
        headings: list[_Line | None] = []
        heading = None
        for line in lines:
            if line.heads:
                heading = line
                headings.append(None)
                continue
            if heading is not None and _pairs(line) is None:
                heading = None
            headings.append(heading)
        told = _Told(_which_are_places(lines, headings))
        for line, under in zip(lines, headings, strict=True):
            if line.heads:
                if _is_turned(line):
                    raise _NotFollowedError("a heading that is denied")
                continue
            if under is None and _what_is_asked(told, line, text[slice(*line.span)]):
                continue
            _take_in(told, line, under)
        shown = {stands: name for name, stands in names.items()}
        if told.asks is None:
            return None
        if told.as_many and told.begins and told.found_at and not told.stay:
            answer, how = _a_round(told, shown), "Every set of visits that can be made was gone through, and no plan has more of them."
        elif told.stay and told.whole and told.link and not told.found_at and not told.between:
            answer, how = _the_stays(told, shown), "The stays were put in an order the links allow, and every day that was named was checked."
        elif told.between and told.link and not (told.found_at or told.stay or told.begins):
            answer, how = _the_way(told, shown), "Every way that could be shorter was gone through."
        else:
            return None
    except (_NotFollowedError, TimeoutError, KeyError, ValueError):
        return None
    return Planned([(told.asks, answer)], how)
