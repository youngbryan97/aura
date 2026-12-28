"""How many of a kind somebody has, added up from what a text says each one has.

"I have 3 violins and 12 pears (picked them today). My aunt has 4 cats. How many fruits and instruments do I have?" gives what each
one has, how many of it, and which kinds are asked about. Whether a pear is a fruit is WordNet's to say
(core/language/which_kind_it_is.py), and what a balafon is, which WordNet does not have, her encyclopedia's
(core/knowledge/what_sort_of_thing.py).

Every sentence has to be read to its last word, or the question is left to somebody else. What stands in brackets may only add to a
count: one that goes through how it came about has to end on the count given, and one that says something was sold, lost or given away
is not passed over. A thing that cannot be placed is named beside the count and is not in it. Told what the word means ("a starchy
fruit"), by whoever knows, the count is finished here in the same way.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from core.cognition.which_of_the_kinds_it_is import _as_told, _by_its_company, _placed, one_of
from core.language.which_kind_it_is import NEITHER, CannotTellError

__all__ = ["Asked", "Counted", "Tallied", "come_to", "one_of", "what_each_has", "worked_out"]


#: What may stand beside a count or a having without changing it.
_BESIDE = frozenset({"also", "now", "currently", "got", "exactly", "and", "too", "still"})
#: A word that ties what is counted to something else: "3 boxes of apples", "2 cats that are hers".
_TIES = frozenset({"of", "that", "which", "who", "whose", "in", "on", "from", "for", "with", "without", "but", "to", "than", "or", "not", "per"})
#: The words a question of this sort is put in, beside the kinds and whoever has them.
_ASKING = frozenset({"what", "is", "are", "the", "total", "number", "absolute", "combined", "overall", "count", "tell", "me", "find", "a"})
#: What a place is told with.
_WHERE = frozenset({"in", "on", "at", "inside", "under", "near", "by"})
#: A word for one of what comes in no ones: "pieces of furniture".
_ONE_OF = frozenset({"piece", "pieces", "item", "items", "kind", "kinds", "type", "types", "article", "articles"})
_AT_THE_END = frozenset({"in", "total", "all", "altogether", "together", "combined", "now", "right", "currently"})


@dataclass(frozen=True, slots=True)
class Asked:
    """One question: where it stands, whose things it asks about ("" for everybody's), the kinds, and whether they are taken together
    or one from the other."""

    span: tuple[int, int]
    who: str
    kinds: tuple[tuple[str, ...], ...]
    how: str
    #: The word for one of what comes in no ones, where it was asked with one: "pieces" of fruit.
    ones: str = ""

    def answered(self, came: Counted) -> str:
        """The answer in words, or, where something could not be placed, what has been counted and what has not."""
        counts = came.counts
        each = [f"{count} {'/'.join(map(one_of, kind) if count == 1 else kind)}" for count, kind in zip(counts, self.kinds, strict=True)]
        if self.ones and len(each) == 1:
            each = [f"{counts[0]} {one_of(self.ones) if counts[0] == 1 else self.ones} of {'/'.join(self.kinds[0])}"]
        said = each[0] if len(each) == 1 else f"{', '.join(each[:-1])} and {each[-1]}"
        said = f"{_told_back(self.who)} {said}" if self.who else f"There are {said}"
        if came.left:
            left = ", ".join(f"{count} {what}" for count, what in came.left)
            return f"{said}, counting everything but these, which are still to be placed: {left}."
        said += "".join(f", taking {_a(word)} to be {_a(meant)}" for word, meant in dict(came.trusted).items())
        if self.how == "apart":
            return f"{said}. The difference is {abs(counts[0] - counts[1])}."
        return f"{said}." if len(each) == 1 else f"{said}. That is {sum(counts)} together."

    def in_short(self, came: Counted) -> str:
        """The one number asked for, or "" where something is still to be placed."""
        return "" if came.left else str(abs(came.counts[0] - came.counts[1]) if self.how == "apart" else sum(came.counts))


def _a(thing: str) -> str:
    return f"{'an' if thing[:1].lower() in 'aeiou' else 'a'} {thing}"


def _told_back(who: str) -> str:
    """Whoever it is, as said to the one who asked: "I" is "You have", "my aunt" is "Your aunt has"."""
    if who == "there":
        return "There are"
    if who in ("i", "we", "you"):
        return {"i": "You have", "we": "You have", "you": "I have"}[who]
    first, _, rest = who.partition(" ")
    return f"{ {'my': 'Your', 'our': 'Your', 'your': 'My'}.get(first, first.capitalize()) } {rest}".strip() + " has"


@dataclass(slots=True)
class Tallied:
    held: list[dict[str, Any]] = field(default_factory=list)
    asked: list[Asked] = field(default_factory=list)
    premises: list[str] = field(default_factory=list)

    def problem(self) -> dict[str, Any]:
        return {"held": self.held, "asked": [{"who": one.who, "kinds": [list(kind) for kind in one.kinds], "how": one.how} for one in self.asked]}


@dataclass(slots=True)
class Counted:
    """How many there are of each kind one question names, what could not be placed and is in none of them, and what was placed by the
    meaning somebody gave its word."""

    counts: list[int]
    left: list[tuple[int, str]] = field(default_factory=list)
    trusted: list[tuple[str, str]] = field(default_factory=list)


def come_to(given: Mapping[str, Any], meanings: Mapping[str, str] | None = None) -> list[Counted]:
    """What each question comes to. ``meanings`` says what a thing is, by the word for one of it, where nothing here knew."""
    answers = []
    for asked in given["asked"]:
        kinds = tuple(tuple(kind) for kind in asked["kinds"])
        came = Counted([0] * len(kinds))
        for one in given["held"]:
            if asked["who"] and one["who"] != asked["who"] or not one["count"]:
                continue
            try:
                at = _placed(one["what"], kinds, asked.setdefault("by_its_article", {}))
            except CannotTellError as why:
                if (said := _as_told(one["what"], meanings or {}, kinds) or (_by_its_company(one["what"], kinds, given["held"]) if why.doubtful else None)) is None:
                    came.left.append((one["count"], one["what"]))
                    continue
                at, meant = said
                came.trusted.append((one_of(one["what"]), meant))
            if at != NEITHER:
                came.counts[at] += one["count"]
        answers.append(came)
    return answers


def _past_brackets(text: str) -> tuple[str, list[tuple[int, str]]] | None:
    """``text`` with blanks where its brackets stood, and each outermost bracket's place and words. None where they do not close."""
    plain, asides, opened, depth = list(text), [], 0, 0
    for at, one in enumerate(text):
        if one == "(":
            opened, depth = (at if not depth else opened), depth + 1
        if depth:
            plain[at] = " "
        if one == ")":
            depth -= 1
            if depth < 0:
                return None
            if not depth:
                asides.append((opened, text[opened + 1:at]))
    return None if depth else ("".join(plain), asides)


def _parted_with(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb, most=1, lose=0, sell=0, give=2, discard=0, die=0, eat=0, lend=1))


def _leaves_the_count(aside: str, count: int) -> bool:
    """Whether what is said in brackets after a count leaves it as it was."""
    from core.language.english_grammar import parse

    numbers = re.findall(r"\d+", aside)
    if numbers:
        return int(numbers[-1]) == count
    said = parse(aside)
    if said is None:
        return False
    mine = any(one.lower_ in ("me", "us") for one in said)
    return not any(_parted_with(one.lemma_.lower()) and not (mine and one.lemma_.lower() in ("give", "lend")) for one in said if one.pos_ in ("VERB", "AUX"))


def _having(tokens: Sequence[Any], asked_by: Collection[str] = ()) -> int | None:
    """Where the verb of having stands, after whoever has: "my aunt also has". A verb the question itself asks by does as well: "she bought two
    lemons" where the question is how many she bought."""
    from core.language.what_a_word_names import an_act_of

    at = next((at for at, one in enumerate(tokens[:7]) if at and one.pos_ in ("VERB", "AUX")), None)
    if at is not None and tokens[at].lemma_.lower() in asked_by:
        return at
    if at is None or "Past" in tokens[at].morph.get("Tense"):
        return None
    return at if tokens[at].lemma_.lower() == "keep" or an_act_of(tokens[at].lemma_.lower(), most=0, have=0, own=0, hold=1) else None


def _when_asked(tokens: Sequence[Any]) -> bool | None:
    """Whether a question asks what somebody had or did, True, or what they have, False; None where it asks what there is."""
    low = [one.lower_ for one in tokens]
    return True if "did" in low else False if "do" in low or "does" in low else None


def _asked_by(tokens: Sequence[Any]) -> str | None:
    """The verb a question asks by, after whoever does it: "buy" of "how many lemons did she buy?"."""
    said = [one for one in tokens if one.is_alpha and one.lower_ not in _AT_THE_END]
    does = next((at for at, one in enumerate(said) if one.lower_ in ("do", "does", "did") and at > 2), None)
    if [one.lower_ for one in said[:2]] != ["how", "many"] or does is None or len(said) < does + 3 or said[-1].tag_ not in ("VB", "VBP", "NN"):
        return None
    return said[-1].lemma_.lower()


def _what_is_there(tokens: Sequence[Any], *, past: bool = False) -> Sequence[Any] | None:
    """What a sentence says there is, wherever that is: "on the table there are ...", "there's ... in the room", "in my bag I've got ..."."""
    low = [one.lower_ for one in tokens]
    if tokens and tokens[0].dep_ == "prep" and tokens[0].lower_ in _WHERE:
        # Where it is comes first; what is said of it follows.
        begins = next((at for at, one in enumerate(tokens) if at and (one.lower_ == "there" or one.dep_ in ("nsubj", "expl"))), None)
        if begins is None or any(one.pos_ == "NUM" for one in tokens[:begins]):
            return None
        tokens, low = tokens[begins:], low[begins:]
        if tokens[0].lower_ != "there" and "Past" not in tokens[0].head.morph.get("Tense"):
            return tokens
    if low[:1] != ["there"] or len(tokens) < 3 or tokens[1].lemma_ not in ("be", "'s", "’s") or not past and "Past" in tokens[1].morph.get("Tense"):
        return None
    last = max((at for at, one in enumerate(tokens) if one.dep_ == "prep" and one.lower_ in _WHERE and not any(other.pos_ == "NUM" or other.lower_ in ("and", ",") for other in tokens[at:])), default=len(tokens))
    return tokens[:last]


def _whoever(tokens: Sequence[Any]) -> str | None:
    """Whoever has it, in small letters: "i", "my aunt", "ana". None for one that is nobody in particular."""
    said = [one for one in tokens if one.lower_ not in _BESIDE]
    if len(said) == 1 and said[0].pos_ == "PRON":
        return said[0].lower_ if said[0].tag_ == "PRP" else None
    first, *rest = said or [None]
    if first is None or len(said) > 4:
        return None
    if first.lower_ == "the" or "Yes" in first.morph.get("Poss"):
        named = bool(rest) and all(one.pos_ in ("NOUN", "PROPN", "ADJ") for one in rest)
    else:
        named = all(one.pos_ == "PROPN" for one in said)
    return " ".join(one.lower_ for one in said) if named else None


def _things(tokens: Sequence[Any]) -> list[tuple[int, str, int]] | None:
    """Each count, what it counts, and where that ends: "3 cats, 2 dogs and 5 pears"."""
    from core.cognition.how_much_is_allowed import number_said

    starts = [at for at, one in enumerate(tokens) if (at == 0 or tokens[at - 1].text == "," or tokens[at - 1].lower_ == "and")
              and (one.lower_ in ("a", "an") or number_said(one) is not None)]
    if not starts or starts[0] != 0:
        return None
    found = []
    for start, stop in zip(starts, [*starts[1:], len(tokens)], strict=True):
        count = 1 if tokens[start].lower_ in ("a", "an") else number_said(tokens[start])
        what = list(tokens[start + 1:stop])
        while what and stop < len(tokens) and (what[-1].text == "," or what[-1].lower_ == "and"):
            what.pop()
        if count is None or count != int(count) or not what or what[0].text == ",":
            return None
        ends = what[-1].idx + len(what[-1].text)
        if len(what) > 2 and what[1].lower_ == "of" and _grows_as(what[0].lower_, what[2].lower_):
            what = [*what[2:], what[0]]
        if len(what) > 2 and what[1].lower_ == "of" and what[0].lemma_.lower() in ("pair", "set") and not any(one.lower_ in _TIES for one in what[2:]):
            # Three pairs of shoes are three or six, so what is counted there is only ever what is not asked about.
            found.append((int(count), f"{what[0].lower_} of {' '.join(one.lower_ for one in what[2:])}", ends))
            continue
        if len(what) > 2 and what[1].lower_ == "of" and what[-1].tag_ == "NN" and not any(one.lower_ in _TIES or one.text in ";:" for one in what[2:]):
            found.append((int(count), f"{one_of(what[0].lower_)} of {' '.join(one.lower_ for one in what[2:])}", ends))  # so much of what is not counted: "a loaf of bread"
            continue
        if any(one.lower_ in _TIES or one.text in ";:" for one in what):
            return None
        found.append((int(count), " ".join(one.lower_ for one in what), ends))
    return found


def _grows_as(part: str, plant: str) -> bool:
    """Whether "a head of broccoli" is one broccoli head: the first word is a part of plants and holds nothing, as a box does."""
    from core.language.what_a_word_names import names_a_kind_of, one_of_them

    unit = one_of_them(part) or part
    return names_a_kind_of(unit, "plant_part") and not names_a_kind_of(unit, "container") and names_a_kind_of(one_of_them(plant) or plant, "plant")


def _kinds(said: str) -> tuple[tuple[str, ...], ...] | None:
    """The kinds a question names: "fruits and animals/insects" is two, the second by either of its names."""
    kinds = tuple(tuple(name.strip() for name in re.split(r"/|\bor\b", kind)) for kind in re.split(r",\s*(?:and\s+)?|\s+and\s+", said.strip()))
    return kinds if kinds and all(name and len(name.split()) <= 3 and not set(name.split()) & (_TIES | _ASKING) for kind in kinds for name in kind) else None


def _question(tokens: Sequence[Any], span: tuple[int, int]) -> Asked | None:
    low = [one.lower_ for one in tokens if one.text not in "?."]
    if low[:2] == ["how", "many"]:
        verb = next((at for at, one in enumerate(low) if one in ("do", "does", "did", "are", "is", "were", "was") and at > 2), None)
        if verb is None:
            return None
        if low[2:4] in (["of", "them"], ["of", "these"], ["of", "those"]) and verb == 4 and low[verb] in ("are", "were"):
            kinds = _said_of(tokens, low, verb + 1, len(low))
            return Asked(span, "", kinds, "together") if kinds else None
        begins = 4 if low[2] in _ONE_OF and low[3] == "of" else 2
        ones = low[2] if begins == 4 else ""
        kinds, how, rest = _said_of(tokens, low, begins, verb), "together", low[verb + 1:]
        while rest and rest[-1] in _AT_THE_END:
            rest.pop()
        if low[verb] in ("are", "is", "were", "was"):
            return Asked(span, "", kinds, how, ones) if kinds and (rest in (["there"], ["that"], ["those"], ["these"]) or rest[:2] == ["there", rest[1] if len(rest) > 1 else ""] and rest[1] in _WHERE) else None
        who = " ".join(rest[:-1]) if rest and (rest[-1] in ("have", "own", "got") or low[verb] == "did" or _having(tokens[verb:]) == len(rest)) else ""
        return Asked(span, who, kinds, how, ones) if kinds and who else None
    of = max((at for at, one in enumerate(low) if one in ("of", "between") and set(low[:at]) <= _ASKING | {"sum", "difference", "of", "between"}), default=0)
    if not of or not set(low[:of]) & {"sum", "difference", "number", "total"}:
        return None
    stop = next((at for at in range(of + 1, len(low)) if low[at] in ("that", "i", "we", "my", "our") or low[at] == "there"), len(low))
    begins = of + 1 + (low[of + 1] == "the" if of + 1 < len(low) else 0)
    kinds, rest = _said_of(tokens, low, begins, stop), [one for one in low[stop:] if one != "that"]
    while rest and rest[-1] in _AT_THE_END:
        rest.pop()
    if not kinds or not rest or rest[-1] not in ("have", "has", "own", "owns"):
        return None
    apart = "difference" in low[:of]
    return Asked(span, " ".join(rest[:-1]), kinds, "apart" if apart else "together") if rest[:-1] and (not apart or len(kinds) == 2) else None


def _said_of(tokens: Sequence[Any], low: Sequence[str], start: int, stop: int) -> tuple[tuple[str, ...], ...] | None:
    return _kinds("".join(one.text_with_ws for one in tokens[start:stop]).lower()) if start < stop <= len(low) else None


@functools.lru_cache(maxsize=8)
def what_each_has(request: str) -> Tallied | None:
    """What ``request`` says each one has and which kinds it asks to have counted; None where a part that could matter was not read.
    What comes back is kept for the next that asks, and is not to be changed."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    if "?" not in request or (cut := _past_brackets(request)) is None:
        return None
    plain, asides = cut
    if (document := parse(plain)) is None:
        return None
    told, seen, unread = Tallied(), set(), set()
    questions = [sentence for sentence in sentences_by_their_marks(document) if sentence.text.rstrip().endswith("?")]
    asked_by = {verb for one in questions if (verb := _asked_by([each for each in one if not each.is_space])) is not None}
    whens = {when for one in questions if (when := _when_asked([each for each in one])) is not None}
    past = all(any("Past" in one.morph.get("Tense") for one in question) or "of them" in question.text.lower() for question in questions)
    for sentence in sentences_by_their_marks(document):
        tokens = [one for one in sentence if not one.is_space]
        start, stop = tokens[0].idx, tokens[-1].idx + len(tokens[-1].text)
        inside = [aside for at, aside in asides if start <= at < stop]
        if tokens[-1].text == "?":
            if inside or (asked := _question(tokens, (start, stop - 1))) is None:
                return None
            told.asked.append(asked)
            continue
        while tokens and tokens[-1].text in ".!":
            tokens.pop()
        if told.asked and {one.lower_ for one in tokens} & {"answer", "reply", "respond"} and not any(one.pos_ == "NUM" for one in tokens):
            continue
        there = _what_is_there(tokens, past=past)
        if there is not None:
            tokens = there
        if there is not None and tokens[0].lower_ == "there":
            at, who = 1, "there"
        elif not tokens or (at := _having(tokens, asked_by)) is None or (who := _whoever(tokens[:at])) is None:
            return None
        elif whens and whens != {"Past" in tokens[at].morph.get("Tense")}:
            return None  # what somebody had says nothing of what they have
        rest = tokens[at + 1:]
        while rest and rest[0].lower_ in _BESIDE:
            rest = rest[1:]
        if (things := _things(rest)) is None or any((who, what) in seen for _, what, _ in things):
            # What somebody has whom nobody asks about need not be read to its end.
            unread.add(who)
            continue
        for count, what, _ends in things:
            seen.add((who, what))
            told.held.append({"who": who, "what": what, "count": count})
        if inside and (len(things) != 1 or not all(_leaves_the_count(aside, things[0][0]) for aside in inside)):
            unread.add(who)
        told.premises.append(request[start:stop].strip())
    whose = {one["who"] for one in told.held}
    if len(whose | unread) > 1 and {"he", "she", "it", "they"} & (whose | unread | {one.who for one in told.asked}):
        return None
    if len(whose) == 1 and not unread:
        # Where one alone is spoken of, "it", "he" and "she" are that one.
        told.asked = [replace(one, who=next(iter(whose))) if one.who in ("he", "she", "it", "they") else one for one in told.asked]
    if not told.held or not told.asked or any(one.who and one.who not in whose or one.who == "i" and "we" in whose | unread
                                                   or unread & ({one.who} if one.who else unread) for one in told.asked):
        return None
    return told


def worked_out(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """What was asked, what it comes to, how it was found, and the evidence, as every engine gives them."""
    asked = "; ".join(f"{one['who'] or 'everybody'}: {', '.join('/'.join(kind) for kind in one['kinds'])}" for one in given["asked"])
    came_to = come_to(given)
    evidence = {"schema": "aura.how_many_of_a_kind.v1", "held": len(given["held"]), "answers": [one.counts for one in came_to]}
    if left := [what for one in came_to for _, what in one.left]:
        return asked, "unresolved", f"What these are is not known: {', '.join(dict.fromkeys(left))}.", {**evidence, "status": "unresolved"}
    said = "; ".join(str(abs(one.counts[0] - one.counts[1]) if asks["how"] == "apart" else sum(one.counts))
                     for asks, one in zip(given["asked"], came_to, strict=True))
    return asked, said, f"Each of the {len(given['held'])} things was placed by what its name means.", {**evidence, "status": "proved"}
