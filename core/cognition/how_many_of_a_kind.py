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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from core.language.which_kind_it_is import NEITHER, CannotTellError, the_one_it_is

if TYPE_CHECKING:
    from core.knowledge.what_sort_of_thing import Sort

__all__ = ["Asked", "Counted", "Tallied", "come_to", "one_of", "what_each_has", "worked_out"]

#: What may stand beside a count or a having without changing it.
_BESIDE = frozenset({"also", "now", "currently", "got", "exactly", "and", "too", "still"})
#: A word that ties what is counted to something else: "3 boxes of apples", "2 cats that are hers".
_TIES = frozenset({"of", "that", "which", "who", "whose", "in", "on", "from", "for", "with", "without", "but", "to", "than", "or", "not", "per"})
#: The words a question of this sort is put in, beside the kinds and whoever has them.
_ASKING = frozenset({"what", "is", "are", "the", "total", "number", "absolute", "combined", "overall", "count", "tell", "me", "find", "a"})
_AT_THE_END = frozenset({"in", "total", "all", "altogether", "together", "combined", "now", "right", "currently"})


@dataclass(frozen=True, slots=True)
class Asked:
    """One question: where it stands, whose things it asks about ("" for everybody's), the kinds, and whether they are taken together
    or one from the other."""

    span: tuple[int, int]
    who: str
    kinds: tuple[tuple[str, ...], ...]
    how: str

    def answered(self, came: Counted) -> str:
        """The answer in words, or, where something could not be placed, what has been counted and what has not."""
        counts = came.counts
        each = [f"{count} {'/'.join(map(one_of, kind) if count == 1 else kind)}" for count, kind in zip(counts, self.kinds, strict=True)]
        said = each[0] if len(each) == 1 else f"{', '.join(each[:-1])} and {each[-1]}"
        said = f"{_told_back(self.who)} {said}" if self.who else f"There are {said}"
        if came.left:
            left = ", ".join(f"{count} {what}" for count, what in came.left)
            return f"{said}, counting everything but these, which are still to be placed: {left}."
        said += "".join(f", taking a {word} to be a {meant}" for word, meant in dict(came.trusted).items())
        if self.how == "apart":
            return f"{said}. The difference is {abs(counts[0] - counts[1])}."
        return f"{said}." if len(each) == 1 else f"{said}. That is {sum(counts)} together."


def _told_back(who: str) -> str:
    """Whoever it is, as said to the one who asked: "I" is "You have", "my aunt" is "Your aunt has"."""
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
                at = _placed(one["what"], kinds)
            except CannotTellError:
                if (said := _as_told(one["what"], meanings or {}, kinds)) is None:
                    came.left.append((one["count"], one["what"]))
                    continue
                at, meant = said
                came.trusted.append((one_of(one["what"]), meant))
            if at != NEITHER:
                came.counts[at] += one["count"]
        answers.append(came)
    return answers


def one_of(things: str) -> str:
    """The word for one of ``things``: "kiwi" for "kiwis"."""
    from core.language.what_a_word_names import one_of_them

    return one_of_them(things) or (things[:-1] if things.endswith("s") and not things.endswith("ss") else things)


def _as_told(thing: str, meanings: Mapping[str, str], kinds: tuple[tuple[str, ...], ...]) -> tuple[int, str] | None:
    """Where the thing belongs by what ``meanings`` says it is, and the word that put it there."""
    from core.knowledge.what_sort_of_thing import Sort
    from core.language.what_a_word_names import things_called

    words = re.findall(r"[a-z]+", meanings.get(one_of(thing), "").lower())
    words = words[1:] if words[:1] in (["a"], ["an"], ["the"]) else words
    if not words or not (head := _head_of(" ".join(words))) or not things_called(head):
        return None
    at = _placed_by(head, Sort(" ".join(words), True, frozenset(words)), kinds)
    return None if at is None else (at, " ".join(words))


def _placed(thing: str, kinds: tuple[tuple[str, ...], ...]) -> int:
    """Where in ``kinds`` the thing belongs, by WordNet, and by her encyclopedia where WordNet has not the word."""
    if "," in thing:
        # "5 violins, cellos": however they are shared out, all five are of the one kind both are of.
        if len(at := {_placed(one.strip(), kinds) for one in thing.split(",")}) == 1:
            return at.pop()
        raise CannotTellError(thing)
    try:
        return the_one_it_is(thing, kinds)
    except CannotTellError as why:
        if not (why.unknown or why.doubtful):
            raise
        return _by_its_article(thing, kinds, doubtful=why.doubtful)


def _by_its_article(thing: str, kinds: tuple[tuple[str, ...], ...], *, doubtful: bool) -> int:
    """The kind an article of that name puts it in. The article of just that name is heard first, and only it, or one that gives its
    own subject the name, may say none of them: what else goes by the name says nothing of what was meant. Where the word is known to mean two things, no other article is heard."""
    from core.knowledge.what_sort_of_thing import sorts_of
    from core.language.what_a_word_names import first_sense_is_a, things_called
    from core.language.which_kind_it_is import two_run_together

    *before, last = thing.split()
    endings = dict.fromkeys(last[:len(last) - cut] for cut, ending in ((1, "s"), (2, "es"), (0, "")) if last.endswith(ending))
    if len(last) > 5 and last.endswith("es") and last[-3] == last[-4]:
        endings[last[:-3]] = None
    apart = two_run_together(last)
    names = tuple(" ".join((*before, one)) for one in (*endings, *((" ".join(apart),) if apart else ())))
    # "Autumn royal grapes" has its article under "Autumn Royal", which says it is a grape.
    called = (" ".join(before),) if before else ()
    if doubtful and before:
        # What a drum is says what an electric drum is.
        names += tuple(endings)
    own, others, given = [], [], []
    for name, sorts in zip((*names, *called), sorts_of((*names, *called)), strict=True):
        for sort in sorts:
            if name in called and sort.said.split()[-1] not in endings:
                continue
            # Nobody has eleven of a liquid, a town or a singer, so an article that says so is not about these.
            if (head := _head_of(sort.said)) and things_called(head) and not first_sense_is_a(head, "person"):
                # "Violins" is the title of something else than a violin. A garlic has no other name to have its article under.
                if sort.own and (name != thing or len(endings) == 1):
                    own.append(_placed_by(head, sort, kinds))
                elif not sort.a_group:
                    (given if sort.given else others).append(_placed_by(head, sort, kinds))
    for heard in (own,) if doubtful else (own, [*others, *given]):
        if len(found := {at for at in heard if at not in (None, NEITHER)}) == 1:
            return found.pop()
        if found:
            break
        # An oil painting called "Garlic" is no vegetable, and says nothing of the garlic whose own article left it open.
        if (sure := own if heard is own else given if not own else []) and None not in [*sure, *heard]:
            return NEITHER
    # Two words run together that are the name of nothing else are what the last one is.
    if apart and not before and not own and not others and not given:
        return the_one_it_is(apart[1], kinds)
    raise CannotTellError(thing)


def _head_of(said: str) -> str:
    """The thing an article says its subject is, by the longest name WordNet has for it: "bass drum", "drum"."""
    from core.language.what_a_word_names import one_of_them, whole_names_ending_in

    parts = said.split()
    head = next((one for at in range(len(parts)) if (one := one_of_them(" ".join(parts[at:])))), "")
    if head and len(head.split()) == 1 and len(parts) > 1 and len(parts[-2]) > 3:
        # "A string instrument" is written "stringed instrument" in WordNet, and that is a musical one.
        head = next((one for one in whole_names_ending_in(head) if len(one.split()) == 2 and one.startswith(parts[-2][:-1])), head)
    return head


def _placed_by(head: str, sort: Sort, kinds: tuple[tuple[str, ...], ...]) -> int | None:
    """Where ``head``, what an article says a thing is, stands among ``kinds``; None where that is not told."""
    from core.language.what_a_word_names import one_of_them

    # "A plucked instrument" is a musical one where the article speaks of music.
    fits = [at for at, kind in enumerate(kinds) for name in kind if len(named := name.split()) == 2 and one_of_them(named[1]) == head
            and any(named[0].startswith(word) and 2 * len(word) > len(named[0]) for word in sort.words)]
    if len(fits) == 1:
        return fits[0]
    try:
        return the_one_it_is(head, kinds)
    except CannotTellError as why:
        # An article that says "drum" does not mean the fish.
        return NEITHER if why.doubtful else None


# ── reading ──────────────────────────────────────────────────────────────────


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


def _having(tokens: Sequence[Any]) -> int | None:
    """Where the verb of having stands, after whoever has: "my aunt also has"."""
    from core.language.what_a_word_names import an_act_of

    at = next((at for at, one in enumerate(tokens[:7]) if at and one.pos_ in ("VERB", "AUX")), None)
    if at is None or "Past" in tokens[at].morph.get("Tense"):
        return None
    return at if an_act_of(tokens[at].lemma_.lower(), most=0, have=0, own=0, hold=1) else None


def _whoever(tokens: Sequence[Any]) -> str | None:
    """Whoever has it, in small letters: "i", "my aunt", "ana". None for one that is nobody in particular."""
    said = [one for one in tokens if one.lower_ not in _BESIDE]
    if len(said) == 1 and said[0].pos_ == "PRON":
        return said[0].lower_ if said[0].lower_ in ("i", "we", "you") else None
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
        verb = next((at for at, one in enumerate(low) if one in ("do", "does", "are") and at > 2), None)
        if verb is None:
            return None
        kinds, how, rest = _said_of(tokens, low, 2, verb), "together", low[verb + 1:]
        while rest and rest[-1] in _AT_THE_END:
            rest.pop()
        if low[verb] == "are":
            return Asked(span, "", kinds, how) if kinds and rest == ["there"] else None
        who = " ".join(rest[:-1]) if rest and rest[-1] in ("have", "own") else ""
        return Asked(span, who, kinds, how) if kinds and who else None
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
        if not tokens or (at := _having(tokens)) is None or (who := _whoever(tokens[:at])) is None:
            return None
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
