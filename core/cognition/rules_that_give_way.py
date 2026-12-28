"""Facts, rules and which rule comes before which, told in sentences, and whether something follows: "The clerk signs for the
driver. Rule 1: if something signs for the driver, then it opens the gate. Rule 2 is preferred over Rule 1. Does the clerk open the gate?"

A rule can be put in many ways ("whenever at least one guest ...", "from observing that a guest ... one can conclude that it ...", "you can
be certain that ..."). What it says is the same few things: who does what to whom, on which condition. So the words around them are not
read. Whoever is spoken of is found first, then the act that follows the name, and whether it is denied. A rule that speaks of nobody in
particular ("something", "one of the guests", "it") holds for each of them.

What somebody has or is ("has more friends than", "is a dentist") is compared with what is told of them where it is a matter of numbers or
of names. Where it would take knowing something that is not in the text, it is left open, and the answer is given only where it comes out
the same whichever way that turns out (core/reasoning/rules_with_exceptions.py).
"""
from __future__ import annotations

import functools
import re
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

from core.reasoning.rules_with_exceptions import Rule, TooManyOpenError, shown_whichever_way

__all__ = ["RulesTold", "asked_of_rules_that_give_way"]

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*(?![A-Za-z])|'s\b|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|\$+|[^\w\s]")
_LABEL = re.compile(r"(?<![\w])([A-Za-z]+ ?\d+) ?: ")
_BEFORE = re.compile(r"([A-Za-z]+ ?\d+) (?:is preferred over|is preferred to|takes precedence over|has priority over|overrides|comes before|beats) ([A-Za-z]+ ?\d+)")
_HELPS = frozenset({"does", "do", "did", "will", "can", "shall", "would", "should", "must"})
_DENIES = frozenset({"not", "never", "n't", "cannot"})
_IS = frozenset({"is", "are", "was", "were", "be"})
_HAS = frozenset({"has", "have", "had"})
_JOINS = frozenset({"and", "but"})
_WHO = frozenset({"that", "which", "who"})
#: What stands before somebody a clause is about, and what ends one somebody was the last word of.
_OPENS = frozenset({"if", "then", "that", "where", "whenever", "regarding", "about", "and", "but", "for", "observing", "while", "because", "unless"})
_CLOSES = frozenset({"then", "whenever", "if", "and", "but", "or", "in", "for", "when", "unless", "without", "with", "because", "combined"})
#: What begins words put in between somebody and what they do.
_BY_THE_WAY = frozenset({"at", "in", "on", "without", "with", "for"})
ANYONE = "?"
Words = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Claim:
    """Somebody (a name, or ``ANYONE``), an act and whom it is done to, or what they are or have; and whether it is denied."""

    who: str
    what: Hashable
    so: bool
    start: int
    end: int
    between: Words = ()


@dataclass(frozen=True, slots=True)
class RulesTold:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    open_conditions: int = 0


def asked_of_rules_that_give_way(text: str) -> RulesTold | None:
    """What the text asks of its own facts and rules, settled; None where it tells of no such rules or one of them was not read."""
    if len(_LABEL.findall(text)) < 2 or not (put_first := _BEFORE.findall(text)):
        return None
    told = _Told.of(text)
    if told is None:
        return None
    question = told.question
    facts, rules, open_ = told.grounded()
    asked = (question.who, question.what)
    try:
        verdict, left = shown_whichever_way(asked, facts, rules, {(a.replace(" ", ""), b.replace(" ", "")) for a, b in put_first}, open_)
    except TooManyOpenError:
        return None
    verdict = verdict if question.so or verdict is None else not verdict
    said = told.names_for_the_answer[{True: 0, False: 1, None: 2}[verdict]]
    how = f"{len(told.rules)} rules put to {len(told.names)} named in the text" + (f"; {left} conditions the text does not settle, taken both ways" if left else "")
    return RulesTold(((told.asked_at, said),), how, left)


@dataclass(slots=True)
class _Told:
    names: tuple[str, ...]
    facts: list[_Claim]
    rules: list[tuple[str, list[_Claim], _Claim]]
    question: _Claim
    asked_at: tuple[int, int]
    names_for_the_answer: tuple[str, str, str]

    @classmethod
    def of(cls, text: str) -> _Told | None:
        labels = [m for m in _LABEL.finditer(text) if len(re.findall(re.escape(m[1]) + r"\b", text)) >= 1]
        stem = re.sub(r"\d+$", "", labels[0][1]).strip()
        labels = [m for m in labels if re.sub(r"\d+$", "", m[1]).strip() == stem]
        first = _BEFORE.search(text, labels[-1].end())
        if first is None:
            return None
        bodies = [(m[1].replace(" ", ""), text[m.end():labels[at + 1].start() if at + 1 < len(labels) else first.start()]) for at, m in enumerate(labels)]
        asks = _asked(text, first.start())
        if asks is None:
            return None
        lead = _plain_of(text[:labels[0].start()])
        kinds = _what_they_are(" ".join(_plain_of(body) for _, body in bodies))
        reader = _Reader(kinds, _named(lead, [*(_plain_of(body) for _, body in bodies), _plain_of(asks[0])], kinds))
        facts = []
        for sentence in re.split(r"(?<=[.])\s+", lead):
            if not reader.speaks_of_someone(sentence):
                continue
            claims = reader.told(sentence)
            if not claims:
                return None
            facts.extend(claims)
        rules = []
        for name, body in bodies:
            if (rule := reader.rule(_plain_of(body))) is None:
                return None
            rules.append((name, *rule))
        question = reader.question(asks[0])
        if not _each_act_told_one_way([*facts, *(one for _, conditions, then in rules for one in (*conditions, then)), question] if question else []):
            return None
        # A question about something no fact and no rule speaks of was misread, or cannot be answered from them.
        if question is None or not any(one.what == question.what for one in (*facts, *(then for _, _, then in rules))):
            return None
        return cls(tuple(reader.names), facts, rules, question, asks[1], asks[2])

    def grounded(self) -> tuple[dict[Hashable, bool], list[Rule], list[Hashable]]:
        """The rules said of each one named, what is settled beforehand, and the conditions that stay open."""
        facts: dict[Hashable, bool] = {(one.who, one.what): one.so for one in self.facts if one.what[0] == "does"}
        has: dict[str, list[Words]] = {}
        for one in self.facts:
            if one.what[0] == "is" and one.so:
                has.setdefault(one.who, []).append(one.what[1])
        rules, open_ = [], []
        for name, conditions, then in self.rules:
            general = any(one.who == ANYONE for one in (*conditions, then))
            for who in self.names if general else ("",):
                said = [(who if one.who == ANYONE else one.who, one) for one in conditions]
                matters = []
                for of, one in said:
                    matter = (of, one.what)
                    if one.what[0] == "is" and matter not in facts:
                        settled = _is_so(of, one.what[1], has)
                        if settled is None:
                            if matter not in open_:
                                open_.append(matter)
                        elif settled:
                            facts[matter] = True
                    matters.append((matter, one.so))
                rules.append(Rule(name, tuple(matters), ((who if then.who == ANYONE else then.who, then.what), then.so)))
        return facts, rules, open_


def _asked(text: str, after: int) -> tuple[str, tuple[int, int], tuple[str, str, str]] | None:
    """The question after the rules, where it stands, and the words for "it does", "it does not" and "neither"."""
    marks = [m for m in re.finditer(r"[^.?!]*\?", text[after:])]
    if len(marks) != 1:
        return None
    start = after + marks[0].start() + len(marks[0][0]) - len(marks[0][0].lstrip())
    rest = text[after + marks[0].end():]
    given = re.findall(r"['\"‘“]([\w ]+)['\"’”] if ([^,'\"]*(?:, ?or[^,'\"]*)?)", rest)
    names = ("Yes", "No", "That cannot be settled from the rules")
    if given:
        found = {}
        for word, when in given:
            said = set(_words(when.lower()))
            key = 2 if said & {"neither", "nor"} or "cannot" in said else 1 if said & {"disproved", "false", "refuted"} or "not" in said else 0
            found[key] = word
        if len(found) != len(given) or len(given) != 3:
            return None
        names = (found[0], found[1], found[2])
    return marks[0][0], (start, after + marks[0].end()), names


def _plain_of(text: str) -> str:
    """The text without what stands in brackets or in quotation marks as such, and without the numbers of a list."""
    text = re.sub(r"(?<!\w)\d+\) ", "", re.sub(r"\s*\((?!\d+\))[^()]*\)", "", text))
    return re.sub(r"[\"“”]", "", text)


def _words(text: str) -> list[str]:
    return [word.replace("’", "'") for word in _TOKEN.findall(text.replace("n't ", " not "))]


def _what_they_are(rules: str) -> frozenset[str]:
    """What the rules call any of them: the noun in "one of the guests", "at least one guest", "the living creature that"."""
    from core.language.what_a_word_names import names_a_kind_of

    low = rules.lower()
    anyone = set(re.findall(r"\b(?:one of the|at least one|one|every|any|each|the living) ([a-z]+)\b", low))
    said = re.findall(r"\ban? ([a-z]+)(?= (?:that|which|who|does|do|is|has|will)\b)", low)
    anyone |= {word for word in said if said.count(word) > 1}
    return frozenset(one for one in (re.sub(r"s$", "", word) for word in anyone) if names_a_kind_of(one, "living thing"))


def _named(lead: str, rules: Sequence[str], kinds: frozenset[str]) -> tuple[str, ...]:
    """Everyone spoken of by a name: "the" and the words between it and an act, where a clause is about them, or and the end of a clause,
    where something is done to them. What is done to and is no living thing ("the moment") is nobody."""
    from core.language.what_a_word_names import can_name_a_thing, names_a_kind_of

    about, done_to = set(), set()
    for text in (lead, *rules):
        words = [word.lower() for word in _words(text)]
        for at, word in enumerate(words):
            if word != "the" or at + 1 == len(words):
                continue
            end = at + 1
            while end < len(words) and end < at + 4 and words[end].isalpha() and not _begins_an_act(words[end]) and words[end] not in _CLOSES | _WHO and not _says_how(words[end]):
                end += 1
            name = " ".join(words[at + 1:end])
            then = next((word for word in words[end:] if not _says_how(word)), ".")
            if end == at + 1 or re.sub(r"s$", "", name.split()[-1]) in kinds or then in _WHO or words[end:end + 2] == ["is", "that"]:
                continue
            opens = not at or not words[at - 1].isalpha() or words[at - 1] in _OPENS
            if opens and (_begins_an_act(then) or then in (",", ":")):
                about.add(name)
            elif not then.isalpha() or then in _CLOSES | _HELPS or then.endswith("s") and _base(then) is not None and "of" not in words[end + 1:end + 2]:
                done_to.add(name)

    def lives(one: str) -> bool:
        return any(names_a_kind_of(one, kind) for kind in ("living thing", "imaginary being", "spiritual being"))

    found = set()
    for one in about | {one for one in done_to if can_name_a_thing(one) is None or lives(one)}:
        # "The coyote lost her keys": what follows the name is no part of it, unless the two make a name the dictionary has.
        first = one.split()[0]
        found.add(first if " " in one and not lives(one) and (first in about | done_to or lives(first)) else one)
    return tuple(sorted(found, key=lambda one: (-len(one.split()), one)))


@functools.lru_cache(maxsize=4096)
def _says_how(word: str) -> bool:
    """Whether the word is one like "definitely", which stands between somebody and what they do."""
    from core.language.what_a_word_names import can_name_a_thing

    return word.endswith("ly") and len(word) > 4 and can_name_a_thing(word) is None


def _past_how(words: Sequence[str], at: int) -> int:
    while at + 1 < len(words) and _says_how(words[at].lower()):
        at += 1
    return at


def _begins_an_act(word: str) -> bool:
    return word in _HELPS | _IS | _HAS | _DENIES or word.endswith("s") and _base(word) is not None


class _Reader:
    def __init__(self, kinds: frozenset[str], names: Sequence[str]) -> None:
        self.kinds, self.names = kinds, list(names)
        self._names = [tuple(one.split()) for one in names]

    def speaks_of_someone(self, sentence: str) -> bool:
        words = [word.lower() for word in _words(sentence)]
        return any(self._name_at(words, at) for at in range(len(words)))

    def _name_at(self, words: Sequence[str], at: int) -> tuple[str, int] | None:
        begins = at + 1 if words[at].lower() == "the" and at + 1 < len(words) else at
        for name in self._names:
            if tuple(word.lower() for word in words[begins:begins + len(name)]) == name:
                return " ".join(name), begins + len(name)
        return None

    def _whoever_at(self, words: Sequence[str], at: int) -> int | None:
        """Where a way of speaking of any of them ends: "something", "an animal", "one of the animals", "the living creature"."""
        low = [word.lower() for word in words[at:at + 5]]
        if low[:1] in (["something"], ["anything"], ["someone"], ["anyone"], ["everyone"]):
            return at + 1
        for skip in (["one", "of", "the"], ["the", "same"], ["at", "least", "one"], ["any", "of", "the"], ["the", "living"], ["that"], ["this"], ["an"], ["a"], ["one"], ["any"], ["every"], ["each"]):
            rest = low[len(skip):len(skip) + 1]
            if low[:len(skip)] == skip and rest and re.sub(r"s$", "", rest[0]) in self.kinds:
                return at + len(skip) + 1
        return None

    def claims(self, words: Sequence[str], topic: str | None, *, bare: bool = False) -> list[_Claim]:
        """Everything said of somebody in ``words``, from left to right. ``topic`` is whom "it" is. ``bare``: an act with nobody
        before it is of the one spoken of last."""
        found: list[_Claim] = []
        at, last = 0, topic
        while at < len(words):
            who, after = None, at
            if named := self._name_at(words, at):
                who, after = named
            elif (after_any := self._whoever_at(words, at)) is not None:
                who, after = ANYONE, after_any
            elif words[at].lower() == "it" and last is not None:
                who, after = last, at + 1
            elif found and words[at].lower() in _JOINS and at + 1 < len(words) and found[-1].end >= at - 1 and not (
                    self._name_at(words, then := _past_how(words, at + 1)) or self._whoever_at(words, then) or words[then].lower() == "it"):
                who, after = last, at + 1
            elif bare and at == 0:
                who, after = last, at
            if who is None:
                at += 1
                continue
            claim = self._act(words, after, who, at)
            if claim is None:
                at = max(after, at + 1)
                continue
            found.append(claim)
            last, at = who, claim.end
        return found

    def _act(self, words: Sequence[str], at: int, who: str, start: int) -> _Claim | None:
        """What is said right after a name: helping words, a "not", and the act with whom it is done to."""
        so = True
        while at < len(words):
            word = words[at].lower()
            if word in _WHO and at == start + (at - start) and at + 1 < len(words) and not self._name_at(words, at + 1):
                at += 1
            elif word in _HELPS or word in _DENIES or word in ("also", "either") or _says_how(word):
                so, at = so and word not in _DENIES, at + 1
            elif word in _IS and (going := next((k for k in (at + 1, at + 2) if [one.lower() for one in words[k:k + 2]] == ["going", "to"]), None)) is not None:
                so, at = so and not any(one.lower() in _DENIES for one in words[at + 1:going]), going + 2
            elif word in _BY_THE_WAY and (act := next((k for k in range(at + 1, min(at + 7, len(words))) if _begins_an_act(words[k].lower())), None)) is not None and not any(
                    self._name_at(words, k) for k in range(at + 1, act)):
                at = act  # "also at the same time opens"
            elif word == "," and (close := next((k for k in range(at + 1, min(at + 7, len(words))) if words[k] == ","), None)) is not None and not any(
                    self._name_at(words, k) for k in range(at + 1, close)):
                at = close + 1  # "will, without hesitation, open": words put in between
            else:
                break
        if at >= len(words) or not re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)*", words[at]):
            return None
        verb = words[at].lower()
        if verb in _CLOSES | _OPENS:
            return None
        is_or_has = verb in _IS | _HAS
        for k in range(at + 1, len(words) if not is_or_has and _base(verb) else 0):
            if words[k] in (".", "?", ";", ":") or k > at + 1 and words[k] == "," :
                break
            if named := self._name_at(words, k):
                return _Claim(who, ("does", _base(verb), named[0]), so, start, named[1], tuple(word.lower() for word in words[at + 1:k]))
        end = _where_it_ends(words, at)
        return _Claim(who, ("is", _as_told(words[at:end])), so, start, end)

    def told(self, sentence: str) -> list[_Claim]:
        """What a sentence of the facts says of somebody, clause by clause: "The clerk has a hat, is named Ada, and signs for the driver."
        Empty where a clause was not read."""
        found: list[_Claim] = []
        clause: list[str] = []
        for word in [*_words(sentence.rstrip(" .!")), ","]:
            if word != ",":
                clause.append(word)
                continue
            clause = clause[1:] if clause[:1] and clause[0].lower() in _JOINS else clause
            said = self.claims(clause, found[-1].who if found else None, bare=bool(found)) if clause else []
            if clause and (not said or said[0].start or said[-1].end < len(clause)):
                return []
            found, clause = found + said, []
        return found

    def _names_somebody(self, claim: _Claim) -> bool:
        said = claim.what[1]
        return any(self._name_at(said, at) for at in range(len(said)))

    def rule(self, text: str) -> tuple[list[_Claim], _Claim] | None:
        """The conditions of a rule and what it comes to."""
        words = _words(text)
        low = [word.lower() for word in words]
        topic = None
        if low[:5] == ["in", "order", "to", "conclude", "that"] and "," in words:
            cut = words.index(",")
            parts = (words[cut + 1:], words[5:cut])
        elif (cut := next((k for k in range(1, len(low) - 3) if low[k:k + 3] == ["in", "this", "case"]), None)) is not None:
            parts = (words[:cut], words[cut + 3:])
        elif "whenever" in low:
            cut = low.index("whenever")
            parts = (words[cut + 1:], words[:cut])
        elif "?" in words[:-1]:
            cut = words.index("?")
            ask = next((k for k in range(cut - 1, 0, -1) if words[k] == "," and low[k + 1] in ("what", "which")), cut)
            parts = (words[:ask], words[cut + 1:])
        elif (cut := _where_the_case(low)) is not None:
            parts = (words[cut[1]:], words[:cut[0]])
        elif "if" in low:
            cut = low.index("if")
            ahead = self.claims(words[:cut], None)
            if ahead:
                parts, topic = (words[cut + 1:], words[:cut]), ahead[-1].who
            else:
                spoken = [named[0] for at in range(cut) if (named := self._name_at(words, at))]
                topic = spoken[-1] if spoken else None
                parts = self._parted(words[cut + 1:], topic)
        elif low[:1] == ["from"]:
            parts = self._parted(words, None)
        else:
            claims = self.claims(words, None)
            if not claims or claims[0].who != ANYONE:
                return None
            parts = (words[:claims[0].end], words[claims[0].end:])
            then = self.claims(parts[1], ANYONE, bare=True)
            return (claims[:1], then[0]) if len(then) == 1 else None
        if parts is None:
            return None
        conditions = self.claims(parts[0], topic)
        if not conditions:
            return None
        then = self.claims(parts[1], topic or conditions[-1].who)
        # What follows from a rule and speaks of somebody is an act done to them. Read as a trait, it was misread.
        return (conditions, then[-1]) if len(then) == 1 and not (then[-1].what[0] == "is" and self._names_somebody(then[-1])) else None

    def _parted(self, words: Sequence[str], topic: str | None) -> tuple[Sequence[str], Sequence[str]] | None:
        """Where the condition ends and what follows from it begins: at the first "then" or comma with something said on both sides."""
        cuts = [k for k, word in enumerate(words) if word.lower() == "then"] + [k for k, word in enumerate(words) if word == ","]
        for k in cuts:
            if k + 1 < len(words) and words[k].lower() == "," and words[k + 1].lower() in _JOINS:
                continue
            ahead = self.claims(words[:k], topic)
            if ahead and self.claims(words[k + 1:], topic or ahead[-1].who):
                return words[:k], words[k + 1:]
        return None

    def question(self, text: str) -> _Claim | None:
        """"Does the clerk open the gate?": the act put as a question."""
        words = _words(_plain_of(text))
        for at, word in enumerate(words):
            if word.lower() in _HELPS and at + 1 < len(words) and self._name_at(words, at + 1):
                claims = self.claims(words[at + 1:], None)
                return claims[0] if len(claims) == 1 else None
        claims = self.claims(words, None)
        return claims[0] if len(claims) == 1 else None


def _where_the_case(low: Sequence[str]) -> tuple[int, int] | None:
    """"..., in the case where ...": where what follows ends, and where its condition begins."""
    return next(((k - 1 if low[k - 1] == "," else k, k + 4) for k in range(1, len(low) - 4) if list(low[k:k + 4]) in (["in", "the", "case", "where"], ["in", "case", "that", "the"])), None)


def _where_it_ends(words: Sequence[str], at: int) -> int:
    for k in range(at + 1, len(words)):
        if words[k] in (".", ",", ";", "?") or words[k].lower() == "then" or words[k].lower() in _JOINS and k + 1 < len(words) and _begins_an_act(words[k + 1].lower()):
            return k
    return len(words)


def _as_told(words: Sequence[str]) -> Words:
    told = [word.lower() for word in words]
    for tail in (["for", "sure"], ["at", "the", "moment"], ["right", "now"]):
        if told[-len(tail):] == tail:
            told = told[:-len(tail)]
    return tuple(word for word in told if word not in ("currently", "also"))


def _each_act_told_one_way(claims: Sequence[_Claim]) -> bool:
    """Whether a verb is of one act all through the text: "acquires a photo of" and "acquires a photograph of", where "opens the gate for" and
    "opens a letter for" are two. An act is known here by its verb and whom it is done to, so a text with two of one verb is left unread."""
    told: dict[str, list[frozenset[str]]] = {}
    for one in claims:
        if one.what[0] == "does" and (matter := _what_it_is_done_with(one.between)):
            told.setdefault(one.what[1], []).append(matter)
    return all(_share(ways[0], way) for ways in told.values() for way in set(ways[1:]))


def _what_it_is_done_with(between: Words) -> frozenset[str]:
    """The words that tell what is done, of those between a verb and whom it is done to: "one of the weapons of" tells of a weapon."""
    from core.language.what_a_word_names import an_act_of, can_name_a_thing, one_of_them
    from core.utils.english_cardinals import read_spoken_integer

    found = set()
    for word in between:
        one = next((form for form in (one_of_them(word), word, word.removesuffix("s")) if form and (can_name_a_thing(form) is not None or an_act_of(form) is not None)), None)
        if one and len(one) > 2 and word not in _OPENS | _CLOSES | _WHO | _HAS and read_spoken_integer(one) is None:
            found.add(one)
    return frozenset(found)


@functools.lru_cache(maxsize=4096)
def _share(one: frozenset[str], other: frozenset[str]) -> bool:
    from core.language.what_a_word_names import an_act_of, name_one_thing

    return bool(one & other) or any(name_one_thing(a, b) or any(an_act_of(a, most=1, **{b: sense}) or an_act_of(b, most=1, **{a: sense}) for sense in range(3)) for a in one for b in other)


@functools.lru_cache(maxsize=4096)
def _base(verb: str) -> str | None:
    """The verb as a dictionary has it: "carries" is "carry"."""
    from core.language.what_a_word_names import an_act_of

    for one in dict.fromkeys((verb, re.sub(r"ies$", "y", verb), re.sub(r"es$", "", verb), re.sub(r"s$", "", verb))):
        if an_act_of(one) is not None and (one == verb or verb.endswith("s")) and not (one == verb and verb.endswith("s") and an_act_of(verb[:-1]) is not None):
            return one
    return None


def _is_so(who: str, asked: Words, has: Mapping[str, list[Words]]) -> bool | None:
    """Whether what is told of ``who`` makes ``asked`` so: True, False, or None where the text does not say or it takes more than the text."""
    from core.cognition.what_is_told_beside_rules import compared

    return compared(who, asked, has)
