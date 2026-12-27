"""Questions about who is related to whom: "Ann is Bo's mother. Cy is Ann's brother. Who is Bo's uncle?".

What a word for kin means is taken from the dictionary's own words for it. "Cousin" is there "the child of your aunt or uncle", and "aunt" is
"the sister of your father or mother", so a cousin is found by going to a parent, to a sibling of theirs and to a child of that one. No
word for kin is known here by itself but the four the rest are told in: parent, child, sibling and spouse.

A tree somebody draws in words is told in the same way ("box has 3 children: cup, hat and toy") and is read by the same reader.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from core.reasoning.a_family import CannotBeError, Family

__all__ = ["KinFound", "asked_who_is_kin"]

_HAS = frozenset({"has", "have", "had"})
_IS = frozenset({"is", "are", "was", "were"})
_THEY = {"he": "male", "his": "male", "him": "male", "she": "female", "her": "female", "it": "", "its": ""}
_ME = frozenset({"i", "my", "me", "mine"})
_BESIDE = frozenset({"also", "only", "just", "exactly", "then", "too"})
#: Words that make of a sentence something other than one more thing that is so.
_UNSURE = frozenset({"not", "never", "if", "or", "may", "might", "maybe", "perhaps", "false", "wrong", "lie", "unless", "either", "neither", "nobody", "pretends", "former"})


class _NotReadError(Exception):
    """A sentence about kin that was not read to its last word."""


@dataclass(frozen=True, slots=True)
class KinFound:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str = "Each word for kin was taken for what the dictionary says it is, and the steps it is made of were gone through."


@dataclass(frozen=True, slots=True)
class _Kin:
    """The steps from somebody to that kin of theirs, and the sex the word tells, where it tells one."""

    ways: tuple[str, ...]
    sex: str = ""


# ---- what a word for kin means


@functools.lru_cache(maxsize=512)
def _kin(word: str) -> _Kin | None:
    """What a word for kin is, from the four that need no telling and from what the dictionary says of the others."""
    from core.language.what_a_word_names import _nouns

    if word in ("parent", "child", "sibling", "spouse"):
        return _Kin((word,))
    nouns = _nouns()
    if nouns is None or not re.fullmatch(r"[a-z][a-z -]*", word):
        return None
    for sense in nouns.senses(word.replace(" ", "_").replace("-", "_"))[:1] or nouns.senses(word.replace(" ", "_"))[:1]:
        said = nouns.definition_at(sense).split(";")[0].split("(")[0].strip().lower()
        if (of := re.fullmatch(r"(?:an?|the) (.+?) of (?:your|a person's|one's) (\w+)(?: or (\w+))?", said)) is not None:
            head, first = _kin(of[1]), _kin(of[2])
            other = _kin(of[3]) if of[3] else first
            if head is None or first is None or other is None or other.ways != first.ways:
                return None
            return _Kin(first.ways + head.ways, head.sex)
        if (of := re.fullmatch(r"(?:an?|the) (?:(male|female) )?(\w+)", said)) is not None and of[2] != word and (kin := _kin(of[2])) is not None:
            return _Kin(kin.ways, of[1] or kin.sex)
        above = [name for one in nouns.kinds_above(sense) for name in nouns.words_at(one)]
        sex = next((sex for sex, sign in (("female", r"\b(?:female|woman|women)\b"), ("male", r"\b(?:male|man|men)\b")) if re.search(sign, f"{said} {' '.join(above)}".replace("_", " "))), "")
        for base, names in (("parent", {"parent"}), ("child", {"offspring", "male_offspring", "female_offspring"}), ("sibling", {"sibling", "male_sibling", "female_sibling"}), ("spouse", {"spouse", "partner"})):
            if names & set(above):
                return _Kin((base,), sex)
    return None


def _kin_at(low: Sequence[str], at: int) -> tuple[_Kin, bool, int] | None:
    """The kin named from ``at`` on, whether it is more than one of them, and where the word for it ends."""
    from core.cognition.which_of_the_kinds_it_is import one_of

    for long in (3, 1):  # "great - grandfather" is cut at its line
        word = "".join(low[at:at + long]) if long == 3 else low[at] if at < len(low) else ""
        if not word or long == 3 and "-" not in word[1:-1]:
            continue
        if (kin := _kin(word)) is not None:
            return kin, False, at + long
        single = "child" if word == "children" else one_of(word)
        if single != word and (kin := _kin(single)) is not None:
            return kin, True, at + long
    return None


# ---- one sentence


@dataclass(slots=True)
class _Told:
    family: Family = field(default_factory=Family)
    names: dict[str, str] = field(default_factory=dict)
    last: list[str] = field(default_factory=list)
    said: int = 0

    def name(self, words: Sequence[str]) -> str:
        """Whoever or whatever the words name, by one key however it is written."""
        words = list(words)
        while words and words[0].lower() in ("the", "a", "an", "and", "named", "called"):
            words = words[1:]
        low = " ".join(words).lower()
        if not words or len(words) > 4 or any(not re.fullmatch(r"[\w'’.-]+", one) for one in words):
            raise _NotReadError(" ".join(words))
        if low in _ME:
            low = "you"
        elif low in _THEY:
            fits = [one for one in self.last if not self.family.sex.get(one) or self.family.sex[one] == _THEY[low]]
            if len(self.last) != 1 or not fits:
                raise _NotReadError(low)
            self.family.is_a(fits[0], _THEY[low])
            return fits[0]
        elif " ".join(words) == low and _kin_at([low], 0) is not None or low in _HAS | _IS or low.isdigit():
            raise _NotReadError(low)
        self.names.setdefault(low, "you" if low == "you" else " ".join(words))
        return low

    def names_in(self, words: Sequence[str]) -> list[list[str]]:
        """A list of names, cut where one ends: "a, b and c". Those with a parent told in brackets are put under that one."""
        found: list[list[str]] = [[]]
        at = 0
        while at < len(words):
            if words[at] in (",", ";") or words[at].lower() == "and":
                if found[-1]:
                    found.append([])
            else:
                found[-1].append(words[at])
            at += 1
        return [one for one in found if one]

    def related(self, one: str, other: str, kin: _Kin) -> None:
        """``one`` is that kin of ``other``."""
        self.family.is_a(one, kin.sex)
        here = other
        for at, way in enumerate(kin.ways):
            last = at == len(kin.ways) - 1
            there = one if last else self.family.somebody()
            if way == "parent":
                self.family.child(here, there)
            elif way == "child":
                self.family.child(there, here)
            elif way == "sibling":
                self.family.siblings(here, there)
            else:
                self.family.couple(here, there)
            here = there
        self.said += 1


def _of_whose(told: _Told, words: Sequence[str], low: Sequence[str]) -> tuple[str, int] | None:
    """The one whose kin is spoken of at the head of ``words``, and where the kin is named: "Ann's", "my", "the box's"."""
    if low and low[0] in ("my", "his", "her", "its"):
        return told.name(words[:1]), 1
    at = next((at for at, one in enumerate(low[:6]) if one in ("'s", "’s") or one in ("'", "’") and at and low[at - 1].endswith("s")), None)
    return (told.name(words[:at]), at + 1) if at else None


def _take(told: _Told, words: list[str]) -> None:
    low = [one.lower() for one in words]
    if not any(_kin_at(low, at) is not None for at in range(len(low))) and "married" not in low:
        if set(low) & (_UNSURE | {"that", "this", "these"}) and told.said:
            raise _NotReadError(" ".join(words))
        named = [one for one in told.names if one in low]
        told.last = named[:1] or told.last
        return
    # What is listed after a colon is names, and a thing may be called anything.
    if set(low[:low.index(":")] if ":" in low else low) & _UNSURE:
        raise _NotReadError(" ".join(words))
    has = next((at for at, one in enumerate(low) if one in _HAS), None)
    verb = next((at for at, one in enumerate(low) if one in _IS), None)
    if has is not None and (verb is None or has < verb or "(" in low):
        _has(told, words, low, has)
    elif verb is not None:
        _is(told, words, low, verb)
    else:
        raise _NotReadError(" ".join(words))


def _has(told: _Told, words: list[str], low: list[str], has: int) -> None:
    """ "Ann has two children: Bo and Cy", "box has no grandchildren but has 2 children: cup and hat"."""
    whose = [told.name(one) for one in told.names_in(words[:has])]
    at = has + 1
    while at < len(words):
        while at < len(words) and (low[at] in _BESIDE | _HAS | {"but", "and", ",", "a", "an", "one"} or low[at].isdigit() or _is_a_number(low[at])):
            at += 1
        none = at < len(words) and low[at] == "no"
        if (named := _kin_at(low, at + none)) is None:
            raise _NotReadError(" ".join(words[at:]))
        kin, _, at = named
        if none:
            if kin.ways == ("child",) and not kin.sex:
                told.family.without |= set(whose)
            while at < len(words) and low[at] in (",", "and", "but"):
                at += 1
            continue
        while at < len(words) and low[at] in (":", ";", ",", "named", "called", "-"):
            at += 1
        # "..., and 2 children: hat and toy", "two sons, Al and Bo, and a daughter, Cy": what is counted next begins another list.
        ends = next((place for place in range(at + 1, len(words) - 1) if (low[place] in ("a", "an") or low[place].isdigit() or _is_a_number(low[place])) and _kin_at(low, place + 1) is not None), len(words))
        for names, parent in _under(told, words[at:ends]):
            for one in map(told.name, names):
                for whom in whose:
                    if parent and kin.ways == ("child", "child"):
                        told.related(told.name(parent), whom, _Kin(("child",)))
                        told.related(one, told.name(parent), _Kin(("child",), kin.sex))
                    elif parent:
                        raise _NotReadError(" ".join(words))
                    else:
                        told.related(one, whom, kin)
        if kin.ways == ("child",) and len(whose) == 2:
            told.family.couple(*whose)
        at = ends
    told.last = whose[:1]


def _under(told: _Told, words: Sequence[str]) -> list[tuple[list[list[str]], list[str]]]:
    """The names of a list by the parent told of each run of them: "a, b, and c (whose parent is d), e (whose parent is f)"."""
    runs: list[tuple[list[list[str]], list[str]]] = []
    run: list[str] = []
    at = 0
    while at < len(words):
        if words[at] != "(":
            run.append(words[at])
            at += 1
            continue
        ends = next((place for place in range(at, len(words)) if words[place] == ")"), None)
        inside = [one.lower() for one in words[at + 1:ends]]
        if ends is None or len(inside) < 4 or inside[0] != "whose" or (kin := _kin(inside[1])) is None or kin.ways != ("parent",) or inside[2] not in _IS:
            raise _NotReadError(" ".join(words[at:]))
        runs.append((told.names_in(run), list(words[at + 4:ends])))
        run, at = [], ends + 1
    if left := told.names_in(run):
        runs.append((left, []))
    if not runs:
        raise _NotReadError("nobody named")
    return runs


@functools.lru_cache(maxsize=256)
def _is_a_number(word: str) -> bool:
    from core.voice.duplex.spoken_form import two_digit_cardinal

    return two_digit_cardinal(word) is not None


def _is(told: _Told, words: list[str], low: list[str], verb: int) -> None:
    """ "Ann is Bo's mother", "Ann is the mother of Bo", "Bo's mother is Ann", "Ann, Bo and Cy are siblings", "Ann is married to Bo"."""
    before, after = words[:verb], words[verb + 1:]
    late = [one.lower() for one in after]
    while late and late[0] in _BESIDE | {"the", "a", "an", "both", "all"}:
        after, late = after[1:], late[1:]
    if late[:1] == ["married"]:
        pair = [told.name(one) for one in told.names_in(before + (["and"] + after[2:] if late[1:2] == ["to"] else after[1:]))]
        if len(pair) != 2:
            raise _NotReadError(" ".join(words))
        told.family.couple(*pair)
        told.said += 1
        told.last = pair[:1]
        return
    if (named := _kin_at(late, 0)) is not None:
        kin, _, ends = named
        ones = [told.name(one) for one in told.names_in(before)]
        if ends == len(late):
            # "Ann, Bo and Cy are siblings": each is that of the others.
            if len(ones) < 2 or kin.ways not in (("sibling",), ("spouse",)):
                raise _NotReadError(" ".join(words))
            for one, other in zip(ones, ones[1:], strict=False):
                told.related(one, other, kin)
                told.family.is_a(other, kin.sex)
        elif late[ends] in ("of", "to"):
            for whom in told.names_in(after[ends + 1:]):
                for one in ones:
                    told.related(one, told.name(whom), kin)
        else:
            raise _NotReadError(" ".join(words))
        told.last = ones[:1]
        return
    if (whose := _of_whose(told, after, late)) is not None and (named := _kin_at(late, whose[1])) is not None and named[2] == len(late):
        ones = [told.name(one) for one in told.names_in(before)]
        for one in ones:
            told.related(one, whose[0], named[0])
        told.last = ones[:1]
        return
    early = [one.lower() for one in before]
    if (whose := _of_whose(told, before, early)) is not None and (named := _kin_at(early, whose[1])) is not None and named[2] == len(early):
        for one in told.names_in(after):
            told.related(told.name(one), whose[0], named[0])
        told.last = [whose[0]]
        return
    raise _NotReadError(" ".join(words))


# ---- what is asked


def _asked(told: _Told, words: list[str]) -> tuple[_Kin, str] | tuple[str, str]:
    """The kin that is asked for and whose, or the two whose kinship is."""
    low = [one.lower() for one in words]
    if (at := next((at for at, one in enumerate(low) if one == "related"), None)) is not None and low[:2] == ["how", "is"] and low[at + 1:at + 2] == ["to"]:
        return told.name(words[2:at]), told.name(words[at + 2:])
    if low[:1] in (["what"], ["which"]) and "to" in low and low[1:3] in (["relation", "is"], ["is", "the"]) and "relation" in low[:4]:
        raise _NotReadError(" ".join(words))
    if low[:1] not in (["who"], ["what"], ["which"]) or len(low) < 4 or low[1] not in _IS:
        raise _NotReadError(" ".join(words))
    rest, late = words[2:], low[2:]
    while late and late[0] in _BESIDE | {"the", "a", "all"}:
        rest, late = rest[1:], late[1:]
    if (named := _kin_at(late, 0)) is not None and late[named[2]:named[2] + 1] == ["of"]:
        return named[0], told.name(rest[named[2] + 1:])
    if (whose := _of_whose(told, rest, late)) is not None and (named := _kin_at(late, whose[1])) is not None and named[2] == len(late):
        return named[0], whose[0]
    # "Who is Ann to Bo?"
    if low[0] == "who" and "to" in late:
        to = late.index("to")
        return told.name(rest[:to]), told.name(rest[to + 1:])
    raise _NotReadError(" ".join(words))


@functools.lru_cache(maxsize=1)
def _all_kin() -> tuple[tuple[str, _Kin], ...]:
    """Every word for kin the dictionary has whose steps can be told, the nearest kin first."""
    from core.language.what_a_word_names import _nouns

    nouns = _nouns()
    if nouns is None:
        return ()
    found: dict[str, _Kin] = {}
    stack = list(nouns.senses("relative")[:1])
    seen = set(stack)
    while stack:
        for below in nouns.points_at(stack.pop(), b"~", b"n"):
            if below in seen:
                continue
            seen.add(below)
            stack.append(below)
            word = nouns.words_at(below)[0].replace("_", " ")
            if word.islower() and (kin := _kin(word)) is not None:
                found.setdefault(word, kin)
    found |= {word: kin for word in ("father", "mother", "son", "daughter", "brother", "sister", "husband", "wife", "parent", "child") if (kin := _kin(word)) is not None}
    return tuple(sorted(found.items(), key=lambda one: (len(one[1].ways), not one[1].sex, len(one[0]))))


def _what_kin(family: Family, one: str, other: str) -> str:
    """The word for what ``one`` is to ``other``, one that tells the sex where that is known."""
    fits = [(word, kin) for word, kin in _all_kin() if one in family.reached(other, kin.ways)]
    if not fits:
        raise _NotReadError("how they are related")
    near = [(word, kin) for word, kin in fits if len(kin.ways) == len(fits[0][1].ways)]
    sex = family.sex.get(one, "")
    word = next((word for word, kin in near if kin.sex == sex), None) or next((word for word, kin in near if not kin.sex), None)
    if word is None:
        raise _NotReadError("a man or a woman")
    return word


def _listed(names: Sequence[str], text: str) -> str:
    """The names as the text wants a list written, or as anybody would say it."""
    names = sorted(names, key=str.casefold) if re.search(r"\balphabetical", text) else list(names)
    if re.search(r"\bcomma[ -]separated\b|\bseparated by commas\b", text):
        return ", ".join(names)
    return " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else names[0]


def _words(sentence: str) -> list[str]:
    return re.findall(r"['’]s\b|\d+|[^\W\d_]+(?:-[^\W\d_]+)*|[^\w\s]", re.sub(r"[.?!]+$", "", sentence.strip()))


@functools.lru_cache(maxsize=8)
def asked_who_is_kin(text: str) -> KinFound | None:
    """Who is that kin of whom, by what ``text`` tells of who is whose; None where it does not tell it, or a word of it is not read."""
    from core.language.how_a_reply_is_to_be_written import only_says_how_to_write_it
    from core.runtime.structured_input import literal_sentence_segments

    if text.count("?") != 1:
        return None
    told, asked, at, span = _Told(), None, 0, (0, 0)
    try:
        for sentence in literal_sentence_segments(text):
            at = text.index(sentence, at)
            if sentence.rstrip().endswith("?"):
                asked, span = _words(sentence), (at, at + len(sentence))
            elif asked is None:
                _take(told, _words(sentence))
            elif not only_says_how_to_write_it(sentence):
                return None
            at += len(sentence)
        if asked is None or told.said < 2:
            return None
        told.family.check()
        what, whom = _asked(told, asked)
        family = told.family
        if whom not in family.everybody():
            return None
        if isinstance(what, str):
            word = _what_kin(family, what, whom)
            whose = "your" if whom == "you" else f"{told.names[whom]}'s"
            return KinFound(((span, f"{'You are' if what == 'you' else told.names[what] + ' is'} {whose} {word}."),))
        those = [one for one in family.everybody() if one in family.reached(whom, what.ways)]
        if what.sex:
            if any(one not in family.sex for one in those):
                return None  # whether it is an uncle or an aunt was not told
            those = [one for one in those if family.sex[one] == what.sex]
    except (_NotReadError, CannotBeError):
        return None
    return KinFound(((span, _listed([told.names[one] for one in those], text) + "."),)) if those else None
