"""Who a question asks about, from the pages read for it: "who painted Guernica" comes to "Pablo Picasso".

What a look-up quotes is for somebody to read, and no later step can be asked about it. "Look up who painted Guernica and tell
me when he died" needs the name before its second question can be put at all.

Each sentence about the thing is read for what it says was done, by whom and to what (core/language/who_did_what.py), so
"Guernica was painted by Pablo Picasso" and "Pablo Picasso, who painted Guernica" count as the same statement. The name can pass
to another step when two pages state it in their own words. Reported speech, speculation and competing names leave it open.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urldefrag

__all__ = ["put_as_said", "who_it_was", "who_the_pages_say"]

#: How many pages have to say so.
_PAGES = 2
#: How many places a page names the thing are read, and how far either side of one where a line is long.
_PLACES, _ROUND = 40, 400
#: What the thing asked about is called while a sentence is read for its parts. A title can be any words at all, and her grammar
#: would look for an act in "Gone with the Wind". A name it has met leaves the rest of the sentence as it was.
_STAND_IN = "Xanadu"
_SOMEBODY = "Somebody"


def put_as_said(asked: str) -> str | None:
    """A question that asks who, said as a statement with {} where the name goes. None where it asks something else."""
    from core.language.english_grammar import parse

    read = parse(str(asked or "").strip().rstrip("?").strip())
    who = [word for word in read if word.tag_ == "WP" and word.lemma_.casefold() in ("who", "whom")] if read is not None else []
    if len(who) != 1 or "{" in read.text or "}" in read.text:
        return None
    who, = who
    does = next((above for above in who.ancestors if above.pos_ in ("VERB", "AUX")), None)
    if does is None:
        return None
    subject = next((word for word in does.children if word.dep_ in ("nsubj", "nsubjpass") and word != who), None)
    if subject is None and who.i == 0:
        # All of it but who, whatever her grammar makes of a title in it: "who wrote Gone with the Wind".
        return f"{{}} {_as_written(read[1:])}."
    rest = [word for word in sorted(does.subtree, key=lambda word: word.i)
            if word != who and not (word.is_punct and word.i == does.right_edge.i)]
    if subject is None:
        return f"{{}} {_as_written(rest)}."
    # "Who was the architect of it" asks it the other way round: "the architect of it was {}". "Did" is said by the verb.
    theirs = list(subject.subtree)
    after = [word for word in rest if word not in theirs and not (word.lemma_ == "do" and word.dep_ == "aux")]
    return f"{_as_written(theirs)} {_as_written(after)} {{}}."


def _as_written(words: Iterable[Any]) -> str:
    return "".join(word.text_with_ws for word in words).strip()


@dataclass(frozen=True, slots=True)
class _Asked:
    """What a question asks who did: the word for it, whether that is a noun, how it was done, and what it was done to."""

    act: str
    noun: bool
    how: frozenset[str]
    thing: str

    def is_said_by(self, doing: Any) -> bool:
        if self.noun:
            return doing.act.pos_ in ("NOUN", "PROPN") and doing.act.lemma_.casefold() == self.act
        return doing.is_doing(self.act) and doing.how == self.how


def _what_is_asked(asked: str) -> _Asked | None:
    from core.language.english_grammar import parse

    form = put_as_said(asked)
    read = parse(form.format(_SOMEBODY)) if form is not None else None
    if read is None:
        return None
    if form.startswith("{} "):
        # The thing is all that follows the act, whatever her grammar makes of the words of a title.
        act = next((word for word in read[1:] if word.pos_ in ("VERB", "AUX")), None)
        if act is None or act.pos_ == "AUX":
            return None
        noun, how, thing = False, frozenset(word.lower_ for word in read[1:act.i]), read[act.i + 1:].text
    else:
        theirs = next((word for word in read if word.dep_ in ("nsubj", "nsubjpass")), None)
        somebody = next((word for word in read if word.text == _SOMEBODY), None)
        if theirs is None or somebody is None:
            return None
        if somebody.head.dep_ == "agent" and theirs.head == somebody.head.head:   # "the museum was designed by Somebody"
            act, noun, thing = theirs.head, False, read[theirs.left_edge.i:theirs.right_edge.i + 1].text
        else:                                                                     # "the architect of the museum was Somebody"
            of = next((one for one in theirs.children if one.dep_ == "prep" and one.lower_ == "of"), None)
            if of is None or theirs.head.lemma_ != "be":
                return None
            act, noun, thing = theirs, True, read[of.i + 1:of.right_edge.i + 1].text
        how = frozenset()
    thing = thing.strip().rstrip(".").strip()
    words = parse(thing)
    # "Who painted it" names nothing to look for in a page.
    if not words or all(word.pos_ == "PRON" or not word.is_alpha and not word.like_num for word in words):
        return None
    return _Asked(act.lemma_.casefold(), noun, how, thing)


def _named_as(thing: str) -> re.Pattern[str]:
    """Where a page names ``thing``, with or without "the" and the marks round a title. A small word inside the name may be left out:
    "the Guggenheim Museum in Bilbao" is the Guggenheim Museum Bilbao."""
    from core.language.english_grammar import parse

    small = {word.lower_ for word in parse(thing) or () if word.pos_ == "ADP"}
    words = re.findall(r"\w+", re.sub(r"[’']s\b", " s", thing))
    if len(words) > 1 and words[0].casefold() in ("the", "a", "an"):
        words = words[1:]
    said = ""
    for at, word in enumerate(words):
        one = (r"[\W_]{1,3}" if at else "") + re.escape(word)
        said += f"(?:{one})?" if 0 < at < len(words) - 1 and word.casefold() in small else one
    return re.compile(rf"(?:\b(?:the|a|an)\s+)?[\"“”‘’'*_]*(?<!\w){said}(?!\w)[\"“”’'*_]*", re.IGNORECASE)


def _round_it(text: str, named: re.Pattern[str]) -> Iterator[str]:
    """The line each naming of the thing stands in, or as much of a long one as is near it, without the marks of footnotes."""
    seen: set[str] = set()
    for place in named.finditer(text):
        low = max(text.rfind("\n", 0, place.start()) + 1, place.start() - _ROUND)
        end = text.find("\n", place.end())
        high = min(end if end >= 0 else len(text), place.end() + _ROUND)
        if low and text[low - 1] != "\n" and (cut := re.search(r"[.!?]\s+", text[low:place.start()])) is not None:
            low += cut.end()
        said = re.sub(r"\[\s*\d+\s*\]", "", re.sub(r"\s+", " ", text[low:high]))
        said = re.sub(r"\s+([,.;:)])", r"\1", said).strip()
        if said and said not in seen:
            seen.add(said)
            yield said
        if len(seen) >= _PLACES:
            return


def _people_in(sentence: str) -> list[str]:
    from core.language.english_grammar import whole

    read_names = whole()
    if read_names is None:
        return []
    return list(dict.fromkeys(name for one in read_names(sentence).ents if one.label_ == "PERSON"
                              if (name := one.text.removesuffix("'s").removesuffix("’s").strip(" ,.;:()[]\"'"))))


def _named_at(word: Any) -> str | None:
    """The person whose name ``word`` stands in, the longest where one name is written inside another. A surname alone, in a
    sentence that gives a person's whole name with it, is a name too."""
    sentence = word.sent.text
    at = word.idx - word.sent.start_char
    held = [name for name in _people_in(sentence) if _STAND_IN not in name
            and any(place.start() <= at < place.end() for place in re.finditer(re.escape(name), sentence))]
    if not held and word.pos_ == "PROPN" and any(name.split()[-1] == word.text for name in _people_in(sentence)):
        return word.text
    return max(held, key=len, default=None)


def _who_did_it(passage: str, asked: _Asked, named: re.Pattern[str]) -> Iterator[tuple[str, str]]:
    """Each person the passage itself says did what is asked, with the sentence that says it."""
    from core.language.english_grammar import parse
    from core.language.who_did_what import doings_in, said_by_itself

    text, at, stands = "", 0, set()
    for place in named.finditer(passage):
        text += passage[at:place.start()]
        stands.add(len(text))
        text, at = text + _STAND_IN, place.end()
    read = parse(text + passage[at:])
    for doing in doings_in(read) if read is not None else ():
        if not asked.is_said_by(doing) or not any(word.idx in stands for word in doing.words_for_what()):
            continue
        doers = doing.words_for_who()
        # "Pierre and Marie Curie discovered it": no one person did.
        if not said_by_itself(doing) or any(one.dep_ == "conj" for word in doers for one in word.children):
            continue
        name = next((name for word in doers if word.idx not in stands and (name := _named_at(word)) is not None), None)
        if name is not None:
            yield name, doing.act.sent.text.strip()


def _plain(name: str) -> tuple[str, ...]:
    return tuple(word for word in re.sub(r"[^\w\s-]", " ", name).casefold().split() if len(word) > 1)


def _one_person(one: tuple[str, ...], other: tuple[str, ...]) -> bool:
    """Whether two names can be one person's: the same, or the longer is the shorter with more given names. A bare surname is
    nobody's in particular."""
    short, long = sorted((one, other), key=len)
    return short == long or (len(short) > 1 and short[-1] == long[-1] and set(short) <= set(long))


def _in_full(name: tuple[str, ...], text: str) -> tuple[str, ...]:
    """A bare surname with the given names its own page has for it, where the page names one person of that surname."""
    if len(name) != 1:
        return name
    whole: set[tuple[str, ...]] = set()
    for place, _at in zip(re.finditer(rf"(?<!\w){re.escape(name[0])}(?!\w)", text, re.IGNORECASE), range(_PLACES), strict=False):
        near = text[max(0, place.start() - 60):place.end() + 10]
        whole |= {full for one in _people_in(near) if len(full := _plain(one)) > 1 and full[-1] == name[0]}
    longest = [one for one in whole if not any(one != other and len(other) > len(one) and _one_person(one, other) for other in whole)]
    return longest[0] if len(longest) == 1 else name


@dataclass(slots=True)
class _Somebody:
    key: tuple[str, ...]
    called: str
    pages: set[str] = field(default_factory=set)


def who_it_was(asked: str, read_on: Sequence[tuple[str, str]]) -> str | None:
    """The one person the pages in ``read_on``, each (which page, what it says), say did what ``asked`` asks. None where they say it
    of nobody or of more than one, or it cannot be read now. Not on her event loop."""
    what = _what_is_asked(asked)
    if what is None:
        return None
    named = _named_as(what.thing)
    texts: dict[str, str] = {}
    for page, text in read_on:
        if page:
            texts[page] = f"{texts.get(page, '')}\n{text}"
    told: dict[str, str] = {}
    people: list[_Somebody] = []
    for page, text in texts.items():
        for passage in _round_it(text, named):
            for name, sentence in _who_did_it(passage, what, named):
                # The same sentence on a second page is the first one copied.
                if told.setdefault(sentence.casefold(), page) != page or not _plain(name):
                    continue
                key = _in_full(_plain(name), text)
                one = next((one for one in people if _one_person(key, one.key)), None)
                if one is None:
                    people.append(one := _Somebody(key, name))
                one.pages.add(page)
                one.key, one.called = max(one.key, key, key=len), max(one.called, name, key=len)
    # A bare surname is not counted for a person named in full elsewhere, nor against them.
    people = [one for one in people if len(one.key) > 1 or not any(other.key[-1] == one.key[0] for other in people if other is not one)]
    return people[0].called if len(people) == 1 and len(people[0].pages) >= _PAGES else None


def _page(row: Mapping[str, Any]) -> str:
    if row.get("fetched") is True and row.get("resolved_url"):
        return urldefrag(str(row.get("canonical_url") or row["resolved_url"]))[0]
    if row.get("source") and type(row.get("doc_id")) is int:
        return f"corpus:{row['source']}:{row['doc_id']}"
    return ""


def who_the_pages_say(asked: str, result: Any) -> str:
    """The person ``asked`` asks after, from the result of a search for it. Raises ``ValueError`` where its pages do not agree on
    one."""
    if not isinstance(result, Mapping) or result.get("ok", result.get("success")) is not True:
        raise ValueError("the step did not give a result that did what it was asked")
    name = who_it_was(asked, [(page, str(row.get("text") or row.get("snippet") or ""))
                              for row in result.get("chunks") or result.get("results") or ()
                              if isinstance(row, Mapping) and (page := _page(row))])
    if name is None:
        raise ValueError(f"the pages read do not agree on {asked}")
    return name
