"""Who has what after everything a text says happened, read from its words for the engine that works it through.

"Ana gets the red cup, Ben gets the blue cup, and Cy gets the green cup. Then Ana and Cy swap cups. Then Ben hands Cy his cup. At the
end, who has the red cup?" gives what each one holds, the changes in the order they came, and what is asked.

- What a change does is the dictionary's to say: a verb that shares a sense with "exchange" swaps, one that shares a sense with
  "hand" or "lend" gives, one under "get" or "steal" takes, and one with no sense outside thought, speech, feeling and perception
  moves nothing (core/language/what_a_word_names.py).
- A change may be given a name ("call this Move 3") and be told again by it ("Move 3 is repeated").
- Every sentence after the holdings has to be read to its last word, since any of them could move something. One that was not leaves
  the question to somebody else. A sentence over the whole stretch ("as the evening goes on, they trade cups") tells that there are
  changes and not which, and those follow it.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from core.language.options_offered import Offered, options_offered

__all__ = ["Happened", "Wanted", "what_happened"]

_ALSO = frozenset({"then", "both", "also", "again", "now", "next", "finally", "first", "later", "afterwards", "afterward", "eventually",
                   "lastly", "second", "third"})
_OF_ONE = frozenset({"their", "his", "her", "its", "the", "a", "an", "own", "two", "respective"})
#: A sentence with one of these can hold back, turn round or make conditional what it says.
_HOLDS_BACK = frozenset({"if", "unless", "when", "whenever", "before", "earlier", "previously", "until", "except", "instead", "without", "not",
                         "n't", "never", "almost", "nearly", "but", "however", "although", "only", "back", "every", "each", "would", "could",
                         "might", "may"})
_EVERYBODY = frozenset({"everyone", "everybody", "all", "both", "any", "anyone", "somebody", "someone", "once", "twice"})
_LAST = frozenset({"end", "finish", "close", "conclusion"})
_AT_FIRST = frozenset({"start", "beginning", "outset"})


@dataclass(frozen=True, slots=True)
class Wanted:
    """One question: where it is, what one holds or who holds a thing or both, when, and the words to answer it in."""

    span: tuple[int, int]
    who: str
    what: str
    when: str | int
    stem: str

    def answered(self, came_to: Sequence[str], offered: Offered | None) -> str:
        if self.who and self.what:
            told = f"{self.who} {'has' if came_to == ['yes'] else 'does not have'} {self.what}"
        elif self.who:
            told = f"{self.stem} {' and '.join(came_to)}" if came_to else f"{self.who} has nothing"
        else:
            told = f"{' and '.join(came_to)} {'has' if len(came_to) == 1 else 'have'} {self.what}" if came_to else f"Nobody has {self.what}"
        option = offered.that_says(came_to[0]) if offered is not None and len(came_to) == 1 else None
        return f"{told}." if option is None else f"{told}, which is option ({option.label})."


@dataclass(slots=True)
class Happened:
    held: list[dict[str, Any]] = field(default_factory=list)
    changes: list[list[Any]] = field(default_factory=list)
    wanted: list[Wanted] = field(default_factory=list)
    premises: list[str] = field(default_factory=list)
    offered: Offered | None = None

    def problem(self) -> dict[str, Any]:
        return {"held": self.held, "changes": self.changes,
                "asked": [{"who": one.who, "what": one.what, "when": one.when} for one in self.wanted]}


def _does(verb: Any) -> str | None:
    """What a verb does to what is held: "swap", "give", "take", or "none" where it moves nothing."""
    from core.language.what_a_word_names import an_act_of, only_of_the_mind

    name = verb.lemma_.lower()
    if an_act_of(name, most=0, swap=0, exchange=0):
        return "swap"
    if an_act_of(name, most=0, hand=0, give=2, lend=1):
        return "give"
    if only_of_the_mind(name):
        return "none"
    return "take" if an_act_of(name, most=1, get=0, steal=0, take=3) else None


def _is_having(verb: Any) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb.lemma_.lower(), most=0, have=0, own=0, hold=1))


def _says_happens_again(verb: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(verb, most=0, repeat=1, recur=0))


def _plain(words: str) -> str:
    return re.sub(r"^(?:the|an?)\s+", "", " ".join(words.casefold().split()))


def _written(tokens: Sequence[Any]) -> str:
    return tokens[0].doc.text[tokens[0].idx:tokens[-1].idx + len(tokens[-1].text)] if tokens else ""


class _Told:
    """The text so far: who holds what, the word for how they hold it, and the names its changes were given."""

    def __init__(self) -> None:
        self.happened = Happened()
        self.how: list[str] = []
        self.verb = ""
        self.things: dict[str, str] = {}
        self.kinds: set[str] = set()
        self.names: dict[tuple[str, ...], int] = {}
        self.ambiguous_names: set[tuple[str, ...]] = set()

    # ── what each one holds ──────────────────────────────────────────────────

    def holdings(self, tokens: Sequence[Any]) -> bool:
        """Reads "Ana has the red cup, Ben has the blue cup, and Cy has the green cup", after a colon where there is one."""
        colon = next((at for at, one in enumerate(tokens) if one.text == ":"), -1)
        said = [one for one in tokens[colon + 1:] if one.text not in ('"',)]
        while said and said[-1].text in ".;":
            said.pop()
        verb = next((at for at, one in enumerate(said) if one.pos_ in ("AUX", "VERB")), 0)
        if not 0 < verb < 5 or not all(one.text[:1].isupper() for one in said[:verb]):
            return False
        first = said[verb].lower_
        # A clause begins where a name is followed by the first clause's verb, after a mark or "and".
        starts = [0]
        for at in range(1, len(said) - 1):
            if said[at - 1].text in ",;" or said[at - 1].lower_ == "and":
                stop = at
                while stop < len(said) and said[stop].text[:1].isupper() and stop - at < 4 and said[stop].lower_ != first:
                    stop += 1
                if at < stop < len(said) and said[stop].lower_ == first:
                    starts.append(at)
        clauses = []
        for start, stop in zip(starts, [*starts[1:], len(said)], strict=True):
            clause = said[start:stop]
            while clause and (clause[-1].text in ",;" or clause[-1].lower_ == "and" and stop < len(said)):
                clause.pop()
            at = next((place for place, one in enumerate(clause) if one.lower_ == first and place), None)
            if at is None:
                return False
            clauses.append((clause[:at], clause[at:]))
        how = 0
        while all(len(rest) > how + 1 and rest[how].lower_ == clauses[0][1][how].lower_ for _, rest in clauses) and (
                clauses[0][1][how].pos_ in ("AUX", "VERB", "ADP", "PART")):
            how += 1
        verbs = [one for one in clauses[0][1][:how] if one.pos_ in ("AUX", "VERB")]
        if not verbs or len(clauses) < 2 and not _is_having(verbs[-1]) or self.how and [one.lower_ for one in clauses[0][1][:how]] != self.how:
            return False
        for name, rest in clauses:
            who, what = _written(name), _written(rest[how:])
            if any(who == one["who"] for one in self.happened.held) or not what:
                return False
            self.happened.held.append({"who": who, "what": [what]})
            self.things.setdefault(_plain(what), what)
        self.how, self.verb = [one.lower_ for one in clauses[0][1][:how]], verbs[-1].lemma_.lower()
        self.kinds |= {one.lemma_.lower() for one in tokens[:colon + 1] if one.pos_ in ("NOUN", "PROPN")}
        self.kinds |= {rest[-1].lemma_.lower() for _, rest in clauses if rest[-1].pos_ in ("NOUN", "ADJ")}
        return True

    def _somebody(self, tokens: Sequence[Any], at: int) -> tuple[str, int] | None:
        for one in sorted(self.happened.held, key=lambda one: -len(one["who"])):
            words = one["who"].split()
            if [token.text for token in tokens[at:at + len(words)]] == words:
                return one["who"], at + len(words)
        return None

    def _names_somebody(self, tokens: Sequence[Any]) -> bool:
        return any(self._somebody(tokens, at) for at in range(len(tokens)))

    # ── what happened ────────────────────────────────────────────────────────

    def _is_one_of_them(self, noun: Any) -> bool:
        from core.language.what_a_word_names import name_one_thing, names_a_kind_of

        word = noun.lemma_.lower()
        return any(word == kind or name_one_thing(word, kind) or names_a_kind_of(word, kind) or names_a_kind_of(kind, word) for kind in self.kinds)

    def _thing(self, tokens: Sequence[Any]) -> str | None:
        """The thing ``tokens`` name: one that somebody holds, by its own name, or "" for "his cup", the only one he has."""
        if (known := self.things.get(_plain(_written(tokens)))) is not None:
            return known
        said = [one for one in tokens if one.lower_ not in _OF_ONE]
        return "" if len(said) == 1 and len(tokens) > 1 and self._is_one_of_them(said[0]) else None

    def change(self, tokens: Sequence[Any]) -> list[Any] | None:
        """The change a sentence tells, or None where any word of it is left over."""
        if any(one.lower_ in _HOLDS_BACK for one in tokens):
            return None
        at = 0
        while at < len(tokens) and (tokens[at].lower_ in _ALSO or tokens[at].text == "," or tokens[at].lower_ in ("after", "that") and at < 3):
            at += 1
        rest = list(tokens[at:])
        if not rest:
            return None
        if (told := self._told_again(rest)) is not None:
            return told
        if rest[0].lower_ == "nothing" and len(rest) > 1 and self._happens(rest[1]):
            return ["none"]
        first = self._somebody(rest, 0)
        if first is None:
            return None
        one, at = first
        other = None
        if at < len(rest) and rest[at].lower_ in ("and", "&"):
            if (second := self._somebody(rest, at + 1)) is None:
                return None
            other, at = second
        while at < len(rest) and rest[at].lower_ in _ALSO:
            at += 1
        if at >= len(rest):
            return None
        kind, left = _does(rest[at]), [one for one in rest[at + 1:] if one.lower_ not in _ALSO]
        if kind == "swap":
            return self._swap(one, other, left)
        if kind == "none":
            return ["none"] if not any(_does(word) not in ("none", None) for word in left if word.pos_ == "VERB") else None
        if other is not None or kind is None:
            return None
        return self._handed(one, left) if kind == "give" else self._taken(one, left)

    def _happens(self, verb: Any) -> bool:
        from core.language.what_a_word_names import an_act_of

        return bool(an_act_of(verb.lemma_.lower(), most=0, happen=0))

    def _told_again(self, rest: Sequence[Any]) -> list[Any] | None:
        for name, at in sorted(self.names.items(), key=lambda one: -len(one[0])):
            low = tuple(one.lower_ for one in rest)
            for start in range(len(low) - len(name) + 1):
                if low[start:start + len(name)] != name:
                    continue
                around = [one for one in (*rest[:start], *rest[start + len(name):]) if one.lower_ not in ("is", "they", "once", "more", "again")]
                if len(around) == 1 and (_says_happens_again(around[0].lemma_.lower()) or "again" in low and self._happens(around[0])):
                    return ["again", at]
                return None
        return None

    def _swap(self, one: str, other: str | None, left: Sequence[Any]) -> list[Any] | None:
        with_at = next((at for at, word in enumerate(left) if word.lower_ == "with"), len(left))
        what, whom = left[:with_at], left[with_at + 1:]
        if whom:
            if other is None:
                found = self._somebody(whom, 0)
                if found is None or found[1] != len(whom):
                    return None
                other = found[0]
            elif [word.lower_ for word in whom] not in (["each", "other"], ["one", "another"]):
                return None
        said = [word for word in what if word.lower_ not in _OF_ONE]
        if other is None or len(said) > 1 or said and not self._is_one_of_them(said[0]):
            return None
        return ["swap", one, other]

    def _handed(self, one: str, left: Sequence[Any]) -> list[Any] | None:
        if not left:
            return None
        if (first := self._somebody(left, 0)) is not None:
            whom, thing = first[0], self._thing(left[first[1]:]) if left[first[1]:] else None
        else:
            to = max((at for at, word in enumerate(left) if word.lower_ == "to"), default=-1)
            found = self._somebody(left, to + 1) if to > 0 else None
            if found is None or found[1] != len(left):
                return None
            whom, thing = found[0], self._thing(left[:to])
        return None if thing is None else ["give", one, whom, thing]

    def _taken(self, one: str, left: Sequence[Any]) -> list[Any] | None:
        came = max((at for at, word in enumerate(left) if word.lower_ == "from"), default=-1)
        if came > 0:
            found = self._somebody(left, came + 1)
            thing = self._thing(left[:came])
            return None if found is None or found[1] != len(left) or thing is None else ["give", found[0], one, thing]
        found = self._somebody(left, 0)
        if found is None or found[1] >= len(left) or left[found[1]].text not in ("'s", "’s", "'", "’"):
            return None
        said = left[found[1] + 1:]
        thing = self.things.get(_plain(_written(said))) if said else None
        if thing is None and not (len(said) == 1 and self._is_one_of_them(said[0])):
            return None
        return ["give", found[0], one, thing or ""]

    def named(self, tokens: Sequence[Any]) -> tuple[str, ...] | None:
        """The name words in brackets give what was just told: "(let's call it Move 3)", "(this is Move 3)"."""
        from core.language.what_a_word_names import gives_a_name

        for at, one in enumerate(tokens):
            if gives_a_name(one.lemma_.lower()) and one.pos_ in ("VERB", "AUX") and at + 2 < len(tokens) and tokens[at + 1].lower_ in ("it", "this", "that"):
                return tuple(word.lower_.rstrip(")") for word in tokens[at + 2:])
        if len(tokens) > 2 and tokens[0].lower_ in ("this", "that") and tokens[1].lower_ == "is":
            return tuple(word.lower_.rstrip(")") for word in tokens[2:])
        return None

    # ── what is asked ────────────────────────────────────────────────────────

    def question(self, tokens: Sequence[Any], span: tuple[int, int]) -> Wanted | None:
        rest = [one for one in tokens if one.text not in ("?", ".", "…", "_", "__", "___")]
        when, rest = _when(rest, self.names)
        if not rest:
            return None
        if (found := self._somebody(rest, 0)) is not None and self._how_they_hold(rest[found[1]:]):
            return Wanted(span, found[0], "", when, _written([one for one in rest if one.lower_ not in ("the", "a", "an")]))
        low = rest[0].lower_
        if low == "who":
            for at in range(1, len(rest)):
                if self._how_they_hold(rest[1:at + 1]) and (thing := self.things.get(_plain(_written(rest[at + 1:])))) is not None:
                    return Wanted(span, "", thing, when, "")
            return None
        if low in ("does", "did") and (found := self._somebody(rest, 1)) is not None:
            for at in range(found[1], len(rest)):
                if self._how_they_hold(rest[found[1]:at + 1]) and (thing := self.things.get(_plain(_written(rest[at + 1:])))) is not None:
                    return Wanted(span, found[0], thing, when, "")
            return None
        if low in ("what", "which"):
            at = 1
            while at < len(rest) and (rest[at].lower_ in _OF_ONE or rest[at].pos_ == "NOUN" and self._is_one_of_them(rest[at])):
                at += 1
            if at < len(rest) and rest[at].pos_ == "AUX" and (found := self._somebody(rest, at + 1)) is not None and (
                    self._how_they_hold(rest[found[1]:])):
                return Wanted(span, found[0], "", when, f"{found[0]} has")
        return None

    def _how_they_hold(self, said: Sequence[Any]) -> bool:
        """Whether ``said`` is the text's own way of holding ("is dancing with"), or a plain one ("has", "ends up with")."""
        words = [one for one in said if one.lower_ not in ("the", "a", "an")]
        low = [one.lower_ for one in words]
        if not words:
            return False
        if low == self.how or low == [one for one in self.how if one not in ("is", "are", "was")]:
            return True
        verbs = [one for one in words if one.pos_ in ("VERB", "AUX")]
        others = [one.lower_ for one in words if one not in verbs]
        if len(verbs) == 1 and verbs[0].lemma_.lower() == "end" and others == ["up", "with"]:
            return True
        return len(words) == len(verbs) and (_is_having(verbs[-1]) or verbs[-1].lemma_.lower() == self.verb)


def _when(tokens: Sequence[Any], names: dict[tuple[str, ...], int]) -> tuple[str | int, list[Any]]:
    """Which moment a question is about, and its words without the phrase that says so. "" where that phrase was not read."""
    rest = list(tokens)
    comma = next((at for at, one in enumerate(rest) if one.text == ","), None)
    for phrase, left in ((rest[:comma], rest[comma + 1:]) if comma is not None else ([], rest), _trailing(rest)):
        lemmas = {one.lemma_.lower() for one in phrase}
        if phrase and phrase[0].lower_ in {"before", "after"}:
            referenced = tuple(one.lower_ for one in phrase[1:])
            if referenced[:1] == ("the",) and referenced not in names:
                referenced = referenced[1:]
            if referenced in names:
                return names[referenced] + (phrase[0].lower_ == "after"), left
            return "", []
        if phrase and lemmas & (_LAST | _AT_FIRST) and phrase[0].lower_ in ("at", "in", "by"):
            return ("end" if lemmas & _LAST else "start"), left
        if phrase and lemmas <= {"now", "finally"}:
            return "end", left
    return ("end", rest) if comma is None else ("", [])


def _trailing(tokens: list[Any]) -> tuple[list[Any], list[Any]]:
    at = next((at for at in range(len(tokens) - 1, 0, -1) if tokens[at].lower_ in ("after", "before")
               or tokens[at].lower_ in ("at", "in", "by", "now")
               and any(one.lemma_.lower() in _LAST | _AT_FIRST | {"now"} for one in tokens[at:at + 4])), None)
    return (tokens[at:], tokens[:at]) if at is not None else ([], tokens)


def _is_an_outline(tokens: Sequence[Any]) -> bool:
    """Whether a sentence speaks of the whole stretch: "throughout the evening ...", "as the game goes on, ...". One that says what
    everybody does in it is a change of its own, and no outline."""
    from core.language.what_a_word_names import an_act_of, says_it_goes_on

    if any(one.lower_ in _HOLDS_BACK | _EVERYBODY or one.pos_ == "NUM" for one in tokens):
        return False
    if tokens[0].lower_ in ("throughout", "during"):
        return True
    if tokens[0].lower_ not in ("as", "while"):
        return False
    opening = tokens[:next((at for at, one in enumerate(tokens) if one.text == ","), 0)]
    for at, one in enumerate(opening):
        # The parser takes "proceeds" for a noun after "the semester", so either will do for the last word before the comma.
        if one.pos_ == "VERB" or one.pos_ == "NOUN" and at == len(opening) - 1 and at > 1:
            whole = f"{one.lemma_} {opening[at + 1].lower_}" if at + 1 < len(opening) and opening[at + 1].pos_ in ("ADP", "ADV") else one.lemma_
            return any(says_it_goes_on(verb.lower()) and says_it_goes_on(verb.lower())[0] or an_act_of(verb.lower(), most=0, progress=1)
                       for verb in (whole, one.lemma_))
    return False


def _without_brackets(tokens: Sequence[Any]) -> tuple[list[Any], list[list[Any]]]:
    plain: list[Any] = []
    inside: list[list[Any]] = []
    depth = 0
    for one in tokens:
        if one.text == "(":
            depth += 1
            inside.append([])
        elif depth and one.text.endswith(")"):
            # "8)" can come as one token.
            depth -= 1
            if one.text != ")":
                inside[-1].append(one)
        else:
            (inside[-1] if depth else plain).append(one)
    return plain, inside


@functools.lru_cache(maxsize=8)
def what_happened(request: str) -> Happened | None:
    """What ``request`` says each one held, what happened then, and what it asks; None where a part that could matter was not read.
    What comes back is kept for the next that asks, and is not to be changed."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    offered = options_offered(request)
    # The options are no part of the story. Blanks in their place leave every other word where it was.
    plain = request if offered is None else request[:offered.span[0]] + re.sub(r"[^\n]", " ", request[slice(*offered.span)]) + request[offered.span[1]:]
    if len(re.findall(r"[.?!\n]", plain)) < 2 or (document := parse(plain)) is None:
        return None
    told = _Told()
    told.happened.offered = offered
    for sentence in sentences_by_their_marks(document):
        tokens = [one for one in sentence if not one.is_space]
        words = sentence.text.strip()
        if told.happened.wanted:
            # Nothing that comes after the question may be left unread, but for how the answer is to be written.
            if {one.lower_ for one in tokens} & {"answer", "reply", "respond"} and not told._names_somebody(tokens):
                continue
            return None
        body, inside = _without_brackets(tokens)
        while body and body[-1].text in ".!":
            body.pop()
        if not body:
            continue
        if not told.happened.changes and not (told.happened.held and len(told.happened.held) > 1 and told._names_somebody(body[:4]) and _does_any(body)) and (
                told.holdings(body)):
            told.happened.premises.append(words)
            continue
        if not told.happened.held:
            if any(one.lower_ in _HOLDS_BACK - {"each", "every", "only"} for one in body):
                return None
            told.happened.premises.append(words)
            continue
        change = told.change(body)
        if change is not None:
            names = [told.named(one) for one in inside]
            if None in names:
                return None
            told.happened.changes.append(change)
            position = len(told.happened.changes) - 1
            for name in set(names) - {None, ()}:
                if name in told.names:
                    told.names.pop(name)
                    told.ambiguous_names.add(name)
                elif name not in told.ambiguous_names:
                    told.names[name] = position
            told.happened.premises.append(words)
            continue
        ends = tokens[-1].text
        start = tokens[0].idx
        span = (start, start + len(words.rstrip(" .?!")))
        if ends not in ".!" and not inside and (wanted := told.question(body, span)) is not None and wanted.when != "":
            told.happened.wanted.append(wanted)
        elif _is_an_outline(body) and not told._names_somebody(body) and not told.happened.changes:
            told.happened.premises.append(words)
        else:
            return None
    if not (told.happened.changes and told.happened.wanted):
        return None
    if offered is not None:
        told.happened.premises.extend(line.strip() for line in request[slice(*offered.span)].splitlines() if line.strip())
    return told.happened


def _does_any(tokens: Sequence[Any]) -> bool:
    return any(_does(one) in ("swap", "give") for one in tokens if one.pos_ in ("VERB", "NOUN") and not one.text[:1].isupper())
