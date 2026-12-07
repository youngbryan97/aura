"""The steps a text tells its reader to take, in the order it gives them: a guide's instructions, or a person's own ("press
the plus, then pick the engine and set the depth to 24").

A step is a verb that puts an act to the one reading, read off the parse of the text by Universal Dependencies
(universal_dependencies.py), which marks each verb's mood and each pronoun's person:

- A verb in the imperative ("open a new tab", "please open Notes, then write it down"), not denied ("don't press
  Resign") and not said as the condition or purpose of another ("to start a game", "if you want to save it").
- An act put to "you" with a modal of what may or should be done ("you can click the board", "can you play a game").
  "You will see the settings" says what comes of a step; it is no step.
- A verb listed after a step, with no subject of its own ("can you play a game and tell me how it went").

Steps offered as a choice ("check out the board, play a game against the computer or start a puzzle") are one step:
read toward what the reader is doing, the one of them nearest it in meaning; read toward nothing, each in turn.

A step is its verb and what it acts on, in the text's own words: without who is to do it or how it was put ("you can",
"please"), when ("then", "first"), the other steps, or a clause of when, why or what comes of it hanging from it.
What it acts on keeps the words that say which one ("the card that says Play Chess").

The parse reads what a step is, so nothing here knows a word of any control, application or step. Two closed classes of
English are named: the modals that say what may or must be done, which the parse does not tell apart from those that
say what will be, and the coordinator that offers a choice, which it does not tell apart from one that adds. A text
that cannot be parsed gives no steps.
"""
from __future__ import annotations

import re
from typing import Any

from core.language.universal_dependencies import parse

__all__ = ["steps_in"]

#: The modals of what may or must be done. "You will see it" and "you would see it" say what comes of something, and
#: "you might miss it" what could; none is what to do.
_WHAT_MAY_BE_DONE = frozenset({"can", "could", "should", "must", "may", "ought", "need", "shall"})
#: How a verb stands as a clause of its own, and can be a step: the sentence's own verb, one of a list of them, or one
#: set beside another. A verb that completes another ("tell her to press it", "the card that says Play") is part of that
#: one's act.
_ITS_OWN = frozenset({"root", "conj", "parataxis"})
#: What hangs from a step and is no part of it: a clause of when, why or on what condition it is done, what is said
#: beside it, and who it is said to.
_BESIDE_IT = frozenset({"advcl", "parataxis", "discourse", "vocative", "list"})
#: What is said before a step's verb and is no part of the act: who is to do it and how it is put to them ("can you",
#: "please"), and when ("then", "first").
_SAID_BEFORE_IT = frozenset({"nsubj", "aux", "advmod", "cc", "mark", "punct", "discourse", "expl"})
#: The coordinator that offers what it joins as a choice, one of them to be taken, where "and" and "then" add one to
#: another.
_ONE_OF = frozenset({"or"})


def _relation(word: Any) -> str:
    return str(word.deprel or "").split(":")[0]


def _feats(word: Any) -> dict[str, str]:
    return dict(pair.split("=", 1) for pair in str(word.feats or "").split("|") if "=" in pair)


class _Sentence:
    """One parsed sentence, with each word's dependents to hand."""

    def __init__(self, sentence: Any) -> None:
        self.words = list(sentence.words)
        self.kids: dict[int, list[Any]] = {}
        for word in self.words:
            self.kids.setdefault(int(word.head), []).append(word)

    def of(self, word: Any) -> list[Any]:
        return self.kids.get(int(word.id), [])

    def subtree(self, word: Any) -> list[Any]:
        found, left = [], [word]
        while left:
            at = left.pop()
            found.append(at)
            left.extend(self.of(at))
        return sorted(found, key=lambda w: int(w.id))

    def subject(self, verb: Any) -> Any | None:
        return next((k for k in self.of(verb) if _relation(k) in ("nsubj", "csubj")), None)

    def denied(self, verb: Any) -> bool:
        return any(_feats(k).get("Polarity") == "Neg" for k in self.of(verb))

    def subordinate(self, verb: Any) -> bool:
        """Said as the condition, time or purpose of another act: it has a "to", "if" or "when" of its own."""
        return any(_relation(k) == "mark" for k in self.of(verb))

    def imperative(self, verb: Any) -> bool:
        return _feats(verb).get("Mood") == "Imp" or any(
            _relation(k) == "aux" and _feats(k).get("Mood") == "Imp" for k in self.of(verb))

    def put_to_the_reader(self, verb: Any) -> bool:
        if (verb.upos != "VERB" or _relation(verb) not in _ITS_OWN or self.denied(verb)
                or self.subordinate(verb)):
            return False
        subject = self.subject(verb)
        if subject is None:
            return self.imperative(verb)
        # Put to "you": a modal of what may or must be done, not one of what will come of it.
        return _feats(subject).get("Person") == "2" and any(
            _relation(k) == "aux" and k.xpos == "MD" and str(k.lemma or "").lower() in _WHAT_MAY_BE_DONE
            for k in self.of(verb))

    def steps(self) -> list[Any]:
        steps = {int(w.id) for w in self.words if self.put_to_the_reader(w)}
        # One of a list of acts, with no subject of its own, goes with the step it is listed after.
        for word in self.words:
            if (word.upos == "VERB" and _relation(word) == "conj" and int(word.head) in steps
                    and self.subject(word) is None and not self.denied(word) and not self.subordinate(word)):
                steps.add(int(word.id))
        return [w for w in self.words if int(w.id) in steps]

    def choices(self, steps: set[int]) -> list[set[int]]:
        """The steps offered as a choice: a step and those listed with it, where one of them is joined by "or"."""
        offered = []
        for word in self.words:
            if int(word.id) not in steps:
                continue
            listed = {int(k.id) for k in self.of(word) if _relation(k) == "conj" and int(k.id) in steps}
            together = [word, *(w for w in self.words if int(w.id) in listed)]
            if listed and any(_relation(k) == "cc" and str(k.lemma or "").lower() in _ONE_OF
                              for one in together for k in self.of(one)):
                offered.append({int(word.id), *listed})
        return offered


def _start(word: Any) -> int:
    return int(word.start_char if word.start_char is not None else word.parent.start_char)


def _end(word: Any) -> int:
    return int(word.end_char if word.end_char is not None else word.parent.end_char)


def _step_text(sentence: _Sentence, verb: Any, steps: set[int], text: str) -> str:
    """The step in the text's own words and spacing ("Wi-Fi", not "Wi - Fi")."""
    # Words written onto the verb with no space between are one word with it ("Right-click").
    one_word: set[int] = set()
    at = int(verb.id) - 1
    while at >= 1 and _end(sentence.words[at - 1]) == _start(sentence.words[at]):
        one_word.add(at)
        at -= 1
    skip: set[int] = set()
    for kid in sentence.of(verb):
        # A clause of when or why has a verb of its own; "as not junk" in "choose Mark as not junk" is a name.
        beside = _relation(kid) in _BESIDE_IT and (_relation(kid) != "advcl" or kid.upos in ("VERB", "AUX"))
        if beside or (int(kid.id) < int(verb.id) and _relation(kid) in _SAID_BEFORE_IT and int(kid.id) not in one_word):
            skip |= {int(w.id) for w in sentence.subtree(kid)}
    # Another step, wherever it hangs in this one's words, is its own.
    for word in sentence.subtree(verb):
        if word is not verb and int(word.id) in steps:
            skip |= {int(w.id) for w in sentence.subtree(word)}
    kept = [w for w in sentence.subtree(verb) if int(w.id) not in skip]
    while kept and kept[0].upos == "PUNCT":
        kept.pop(0)
    while kept and kept[-1].upos == "PUNCT":
        kept.pop()
    said = ""
    for before, word in zip([None, *kept[:-1]], kept, strict=True):
        if before is not None:
            if (_start(word), _end(word)) == (_start(before), _end(before)):
                continue  # two words written as one ("it's"), written once
            # Where words between two kept ones were left out, a space stands for them.
            said += text[_end(before):_start(word)] if int(word.id) == int(before.id) + 1 else " "
        said += text[_start(word):_end(word)]
    return " ".join(said.split())


#: What a path through an application's menus is written with: "File > Open Folder", "Settings › Privacy".
_ON_TO = re.compile(r"\s*(?:>|›|→|»)\s*")


def _one_press_each(step: str) -> list[str]:
    """A step that names a path through menus is one press of each item on it, in turn: "select File > Open Folder" is
    "select File", then "select Open Folder". Read whole, the first press opened the menu, the screen changed, and the
    step was taken as done before its last item was pressed. Where a part after the first begins with no letter, it is
    no path ("make sure the count > 5") and the step is left whole."""
    parts = [part for part in _ON_TO.split(step)]
    if len(parts) < 2 or not all(part[:1].isalpha() for part in parts[1:]) or not parts[0].strip():
        return [step]
    return [parts[0], *(_the_same_way(parts[0], part) for part in parts[1:])]


def _the_same_way(first: str, item: str) -> str:
    """``item`` put where the last thing the step ``first`` acts on stands, so it is done as that was: "Go to File" and
    "Settings" make "Go to Settings". The step's own first word and ``item`` where the parse gives no such thing."""
    for parsed in parse(first):
        sentence = _Sentence(parsed)
        verbs = sentence.steps()
        if not verbs:
            break
        things = [kid for kid in sentence.of(verbs[0]) if _relation(kid) in ("obj", "obl")]
        if not things:
            break
        own = [word for word in sentence.subtree(things[-1])
               if not (_relation(word) == "case" and int(word.head) == int(things[-1].id))]
        return first[:min(_start(word) for word in own)] + item
    return f"{first.split()[0]} {item}"


def steps_in(text: str, toward: str = "") -> list[str]:
    """The steps ``text`` tells its reader to take, in order, each in its own words; [] where it gives none. Each line
    is read on its own, as the writer laid it out. Of steps offered as a choice, the one nearest ``toward`` in meaning
    is taken, where it is given and her sense of what words mean can be had; else each is given in turn."""
    found: list[tuple[str, int | None]] = []
    offered: list[list[int]] = []
    for line in str(text or "").splitlines():
        if not line.strip():
            continue
        for parsed in parse(line):
            sentence = _Sentence(parsed)
            steps = sentence.steps()
            at = {int(w.id) for w in steps}
            choices = sentence.choices(at) if toward.strip() else []
            first = len(offered)
            offered.extend([] for _ in choices)
            for verb in steps:
                step = _step_text(sentence, verb, at, line)
                if not step:
                    continue
                among = next((first + n for n, one in enumerate(choices) if int(verb.id) in one), None)
                if among is not None:
                    offered[among].append(len(found))
                found.append((step, among))
    taken = _taken_of(toward, [[found[i][0] for i in one] for one in offered])
    return [press for at, (step, among) in enumerate(found)
            if among is None or taken.get(among) is None or offered[among][taken[among]] == at
            for press in _one_press_each(step)]


def _taken_of(toward: str, offered: list[list[str]]) -> dict[int, int | None]:
    """Of each choice of steps, the one nearest ``toward`` in meaning; none where the meaning cannot be had."""
    offered_now = [(n, one) for n, one in enumerate(offered) if len(one) > 1]
    if not offered_now:
        return {}
    from core.language.learned_matcher import embed_sentences

    flat = [step for _, one in offered_now for step in one]
    vectors = embed_sentences([toward, *flat])
    if len(vectors) != len(flat) + 1:
        return {}
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    near = matrix[1:] @ matrix[0]
    taken, at = {}, 0
    for n, one in offered_now:
        taken[n] = int(np.argmax(near[at:at + len(one)]))
        at += len(one)
    return taken
