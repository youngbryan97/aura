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

A heading names what the steps of its section do, as text marks it ("## Configure engines", core/search/page_text.py):
where the section under it gives steps, its own words are no step of their own. A heading with no steps under it is
read as any other line.

A path through menus ("open Start > Settings > Devices") stands for one thing however many words it has. Parsed as it
is written, each ">" ends a sentence, and its items are read as steps of their own ("Display Show grid") or as none. So
the parse is given each path as "it", one word that stands for one thing, and the step is given back in the text's own
words. A capitalised name elsewhere in a step is parsed as written: given as "it" too, it read "press Esc" and "select
Add device" rightly, but over 29,603 lines of guide pages as many headings became steps ("Spotify for Creators") and
"it" broke as many noun phrases ("the Google Chrome icon") as it mended.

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
#: The brackets that set what is in them beside what is said.
_OPENS, _CLOSES = frozenset("([{"), frozenset(")]}")
#: How plain text marks a heading and its level: as many "#" as the level, and a space.
_A_HEADING = re.compile(r"^(#{1,6}) (?=\S)")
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

    def set_off(self, subject: Any, verb: Any) -> bool:
        """Whether ``subject`` stands before ``verb`` with a comma between them."""
        return int(subject.id) < int(verb.id) and any(
            word.text == "," for word in self.words if int(subject.id) < int(word.id) < int(verb.id))

    def imperative(self, verb: Any) -> bool:
        return _feats(verb).get("Mood") == "Imp" or any(
            _relation(k) == "aux" and _feats(k).get("Mood") == "Imp" for k in self.of(verb))

    def put_to_the_reader(self, verb: Any) -> bool:
        if (verb.upos != "VERB" or _relation(verb) not in _ITS_OWN or self.denied(verb)
                or self.subordinate(verb)):
            return False
        subject = self.subject(verb)
        if subject is None or (self.imperative(verb) and self.set_off(subject, verb)):
            # Who or where it is said to, named before it and set off by a comma ("Sam, close the door", "Tools >
            # Options, tick Show grid"), is no subject that does it.
            return self.imperative(verb)
        # Put to "you": a modal of what may or must be done, not one of what will come of it. Asked what, where or how
        # of them, the asking word set before them ("What would you do?"), it is a question, not an act; set after the
        # act ("you can see where it is kept"), it is part of what is done.
        if _feats(subject).get("Person") != "2" or any(
                _feats(k).get("PronType") == "Int" and int(k.id) < int(subject.id) for k in self.of(verb)):
            return False
        modals = [k for k in self.of(verb) if _relation(k) == "aux" and k.xpos == "MD"]
        if any(str(k.lemma or "").lower() in _WHAT_MAY_BE_DONE for k in modals):
            return True
        # Any modal set before "you" asks the act of them ("Would you close the door?"), where "you would" says what
        # comes of something; but not where the act is another verb it takes ("Would you like to start it?"), which
        # offers a choice. LIVE 7 December 2026 "Would you play a new game ...?" gave her no act, and she asked
        # "How do I would you play ...?".
        return (any(int(k.id) < int(subject.id) for k in modals)
                and not any(_relation(k) == "xcomp" for k in self.of(verb)))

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


def _start_parsed(word: Any) -> int:
    return int(word.start_char if word.start_char is not None else word.parent.start_char)


def _end_parsed(word: Any) -> int:
    return int(word.end_char if word.end_char is not None else word.parent.end_char)


def _step_text(sentence: _Sentence, verb: Any, steps: set[int], text: str, back: Any = None) -> str:
    """The step in the text's own words and spacing ("Wi-Fi", not "Wi - Fi"). ``back`` takes a place in what was parsed
    to its place in ``text``, where a name was parsed as "it"."""
    back = back or (lambda at: at)

    def _start(word: Any) -> int:
        return back(_start_parsed(word))

    def _end(word: Any) -> int:
        return back(_end_parsed(word))

    # Words written onto the verb with no space between are one word with it ("Right-click").
    one_word: set[int] = set()
    at = int(verb.id) - 1
    while at >= 1 and _end(sentence.words[at - 1]) == _start(sentence.words[at]):
        one_word.add(at)
        at -= 1
    skip: set[int] = set()
    for kid in sentence.of(verb):
        # A clause of when or why has a verb of its own; "as not junk" in "choose Mark as not junk" is a name. What is
        # set in brackets is said beside the step ("choose Play (from the menu at the top)").
        said = sentence.subtree(kid)
        beside = (_relation(kid) in _BESIDE_IT and (_relation(kid) != "advcl" or kid.upos in ("VERB", "AUX"))) or (
            said[0].text in _OPENS and said[-1].text in _CLOSES)
        if beside or (int(kid.id) < int(verb.id) and _relation(kid) in _SAID_BEFORE_IT and int(kid.id) not in one_word):
            skip |= {int(w.id) for w in sentence.subtree(kid)}
    # Another step, wherever it hangs in this one's words, is its own.
    for word in sentence.subtree(verb):
        if word is not verb and int(word.id) in steps:
            skip |= {int(w.id) for w in sentence.subtree(word)}
    kept = [w for w in sentence.subtree(verb) if int(w.id) not in skip]
    while kept and kept[0].upos == "PUNCT":
        kept.pop(0)
    # A bracket closing one opened within the step is part of it ("add an engine (like the one you use)").
    while kept and kept[-1].upos == "PUNCT" and not (
            kept[-1].text in _CLOSES
            and sum(w.text in _OPENS for w in kept) >= sum(w.text in _CLOSES for w in kept)):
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
#: A path through menus as it stands in a sentence, its marks with a space each side.
_ON_TO_IN_A_SENTENCE = re.compile(r"\s(?:>|›|→|»)\s")
#: What a word may be written inside: quotes, brackets, and the marks that end a clause or a sentence.
_AROUND_A_WORD = "\"'‘’“”([{)]}.,;:!?"
#: Marks that end what was said before, so the word after them begins a sentence of its own.
_ENDS_A_SENTENCE = (".", "!", "?", ":")
#: What joins two words of one item of a path through menus ("Bluetooth & devices").
_JOINS_AN_ITEM = frozenset({"&", "+"})
#: What one path through menus is parsed as.
_ONE_THING = "it"


def _words(line: str) -> list[tuple[int, int, bool, bool, bool, bool]]:
    """Each word of ``line`` without the marks it is written inside: where it starts and ends, whether it is written
    with a capital or without one, and whether a mark stands before it or after it."""
    words = []
    for found in re.finditer(r"\S+", line):
        raw = found.group()
        own = raw.strip(_AROUND_A_WORD)
        start = found.start() + (raw.index(own) if own else 0)
        end = start + len(own)
        letter = own[:1].isalpha()
        words.append((start, end, letter and own[0].isupper(), letter and own[0].islower(),
                      not own or start > found.start(), not own or end < found.end()))
    return words


def _paths_held(line: str) -> tuple[str, Any]:
    """``line`` with each path through menus in it written as "it", and what takes a place in that back to its place
    in ``line``. A path runs from the item before its first mark to the one after its last ("open Start > Settings >
    Devices")."""
    words = _words(line)
    held_at: list[tuple[int, int]] = []
    # Its marks are one path while nothing but an item stands between them.
    paths: list[list[Any]] = []
    for mark in _ON_TO_IN_A_SENTENCE.finditer(line):
        between = line[paths[-1][-1].end():mark.start()] if paths else ""
        if paths and between.strip() and not re.search(r"[.,;:!?](?:\s|$)", between):
            paths[-1].append(mark)
        else:
            paths.append([mark])
    for path in paths:
        first = _the_item(words, line, path[0].start(), -1)
        last = _the_item(words, line, path[-1].end(), 1)
        if first is None or last is None:
            continue
        held_at.append((first[0], last[1]))
    held, places, at, moved = [], [], 0, 0
    for start, end in sorted(held_at):
        held.append(line[at:start])
        held.append(_ONE_THING)
        places.append((start + moved, start + moved + len(_ONE_THING), start, end))
        moved += len(_ONE_THING) - (end - start)
        at = end
    held.append(line[at:])

    def back(place: int) -> int:
        moved = 0
        for held_start, held_end, start, end in places:
            if place <= held_start:
                break
            if place < held_end:
                return start
            moved = end - held_end
        return place + moved

    return "".join(held), back


def _the_item(words: list[tuple[Any, ...]], line: str, at: int, way: int) -> tuple[int, int] | None:
    """The item of a path through menus that ends (``way`` -1) or begins (1) at ``at``: its words written with a capital,
    and those joined to them by "&". Read back from a mark, the item stops at the word that begins a sentence, so the
    step's own verb is no part of it ("Open Start > Settings" is "Start"); where that word is all there is, it is the
    item ("Settings > Privacy"). None where no such word stands there."""
    if way < 0:
        order = [n for n in range(len(words)) if words[n][1] <= at][::-1]
    else:
        order = [n for n in range(len(words)) if words[n][0] >= at]
    if not order or (words[order[0]][1] if way < 0 else words[order[0]][0]) != at:
        return None
    # An item's last word may be written without a capital where "&" joins it to the rest ("Bluetooth & devices").
    joined_on = way < 0 and len(order) > 2 and line[words[order[1]][0]:words[order[1]][1]] in _JOINS_AN_ITEM and (
        words[order[2]][2])
    if not (words[order[0]][2] or (joined_on and words[order[0]][3])):
        return None
    taken = [order[0]]
    for n in order[1:]:
        near = taken[-1]
        between = line[min(words[near][1], words[n][1]):max(words[near][0], words[n][0])]
        if not between.isspace():
            break
        joined = line[words[n][0]:words[n][1]] in _JOINS_AN_ITEM or line[words[near][0]:words[near][1]] in _JOINS_AN_ITEM
        if not (words[n][2] or joined) or (words[n][5] if way < 0 else words[n][4]):
            break
        taken.append(n)
    if way < 0 and len(taken) > 1:
        first = taken[-1]
        ahead = [w for w in words[:first] if w[2] or w[3]]
        if not ahead or not (words[first - 1][2] or words[first - 1][3]) or any(
                mark in line[words[first - 1][1]:words[first][0]] for mark in _ENDS_A_SENTENCE):
            taken.pop()
    span = sorted(taken)
    return words[span[0]][0], words[span[-1]][1]


def _one_press_each(step: str) -> list[str]:
    """A step that names a path through menus is one press of each item on it, in turn: "select File > Open Folder" is
    "select File", then "select Open Folder". Read whole, the first press opened the menu, the screen changed, and the
    step was taken as done before its last item was pressed. Where a part after the first begins with no letter, it is
    no path ("make sure the count > 5") and the step is left whole."""
    parts = [part for part in _ON_TO.split(step)]
    if len(parts) < 2 or not all(part[:1].isalpha() for part in parts[1:]):
        return [step]
    # Each later item stands where the first item stood, read off the words as the path was ("With Finder in front,
    # click Go > Downloads" is "... click Downloads"); where no first item can be read so, where the step acts.
    mark = _ON_TO.search(step)
    item = _the_item(_words(step), step, mark.start(), -1) if mark else None
    if item is None and not parts[0].strip():
        return [step]
    return [parts[0], *((step[:item[0]] + part) if item is not None else _the_same_way(parts[0], part)
                        for part in parts[1:])]


def _the_same_way(first: str, item: str) -> str:
    """``item`` put where the last thing the step ``first`` acts on stands, so it is done as that was: "Go to File" and
    "Settings" make "Go to Settings". The step's own first word and ``item`` where the parse gives no such thing."""
    held, back = _paths_held(first)
    for parsed in parse(held):
        sentence = _Sentence(parsed)
        verbs = sentence.steps()
        if not verbs:
            break
        things = [kid for kid in sentence.of(verbs[0]) if _relation(kid) in ("obj", "obl")]
        if not things:
            break
        own = [word for word in sentence.subtree(things[-1])
               if not (_relation(word) == "case" and int(word.head) == int(things[-1].id))]
        return first[:back(min(_start_parsed(word) for word in own))] + item
    return f"{first.split()[0]} {item}"


def steps_in(text: str, toward: str = "") -> list[str]:
    """The steps ``text`` tells its reader to take, in order, each in its own words; [] where it gives none. Each line
    is read on its own, as the writer laid it out. Of steps offered as a choice, the one nearest ``toward`` in meaning
    is taken, where it is given and her sense of what words mean can be had; else each is given in turn."""
    found: list[tuple[str, int | None]] = []
    offered: list[list[int]] = []
    lines = [line for line in str(text or "").splitlines() if line.strip()]
    levels = [len(heading.group(1)) if (heading := _A_HEADING.match(line)) else 0 for line in lines]
    from_line: list[int] = []
    for at_line, line in enumerate(lines):
        line = _A_HEADING.sub("", line, count=1)
        held, back = _paths_held(line)
        for parsed in parse(held):
            sentence = _Sentence(parsed)
            steps = sentence.steps()
            at = {int(w.id) for w in steps}
            choices = sentence.choices(at) if toward.strip() else []
            first = len(offered)
            offered.extend([] for _ in choices)
            alone = _a_path_alone(sentence, line, back)
            if alone and not steps:
                found.append((alone, None))
                from_line.append(at_line)
            for verb in steps:
                step = _step_text(sentence, verb, at, line, back)
                if not step:
                    continue
                subject = sentence.subject(verb)
                if subject is not None and sentence.set_off(subject, verb) and _a_path(subject, line, back):
                    found.append((_a_path(subject, line, back), None))
                    from_line.append(at_line)
                among = next((first + n for n, one in enumerate(choices) if int(verb.id) in one), None)
                if among is not None:
                    offered[among].append(len(found))
                found.append((step, among))
                from_line.append(at_line)
    named = _headings_of_steps(levels, from_line)
    taken = _taken_of(toward, [[found[i][0] for i in one] for one in offered])
    return [press for at, (step, among) in enumerate(found)
            if from_line[at] not in named
            and (among is None or taken.get(among) is None or offered[among][taken[among]] == at)
            for press in _one_press_each(step)]


def _headings_of_steps(levels: list[int], from_line: list[int]) -> set[int]:
    """The lines that head a section giving steps of its own: a heading's section runs to the next heading of its level
    or above."""
    giving = set(from_line)
    named = set()
    for at, level in enumerate(levels):
        if not level:
            continue
        end = next((n for n in range(at + 1, len(levels)) if 0 < levels[n] <= level), len(levels))
        if giving & set(range(at + 1, end)):
            named.add(at)
    return named


def _a_path(word: Any, line: str, back: Any) -> str:
    """The path through menus ``word`` was parsed for, as ``line`` writes it; "" where it stands for none."""
    said = line[back(_start_parsed(word)):back(_end_parsed(word))]
    return said if _ON_TO_IN_A_SENTENCE.search(said) else ""


def _a_path_alone(sentence: _Sentence, line: str, back: Any) -> str:
    """A path through menus that is all a sentence says, apart from marks and what it sets in brackets ("File > Auto
    Save", "Run > Start Debugging (F5)"): a way through the menus with no verb of its own. "" where it says more."""
    depth, said = 0, []
    for word in sentence.words:
        if word.text in _OPENS:
            depth += 1
        elif word.text in _CLOSES:
            depth = max(0, depth - 1)
        elif not depth and word.upos != "PUNCT":
            said.append(word)
    return _a_path(said[0], line, back) if len(said) == 1 else ""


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
