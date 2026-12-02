"""What a sentence asks of whoever reads it, read from its grammar and what its words mean, and never by her model.

"Drag the blocks onto the ramp until the ball reaches the cup" asks one step: drag, done to the blocks, onto the ramp,
again until the ball reaches the cup. Its grammar says most of that. A verb with no subject, or one addressed to the
reader, is a step asked; a verb joined to it by "or" or "and" is another, unless it has nothing of its own ("click and
drag a device" is one step). What it is done to is the verb's object. A clause opened by a word that marks a time or a
condition says when; a clause of "to" and a verb says what it is for; "not" against the verb says never. A statement
whose verb is "be", or one that names the reader, with "to" and a verb after it ("The goal is to get the mouse into the
cage", "Tom needs your help to build a trap") says what the whole place is for, and that is the step.

What grammar cannot say is read by meaning, with her encoder, each the choice whose examples are nearest: which of her
ways of acting a step is; whether a phrase such as "onto the ramp" says where a thing goes, what it is done with, what
it is done to or where it is taken from; whether a clause of time asks for something again and again, once, or says
what it is for; and whether what a step names is a control it is done through ("Use the slider to set the speed": the
step is setting the speed, with the slider) or a thing it is done to; and whether a step asked is itself what the
place is for ("Bring all the sheep into the pen") or a means to it. Each is decided by what the words mean beside
examples, not by a word looked for.

The words are read as shown, and where that reads no step, as plain lower case (a screen's capitals are how it is
drawn), and with the reader its unsaid subject ("you hop over the gaps"), since a parse can take a verb that opens a
sentence for a noun. The parts of a step are always the passage's own words.

A sentence none of these read a step in asks nothing, and is taken as only to be read. Bryan, 30 November 2026: a model
that reads and decides for her suppresses what she can do; her model read these sentences into steps until then.

Nothing here knows a place, a game or a word.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.runtime.lockdep import LockRank, checked_lock

logger = logging.getLogger("Aura.WhatASentenceAsks")

__all__ = ["AStep", "CLAUSES", "ENDS", "OBJECTS", "ROLES", "THERE", "WAYS_ASKED", "nearness_to", "steps_asked",
           "things_there"]

#: How each of her ways of acting is asked for, in sentences of the kind places show: a step is the way whose examples,
#: taken together, are nearest it in meaning. Examples, not words looked for: what decides is what the step means beside
#: them. Measured on 38 sentences written apart from these (30 November 2026), 30 were read as the way a person would
#: take them; by each way's account of itself, 10 of 20. Weighed as well without the things it names and as its core
#: (``_ways_of``), MEASURED_WAYS below.
WAYS_ASKED = {
    "steer": ("Use the arrow keys to move.", "Walk to the door.", "Drive the car along the road.",
              "Fly the ship between the rocks.", "Dodge the cars.", "Reach the exit.", "Get to the top of the hill."),
    "shoot": ("Shoot the asteroids.", "Fire at the enemies.", "Aim and fire at the targets.", "Blast the aliens."),
    "strike": ("Punch the enemy.", "Swing your sword at the monster.", "Kick the ball.", "Hit the drum."),
    "charge": ("Hold space to charge your jump.", "Hold the button to build up power.",
               "Press and hold to charge the shot, then let go."),
    "click things": ("Click the green button.", "Click here to begin.", "Press start.", "Choose an option from the menu.",
                     "Select a level.", "Tap the bubbles as they appear.", "Open the settings."),
    "send": ("Pull back the slingshot and let go.", "Drag back and release to throw.", "Flick the ball toward the goal.",
             "Launch the bird at the tower."),
    "type": ("Type your name.", "Enter the answer in the box.", "Fill in your email address.", "Write the word you see.",
             "Search for a city."),
    "jump": ("Press space to jump.", "Jump over the logs.", "Leap across the gap.", "Dash past the guards."),
    "time a press": ("Press when the bar is in the green zone.", "Tap just as the note reaches the line.",
                     "Stop the wheel at the right moment."),
    "use things": ("Pick up the key and use it on the door.", "Combine the two items.",
                   "Click the hammer, then click the nail."),
    "carry": ("Drag the file into the folder.", "Drop the piece onto the board.", "Place each card on its pile.",
              "Move each crate onto a marked square.", "Slide the tiles into the empty slots."),
    "remember what was shown": ("Match the pairs of cards.", "Find the two cards that are alike.",
                                "Remember where each picture was."),
    "switch": ("Press tab to switch to the next character.", "Change to the other player.",
               "Swap between your team members."),
    "keys shown": ("Press the keys shown on the screen.", "Hit the arrows as they appear.", "Follow the button prompts."),
    "copy a sequence": ("Repeat the pattern you saw.", "Copy the sequence of lights.",
                        "Press the colours in the same order."),
    "a board in turns": ("Move your piece across the board.", "Capture your opponent's pieces.",
                         "Take turns placing your marks."),
    "a grid's rule": ("Fill the grid so every row has each number once.", "Slide the tiles to merge them.",
                      "Clear the rows by lining up blocks."),
    "make": ("Build a house.", "Draw a picture.", "Design your own level.", "Create a new character."),
    "stack": ("Stack the blocks as high as you can.", "Drop each piece onto the tower.",
              "Build the tower without letting it fall."),
    "a chain": ("Connect the pipes from start to end.", "Link each part to the next.",
                "Lay the track from the station to the town."),
    "serve": ("Give each customer what they ordered.", "Serve the dishes to the tables.", "Feed each animal its food."),
}

#: What a phrase under a step says, by examples of such phrases: where a thing goes, what it is done with, what it is
#: done to, or where it is taken from (which a step has no part for). The phrase alone is weighed: with its verb before
#: it, the verb's meaning outweighed the phrase's, and 10 of 16 phrases written apart from these were placed as a
#: person would place them, against 14 of 16 alone (1 December 2026).
ROLES = {
    "where": ("onto the board", "into the box", "to the gate", "at the end of the line", "on the green square"),
    "using": ("with your sword", "using the arrow keys", "by pressing the W key", "with the left button",
              "with the stick"),
    "done to": ("on the icon", "at the enemies", "on each balloon", "at the picture", "at the target"),
    "whence": ("out of the box", "off the table", "from the pile", "from the shelf"),
}
#: What a clause opened by a word of time or condition says, by what its opening words mean: to keep at a step, to do it
#: once, or what it is for. Weighed as the opening words before something that happens, since what happens in the
#: clause outweighed them: whole, 4 of 7 clauses written apart from these were placed as a person would place them;
#: by their opening words, 7 of 7, and 10 of 12 openings that are not among these (1 December 2026).
CLAUSES = {
    "again": ("until it happens", "while it happens", "as long as it happens"),
    "once": ("when it happens", "if it happens", "after it happens", "as soon as it happens", "once it happens"),
    "what for": ("so that it happens", "in order that it happens"),
}
#: What follows a clause's opening words when they are weighed: something that happens, and nothing more.
_SOMETHING_HAPPENS = "it happens"
#: What a step's object is: a control the step is done through, so that what it is for is the step, or a thing it is
#: done to.
OBJECTS = {
    "a control": ("the arrow keys", "the start button", "the controls", "the joystick", "the W key", "the trigger",
                  "the left button"),
    "a thing": ("the apple", "a photo", "the blocks", "the gate", "the enemy", "your name", "a level"),
}
#: Whether a phrase names something in a place one can act on (get, keep clear of, shoot or help), or no such thing: a
#: time, an amount, a manner, a page. Her guides kept "same time", "the way", "a try", "minutes" and a wiki's name as
#: things to get or keep clear of, and "good job", "keep it low" and "in air" as who she is. MEASURED_THERE.
THERE = {
    "a thing there": ("the apple", "the blocks", "the enemy", "the spikes", "the robot", "a coin", "the castle guard"),
    "no thing there": ("the time", "your score", "the way to do it", "a web page", "a turn", "the end of the game",
                       "an hour"),
}
#: Of 40 noun phrases written apart (2 December 2026, 20 things and 20 times, amounts, pages and the like), weighed
#: whole, the 20 things were kept and none of the rest; it was the best of eight ways tried on them. On her 90 kept guides,
#: labelled by hand: of what the verb lists put in their things, 38 right and 27 wrong before, 35 and 17 with it; of the
#: names the patterns gave her for who she is and where she goes (only who she is is weighed, a place to go is no thing
#: to act on), 35 right and 70 wrong before, 34 and 50 with it.
MEASURED_THERE = {"phrases written apart": (20, 0, 20), "things of her guides": ((38, 27), (35, 17)),
                  "names of her guides": ((35, 70), (34, 50))}

#: Whether a step asked is an end the place is for, or a means to one: "Bring all the sheep into the pen" says what the
#: place is for; "Hold shift to run faster" says how it is worked. A list of words that win stood here
#: (core/cognition/a_guide_to_a_place.py, "reach", "collect", "rescue", "try to").
ENDS = {
    "an end": ("Reach the exit.", "Collect all the stars.", "Save the princess from the tower.",
               "Survive as long as you can.", "Get the ball into the goal.", "Beat the high score.",
               "Catch every falling apple.", "Escape from the maze.", "Don't let the ball touch the ground."),
    "a means": ("Press the button.", "Use the mouse to aim.", "Click the menu.", "Hold the key down.",
                "Drag the item onto the board.", "Tap the screen to start.", "Choose an option.", "Open the settings."),
}

#: What is put before a sentence to read it with the reader as its subject, and what is kept out of a step's words
#: when its way is weighed: "not", and the "do" that carries it.
_THE_READER = "you "
_LEFT_OUT_OF_A_WAY = frozenset({"neg", "aux", "auxpass"})


@dataclass(frozen=True)
class AStep:
    """One step a sentence asks: its way of acting (one of ``ways``, or "" where none was given), what it is done to,
    where, with what, when, whether never, what for, whether it says what the whole place is for, whether again, and
    the words of the step itself."""

    act: str
    thing: str = ""
    where: str = ""
    using: str = ""
    when: str = ""
    never: bool = False
    for_what: str = ""
    is_what_it_is_for: bool = False
    again: bool = False
    words: str = ""
    #: The whole phrase that says where ("into the cage"), the word that says how with it; every phrase of a
    #: preposition under the step, whatever it was read as saying; and the step's verb, as its dictionary form.
    where_said: str = ""
    phrases: tuple[str, ...] = ()
    verb: str = ""


class _Reading:
    """A parse of one sentence of a passage, and how its tokens are read back as the passage's own words: the parse may
    be of the sentence in plain case, or with the reader put before it."""

    def __init__(self, source: str, start: int, lead: int) -> None:
        self.source, self.start, self.lead = source, start, lead

    def _runs(self, tokens: Any) -> list[list[Any]]:
        ordered = sorted({t.i: t for t in tokens if t.idx >= self.lead}.values(), key=lambda t: t.i)
        runs: list[list[Any]] = []
        for token in ordered:
            if runs and token.i == runs[-1][-1].i + 1:
                runs[-1].append(token)
            else:
                runs.append([token])
        return runs

    def own(self, tokens: Any) -> str:
        """The passage's own words for these tokens, each unbroken run as it is written; nothing where they are only
        marks ("+", "→"), which name nothing."""
        at = self.start - self.lead
        words = " ".join(self.source[run[0].idx + at:run[-1].idx + len(run[-1].text) + at]
                         for run in self._runs(tokens)).strip(" .,;:!?")
        return words if any(c.isalnum() for c in words) else ""

    def said(self, tokens: Any) -> str:
        """These tokens as the parse read them, for her encoder to weigh."""
        return " ".join(" ".join(t.text for t in run) for run in self._runs(tokens)).replace(" 's", "'s").strip()


def _below(token: Any, leave_out: Sequence[Any] = ()) -> list[Any]:
    out = {t.i for kept in leave_out if kept is not None for t in kept.subtree}
    return [t for t in token.subtree if t.i not in out]


def _addressed_to_the_reader(verb: Any) -> bool:
    """Whether a verb asks the reader: it has no subject and is in its plain form, as an order is ("Created by a small
    team" has no subject, and asks nothing); or its subject is the second person and it is in the present ("you need to
    sort the letters"), since "you created" tells of what was."""
    subjects = [c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")]
    if not subjects:
        return verb.tag_ == "VB"
    return verb.tag_ in ("VB", "VBP") and all("2" in c.morph.get("Person") for c in subjects)


def _objects(verb: Any) -> list[Any]:
    return [c for c in verb.children if c.dep_ in ("dobj", "attr", "oprd", "dative")]


def _purpose(verb: Any) -> Any | None:
    """A clause of "to" and a verb under ``verb``, or under its object: what it is for."""
    def to_a_verb(token: Any) -> bool:
        return token.pos_ in ("VERB", "AUX") and any(c.dep_ == "aux" and c.tag_ == "TO" for c in token.children)

    for child in verb.children:
        if child.dep_ in ("xcomp", "advcl") and to_a_verb(child):
            return child
    for thing in _objects(verb):
        for child in thing.children:
            if child.dep_ == "acl" and to_a_verb(child):
                return child
    return None


def _names_the_reader(verb: Any, purpose: Any) -> bool:
    """Whether a statement names the reader ("your help", "needs you") outside what it says is to be done."""
    inside = {t.i for t in purpose.subtree}
    return any("2" in t.morph.get("Person") for t in verb.subtree if t.i not in inside)


def _joined(verb: Any) -> list[Any]:
    """The verbs joined to ``verb`` by "and" or "or", each in turn, in the order written."""
    found: list[Any] = []
    stack = [verb]
    while stack:
        for child in stack.pop().children:
            if child.dep_ == "conj" and child.pos_ in ("VERB", "AUX") and child not in found:
                found.append(child)
                stack.append(child)
    return sorted(found, key=lambda t: t.i)


def _has_nothing_of_its_own(verb: Any) -> bool:
    """Whether a verb has no object, phrase or clause of its own: "click" in "click and drag a device"."""
    return all(c.dep_ in ("cc", "punct", "conj", "neg", "aux", "advmod") for c in verb.children)


def _steps_of(sentence: Any) -> list[tuple[list[Any], bool]]:
    """The steps a parsed sentence asks of the reader: each the verbs it is asked by, the last the one with what it is
    done to, and whether the sentence says by it what the whole place is for."""
    heads: list[tuple[Any, bool]] = []
    for token in sentence:
        if token.dep_ != "ROOT":
            continue
        if token.pos_ == "VERB" and _addressed_to_the_reader(token):
            heads.append((token, False))
        elif any(c.dep_ in ("nsubj", "nsubjpass") for c in token.children):
            # A statement of what the reader is to do: "The goal is to get the mouse into the cage", "Tom needs your
            # help to build a trap".
            purpose = _purpose(token)
            if purpose is not None and (token.pos_ == "AUX" or _names_the_reader(token, purpose)):
                heads.append((purpose, True))
    steps: list[tuple[list[Any], bool]] = []
    for verb, says_what_for in heads:
        group: list[Any] = []
        for each in [verb, *_joined(verb)]:
            group.append(each)
            if not _has_nothing_of_its_own(each):
                steps.append((group, says_what_for))
                group = []
        if group:
            steps.append((group, says_what_for))
    return steps


def _readings(text: str) -> list[tuple[_Reading, list[tuple[list[Any], bool]]]]:
    """Each sentence of ``text`` parsed, with the steps it asks: as shown, else in plain case, else with the reader
    as its subject, whichever first reads a step."""
    from core.language.english_grammar import parse

    doc = parse(text)
    if doc is None:
        return []
    out: list[tuple[_Reading, list[tuple[list[Any], bool]]]] = []
    for sentence in doc.sents:
        # The parse of the whole passage reads its own offsets; a sentence parsed again reads from where it begins.
        found, reading = _steps_of(sentence), _Reading(text, 0, 0)
        shown = text[sentence.start_char:sentence.end_char]
        plain = shown[:1].upper() + shown[1:].lower()
        plain = plain if plain != shown and len(plain) == len(shown) else ""
        # Words drawn in capitals are read in plain case first, as shown words that read no step are.
        capitals = sum(c.isupper() for c in shown) > sum(c.islower() for c in shown)
        tries = [(plain, 0)] if plain and (capitals or not found) else []
        if not found:
            tries += [(_THE_READER + t[:1].lower() + t[1:], len(_THE_READER)) for t in (shown, plain) if t]
        for tried, lead in tries:
            again = parse(tried)
            if again is None:
                break
            steps = [step for s in again.sents for step in _steps_of(s)]
            if steps:
                found, reading = steps, _Reading(text, sentence.start_char, lead)
                break
        if found:
            out.append((reading, found))
    return out


#: Her encoder's vectors of each set of examples, kept while it gives the same vector for a sentence it was asked
#: before: a different encoder (her app's, or the shared one) is a different space, and is asked afresh.
_KEPT: dict[tuple[Any, ...], tuple[Any, Any]] = {}
# Held only over a dictionary: the encoder is asked outside it.
_KEPT_LOCK = checked_lock("cognition.what_a_sentence_asks.kept", rank=LockRank.LEAF)
_PROBE = "a sentence to tell one encoder from another"


def _centres(choices: Mapping[str, Sequence[str]], probe: Any) -> Any | None:
    import numpy as np

    from core.language.learned_matcher import embed_sentences

    key = tuple((name, tuple(examples)) for name, examples in choices.items())
    with _KEPT_LOCK:
        kept = _KEPT.get(key)
    if kept is not None and kept[0].shape == probe.shape and np.allclose(kept[0], probe, atol=1e-5):
        return kept[1]
    examples = [(name, example) for name, said in choices.items() for example in said]
    vectors = embed_sentences([example for _name, example in examples])
    if len(vectors) != len(examples):
        return None
    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    centres = np.stack([matrix[[i for i, (n, _e) in enumerate(examples) if n == name]].mean(axis=0)
                        for name in choices])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True) + 1e-12
    with _KEPT_LOCK:
        if len(_KEPT) > 32:
            _KEPT.clear()
        _KEPT[key] = (probe, centres)
    return centres


def nearness_to(texts: Sequence[str], choices: Mapping[str, Sequence[str]]) -> Any | None:
    """How near each of ``texts`` is in meaning to each choice's examples taken together, by her encoder: a row for
    each text, a column for each choice. None where it cannot weigh them."""
    import numpy as np

    from core.language.learned_matcher import embed_sentences

    choices = {name: tuple(said) for name, said in choices.items() if said}
    if not texts or not choices:
        return None
    vectors = embed_sentences([*texts, _PROBE])
    if len(vectors) != len(texts) + 1:
        return None
    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    centres = _centres(choices, matrix[-1])
    if centres is None or centres.shape[1] != matrix.shape[1]:
        return None
    return matrix[:-1] @ centres.T


def things_there(phrases: Sequence[str]) -> list[bool] | None:
    """Whether each phrase names something in a place one can act on (``THERE``), by her encoder, asked only where she
    already holds it: what is heard in play is not held up while a model loads. None where it is not held."""
    from core.cognition.evidence_relevance import semantic_routing_ready

    if not phrases:
        return []
    if not semantic_routing_ready():
        return None
    found = _nearest(list(phrases), THERE)
    return [one == "a thing there" for one in found] if len(found) == len(phrases) else None


def _nearest(texts: Sequence[str], choices: Mapping[str, Sequence[str]]) -> list[str]:
    """For each of ``texts``, the choice whose examples, taken together, are nearest it in meaning, by her encoder; []
    where it cannot weigh them."""
    near = nearness_to(texts, choices)
    if near is None:
        return []
    names = [name for name, said in choices.items() if said]
    return [names[int(i)] for i in near.argmax(axis=1)]


#: What each thing a step names is put as when its way is weighed without them. The way a step asks is what is done,
#: and how; a thing named can belong to another way, and outweighed the verb: "Steer your ship through the asteroids"
#: was read as shooting, beside "Shoot the asteroids".
_A_THING = "something"
#: What hangs on a step's verb and is not what is done to what: its phrases, clauses and adverbs.
_HUNG_ON_IT = frozenset({"prep", "advcl", "xcomp", "ccomp", "relcl", "acl", "mark", "npadvmod", "advmod", "punct",
                         "conj", "cc", "dative", "agent"})
#: How the ways were read by each weighing, 1 December 2026: of 38 sentences written apart from the examples, of 36
#: written to name things that belong to another way, and of the seven sentences of a lesson she met live (2026-10-10).
#: Whole: 32, 25, 5. Whole and without its things: 34, 32, 3. All three: 34, 29, 6, the only weighing no worse than
#: the whole on any of them, and the one used. It does no better on "Tap the fish before they swim away", "Take the
#: lantern and use it on the dark cave" or "Design a car that can climb the hill".
MEASURED_WAYS = {"whole": (32, 25, 5), "without its things": (34, 32, 3), "all three": (34, 29, 6)}


def _without_its_things(words: str) -> str:
    """``words`` with each noun phrase in them put as ``_A_THING``, by the parse: "steer something through something".
    A pronoun stays, as it names no thing. The words as they are where there is no parse."""
    from core.language.english_grammar import parse

    doc = parse(words)
    if doc is None:
        return words
    put: dict[int, str] = {}
    left_out: set[int] = set()
    for chunk in doc.noun_chunks:
        if chunk.root.pos_ == "PRON":
            continue
        put[chunk.start] = _A_THING
        left_out |= set(range(chunk.start + 1, chunk.end))
    return " ".join(put.get(t.i, t.text) for t in doc if t.i not in left_out)


def _its_core(words: str) -> str:
    """A step's verb with what it is done to, and nothing hung on it: "Steer your ship" of "Steer your ship through the
    asteroids"; verbs joined to it with theirs. The words as they are where there is no parse. Taking the things out
    takes out what some of them mean ("at the right moment" is a time): this keeps them, and drops the phrases instead."""
    from core.language.english_grammar import parse

    doc = parse(words)
    if doc is None:
        return words
    kept: set[int] = set()

    def take(token: Any, a_verb: bool) -> None:
        kept.add(token.i)
        for child in token.children:
            if a_verb and child.dep_ == "conj" and child.pos_ == "VERB":
                take(child, True)
            elif not (a_verb and child.dep_ in _HUNG_ON_IT):
                take(child, False)

    for root in (t for t in doc if t.dep_ == "ROOT"):
        take(root, True)
    return " ".join(t.text for t in doc if t.i in kept) or words


#: Each set of ways' examples as each weighing reads them, kept by the examples.
_REWEIGHED: dict[tuple[Any, ...], tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]] = {}


def _a_key_it_names(said: str, sentence: str) -> bool:
    """Whether an object is a key the sentence names, by her reader of controls
    (core/agency/the_controls_a_game_names.py): a key's name alone ("Hit X", "Press P") means too little to her encoder
    beside the examples of controls, and was read as a thing done to."""
    from core.agency.the_controls_a_game_names import controls_named_in

    keys, _pointer = controls_named_in(sentence, keys_without_words=(), during_play=True)
    words = " ".join(str(said or "").lower().replace("the ", " ").split())
    return bool(words) and words in {str(key).lower() for key in keys}


def _ways_of(texts: Sequence[str], ways: Mapping[str, Sequence[str]]) -> list[str]:
    """The way each of ``texts`` asks, weighed three times against the ways' examples read the same way: whole, without
    the things it names, and as its core. The three nearnesses are added, none weighted over another (MEASURED_WAYS).
    Whole alone where the parse is not to hand."""
    whole = nearness_to(texts, ways)
    if whole is None:
        return []
    key = tuple((name, tuple(said)) for name, said in ways.items())
    with _KEPT_LOCK:
        reweighed = _REWEIGHED.get(key)
    if reweighed is None:
        reweighed = ({name: tuple(_without_its_things(e) for e in said) for name, said in ways.items()},
                     {name: tuple(_its_core(e) for e in said) for name, said in ways.items()})
        with _KEPT_LOCK:
            if len(_REWEIGHED) > 8:
                _REWEIGHED.clear()
            _REWEIGHED[key] = reweighed
    near = whole
    for reading, examples in ((_without_its_things, reweighed[0]), (_its_core, reweighed[1])):
        other = nearness_to([reading(t) for t in texts], examples)
        if other is not None and other.shape == whole.shape:
            near = near + other
    names = [name for name, said in ways.items() if said]
    return [names[int(i)] for i in near.argmax(axis=1)]


def _clause_of_time(verbs: Sequence[Any], leave_out: set[int]) -> Any | None:
    """A clause under these verbs, opened by a word that marks a time or a condition, outside ``leave_out``."""
    for verb in verbs:
        for token in verb.subtree:
            if token.i not in leave_out and token.dep_ == "advcl" and any(
                    c.dep_ == "mark" or c.tag_ == "WRB" for c in token.children):
                return token
    return None


def _opening(clause: Any) -> list[Any]:
    """The words a clause opens with, before what it says happens: "until", "so that", "as soon as"."""
    nucleus = [c for c in clause.children if c.dep_ in ("nsubj", "nsubjpass", "expl")]
    begins = min([t.i for c in nucleus for t in c.subtree] + [clause.i])
    return [t for t in clause.subtree if t.i < begins]


def _phrases(verbs: Sequence[Any]) -> list[tuple[Any, Any, Any]]:
    """Each phrase of a preposition and its object under these verbs, or under a word that goes with them ("back to
    the pen"): the verb, the phrase and its object."""
    out = []
    for verb in verbs:
        for near in [verb, *(c for c in verb.children if c.dep_ in ("advmod", "prt"))]:
            for child in near.children:
                if child.dep_ in ("prep", "agent"):
                    obj = next((g for g in child.children if g.dep_ == "pobj"), None)
                    if obj is not None:
                        out.append((verb, child, obj))
    return out


def steps_asked(text: str, ways: Mapping[str, Sequence[str]] | None = None) -> list[AStep]:
    """The steps ``text`` asks of whoever reads it, in order; with ``ways`` (each way's name and examples of how it is
    asked for, ``WAYS_ASKED`` by default), the way each step is. Nothing where it asks nothing the grammar can read, or
    the grammar cannot be read."""
    ways = WAYS_ASKED if ways is None else ways
    text = " ".join(str(text or "").split())
    raw: list[dict[str, Any]] = []
    for reading, found in _readings(text):
        others = {t.i for group, _f in found for verb in group for t in verb.subtree}
        for group, says_what_for in found:
            mine = {t.i for verb in group for t in verb.subtree}
            # What belongs to the other steps of this sentence is not this one's.
            elsewhere = others - mine | {t.i for verb in group for c in verb.children
                                         if c.dep_ == "conj" and c not in group for t in c.subtree}
            purpose = next((p for p in (_purpose(v) for v in reversed(group)) if p is not None), None)
            in_purpose = {t.i for t in purpose.subtree} if purpose is not None else set()
            timed = _clause_of_time(group, elsewhere | in_purpose)
            in_time = {t.i for t in timed.subtree} if timed is not None else set()
            objects = [o for v in reversed(group) for o in _objects(v) if o.i not in in_purpose]
            phrases = [p for p in _phrases(group) if p[1].i not in in_purpose | in_time | elsewhere]
            raw.append({"reading": reading, "group": group, "purpose": purpose, "timed": timed,
                        "objects": objects, "phrases": phrases, "says_what_for": says_what_for,
                        "out": elsewhere, "in_purpose": in_purpose})
    if not raw:
        return []
    # Whether what a step names is a control it is done through: then what it is for is the step.
    named = [(at, step["reading"].said(step["objects"][0].subtree)) for at, step in enumerate(raw)
             if step["purpose"] is not None and step["objects"]]
    for (at, said), kind in zip(named, _nearest([n for _at, n in named], OBJECTS), strict=False):
        raw[at]["through"] = kind == "a control" or _a_key_it_names(said, raw[at]["reading"].source)
    for step in raw:
        if step["purpose"] is not None and not step["objects"] and not step["phrases"]:
            step["through"] = True                                   # "Tap anywhere to start", "Click here to open"
    out_steps: list[dict[str, Any]] = []
    role_asks: list[tuple[int, str, Any]] = []
    time_asks: list[tuple[int, str]] = []
    for at, step in enumerate(raw):
        reading, purpose, through = step["reading"], step["purpose"], bool(step.get("through"))
        aims = [purpose, *_joined(purpose)] if through and purpose is not None else list(step["group"])
        aimed_objects = [o for v in reversed(aims) for o in _objects(v)] if through else step["objects"]
        thing = aimed_objects[0] if aimed_objects else None
        part: dict[str, Any] = {
            "thing": reading.own(_below(thing, [step["timed"]])) if thing is not None else "",
            "using": reading.own(step["objects"][0].subtree) if through and step["objects"] else "",
            "never": any(c.dep_ == "neg" for v in step["group"] for c in v.children),
            "for_what": reading.own([t for t in purpose.subtree if not (t.dep_ == "aux" and t.tag_ == "TO")])
            if purpose is not None else "",
            "is_what_it_is_for": step["says_what_for"],
        }
        if step["timed"] is not None:
            timed = step["timed"]
            opening = _opening(timed)
            part["when"] = reading.own([t for t in timed.subtree if t not in opening])
            time_asks.append((at, f"{reading.said(opening)} {_SOMETHING_HAPPENS}" if opening
                              else reading.said(timed.subtree)))
        phrases = step["phrases"] + (_phrases(aims) if through else [])
        part["phrases"] = tuple(reading.own(phrase.subtree) for _v, phrase, _o in phrases)
        part["verb"] = (aims[-1] if through and aims else step["group"][-1]).lemma_.lower()
        for _verb, phrase, obj in phrases:
            role_asks.append((at, reading.said(phrase.subtree), reading.own(obj.subtree), reading.own(phrase.subtree)))
        leave = step["out"] | (set() if through else step["in_purpose"])
        words = [t for verb in step["group"] for t in verb.subtree
                 if t.i not in leave and not (t.head in step["group"] and t.dep_ in _LEFT_OUT_OF_A_WAY)]
        part["words"] = reading.said(words)
        part["whole"] = reading.said([t for verb in step["group"] for t in verb.subtree if t.i not in step["out"]])
        out_steps.append(part)
    for (at, _phrase, obj, whole), role in zip(role_asks, _nearest([p for _at, p, _o, _w in role_asks], ROLES),
                                               strict=False):
        if role == "done to":
            role = "where" if out_steps[at]["thing"] else "thing"
        if role in ("where", "using", "thing") and not out_steps[at].get(role):
            out_steps[at][role] = obj
            if role == "where":
                out_steps[at]["where_said"] = whole
    for (at, _clause), kind in zip(time_asks, _nearest([c for _at, c in time_asks], CLAUSES), strict=False):
        out_steps[at]["again"] = kind == "again"
        if kind == "what for":
            out_steps[at]["for_what"] = out_steps[at]["for_what"] or out_steps[at].pop("when", "")
            out_steps[at]["when"] = ""
    acts = _ways_of([s["words"] for s in out_steps], ways) if ways else []
    # A step asked may itself be what the place is for: weighed whole, "not" and what it is for with it. One done through
    # a control is a means by its grammar, and is an end only where what it is done for is one as well: "Use the arrow
    # keys to guide the lander onto the pad" is for landing it, "Click Next to continue" for going on.
    asked = [at for at, s in enumerate(out_steps) if not s["is_what_it_is_for"]]
    for at, kind in zip(asked, _nearest([out_steps[at]["whole"] for at in asked], ENDS), strict=False):
        out_steps[at]["is_what_it_is_for"] = kind == "an end"
    through = [at for at in asked if raw[at].get("through") and out_steps[at]["for_what"]
               and out_steps[at]["is_what_it_is_for"]]
    for at, kind in zip(through, _nearest([out_steps[at]["for_what"] for at in through], ENDS), strict=False):
        out_steps[at]["is_what_it_is_for"] = kind == "an end"
    return [AStep(act=acts[at] if at < len(acts) else "", thing=s["thing"], where=s.get("where", ""),
                  using=s.get("using", ""), when=s.get("when", ""), never=s["never"], for_what=s["for_what"],
                  is_what_it_is_for=s["is_what_it_is_for"], again=bool(s.get("again")), words=s["words"],
                  where_said=s.get("where_said", ""), phrases=s.get("phrases", ()), verb=s.get("verb", ""))
            for at, s in enumerate(out_steps)]
