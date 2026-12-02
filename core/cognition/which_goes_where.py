"""Which of two things goes in which of two inputs that could each take either, learned from other subjects.

"Move a to b" gives a place something is and a place it is to go, and both are paths. Her encoder says what sort of thing
each is. It hardly tells the part one plays from the other's: on 1 December 2026, "the file path to move" and "the file
path to move it to" each came nearer the place it is now, by 2.7 and 2.1 deviations. In "copy a and leave it in b" the
wrong one came nearer.

So the two are read together, as a difference. How the part one plays differs from the other's is set beside how what
one input is for differs from the other's. Which way round differences like those have gone is learned from EXAMPLES, by
how like each the new pair is in both (kernel ridge regression on the two differences multiplied, read by her encoder
alone). "Translate it from French to Spanish" then says something of "move a to b", which is of another subject and has
none of its words. Turned the other way round, a pair always gets the opposite answer.

A part is read as it is ("the file path to move it to"), or with what is done and what sort of thing it is left out
("the thing to do it to"), or as both. Which one is settled by the examples too (``READ_AS``).

Nothing it is learned from was said by anybody. None of it is of files, web pages, messages, searching, speaking or
making pictures, which are what it is measured on (tests/fixtures/inputs_to_work_out.py). Both were thought of by one
author, who had written what it is measured on first. So it may do less well on what others say than it does there.

How much it leans on any one example is settled by leaving each out in turn and reading it by the rest. So is how sure it
must be. No answer is given where one that was as sure was wrong (``how_it_was_settled``). Where it is not sure, or her
encoder is not there, it says nothing.

Her reader of what follows from what (what_her_record_refutes.READER) does better, and learns nothing from the examples
(``which_way_round``). What was said is read against "French is the source language." and "Spanish is the target
language.", and against the two the other way round. On 2 December 2026, of the 80 examples, it put 76 the right way
round and 4 the wrong way, and 62 were past the surest of those 4. Read by her encoder, each by the rest, it was 69
right, 11 wrong and 31 sure enough to say. A part read as what it is for did better than with what is said of it too
(75, 5 and 49), and her runtime's smaller reader did worse (71, 9 and 43). So the examples now settle only how sure that
reader must be, and her encoder's way is kept for where the reader is not there.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from core.runtime.lockdep import checked_lock

__all__ = ["EXAMPLES", "READ_AS", "Example", "ReadByEntailment", "Settled", "how_it_reads_by_entailment", "how_it_was_settled",
           "which_goes_where", "which_way_round"]

logger = logging.getLogger("Aura.Cognition.WhichGoesWhere")


@dataclass(frozen=True)
class Example:
    """Something said, two things in it, and what the input each of them goes in is for."""

    said: str
    one: str
    other: str
    one_is_for: str
    other_is_for: str


def _e(said: str, one: str, other: str, one_is_for: str, other_is_for: str) -> Example:
    return Example(said, one, other, one_is_for, other_is_for)


EXAMPLES: tuple[Example, ...] = (
    # ── from one to another
    _e("Translate 'bonjour' from French to Spanish", "French", "Spanish", "source language. The language it is in now", "target language. The language to put it into"),
    _e("Into Welsh, translate the song from Irish", "Irish", "Welsh", "translated from. What it was written in", "translated into. What it becomes"),
    _e("Transfer 40 points from Maria to Tomas", "Maria", "Tomas", "giver. Whose points they are", "receiver. Who is given them"),
    _e("Take the train from Leeds to York", "Leeds", "York", "departure. The station it leaves", "arrival. The station it reaches"),
    _e("To Oslo, fly from Bergen", "Bergen", "Oslo", "origin. Where the flight begins", "destination city. Where the flight ends"),
    _e("Change the paint from Amber to Cobalt", "Amber", "Cobalt", "old colour. What it is painted now", "new colour. What it is to be painted"),
    _e("Rename Paulo to Pablo", "Paulo", "Pablo", "current name. What it is called now", "new name. What it is to be called"),
    _e("Promote Nadia from Analyst to Manager", "Analyst", "Manager", "present role. The job held now", "next role. The job to be held"),
    _e("Move the meeting from Tuesday to Friday", "Tuesday", "Friday", "day now. When it was set for", "new day. When it is to be"),
    _e("Convert 12 from Celsius to Fahrenheit", "Celsius", "Fahrenheit", "unit in. What it was measured in", "unit out. What it is wanted in"),
    _e("Pour the paint from the jug into the tray", "jug", "tray", "pour out of. What holds it now", "pour into. What is to hold it"),
    _e("Carry Rosie out of the cottage and into the barn", "cottage", "barn", "taken out of. Where they were", "taken into. Where they end up"),
    _e("Swap Ahmed for Yusuf in the team", "Ahmed", "Yusuf", "player off. Who leaves the team", "player on. Who joins the team"),
    _e("Replace Iris with Holly", "Iris", "Holly", "replaced. What is taken away", "replacement. What is put in its place"),
    _e("Substitute honey for sugar in the cake", "honey", "sugar", "ingredient to add. What goes in", "ingredient to leave out. What does not go in"),
    # ── who or what it is done to, and who it is for
    _e("Give Teodor to Amelia", "Teodor", "Amelia", "gift. What is given", "recipient. Who is to have it"),
    _e("Lend Walden to Priya", "Walden", "Priya", "book lent. The title that is lent", "borrower. Who is to have it for now"),
    _e("Introduce Kofi to Ingrid", "Kofi", "Ingrid", "person introduced. Who is being presented", "introduced to. Who is to meet them"),
    _e("Teach Mandarin to Oscar", "Mandarin", "Oscar", "subject. What is learned", "pupil. Who learns it"),
    _e("Sell Rosebud to Vikram", "Rosebud", "Vikram", "horse sold. What changes hands", "buyer. Who pays for it"),
    _e("Buy Juniper from Olga", "Juniper", "Olga", "pony bought. What changes hands", "seller. Who is paid for it"),
    _e("Book Elena with Dr Osei", "Elena", "Dr Osei", "patient. Who is to be seen", "doctor. Who sees them"),
    _e("Seat Bruno beside Clara", "Bruno", "Clara", "guest to seat. Who is being placed", "neighbour. Who they are placed next to"),
    _e("Pair Hugo with Lena for the dance", "Hugo", "Lena", "dancer. Who needs a partner", "partner. Who they dance with"),
    _e("Fasten the rope to the mast", "rope", "mast", "tied. What is being fastened", "anchor point. What it is fastened to"),
    _e("Call the kitten 'Biscuit' after Grandpa", "Biscuit", "Grandpa", "name given. What it will be called", "namesake. Whose name it honours"),
    _e("Plant the lavender beside the rosemary", "lavender", "rosemary", "plant to add. What goes in the ground", "companion. What is growing there"),
    _e("Dedicate Nocturne to Beatriz", "Nocturne", "Beatriz", "piece. What is dedicated", "dedicatee. Who it honours"),
    _e("Compare Saturn with Jupiter", "Saturn", "Jupiter", "main planet. What is being judged", "reference planet. What it is judged against"),
    _e("Measure Kestrel against Falcon", "Kestrel", "Falcon", "bird measured. What is being judged", "baseline. What it is judged against"),
    # ── with what, and what it is done to
    _e("Cut the oak with the bandsaw", "oak", "bandsaw", "timber. What is being cut", "tool. What does the cutting"),
    _e("Paint the fence with creosote", "fence", "creosote", "surface. What is being covered", "coating. What it is covered with"),
    _e("Fill the kettle with rainwater", "kettle", "rainwater", "vessel. What is being filled", "contents. What goes inside it"),
    _e("Using vinegar, clean the window", "window", "vinegar", "cleaned. What is being cleaned", "cleaner. What it is cleaned with"),
    _e("With cedar, build the cabinet", "cabinet", "cedar", "object made. What is being built", "material. What it is built out of"),
    _e("Carve the owl out of soapstone", "owl", "soapstone", "figure. What is being made", "stone. What it is made from"),
    _e("Season the stew with cumin", "stew", "cumin", "dish. What is being seasoned", "spice. What is added to it"),
    _e("Play Greensleeves on the cello", "Greensleeves", "cello", "tune. What is performed", "instrument. What it is performed on"),
    _e("Tune the viola to the organ", "viola", "organ", "instrument to tune. What is being changed", "reference pitch. What it is changed to match"),
    _e("Grow the basil in vermiculite", "basil", "vermiculite", "crop. What is being grown", "growing medium. What it is grown in"),
    # ── about what, and in what form or place
    _e("Write 'Harvest' as a sonnet about Autumn", "Harvest", "Autumn", "poem title. What the poem is called", "poem subject. What the poem is about"),
    _e("Lecture on volcanoes at the museum", "volcanoes", "museum", "topic. What the class covers", "venue. Where the class is held"),
    _e("Hold the regatta in Plymouth", "regatta", "Plymouth", "event. What takes place", "location. Where it takes place"),
    _e("Hide Excalibur under Camelot", "Excalibur", "Camelot", "hidden. What nobody is to find", "hiding place. What it is put beneath"),
    _e("Hang the portrait above the fireplace", "portrait", "fireplace", "painting. What goes on the wall", "hung above. What is below it"),
    _e("Park the carriage behind the stables", "carriage", "stables", "carriage. What is being parked", "parking place. Where it is left"),
    _e("Grow orchids in the conservatory", "orchids", "conservatory", "flower. What is grown", "room. Where it is grown"),
    _e("Film Macbeth in Glencoe", "Macbeth", "Glencoe", "production. What is being filmed", "setting. Where it is filmed"),
    _e("On Sunday, roast a chicken for Easter", "Easter", "Sunday", "occasion. What it is in honour of", "cooking day. When it is made"),
    _e("Explain entropy to the class using dominoes", "entropy", "dominoes", "idea. What is being explained", "illustration. What is used to show it"),
    # ── one end and the other
    _e("Run the pump between 6 and 9", "6", "9", "start hour. When it begins", "finish hour. When it stops"),
    _e("Open the pool from 7 to 20", "7", "20", "opening hour. When it opens", "closing hour. When it shuts"),
    _e("Learn verses 3 to 8 by heart", "3", "8", "first verse. Where to begin", "last verse. Where to stop"),
    _e("Practise bars 12-30 slowly", "12", "30", "opening bar. The bar to begin on", "closing bar. The bar to end on"),
    _e("Find a hotel costing from 80 to 120 pounds", "80", "120", "lowest price. The least to pay", "highest price. The most to pay"),
    _e("Rent bikes to riders aged 12 to 70", "12", "70", "youngest age. The least age allowed", "oldest age. The greatest age allowed"),
    _e("Keep the oven from 150 to 180 degrees", "150", "180", "minimum heat. The coolest it can be", "maximum heat. The hottest it can be"),
    _e("Sail from Monday until Thursday", "Monday", "Thursday", "first day. When the trip starts", "last day. When the trip ends"),
    _e("Close the road from March until June", "March", "June", "start month. When it closes", "end month. When it reopens"),
    _e("Count from 5 to 50", "5", "50", "count from. The number to begin with", "count to. The number to stop at"),
    # ── how many of one thing, how much of another
    _e("Bake 24 scones with 3 trays", "24", "3", "scone count. How many are baked", "tray count. How many trays are used"),
    _e("Plant 60 bulbs 4 inches deep", "60", "4", "bulb count. How many are planted", "depth. How far down they go"),
    _e("Build a shed 8 feet long and 5 feet wide", "8", "5", "shed length. How long it is", "shed width. How wide it is"),
    _e("Cut a plank 90 centimetres long and 12 centimetres thick", "90", "12", "plank length. How long to cut it", "plank thickness. How thick to cut it"),
    _e("Roast it at 200 degrees for 45 minutes", "200", "45", "temperature. How hot the oven is", "cooking time. How long it roasts"),
    _e("Simmer 2 onions for 30 minutes", "2", "30", "onion count. How many onions", "simmer time. How long it simmers"),
    _e("Row 5 miles at 18 strokes a minute", "5", "18", "distance. How far to row", "stroke rate. How fast to row"),
    _e("Hire 6 drummers for 90 pounds each", "6", "90", "drummer count. How many to hire", "fee. How much each is paid"),
    _e("Play it 3 times at 72 beats a minute", "3", "72", "repeats. How many times", "tempo. How fast it goes"),
    _e("Lift 40 kilos for 12 repetitions", "40", "12", "weight. How heavy it is", "repetitions. How many times it is lifted"),
    # ── what it is called, and what it says
    _e("Put up a poster titled 'Bake Sale' that says 'Cakes at noon'", "Bake Sale", "Cakes at noon", "heading. The big words at the top", "poster text. What it tells people"),
    _e("Engrave a plaque with the name 'Ada' and the words 'Always curious'", "Ada", "Always curious", "name on the plaque. Who it honours", "inscription. What it says of them"),
    _e("Start a play called 'Lanterns' with the line 'It is late'", "Lanterns", "It is late", "play title. What the play is called", "opening line. What is spoken first"),
    _e("Answer 'Why is it blue?' with 'It scatters'", "Why is it blue?", "It scatters", "asked. What needs a reply", "reply. What is said back"),
    _e("Caption the photo 'Dawn' and sign it 'Mira'", "Dawn", "Mira", "caption. What describes the photo", "signature. Who it is by"),
    _e("Label the jar 'Plum' with the note 'Open last'", "Plum", "Open last", "jar label. What is in the jar", "jar note. What to do with it"),
    _e("Sing 'Skylark' after 'Moonbeam'", "Skylark", "Moonbeam", "next song. What is sung now", "earlier song. What is sung before it"),
    _e("Print 'Closed' below 'Monday'", "Closed", "Monday", "lower line. What goes underneath", "upper line. What is above it"),
    _e("Name the boat 'Wren' and the dock 'Lark'", "Wren", "Lark", "boat name. What the boat is called", "dock name. What the dock is called"),
    _e("Quote 'Be kind' from 'Letters'", "Be kind", "Letters", "quotation. The words that are quoted", "quoted work. Where the words come from"),
)


# ── how it is learned ─────────────────────────────────────────────────────────

Vectors = Callable[[Sequence[str]], Sequence[Sequence[float]]]


@dataclass(frozen=True, eq=False)
class Settled:
    """What was learned, and how that came out with each example read by the rest."""

    #: Which of READ_AS a part is read as.
    read_as: str
    parts: np.ndarray
    inputs: np.ndarray
    counts: np.ndarray
    #: How much less each counts for being like the others.
    ridge: float
    #: How sure an answer must be: none of the examples that was surer was read wrongly by the rest.
    sure: float
    #: How many of the examples were read rightly by the rest and how many wrongly, however sure; and how many were read
    #: surely enough to be said. None of those is wrong, since that is what ``sure`` is settled by.
    right: int
    wrong: int
    said: int
    unread: tuple[str, ...] = ()


def _between(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """How each of some pairs differs, with its length taken out; nothing where the two are the same."""
    apart = one - other
    length = np.linalg.norm(apart, axis=1, keepdims=True)
    return np.divide(apart, length, out=np.zeros_like(apart), where=length > 1e-9)


def _unit(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    rows = np.asarray(vectors, dtype=np.float64)
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12)


def _left_out(alike: np.ndarray, ridge: float) -> np.ndarray:
    """What each example is read as by the rest, where what it is read as with itself is 1."""
    inverse = np.linalg.inv(alike + ridge * np.eye(len(alike)))
    counts = inverse.sum(axis=1)
    return 1.0 - counts / np.diag(inverse)


def settle(parts: np.ndarray, inputs: np.ndarray, unread: tuple[str, ...] = (), read_as: str = "") -> Settled:
    """What is learned from how the parts differ and how the inputs differ, where each pair is the right way round."""
    alike = (parts @ parts.T) * (inputs @ inputs.T)
    # By factors of two, from hardly any to more than any one of them counts for. The one that reads them best is taken.
    ridges = [float(2.0 ** power) for power in range(-20, 7)]
    ridge = min(ridges, key=lambda one: float(((1.0 - _left_out(alike, one)) ** 2).mean()))
    by_the_rest = _left_out(alike, ridge)
    wrong = by_the_rest[by_the_rest <= 0]
    sure = float(np.abs(wrong).max()) if len(wrong) else 0.0
    return Settled(read_as, parts, inputs, np.linalg.solve(alike + ridge * np.eye(len(alike)), np.ones(len(alike))), ridge, sure,
                   int((by_the_rest > 0).sum()), len(wrong), int((by_the_rest > sure).sum()), unread)


#: What a part can be read as: as it is, with what is done left out, or both.
READ_AS = ("part", "plainly", "both")


def _parts_apart(read_as: str, one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """How two parts differ. Each has a row for how it is and one for how it is plainly, along its second axis."""
    differ = [_between(one[:, at], other[:, at]) for at in (0, 1)]
    if read_as == "both":
        return np.hstack(differ) / np.sqrt(2.0)
    return differ[READ_AS.index(read_as)]


def _without_its_article(value: str) -> str:
    first, _space, rest = value.partition(" ")
    return rest if rest and first.lower() in ("a", "an", "the") else value


def _read(vectors: Vectors) -> Settled | None:
    from core.cognition.what_each_input_is import held_in

    read: list[tuple[str, ...]] = []
    unread: list[str] = []
    for example in EXAMPLES:
        held = {_without_its_article(str(one.value)): one for one in held_in(example.said)}
        one, other = held.get(example.one), held.get(example.other)
        if one is None or other is None or one.part == other.part:
            unread.append(example.said)
        else:
            read.append((one.part, one.plainly, other.part, other.plainly, example.one_is_for, example.other_is_for))
    if not read:
        return None
    given = vectors([words for six in read for words in six])
    if len(given) != 6 * len(read):
        return None
    every = _unit(given).reshape(len(read), 6, -1)
    if not np.isfinite(every).all():
        return None
    inputs = _between(every[:, 4], every[:, 5])
    came = [settle(_parts_apart(read_as, every[:, :2], every[:, 2:4]), inputs, tuple(unread), read_as) for read_as in READ_AS]
    # The one the rest read best, and of two that are as good, the one that says more.
    return max(came, key=lambda one: (one.right, one.said))


_LOCK = checked_lock("cognition.which_goes_where")


def _by_her_encoder(words: Sequence[str]) -> Sequence[Sequence[float]]:
    from core.cognition.evidence_relevance import vectors_if_ready

    return vectors_if_ready(list(words))


@lru_cache(maxsize=1)
def _learned() -> Settled:
    came = _read(_by_her_encoder)
    if came is None:
        # Not kept, so it is learned once her encoder is there.
        raise LookupError("her encoder is not there")
    logger.info("which goes where, by %s: of %d examples, each read by the rest, %d came out right, %d wrong, and %d surely "
                "enough to say (past %.2f); %d could not be read", came.read_as, len(came.parts), came.right, came.wrong, came.said, came.sure,
                len(came.unread))
    return came


def how_it_was_settled() -> Settled | None:
    """What it has learned and how well; None where her encoder is not there."""
    with _LOCK:
        try:
            return _learned()
        # not a failure: it is learned once her encoder is there, and says nothing until then.
        except LookupError:
            return None


# ── by entailment ─────────────────────────────────────────────────────────────

Follows = Callable[[str, list[str]], "list[float] | None"]


def _role(is_for: str) -> str:
    """What an input is for, as the name of the part: "source language", of "source language. The language it is in now"."""
    return is_for.split(". ", 1)[0].strip().rstrip(".")


def _turned(said: str, one: str, other: str, one_is_for: str, other_is_for: str, follows: Follows) -> float | None:
    """How far what was said bears out each going where it is put, less how far it bears out the other way round."""
    first, second = _role(one_is_for), _role(other_is_for)
    borne = follows(said, [f"{one} is the {first}.", f"{other} is the {second}.", f"{one} is the {second}.",
                           f"{other} is the {first}."])
    if borne is None or len(borne) != 4:
        return None
    return float(borne[0] + borne[1] - borne[2] - borne[3])


@dataclass(frozen=True)
class ReadByEntailment:
    """How the examples came out read by entailment, each by itself, since nothing is learned from the others."""

    #: How sure an answer must be: beyond the surest of the examples that came out wrong.
    sure: float
    right: int
    wrong: int
    said: int


def _by_her_reader(premise: str, hypotheses: list[str]) -> list[float] | None:
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    return how_far_each_follows(premise, hypotheses)


@lru_cache(maxsize=1)
def _read_by_entailment() -> ReadByEntailment:
    came = [_turned(one.said, one.one, one.other, one.one_is_for, one.other_is_for, _by_her_reader) for one in EXAMPLES]
    if any(one is None for one in came):
        # Not kept, so it is read once her reader is there.
        raise LookupError("her reader is not there")
    turned = np.asarray(came, dtype=np.float64)
    wrong = turned[turned <= 0]
    sure = float(np.abs(wrong).max()) if len(wrong) else 0.0
    read = ReadByEntailment(sure, int((turned > 0).sum()), len(wrong), int((turned > sure).sum()))
    logger.info("which goes where, by entailment: of %d examples, %d came out right, %d wrong, and %d surely enough to "
                "say (past %.2f)", len(EXAMPLES), read.right, read.wrong, read.said, read.sure)
    return read


def how_it_reads_by_entailment() -> ReadByEntailment | None:
    """How the examples came out by entailment; None where her reader is not there. Read with no lock held: loading her
    reader writes down its place in the model lane, and a write that waits on the disk under a lock can freeze her."""
    try:
        return _read_by_entailment()
    # not a failure: it is read once her reader is there, and says nothing until then.
    except LookupError:
        return None


def which_way_round(said: str, one: Any, other: Any, one_is_for: str, other_is_for: str, *,
                    read: ReadByEntailment | None = None, follows: Follows | None = None) -> bool | None:
    """Whether what was said bears out the first thing going in the first input and the second in the second, by
    entailment: True, False where it bears out the other way round, and None where it is not sure or her reader is not
    there. "From /tmp/a, make a copy at /tmp/b" is read as bearing out "/tmp/b is the destination" and not "/tmp/a is the
    destination", which her encoder could not tell from each other."""
    read = read if read is not None else how_it_reads_by_entailment()
    if read is None or not str(said or "").strip():
        return None
    turned = _turned(said, str(one.value), str(other.value), one_is_for, other_is_for, follows or _by_her_reader)
    return turned > 0 if turned is not None and abs(turned) > read.sure else None


def which_goes_where(one: Any, other: Any, one_is_for: str, other_is_for: str, *,
                     learned: Settled | None = None, vectors: Vectors | None = None) -> bool | None:
    """Whether the first thing goes in the first input and the second in the second; False where they go the other way
    round, and None where that is not sure. Each thing is one she has (``what_each_input_is.Held``), and each input is put
    as what it is for."""
    learned = learned if learned is not None else how_it_was_settled()
    if learned is None:
        return None
    given = (vectors or _by_her_encoder)([one.part, one.plainly or one.part, other.part, other.plainly or other.part,
                                          one_is_for, other_is_for])
    if len(given) != 6:
        return None
    six = _unit(given)
    if not np.isfinite(six).all():
        return None
    part = _parts_apart(learned.read_as, six[None, :2], six[None, 2:4])[0]
    purpose = _between(six[4:5], six[5:6])[0]
    said = float(((learned.parts @ part) * (learned.inputs @ purpose)) @ learned.counts)
    return said > 0 if abs(said) > learned.sure else None
