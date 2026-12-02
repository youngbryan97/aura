"""What the things she sees are, from what she knows of such things anywhere: a zombie is trouble, a coin is worth
getting, a bat is swung, a platform is stood on, a door is a way through.

A person who sees a zombie in a game they have never played already knows a good deal: zombies are usually hostile,
so it is best kept clear of, or fought. They know a bat is something you swing, perhaps to defend yourself; that a
platform is something you stand on; that a cursor is where the mouse is, not a character. None of it is sure (this
zombie may be a friendly one), and all of it is where a person starts.

So does she. How a kind of thing usually bears on whoever is there (a danger, a thing to get, to use, to stand on, to
reach, a friend, a control to press, something to read, scenery) is hers to say, from the surest of: what meeting
things by that name did in every place she has met them (``WhatThingsAre.met_by_name``, kept from
core/agency/what_meeting_things_does.py); the mechanics she knows of every place where a name speaks of one ("spikes"
are a hazard, core/agency/mechanics_she_knows.py); and the name and her library's opening on it read by meaning beside
general sayings of each way (``BEARS_SAID``), taken only where the two readings agree. Each name is read once, beside her
work, and kept for every place after (``what_things_are``).

Her model said all of it until 1 December 2026, and what it said set the stance she took toward every new thing. It is
asked now only what such a thing usually is, and only where nothing of hers could tell how it bears; what it says is
kept as what she thinks, and sets no stance. MEASURED below (``BEARS_MEASURED``).

What she sees in one place (``WhatSheSees``, held by the guide to it, core/cognition/a_guide_to_a_place.py) is each
kind of thing by what it was seen as, what about one looked unlike its kind, and who the place's characters are, as
her model knows them: for her reasoning, her names for things and what she makes of them.

Nothing here knows a game, a site or a program.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.runtime.lockdep import checked_lock
from core.perception.names_for_observed_instances import InstanceNames, InstanceQuery

__all__ = ["BEARS", "WhatAThingIs", "WhatSheSees", "WhatThingsAre", "asked_patiently", "first_guess", "what_things_are",
           "words_shared"]

logger = logging.getLogger("Aura.WhatThingsAre")

#: How a kind of thing may bear on whoever is there.
BEARS = ("danger", "to get", "to use", "to stand on", "to reach", "a friend", "to press", "information", "scenery",
         "unsure")

#: How many names her model is asked of at once, and the most it writes.
ASKED_AT_ONCE = 8
MOST_TOKENS = 400

#: How each way a thing may bear on whoever is there is said of things in general: examples, not words looked for. A
#: name, and her library's opening on it, are each read beside them by meaning.
BEARS_SAID = {
    "danger": ("A dangerous creature that attacks and hurts people.", "Something that injures whoever touches it.",
               "A weapon fired at someone.", "A deadly hazard to keep away from."),
    "to get": ("A valuable thing people collect.", "Food that is good to eat.", "A reward that is picked up.",
               "Money and valuables."),
    "to use": ("A tool held in the hand to do a job.", "An object used to open or fix things.",
               "Equipment that is worn or carried."),
    "to stand on": ("A flat raised surface to stand on.", "A floor or ledge that holds someone up."),
    "to reach": ("A way through to another place.", "A place someone is trying to get to.",
                 "An opening one walks through."),
    "a friend": ("A loyal companion who helps.", "A kind animal kept as a pet.", "Someone on your side."),
    "to press": ("A control that is pushed to make something happen.", "A control flipped to turn a machine on."),
    "information": ("Something that shows written facts or numbers.", "A display that tells the time or a count."),
    "scenery": ("Furniture that stands in a room.", "Grass and flowers growing in a garden.",
                "Part of the landscape in the background."),
}
#: How each reading did, 1 December 2026, against labels written from the names alone: right of said, on the 76 names
#: her model had been asked of and 35 she had not met. Her model, 64 of 76 (it was never asked the 35). The name by
#: meaning, 47 of 76 and 26 of 35; where it and her library's opening on it agree, 20 of 24 and 14 of 16; with the
#: mechanics she knows first, 24 of 30 and 18 of 19. Agreement is as sure as her model was, of under half the names: the
#: rest she meets unsure, and play says. Wrong where agreed: a light switch, a refrigerator and a stove "to use", the
#: moon and a snake "a friend", a goal "to get".
BEARS_MEASURED = {"her model": (64, 76, 0, 0), "agreed": (20, 24, 14, 16), "mechanics, then agreed": (24, 30, 18, 19)}
#: Who said what a thing is.
MET, READ, MODEL_SAID = "what meeting one did", "what it means and what my library says", "her model"
#: The most names kept, across every place.
MOST_KEPT = 600


@dataclass
class WhatAThingIs:
    """What a kind of thing usually is, how it bears on whoever is there, a thought on seeing one, how one looks."""

    name: str
    usually: str = ""
    bears: str = "unsure"
    thought: str = ""
    looks: str = ""
    source: str = ""

    def as_memory(self) -> dict[str, str]:
        return {"usually": self.usually, "bears": self.bears, "thought": self.thought, "looks": self.looks,
                "source": self.source}


#: The mechanics whose words, in a thing's name, say how it bears; in the order they are believed.
_BY_MECHANIC = (("hazards", "danger"), ("enemies", "danger"), ("being seen", "danger"), ("power-ups", "to get"),
                ("collecting", "to get"), ("rescue and allies", "a friend"), ("reaching a place", "to reach"),
                ("information shown", "information"), ("decoration", "scenery"))


def first_guess(name: str) -> WhatAThingIs | None:
    """How a thing bears, from the mechanics she knows of every place, where its name speaks of one; else None."""
    from core.agency.mechanics_she_knows import mechanics_in

    found = mechanics_in(str(name or ""))
    for mechanic, bears in _BY_MECHANIC:
        if mechanic in found:
            return WhatAThingIs(name=_key(name), bears=bears, source=f"what I know of {mechanic}")
    return None


def _key(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' -]", " ", str(name or "").lower()).split())


@dataclass
class WhatThingsAre:
    """What she knows of kinds of things anywhere, by name: read once a name, kept for every place."""

    known: dict[str, WhatAThingIs] = field(default_factory=dict)
    #: What meeting things by each name did, in every place: [summed gain after touching one, touches settled, summed
    #: gain after letting one by, passes settled, summed gain after shooting one, shots settled].
    met_by_name: dict[str, list[float]] = field(default_factory=dict)
    asking: set[str] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    #: Names waiting to be asked of, the one question being asked, and who is told of answers.
    queue: list[str] = field(default_factory=list)
    asker: Any = field(default=None, repr=False)
    then: list[Any] = field(default_factory=list, repr=False)
    _owned_queues: dict[Any, list[str]] = field(default_factory=dict, repr=False)
    _owned_tasks: dict[Any, asyncio.Task] = field(default_factory=dict, repr=False)
    _owned_callbacks: dict[Any, list[Any]] = field(default_factory=dict, repr=False)
    #: The keeping under way off the loop, and whether more has been learned since it began.
    keeping: Any = field(default=None, repr=False)
    unkept: bool = False

    def of(self, name: str) -> WhatAThingIs | None:
        """What she knows of a thing by this name, from the surest that tells how it bears: what meeting things by it
        did, the mechanics she knows, the name and her library read by meaning. Else what was read of it that tells
        nothing of how it bears (her library's opening, or what her model said, as what she thinks); else None. A name
        of several words is known by its longest ending that is known ("old baseball bat" by "baseball bat")."""
        key = _key(name)
        if not key:
            return None
        words = key.split()
        endings = [" ".join(words[i:]) for i in range(len(words))]
        found = next((self.known[k] for k in endings if k in self.known), None)
        met = next((one for one in (self.met_as(k) for k in endings) if one is not None), None)
        for one in (met, first_guess(key), found if found is not None and found.source != MODEL_SAID else None):
            if one is not None and one.bears != "unsure":
                if found is None or one is found:
                    return one
                # How it bears from the surest that says; what it is, from what was read of it.
                return WhatAThingIs(name=one.name, bears=one.bears, source=one.source, usually=one.usually or found.usually,
                                    thought=one.thought or found.thought, looks=one.looks or found.looks)
        return found

    def met(self, name: str, *, touched: float = 0.0, touches: int = 0, passed: float = 0.0, passes: int = 0,
            shot: float = 0.0, shots: int = 0) -> None:
        """What meeting things seen as ``name`` did lately in a place, added to what it did everywhere."""
        key = _key(name)
        if not key or not (touches or passes or shots):
            return
        with self.lock:
            kept = self.met_by_name.setdefault(key, [0.0, 0, 0.0, 0, 0.0, 0])
            for at, value in enumerate((touched, touches, passed, passes, shot, shots)):
                kept[at] += value
            while len(self.met_by_name) > MOST_KEPT:
                del self.met_by_name[next(iter(self.met_by_name))]

    def met_as(self, key: str) -> WhatAThingIs | None:
        """How things by this name bear, from what meeting them did in every place, where enough meetings settled to
        say (as many as it takes to overrule what she was told in one place): the same measure as one place's
        (core/agency/what_meeting_things_does.py), better met than let by, worse, or worth shooting. None otherwise."""
        from core.agency.what_meeting_things_does import OVERRULES, SETTLED_ENOUGH

        kept = self.met_by_name.get(key)
        if kept is None:
            return None
        touched, touches, passed, passes, shot, shots = kept
        if touches + passes + shots < SETTLED_ENOUGH:
            return None
        if shots and shot / shots >= 0.5:
            return WhatAThingIs(name=key, bears="danger", source=MET)
        meet = (touched / touches if touches else 0.0) - (passed / passes if passes else 0.0)
        if meet <= -OVERRULES:
            return WhatAThingIs(name=key, bears="danger", source=MET)
        if meet >= OVERRULES:
            return WhatAThingIs(name=key, bears="to get", source=MET)
        return None

    def read_about(self, names: Iterable[str]) -> list[WhatAThingIs]:
        """Each name not yet read, read by meaning and in her library (``read_by_meaning``), and kept. What was read.
        Her encoder and her library are asked: off the loop."""
        wanted = [k for k in dict.fromkeys(_key(n) for n in names) if k and k not in self.known]
        read = read_by_meaning(wanted) if wanted else []
        if read:
            with self.lock:
                for one in read:
                    self.known[one.name] = one
                while len(self.known) > MOST_KEPT:
                    del self.known[next(iter(self.known))]
            self.keep()
            logger.info("what things are, read by meaning and in her library: %s", {o.name: o.bears for o in read})
        return read

    def ask_about(self, names: Iterable[str], ask: Callable[..., Awaitable[Any]] | None, *,
                  then: Callable[[list[WhatAThingIs]], Any] | None = None) -> bool:
        """Read the names not yet known, beside her work, a few at a time and one at a time (``read_about``); and ask
        her model, last, of those her readings left unsure and her library has nothing on, what such a thing usually
        is. The names wait their turn in a queue (LIVE 2026-10-10 each thing seen was asked of at once, and a dozen
        questions waited on her busy model together, most given up). ``then`` is told of what each reading and answer
        said. Whether any name was put to be read."""
        wanted = [k for k in dict.fromkeys(_key(n) for n in names) if k and k not in self.known and k not in self.asking]
        if not wanted:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # not a failure: with no running loop there is nowhere to start it, and False says it was not started
            return False
        from core.cognition.guidance_lifetime import create_guidance_task, publication_stamp

        stamp = publication_stamp()
        if stamp.lifetime is not None:
            owner = stamp.lifetime
            queue = self._owned_queues.setdefault(owner, [])
            callbacks = self._owned_callbacks.setdefault(owner, [])
            self.asking |= set(wanted)
            queue.extend(wanted)
            if then is not None:
                callbacks.append(then)
            task = self._owned_tasks.get(owner)
            if task is None or task.done():
                self.asker = create_guidance_task(self._ask_owned(ask, queue, callbacks, stamp))
                self._owned_tasks[owner] = self.asker
            return True
        self.asking |= set(wanted)
        self.queue += wanted
        if then is not None:
            self.then.append(then)
        if self.asker is None or self.asker.done():
            self.asker = loop.create_task(self._ask_in_turn(ask))
        return True

    async def _ask_owned(self, ask: Callable[..., Awaitable[Any]], queue: list[str], callbacks: list[Any], stamp: Any) -> None:
        try:
            await self._ask_in_turn(ask, queue=queue, callbacks=callbacks, stamp=stamp)
        finally:
            self.asking -= set(queue)
            queue.clear()
            callbacks.clear()
            self._owned_queues.pop(stamp.lifetime, None)
            self._owned_callbacks.pop(stamp.lifetime, None)
            self._owned_tasks.pop(stamp.lifetime, None)

    async def _ask_in_turn(self, ask: Callable[..., Awaitable[Any]] | None, *, queue: list[str] | None = None,
                           callbacks: list[Any] | None = None, stamp: Any = None) -> None:
        queue = self.queue if queue is None else queue
        callbacks = self.then if callbacks is None else callbacks
        while queue:
            batch = queue[:ASKED_AT_ONCE]
            del queue[:ASKED_AT_ONCE]
            try:
                learned = await asyncio.to_thread(self.read_about, batch)
                if stamp is not None:
                    stamp.check()
                # Her model last, as a consultant: only what her own readings could not tell and her library has
                # nothing on, and only what such a thing usually is. Kept as what she thinks: it sets no stance.
                unsure = [k for k in batch if (self.known.get(k) is None or self.known[k].bears == "unsure")
                          and not (self.known.get(k) and self.known[k].usually)
                          and self.met_as(k) is None and first_guess(k) is None]
                if unsure and ask is not None:
                    said = await _asked_of_her_model(unsure, ask)
                    if stamp is not None:
                        stamp.check()
                    with self.lock:
                        for one in said:
                            self.known[one.name] = one
                    if said:
                        self.keep()
                        logger.info("what things are, as her model would have it (unchecked): %s",
                                    {o.name: o.usually for o in said})
                    learned = [*learned, *said]
            finally:
                self.asking -= set(batch)
            if not learned:
                continue
            for then in list(callbacks):
                then(learned)

    def keep_soon(self) -> None:
        """Keep what is known, off the loop where there is one: one keeping at a time, and once more after it where
        more was learned while it was under way."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # not a failure: outside a running loop it is kept here, at once
            self.keep()
            return
        self.unkept = True
        if self.keeping is not None and not self.keeping.done():
            return
        self.unkept = False
        self.keeping = task = loop.create_task(asyncio.to_thread(self.keep))

        def again(_done: Any) -> None:
            if self.unkept:
                self.keep_soon()

        task.add_done_callback(again)

    def keep(self) -> None:
        from core.runtime.what_she_learned import named, remember

        try:
            remember(named("what holds everywhere", "what things are"), self.as_memory())
        except (RuntimeError, OSError, ValueError, TypeError) as why:
            logger.info("what things are could not be kept: %s", why)

    def as_memory(self) -> dict[str, Any]:
        with self.lock:
            return {"things": {name: one.as_memory() for name, one in self.known.items()},
                    "met": {name: list(kept) for name, kept in self.met_by_name.items()}}

    def take_in(self, held: Any) -> None:
        """What was kept. How a thing bears, as her model said it before 1 December 2026, is left: what it said such a
        thing usually is stays, as what she thinks, and the name is read again by her own readings when it is next
        seen."""
        for name, one in ((held or {}).get("things") or {}).items() if isinstance(held, dict) else ():
            if isinstance(one, dict):
                said = {k: str(one.get(k) or "") for k in ("usually", "bears", "thought", "looks", "source")}
                if said["source"] == MODEL_SAID:
                    said["bears"] = "unsure"
                    if said["thought"] and not said["thought"].startswith(_I_THINK):
                        said["thought"] = _thought(said["thought"])
                self.known[_key(name)] = WhatAThingIs(name=_key(name), **said)
        for name, kept in ((held or {}).get("met") or {}).items() if isinstance(held, dict) else ():
            if isinstance(kept, list) and len(kept) == 6:
                self.met_by_name[_key(name)] = [float(v) for v in kept]


#: How what her model said of a thing is said: what she thinks, not what she knows (Bryan, 1 December 2026: "I *THINK*
#: this may be true").
_I_THINK = "I think"


def _thought(said: str) -> str:
    """What her model said, as what she thinks: "I think a bat is swung to hit a ball." A name it starts with keeps its
    capital (core/language/words_of_the_language.py as_said_inside)."""
    from core.language.words_of_the_language import as_said_inside

    inside = as_said_inside(" ".join(str(said or "").split()))
    return f"{_I_THINK} {inside}." if inside else ""


def _library_says(name: str, store: Any) -> str:
    """The opening of the article in her library (``store``) on a thing by this name, from where it is first named: ""
    where there is none, or only a page of other things the name may mean."""
    for title in dict.fromkeys([name.capitalize(), name.rstrip("s").capitalize(), name.title()]):
        hit = store.by_title(title)
        if hit is None:
            continue
        body = " ".join(store.body(hit.doc_id, max_chars=800).split())
        at = _where_it_is_said_to_be(body, name)
        opening = " ".join(re.split(r"(?<=[.!?])\s+", body[at:])[:2]).strip(" ]")
        return "" if "may refer to" in opening or "refers to" in opening[:60] else opening
    return ""


def _where_it_is_said_to_be(body: str, name: str) -> int:
    """Where an article opens on what its thing is: the phrase that is the subject of its first "is" whose head is the
    thing's own word ("A coin is a small object"), by the parse; a picture's caption before it ("A coin from 1900") is
    passed over. Where there is no parse, where it is first named, with the article before it."""
    from core.language.english_grammar import parse

    head = name.split()[-1].lower() if name.split() else ""
    doc = parse(body)
    if doc is not None and head:
        for token in doc:
            if token.dep_ in ("nsubj", "nsubjpass") and token.head.lemma_ == "be" \
                    and token.lemma_.lower() in (head, head.rstrip("s")):
                return token.left_edge.idx
    at = max(0, body.lower().find(name.rstrip("s").lower()))
    before = body[:at].split()
    return body.rfind(before[-1], 0, at) if before and before[-1].lower() in _AN_ARTICLE else at


#: The articles of English, the grammar's closed class: what may stand before a name that opens an article.
_AN_ARTICLE = frozenset({"a", "an", "the"})


def read_by_meaning(names: Sequence[str], *, library: Any = None) -> list[WhatAThingIs]:
    """How each thing by these names bears, by her own readings: the name, and her library's opening on it, each read
    by meaning beside ``BEARS_SAID``; taken where the two agree, and "unsure" where they do not or there is no opening.
    What her library says of it is kept as what it usually is. [] where her encoder is not to hand. ``library`` is her
    library (core/knowledge/local_corpus.py) unless another is given."""
    from core.cognition.what_a_sentence_asks import nearness_to
    from core.knowledge.local_corpus import get_local_corpus_store

    names = [n for n in names if n]
    if not names:
        return []
    by_name = nearness_to([f"a {n}" for n in names], BEARS_SAID)
    if by_name is None:
        return []
    ways = list(BEARS_SAID)
    library = library if library is not None else get_local_corpus_store()
    openings = {n: _library_says(n, library) for n in names}
    said = [n for n in names if openings[n]]
    by_opening = nearness_to([openings[n] for n in said], BEARS_SAID) if said else None
    out = []
    for at, name in enumerate(names):
        named = ways[int(by_name[at].argmax())]
        opened = ways[int(by_opening[said.index(name)].argmax())] if by_opening is not None and name in said else ""
        out.append(WhatAThingIs(name=name, usually=openings[name][:240], bears=named if opened == named else "unsure",
                                thought=openings[name].split(". ")[0][:180] if openings[name] else "", source=READ))
    return out


async def _asked_of_her_model(names: list[str], ask: Callable[..., Awaitable[Any]]) -> list[WhatAThingIs]:
    """What her model says such things usually are, one sentence each: kept as what she thinks, bearing on nothing."""
    from pydantic import BaseModel, Field

    class _One(BaseModel):
        name: str = Field(description="the name, as asked")
        usually: str = Field(default="", max_length=140, description="what such a thing usually is")

    class _All(BaseModel):
        things: list[_One] = Field(default_factory=list, max_length=ASKED_AT_ONCE)

    prompt = ("What is each of these, usually, in one plain sentence? " + "; ".join(names) + ". Leave it empty where "
              "you do not know.")
    try:
        from core.cognition.asking_in_turn import THINGS

        got = await asked_patiently(ask, prompt, _All, MOST_TOKENS, matters=THINGS)
    except (RuntimeError, OSError, ValueError, TypeError, TimeoutError) as why:
        logger.info("what things are could not be asked: %s", str(why)[:160])
        return []
    out: list[WhatAThingIs] = []
    for one in getattr(got, "things", None) or []:
        key, usually = _key(one.name), " ".join(one.usually.split())
        if key in names and usually:
            out.append(WhatAThingIs(name=key, usually=usually, bears="unsure", thought=_thought(usually),
                                    source=MODEL_SAID))
    return out


#: How long to wait before asking her model again, each time it was busy with what she is doing (her thinking at each
#: move holds it; a question beside her work waits its turn rather than going unasked, LIVE 2026-10-10).
WAITS_S = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0)


async def asked_patiently(ask: Callable[..., Awaitable[Any]], prompt: str, schema: Any, most: int, *,
                          matters: int) -> Any:
    """Her model's answer, once it is this question's turn among hers (core/cognition/asking_in_turn.py), asked again
    after a wait each time it was busy; what the last try raised, where none answered."""
    from core.cognition.asking_in_turn import in_turn
    from core.cognition.guidance_lifetime import question_work

    with question_work() as stamp:
        async with in_turn(matters):
            for wait in (*WAITS_S, None):
                stamp.check()
                try:
                    answer = await ask(prompt, schema, most)
                    stamp.check()
                    return answer
                except RuntimeError:
                    if wait is None:
                        raise
                    await asyncio.sleep(wait)
    return None


_ALL: dict[str, WhatThingsAre] = {}
_LOADING = checked_lock("what_things_are.loading")


def what_things_are() -> WhatThingsAre:
    """What she knows of kinds of things, for every place: one store for her, kept between sittings (one per place her
    learning is kept in)."""
    from core.runtime.what_she_learned import _kept_in, named, recall

    where = str(_kept_in())
    with _LOADING:
        if where not in _ALL:
            _ALL[where] = WhatThingsAre()
            try:
                _ALL[where].take_in(recall(named("what holds everywhere", "what things are")))
            except (RuntimeError, OSError, ValueError, TypeError) as why:
                logger.info("what things are, kept before, could not be read: %s", why)
        return _ALL[where]


#: Words two names may share without being of one thing.
_COMMON = frozenset("""the a an of and with in on at to my your his her its their big small little old new red orange
    yellow green blue purple pink brown black white grey gray dark light thing one man woman""".split())


def words_shared(a: str, b: str) -> set[str]:
    """The words two names share that say what a thing is ("Cow" and "a purple cow": cow)."""
    def words(name: str) -> set[str]:
        return {w.rstrip("s") for w in _key(name).split() if w not in _COMMON and len(w) >= 3}
    return words(a) & words(b)


@dataclass
class WhatSheSees:
    """What she sees in one place: each kind of thing as it was seen (by the number play gave its kind), what about one
    looked unlike its kind, and who the place's characters are, as her model knows them."""

    by_kind: dict[int, str] = field(default_factory=dict)
    odd: dict[int, str] = field(default_factory=dict)
    #: The place's characters and named things, as her model knows them: name, what they are, how they usually look,
    #: whose side they are on ("you", "with you", "against you", "neither").
    cast: dict[str, dict[str, str]] = field(default_factory=dict)
    #: Kinds seen as one of the cast, by the name.
    who: dict[int, str] = field(default_factory=dict)
    #: The kind her eyes took for the player's own, and what it looked like (core/perception/where_i_am_on_screen.py).
    mine: tuple[int, str] | None = None
    instances: InstanceNames = field(default_factory=InstanceNames, repr=False)

    def saw(self, kind: int, what: str, odd: str = "", who: str = "") -> str:
        """A kind seen as ``what`` (and known by name as ``who``, where her eyes knew it): the place's character it is,
        by name, where it is one; else the name her eyes knew it by; else ""."""
        self.by_kind[kind] = what
        self.who.pop(kind, None)
        self.odd.pop(kind, None)
        if odd:
            self.odd[kind] = odd
        for name in self.cast:
            if (words_shared(name, who) or words_shared(name, what)
                    or words_shared(name, self.cast[name].get("what", "")) & set(_key(what).split())):
                self.who[kind] = name
                return name
        if who:
            self.who[kind] = who
        return who

    def take_in_cast(self, who: Iterable[Any]) -> list[str]:
        """Her model's knowledge of who and what the place has in it: what was added."""
        added: list[str] = []
        for one in who or []:
            said = one if isinstance(one, dict) else getattr(one, "model_dump", lambda: {})()
            name = " ".join(str(said.get("name") or "").split())
            if not name or len(name.split()) > 4 or _key(name) in {_key(n) for n in self.cast}:
                continue
            self.cast[name] = {k: " ".join(str(said.get(k) or "").split())[:160] for k in ("what", "looks", "side")}
            added.append(name)
        return added

    def saw_instance(self, observer: Any, query: InstanceQuery, what: str, odd: str = '', who: str = '') -> str | None:
        """Keep a semantic guess on the instance boxed in that query."""
        known = next((name for name in self.cast if words_shared(name, who) or words_shared(name, what)
                      or words_shared(name, self.cast[name].get('what', '')) & set(_key(what).split())), who)
        return known if self.instances.record_for(observer, query, what, odd, known) else None

    def refresh_instances(self, observer: Any) -> set[int]:
        """Only agreement across current peers can supply a class-wide guess."""
        if not self.instances.active(observer):
            return set()
        uncertain = set()
        for kind in {thing.kind for thing in observer.things.values()}:
            common = self.instances.consensus(observer, kind)
            if common is None:
                uncertain.add(kind)
                for field in (self.by_kind, self.who, self.odd):
                    field.pop(kind, None)
            else:
                self.saw(kind, common.what, common.odd, common.who)
        return uncertain

    def as_seen(self, kind: int) -> str:
        """What a kind is called by what it was seen as: the cast member it is, else what it looked like; "" if neither."""
        return self.who.get(kind) or self.by_kind.get(kind, "")

    def for_thinking(self) -> str:
        """What she sees and who is who, for reasoning with."""
        lines: list[str] = []
        store = what_things_are()
        seen = []
        for kind, what in list(self.by_kind.items())[:8]:
            known = store.of(what)
            bears = f" ({known.bears}{': ' + known.usually if known.usually else ''})" if known and known.bears != "unsure" else ""
            if known is not None and known.bears == "unsure" and known.source == MODEL_SAID and known.usually:
                bears = f" ({_I_THINK}, unchecked: {known.usually})"
            odd = f" [looks odd: {self.odd[kind]}]" if kind in self.odd else ""
            seen.append(f"{self.as_seen(kind)}{bears}{odd}")
        if seen:
            lines.append("What I see here: " + "; ".join(seen))
        cast = [f"{name} — {c.get('what') or '?'}" + (f", {c['side']}" if c.get("side") else "")
                for name, c in list(self.cast.items())[:6]]
        if cast:
            lines.append("Who's who, from what I know: " + "; ".join(cast))
        return "\n".join(lines)
