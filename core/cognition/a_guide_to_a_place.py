"""A guide to the place she is in: how it is worked, what it wants, what is in it, kept up to date as she goes.

A person new to a game, a program or a site does not work it out from nothing.
They read what it says, what the box says, what a friend or the web says, and
they bring what they know of games and programs in general; and they keep a
picture in their head of how this one works that changes as it does: the third
level adds lasers, the shield wore off, the arrows now steer a boat. The
picture tells them how to operate; it does not play for them.

This is that picture. It is built from every source there is, each kept with
where it came from:

- what the place shows and tells her (its instructions, hints, labels, the
  words between stages): the most trusted, and what keeps the guide current;
- what its page says of it;
- its program, where it can be had (core/perception/reading_a_program.py): only
  how it is worked (keys, pointer, controls, its instructions), never what
  play would show her later (answers, secrets, what is ahead, cheats);
- counsel from her own model, her Wikipedia and the web
  (core/cognition/taking_stock.py);
- the mechanics she knows of every place (core/agency/mechanics_she_knows.py),
  which say what each thing she finds means and how it is played.

Words outrank code: a key a program listens for that no word names is offered
only where no word names any. What the place says now outranks what it said:
a mechanic it says is gone is gone, one it says is new is added, and each such
change is kept with when it came, so she can say what changed and reason with
the place as it is now. It is informational: it says how; she decides what.

Nothing here knows a place.
"""
from __future__ import annotations

import contextvars
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from core.cognition.locks_she_met import Locks, locks_as_memory, locks_from_memory
from core.cognition.reading_a_places_progress import (  # noqa: F401 (the existing readout patterns)
    _A_READOUT,
    _A_STAGE,
    readout_from,
    stage_from,
)
from core.cognition.reading_the_rules import NOTHING, READ, Frame, Rules
from core.cognition.what_she_notices import Notebook
from core.cognition.what_things_are import WhatSheSees
from core.cognition.what_this_place_is import WhatThisPlaceIs

logger = logging.getLogger("Aura.AGuideToAPlace")

__all__ = ["MODEL", "THE_GUIDE", "Guide", "carry_over", "confirmed_by", "guide_for", "guide_of", "heard_in_play", "the_guide"]

#: Sources, most trusted first. What her own model says of a place is not one: since 1 December 2026 it is kept as what
#: she thinks (Guide.unchecked), and MODEL only marks a guide kept before then with her model's words in it.
SCREEN, TOLD, PAGE, COUNSEL, MODEL, PROGRAM = ("the screen", "its instructions", "its page", "what I looked up",
                                               "what I know of it", "its program")
#: What its code was read to say (core/cognition/what_its_code_says.py) is what the place does: above all of them.
CODE = "its code"
_TRUST = {CODE: 6, SCREEN: 5, TOLD: 4, PAGE: 3, COUNSEL: 2, MODEL: 1.5, PROGRAM: 1}

#: Sentences that say how a round is won, how it is lost, and how to do well: a manual's other sections.
_A_WIN = re.compile(r"\b(?:to win|you win|wins? (?:the|a|by|if|when)|beat (?:the|each|every|all)|complete (?:the|each|all)|"
                    r"clear (?:the|each|all)|land (?:safely|softly|gently)|safe landing|victory|until you)\b", re.I)
_A_LOSS = re.compile(r"\b(?:you lose|lose (?:a|one|all|the|your)|game over|crash\w*|you die|dies|killed|fail\w*|run out|"
                     r"runs out|don'?t let|if you (?:touch|hit|fall|miss|crash|run)|too (?:fast|hard|slow))\b", re.I)
_HOW_IT_IS_WORKED = re.compile(r"^\W*(?:use|press|hold|click|tap|move) (?:the |your )?(?:mouse|arrow|keys?|space|\w+ key|"
                               r"left|right|up|down|button)", re.I)
_A_TIP = re.compile(r"\b(?:tip|trick|best (?:way|to)|make sure|remember|be careful|slowly|gently|first|strategy|it helps|"
                    r"the key is|instead of|rather than|don'?t (?:waste|rush))\b", re.I)

#: A heading a sentence was read run into ("INSTRUCTIONS Use the arrow keys", "Winning Objective: Land safely"): the
#: section's name, not what it says.
_A_HEADING = re.compile(r"^\s*(?:(?:[A-Z]{3,}\s+){1,3}(?=[A-Z][a-z])|(?:[A-Z][A-Za-z]*\s+){0,2}(?i:objective|goal|controls?|"
                        r"instructions|how to play|rules|tips?|strategy|hint)\s*:\s*)")
#: A power that lasts a while: "invincible for 10 seconds".
_FOR_A_WHILE = re.compile(r"\bfor (\d{1,3}) (?:seconds|secs?)\b", re.I)
#: Buttons and keys that are not part of play: pressed in play, they stop it, silence it, or leave it.
_NOT_FOR_PLAY = ("pause", "mute", "unmute", "sound", "music", "menu", "quit", "exit", "credits", "more games", "options",
                 "settings", "help", "fullscreen", "level select", "home")
#: Keys a program's handlers listen for that work its menus, fields and windows, not play.
_NOT_PLAYED_BY = ("escape", "tab", "control", "shift", "alt", "home", "end", "pageup", "pagedown", "delete", "backspace",
                  "insert", "return")
#: The clusters of letters keyboards steer by, and the acts a key may be tested for in play.
_CLUSTERS = ("wasd", "ijkl", "esdf", "zqsd")
_PLAY_ACTS = ("jump", "fire", "shoot", "throw", "attack", "punch", "kick", "stomp", "thrust", "boost", "brake",
              "accelerat", "rotate", "duck", "crouch", "block", "dash", "switch", "swap")
#: What a control may be for that stops, silences or leaves play: not part of the task while it goes on.
_INTERRUPTS = ("pause", "mute", "sound", "quit", "menu", "help")
#: What the pointer may be named for where keys move her: aiming and what is done at what is aimed at.
_AIMS = ("aim", "shoot", "fire", "throw", "aim and shoot", "aim and fire", "aim and throw", "click", "attack", "launch",
         "select", "use")
#: The keys a body is moved by.
_MOVING = frozenset({"up", "down", "left", "right", *"wasdijklefzq"})
#: What a key kept for something other than play is for: the menu's keys, not play's.
_KEYS_NOT_FOR_PLAY = ("pause", "mute", "sound", "quit", "menu", "help", "restart", "play", "start", "begin", "continue",
                      "cheat")


@dataclass
class Control:
    """One control: a key ("left", "space", "w") or the pointer, what it does, and where that was learned."""

    key: str
    act: str
    source: str
    since: float = 0.0
    #: What it is said to be used on, where its words say ("Press SPACE to open doors": doors).
    on: str = ""


@dataclass
class Known:
    """A mechanic as this place has it: the evidence, from where, since when, and whether it is in play now."""

    name: str
    evidence: list[str] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)
    since: float = 0.0
    in_play: bool = True
    until: float = 0.0


@dataclass
class Guide:
    """What she knows of how one place is worked, from every source, as it is now."""

    place: str = ""
    controls: dict[str, Control] = field(default_factory=dict)
    pointer: dict[str, str] = field(default_factory=dict)
    mechanics: dict[str, Known] = field(default_factory=dict)
    goals: list[str] = field(default_factory=list)
    #: How a round is won, how it is lost, and how to do well, as the sources say it.
    win: list[str] = field(default_factory=list)
    lose: list[str] = field(default_factory=list)
    tips: list[str] = field(default_factory=list)
    #: A thing's words, and what to do about it: "meet", "avoid", "shoot".
    things: dict[str, str] = field(default_factory=dict)
    #: What the people of the place have asked of her, and offered for it (core/cognition/what_is_asked_of_her.py).
    errands: list[Any] = field(default_factory=list)
    #: A label read off the screen, and the mechanic it measures.
    readouts: dict[str, str] = field(default_factory=dict)
    #: Controls that are not part of play, by what they are for.
    not_for_play: list[str] = field(default_factory=list)
    #: What its code was read to say of how it is played (core/perception/how_a_program_plays.py), where it was.
    code_says: Any = None
    #: Its world as its code makes it: her body's physics, the ground, the clock
    #: (core/perception/a_world_as_its_code_makes_it.py), where its code was read.
    world_its_code_makes: Any = None
    #: Current source declarations only; they give no observed names or control identity.
    program_visual_assets: tuple[Any, ...] = ()
    #: Source layers propose pictures only; current pixels still establish what is visible.
    program_visual_layers: tuple[Any, ...] = ()
    #: Where the thing that draws it lies in her picture of play (left, top, width, height, as shares of the picture);
    #: None for the whole picture.
    stage_in_her_picture: Any = None
    strategy: list[str] = field(default_factory=list)
    #: (when, what changed), oldest first.
    changes: list[tuple[float, str]] = field(default_factory=list)
    stage: str = ""
    sources: set[str] = field(default_factory=set)
    #: Sentences already taken in, so a screen read again is not news.
    _read: set[str] = field(default_factory=set)
    began: float = field(default_factory=time.monotonic)
    #: Whether what it holds has been said to whoever is watching, and whether play has begun.
    said: bool = False
    playing: bool = False
    #: Whether her own model has been asked what it knows of the place (core/cognition/what_i_know_of_a_place.py).
    asked_what_i_know: bool = False
    asking_what_i_know: Any = None
    #: How her model is asked, as whoever began the work here gave it (core/cognition/what_i_know_of_a_place.py).
    ask_her_model: Any = None
    #: The sentence each control was named in, for what play confirms of it.
    named_in: dict[str, str] = field(default_factory=dict)
    #: The place's own names for things, by the part they play ("me", "goal", "get", "avoid", "shoot"), and which
    #: name each thing she sees has been given, by the part it plays and what it looks like.
    names: dict[str, list[str]] = field(default_factory=dict)
    given: dict[tuple[str, str], str] = field(default_factory=dict)
    #: What she notices there, and the theories it grew into (core/cognition/what_she_notices.py).
    notes: Notebook = field(default_factory=Notebook)
    #: What the things she sees there are, as they look, and who its characters are (core/cognition/what_things_are.py).
    seen: WhatSheSees = field(default_factory=WhatSheSees)
    #: What the place is: what it is about, who she is in it, what she works it with and by what, what she wants out of
    #: it, and what makes sense there (core/cognition/what_this_place_is.py).
    reading: WhatThisPlaceIs = field(default_factory=WhatThisPlaceIs)
    #: Her plan from where things start to what she is there to do, the asking of it under way, and why it is to be
    #: made again (core/cognition/a_plan_to_an_end.py).
    plan: Any = None
    planning: Any = None
    plan_again_because: str = ""
    #: What she has found the things here do when acted on, a line each (core/agency/where_things_lead.py); and what she
    #: has built here so far, in a line, for a plan made again after a test of it.
    found_to_do: list[str] = field(default_factory=list)
    built: str = ""
    #: Ways here that would not open yet, what each wants, and what she has gained (core/cognition/locks_she_met.py).
    locks: Locks = field(default_factory=Locks)
    #: The place's sentences as she read them: what each asks, and its lesson as a procedure
    #: (core/cognition/reading_the_rules.py).
    rules: Rules = field(default_factory=Rules)
    #: What reading the place's sentences beside her work changed in the guide, as lines not yet said.
    unsaid: list[str] = field(default_factory=list)
    #: What her model said of the place, as a consultant (core/cognition/what_i_know_of_a_place.py): what a source of
    #: hers agreed with, and what nothing she has could check, which she thinks may be so and is to check. Neither is
    #: read for goals, things, controls or how a round goes: it is what she bears in mind, said as what it is.
    checked_by_her_sources: list[str] = field(default_factory=list)
    unchecked: list[str] = field(default_factory=list)
    #: Where a test of what she built stopped: the middle of the part placed there and its size, the join to mend
    #: (core/agency/mending_what_broke.py).
    broke_at: tuple[float, float, float] | None = None
    #: The board game she settled the place is, where it is one: its family, the variation of it, and which side is hers
    #: (core/agency/playing_a_board.py).
    board: dict[str, Any] = field(default_factory=dict)
    #: How the place works, axis by axis, as last worked out from what it has said (core/agency/how_a_game_works.py);
    #: and what her play there has shown of each, which outweighs what was said.
    how: Any = None
    how_seen: dict[str, Any] = field(default_factory=dict)
    #: What she last said of how the place works, so it is said again only where it has changed.
    how_said: str = ""

    # -- taking things in ---------------------------------------------------------------------------------------

    def take_in(self, source: str, said: str | Iterable[str], at: float | None = None, *,
                passages: Iterable[str] | None = None) -> list[str]:
        """Writing from one source: its controls, goals, things, readouts and mechanics; what it changed, said.
        ``passages`` are what its rules are read from, where its sentences are not: a screen's words read whole.

        Her model's words are not taken in as the place's: what it says of a place is kept as what she thinks, unchecked
        or checked by a source of hers (``unchecked``, ``checked_by_her_sources``), and sets nothing here."""
        from core.agency.mechanics_she_knows import changes_told, mechanics_in

        if source == MODEL:
            return []
        at = time.monotonic() if at is None else at
        lines = [said] if isinstance(said, str) else list(said)
        sentences = [s.strip() for line in lines for s in re.split(r"(?<=[.!?])\s+|\n|•", str(line or "")) if s and s.strip()]
        new = [s for s in sentences if s.lower() not in self._read]
        if not new:
            return []
        self._read |= {s.lower() for s in new}
        self.sources.add(source)
        text = " ".join(new)
        news: list[str] = []
        self._controls_from(new, source, at)
        news += self._errands_from(new)
        goals_before = list(self.goals)
        self._goals_and_things_from(new)
        news += said_for_itself(self, [g for g in self.goals if g not in goals_before])
        # Every passage the place shows is read for what it asks; one read before is understood at once, and the rest
        # beside her work. What the place says it is for is read there too.
        self.rules.hear(new if passages is None else passages)
        news += rules_read(self, self.rules.in_order())
        self.read_beside()
        self._sections_from(new)
        self._names_from(new)
        if source == SCREEN:
            # A label read off the screen with a value beside it; an instruction ("Watch your fuel") is not one.
            for label in new:
                readout_from(self, label)
        news += stage_from(self, text, at)
        # New to play, not merely read first: what the place shows after play has begun that it had not shown before.
        late = self.playing and source == SCREEN and bool(self.mechanics)
        # What the place says is new or gone first; then what it only mentions.
        for how, name, sentence in changes_told(text):
            news += self._changed(how, name, sentence, at)
        for name, evidence in mechanics_in(text).items():
            news += self._know(name, evidence, source, at, late=late)
        return news

    def take_in_program(self, read: Any, at: float | None = None) -> None:
        """What a program says of how it is worked, as the least trusted source; its instructions as its words."""
        from core.agency.mechanics_she_knows import mechanics_in

        # A new acquisition replaces the current source scope, including a
        # failed acquisition. Historical declarations cannot keep artwork live.
        self.program_visual_assets = tuple(getattr(read, 'visual_assets', ()) or ())
        self.program_visual_layers = tuple(getattr(read, 'visual_layers', ()) or ())
        if not read:
            return
        at = time.monotonic() if at is None else at
        # The instructions a program holds are what it tells its player, as a manual does: its instructions.
        words = [str(w) for w in getattr(read, "words", []) or [] if w]
        # A program's words are its screens' sentences, their lines joined (core/perception/reading_a_program.py).
        self.take_in(TOLD, words, at, passages=words)
        for key, purpose in (getattr(read, "keys", {}) or {}).items():
            if key not in self.controls:
                self.controls[key] = Control(key, purpose or "", PROGRAM, at)
            if purpose in _INTERRUPTS and purpose not in self.not_for_play:
                self.not_for_play.append(f"{purpose} ({key})")
        for act in getattr(read, "keyed", []) or []:
            self.pointer.setdefault(f"keys kept for {act}", PROGRAM)
        for use in getattr(read, "pointer", []) or []:
            self.pointer.setdefault(use, PROGRAM)
        for button in getattr(read, "buttons", []) or []:
            if button in _NOT_FOR_PLAY and button not in self.not_for_play:
                self.not_for_play.append(button)
        for name, evidence in mechanics_in(program=getattr(read, "text", "")).items():
            self._know(name, evidence, PROGRAM, at)
        for name in getattr(read, "mechanics_found", []) or []:
            self._know(name, ["its program shows it"], PROGRAM, at)
        self.sources.add(PROGRAM)
        # What its code says of how it is played is the surest thing known of it (core/cognition/what_its_code_says.py).
        from core.cognition.what_its_code_says import take_in_how_it_plays

        take_in_how_it_plays(self, getattr(read, "plays", None), at)
        self.world_its_code_makes = getattr(read, "world", None) or self.world_its_code_makes

    def take_in_counsel(self, told: str, at: float | None = None) -> None:
        if told:
            self.strategy += [s for s in re.split(r"(?<=[.!?])\s+", told) if s and s not in self.strategy][:6]
            self.take_in(COUNSEL, told, at)

    # -- what it holds ---------------------------------------------------------------------------------------------

    def keys_for_play(self) -> list[str]:
        """The keys play is worked by: those words name; a program's only where no word names a key."""
        local_controls = any(c.source in (CODE, SCREEN, TOLD, PAGE) for c in self.controls.values())
        worded = [c.key for c in self.controls.values() if c.source != PROGRAM and c.key != "the pointer"
                  and (not local_controls or c.source != COUNSEL)
                  and not self._not_for_play_act(c.act)]
        if worded or any(c.source != PROGRAM for c in self.controls.values()):
            # Words that name only what keys do ("space to attack") say nothing of how she moves: the keys its
            # program moves her by are kept beside them.
            if worded and not set(worded) & _MOVING:
                worded += [c.key for c in self.controls.values() if c.source == PROGRAM and c.key in _MOVING
                           and c.key not in worded]
            return worded
        # A program's handlers listen for keys its menus and its debugging use too: only the keys play is usually
        # worked by are taken from it, digits only where it switches between things.
        coded = [c for c in self.controls.values() if c.source == PROGRAM and c.key != "the pointer"
                 and not self._not_for_play_act(c.act) and c.key not in _NOT_PLAYED_BY]
        letters = {c.key for c in coded if len(c.key) == 1 and c.key.isalpha()}
        clusters = {k for cluster in _CLUSTERS if set(cluster) <= letters for k in cluster}
        # A letter a program tests is a key of play only in a cluster keyboards steer by, or tested for something play
        # does: letters tested one after another spell a code (a cheat, a name), not controls.
        return [c.key for c in coded
                if (not c.key.isdigit() or "switching" in self.mechanics)
                and (not (len(c.key) == 1 and c.key.isalpha()) or c.key in clusters or c.act in _PLAY_ACTS)]

    def pointer_named(self) -> bool:
        """Whether the place is worked with the pointer, by words; or by its program where no word names any control.
        Where keys move her and the pointer aims or shoots ("WASD to move, mouse to aim"), it is worked by the keys,
        the pointer only aiming: LIVE 2026-10-09 the reticle that followed the mouse was taken for her, and the body
        her keys moved was never found."""
        pointer = self.controls.get("the pointer")
        if self.pointer.get("moves"):
            return True
        if self.pointer_aims():
            return False
        if pointer is not None:
            return True
        worded = any(c.source != PROGRAM for c in self.controls.values())
        return not worded and any(use in ("steers", "aims", "drags") for use in self.pointer)

    def pointer_aims(self) -> bool:
        """Whether keys move her and the pointer only aims or shoots: her body is found by the keys, not the pointer.
        Not where the place's words say the pointer moves her."""
        pointer = self.controls.get("the pointer")
        return (pointer is not None and pointer.act in _AIMS and not self.pointer.get("moves")
                and any(key in _MOVING for key in self.keys_for_play()))

    def in_play(self, name: str) -> bool:
        known = self.mechanics.get(name)
        return bool(known and known.in_play and (not known.until or time.monotonic() < known.until))

    def measures(self, label: str) -> str:
        """The mechanic a label on the screen measures ("health", "charging", "a clock"), or ""."""
        from core.agency.mechanics_she_knows import what_a_label_measures

        said = " ".join(str(label or "").lower().split())
        return self.readouts.get(said) or what_a_label_measures(said)

    def is_not_for_play(self, label: str) -> bool:
        said = " ".join(str(label or "").lower().split())
        return any(re.search(rf"\b{re.escape(c.split(' (')[0])}\b", said) for c in self.not_for_play) or said in _NOT_FOR_PLAY

    def has_said(self, name: str) -> bool:
        """Whether the place's words, or what was said of it, have ``name`` in them as a name of something in it: not
        the place's own name, nor the last part of it (its title after the maker's)."""
        key = " ".join(name.lower().split())
        if not key or key in {" ".join(part.lower().split()) for part in (self.place, self.place.split(":")[-1])}:
            return False
        return any(key in sentence for sentence in self._read) or any(key == n.lower() for n in self.seen.cast)

    def is_to_read(self, label: str) -> bool:
        """Whether a label on the screen is information to read, not something to press."""
        said = " ".join(str(label or "").lower().split())
        return said in self.readouts or bool(self.measures(said)) and len(said.split()) <= 3

    def changed_since(self, since: float) -> list[str]:
        return [what for when, what in self.changes if when > since]

    # -- saying it -------------------------------------------------------------------------------------------------

    def says(self) -> str:
        """The guide as a person would give it before handing over: what it is for, how a round is won and lost, how it
        is worked, how its mechanics behave, what to get and keep clear of, what to watch, and a plan; each part from
        where it came. "" where it holds nothing worth saying."""
        lines: list[str] = []
        goal = self.goals[0] if self.goals else ""
        if goal:
            lines.append(f"• Goal: {_short(goal)}")
        win = next((w for w in self.win if w != goal and _says_how(w)), "")
        if win:
            lines.append(f"• To win: {_short(win)}")
        lose = next((w for w in self.lose if _says_how(w)), "")
        if lose:
            lines.append(f"• What loses: {_short(lose)}")
        controls = self._controls_said()
        if controls:
            lines.append(f"• {controls}")
        for mechanic in self._the_mechanics_that_matter()[:2]:
            lines.append(f"• How it works ({mechanic.name}): {mechanic.what}; {mechanic.means}.")
        get = [w for w, st in self.things.items() if st == "meet"][:3]
        avoid = [w for w, st in self.things.items() if st == "avoid"][:3]
        if get or avoid:
            lines.append("• " + "; ".join(([f"worth getting: {_listed(get)}"] if get else [])
                                          + ([f"keep clear of: {_listed(avoid)}"] if avoid else [])).capitalize() + ".")
        watch = list(dict.fromkeys([*self.readouts, *(n for n in ("fuel", "health", "lives", "a clock") if self.in_play(n))]))
        if watch:
            lines.append(f"• Watch: {_listed(watch[:4])}.")
        # A plan from what helped or was told, else from how its controls behave (a control's mechanic before the
        # world's).
        mattering = sorted(self._the_mechanics_that_matter(), key=lambda m: m.kind != "control")
        plan = self.tips[0] if self.tips else (mattering[0].play if mattering else "")
        if plan:
            lines.append(f"• Plan: {_short(re.sub(r'^(?:tips?|hint|strategy)\s*:\s*', '', plan, flags=re.I))}")
        crafts = [c for c in crafts_of(self, most=4) if not c.foundational][:1]
        if crafts:
            lines.append(f"• As people play it: {_short(crafts[0].moment, 170).rstrip('.')}, because {crafts[0].why}.")
        if self.not_for_play:
            names = list(dict.fromkeys(c.split(" (")[0] for c in self.not_for_play))[:3]
            lines.append(f"• Its {_listed(names)} controls aren't part of play.")
        if len(lines) < 2:
            return ""
        sources = [x for x in (CODE, SCREEN, TOLD, PAGE, COUNSEL, MODEL, PROGRAM) if x in self.sources]
        place = f" to {self.place}" if self.place and len(self.place) <= 60 else ""
        return f"My guide{place}, from {_listed(sources)}:\n" + "\n".join(lines)

    def _the_mechanics_that_matter(self) -> list[Any]:
        """The mechanics in play that say most about how this place behaves, the ones its words speak of first."""
        from core.agency.mechanics_she_knows import known

        found = []
        for name, kept in self.mechanics.items():
            mechanic = known(name)
            if mechanic is None or not self.in_play(name) or name in _SAID_ELSEWHERE or mechanic.kind not in _BEHAVES:
                continue
            worded = any(source != PROGRAM for source in kept.sources)
            # One word alone is a weak sign: LIVE 2026-10-10 a tunnel racer's "Zip Arrows 1000 pts" made it a place of
            # forms to fill. What more than one thing speaks of comes first.
            strong = len(set(kept.evidence)) >= 2
            found.append((0 if worded else 1, 0 if strong else 1, _BEHAVES.index(mechanic.kind), -len(kept.evidence),
                          mechanic))
        return [mechanic for *_rank, mechanic in sorted(found, key=lambda row: row[:4])]

    def in_brief(self) -> str:
        """What a move is chosen with: what it is for, how it is worked, what to get and keep clear of, what is not part
        of the task, and what changed lately; short, as it is read at every move."""
        lines = [f"Place: {self.place}" if self.place else "", self.reading.for_thinking(), self.rules.for_thinking(),
                 "Goal: " + _short(self.goals[0]) if self.goals else "",
                 "What loses: " + _short(self.lose[0]) if self.lose else "",
                 self._controls_said(),
                 "Things: " + ", ".join(f"{w} ({s})" for w, s in list(self.things.items())[:6]) if self.things else "",
                 "Not part of the task: " + ", ".join(self.not_for_play[:4]) if self.not_for_play else "",
                 "Lately changed: " + " | ".join(what for _when, what in self.changes[-2:]) if self.changes else ""]
        noted = self.notes.for_thinking(time.monotonic()) if self.notes is not None else ""
        crafts = [c for c in crafts_of(self, most=4) if not c.foundational][:1]
        craft = f"As people play it: {_short(crafts[0].moment, 160)}" if crafts else ""
        return "\n".join(line for line in [*lines, craft, self.seen.for_thinking(), noted] if line)[:1600]

    def for_thinking(self) -> str:
        """Everything it holds, plainly, for reasoning with: what she is told, never what she must do."""
        lines = [f"Place: {self.place}" if self.place else "", self.reading.for_thinking(), self.rules.for_thinking(),
                 self.plan.for_thinking() if self.plan is not None else "", self.locks.for_thinking(),
                 self._controls_said(),
                 "Goals: " + " | ".join(self.goals[:4]) if self.goals else "",
                 "Asked of me: " + " | ".join(e.says() for e in self.errands[-4:]) if self.errands else "",
                 "Mechanics in play: " + ", ".join(n for n in self.mechanics if self.in_play(n))
                 if any(self.in_play(n) for n in self.mechanics) else "",
                 "Gone from play: " + ", ".join(n for n in self.mechanics if not self.in_play(n))
                 if any(not self.in_play(n) for n in self.mechanics) else "",
                 "Things: " + ", ".join(f"{w} ({s})" for w, s in list(self.things.items())[:8]) if self.things else "",
                 "Read off the screen: " + ", ".join(f"{w} ({m})" for w, m in list(self.readouts.items())[:8])
                 if self.readouts else "",
                 "Not part of the task: " + ", ".join(self.not_for_play[:6]) if self.not_for_play else "",
                 f"Now: {self.stage}" if self.stage else "",
                 "Lately changed: " + " | ".join(what for _when, what in self.changes[-3:]) if self.changes else "",
                 "To win: " + " | ".join(self.win[:2]) if self.win else "",
                 "What loses: " + " | ".join(self.lose[:2]) if self.lose else "",
                 "Tips: " + " | ".join(self.tips[:3]) if self.tips else "",
                 "Counsel: " + " ".join(self.strategy[:3]) if self.strategy else "",
                 "My model says, and a source of mine agrees: " + " | ".join(self.checked_by_her_sources[:2])
                 if self.checked_by_her_sources else "",
                 "I think, unchecked (my model's word alone): " + " | ".join(self.unchecked[:2]) if self.unchecked else ""]
        from core.agency.mechanics_she_knows import known
        from core.agency.the_craft_of_play import PRINCIPLES

        for craft in crafts_of(self):
            lines.append(f"How people play it ({craft.name}): first, {craft.first}; then, {craft.moment}; over a round, "
                         f"{craft.strategy}; not {craft.mistakes}. Why: {craft.why}.")
        lines.append("What all good play rests on: " + "; ".join(PRINCIPLES[:5]) + ".")
        lines.append(self.seen.for_thinking())
        if self.notes is not None and self.notes.for_thinking(time.monotonic()):
            lines.append(self.notes.for_thinking(time.monotonic()))
        for name in [n for n in self.mechanics if self.in_play(n)][:6]:
            mechanic = known(name)
            if mechanic is not None:
                lines.append(f"{name}: {mechanic.means}; {mechanic.play}")
        return "\n".join(line for line in lines if line)

    # -- inside -----------------------------------------------------------------------------------------------------

    def _controls_from(self, sentences: list[str], source: str, at: float) -> None:
        from core.agency.the_controls_a_game_names import a_legend_of_controls, controls_named_in

        for sentence in sentences:
            # A legend names controls by what they do beside pictures of their keys: each is the key custom gives it.
            for name, key in a_legend_of_controls(sentence):
                if key and key not in self.controls:
                    self.controls[key] = Control(key, name, source, at)
                    self.named_in[key] = sentence[:200]
            keys, pointer = controls_named_in(sentence, keys_without_words=(), during_play=True)
            act, on = _the_act_and_what_on(sentence)
            own = _each_controls_own_act(sentence)
            for key in keys:
                known = self.controls.get(key)
                if known is None or _TRUST.get(source, 0) >= _TRUST.get(known.source, 0):
                    act_of, on_of = own.get(key, (act, on))
                    self.controls[key] = Control(key, act_of or (known.act if known else ""), source, at,
                                                 on=on_of or (known.on if known else ""))
                    self.named_in[key] = sentence[:200]
            if pointer:
                known = self.controls.get("the pointer")
                if known is None or _TRUST.get(source, 0) >= _TRUST.get(known.source, 0):
                    act_of, on_of = own.get("the pointer", (act, on))
                    self.controls["the pointer"] = Control("the pointer", act_of or (known.act if known else ""), source,
                                                           at, on=on_of or (known.on if known else ""))
                # What the pointer moves is kept apart from what a click does: LIVE 2026-10-11 "USE THE MOUSE TO MOVE
                # MAC. THEN CLICK TO THROW THE BALL" kept only the throw, the pointer was taken to aim, and Mac was
                # never moved while the eggs fell.
                moved = moved_by_the_pointer(sentence)
                if moved and source != PROGRAM:
                    self.pointer["moves"] = moved

    def _errands_from(self, sentences: list[str]) -> list[str]:
        """What the place's people ask of her: kept, the thing wanted made a thing to get, and each said once."""
        from core.cognition.what_is_asked_of_her import errands_in

        said: list[str] = []
        for sentence in sentences:
            for errand in errands_in(sentence):
                if any(e.want == errand.want for e in self.errands):
                    continue
                self.errands.append(errand)
                self.things.setdefault(errand.want, "get")
                said.append(errand.says())
        del self.errands[:-8]
        return said

    def read_beside(self) -> bool:
        """Read the place's sentences not yet read, beside her work (core/cognition/reading_the_rules.py): what they
        change here (what the place says it is for leads) kept as lines to say. Whether set going."""
        from core.cognition.reading_the_rules import read_the_rules_beside
        from core.language.english_grammar import held

        # Taking words in never loads the grammar as a side effect: her app warms it as it starts
        # (interface/server.py), and until it is in, what is unread stays unread for the next time.
        if not held():
            return False
        return read_the_rules_beside(self, then=lambda frames: self.unsaid.extend(rules_read(self, frames)))

    def _goals_and_things_from(self, sentences: list[str]) -> None:
        from core.agency.the_controls_a_game_names import without_a_legend
        from core.cognition.what_a_sentence_asks import things_there
        from core.epistemics.what_her_record_refutes import held
        from core.perception.what_a_legend_shows import stance_of

        said: list[tuple[str, str]] = []
        for sentence in sentences:
            # A legend of controls says nothing of the things in the place: LIVE 2026-10-10 "Forward Reverse Turn left
            # Turn right Quit Music on/off" was taken for a game's goal. What the place is for is read with its rules.
            sentence = without_a_legend(_A_HEADING.sub("", sentence))
            # Each thing by what its own clause says to do about it ("steer the cart and collect the coins": the coins
            # are to get), else by what a caption beside it says ("Candy: gives you invincibility").
            # A caption ("Candy: gives you invincibility") is read by her reader of entailment, where she already holds
            # it: what she hears here is not held up while it loads (core/perception/what_a_legend_shows.py).
            said.extend((thing, _STANCE_OF_A_VERB.get(verb.lower(), "") or (stance_of(sentence) if held() else ""))
                        for verb, thing in _things_spoken_of(sentence))
        said = [(thing, stance) for thing, stance in said if stance]
        # Only what names something in the place one can act on: not a time, an amount, a manner or a page ("same time",
        # "the way", a wiki's name), by her encoder where she holds it (what_a_sentence_asks.things_there).
        there = things_there([thing for thing, _stance in said])
        for (thing, stance), kept in zip(said, there if there is not None else [True] * len(said), strict=True):
            if kept:
                self.things[thing] = stance
        del self.goals[:-8]

    def _names_from(self, sentences: list[str]) -> None:
        """The place's own names for what plays each part: what its controls move, where it is to be brought, what to
        get, keep clear of and shoot."""
        from core.cognition.what_a_sentence_asks import things_there

        named = [(part, _a_name(found.group(1))) for sentence in sentences for part, says in _NAMING
                 for found in says.finditer(sentence)]
        named = [(part, name) for part, name in named if name and name not in self.names.get(part, [])]
        # Who she is, and what she is to get, keep clear of or shoot, each names something in the place ("good job",
        # "keep it low" and "in air" were taken for her, "extra turns" for a thing to get); where she is to go is a
        # place, and is not weighed so (what_a_sentence_asks.things_there).
        weighed = list(dict.fromkeys(name for part, name in named if part != "goal"))
        there = things_there(weighed)
        not_there = {name for name, kept in zip(weighed, there or [], strict=False) if not kept}
        for part, name in named:
            if not (part != "goal" and name in not_there) and name not in self.names.setdefault(part, []):
                self.names[part].append(name)
        # Whose the place is, by its title ("Buddy's Big Adventure"): who she likely plays, after what its words say.
        for found in _A_TITLE_OWNER.finditer(self.place or ""):
            name = _a_name(found.group(1))
            if name and name not in self.names.setdefault("me", []):
                self.names["me"].append(name)
        for thing, stance in self.things.items():
            part = {"meet": "get", "avoid": "avoid", "shoot": "shoot"}.get(stance, "")
            name = _a_name(thing)
            if part and name and name not in self.names.setdefault(part, []):
                self.names[part].append(name)

    def name_for(self, part: str, looks: str, *, alternatives: tuple[str, ...] = ()) -> str:
        """What the place calls the thing she sees that plays ``part``, looking like ``looks`` (a colour); "" where its
        words name nothing for it. The same thing keeps its name; two things are not given one name."""
        if (part, looks) in self.given:
            return self.given[(part, looks)]
        taken = set(self.given.values())
        candidates = [n for p in (part, *alternatives) for n in self.names.get(p, []) if n not in taken]
        if not candidates:
            return ""
        coloured = [n for n in candidates if looks and looks in n.split()]
        name = (coloured or candidates)[0]
        self.given[(part, looks)] = name
        return name

    def _sections_from(self, sentences: list[str]) -> None:
        """Each sentence that says how a round is won or lost, or how to do well, kept under that."""
        from core.agency.the_controls_a_game_names import without_a_legend

        for sentence in (without_a_legend(_A_HEADING.sub("", s)) for s in sentences):
            if len(sentence.split()) < 3:
                continue
            # A sentence that says how the controls work says that, not how a round is won or lost: "Use the mouse to
            # move him to catch the eggs before they crash" is no loss (LIVE-like 2026-10-10).
            controls = bool(_HOW_IT_IS_WORKED.search(sentence))
            for kept, says in ((self.win, _A_WIN), (self.lose, _A_LOSS), (self.tips, _A_TIP)):
                if says.search(sentence) and sentence not in kept and not (controls and kept is not self.tips):
                    kept.append(sentence[:220])
                    del kept[:-6]

    def _know(self, name: str, evidence: list[str], source: str, at: float, *, late: bool = False) -> list[str]:
        known = self.mechanics.get(name)
        if known is None:
            known = self.mechanics[name] = Known(name, since=at)
            if late:
                # First read once play is under way: a note of hers, not news. What the place says is new is said
                # (``_changed``); a screen that only mentions a thing is not.
                self.changes.append((at, f"{name} first read of"))
                self.notes.notice(f"read of {name}", f"this place speaks of {name} now", at, kind="read of")
        known.evidence += [e for e in evidence if e not in known.evidence][:6]
        known.sources.add(source)
        return []

    def _changed(self, how: str, name: str, sentence: str, at: float) -> list[str]:
        new = name not in self.mechanics
        known = self.mechanics.setdefault(name, Known(name, since=at))
        was = known.in_play and not new
        known.in_play = how == "added"
        lasts = _FOR_A_WHILE.search(sentence)
        known.until = at + float(lasts.group(1)) if lasts and how == "added" else 0.0
        if was == known.in_play and how == "added" and not known.until:
            return []
        said = f"{name} {'came into play' if how == 'added' else 'went out of play'}: “{sentence[:120]}”"
        self.changes.append((at, said))
        del self.changes[:-40]
        return [f"Something changed: {said}."]

    def _controls_said(self) -> str:
        by_act: dict[str, list[str]] = {}
        playing = set(self.keys_for_play()) | {"the pointer"}
        for control in self.controls.values():
            if control.source == PROGRAM and control.key not in playing:
                continue
            by_act.setdefault(f"{control.act} {control.on}".strip() if control.act else "?", []).append(control.key)
        said = [f"{_listed(keys)} {'to ' + act if act != '?' else ''}".strip() for act, keys in by_act.items()]
        uses = [use for use in self.pointer if not use.startswith("keys kept")]
        if uses and "the pointer" not in self.controls:
            said.append(f"the mouse {_listed(uses)}")
        return ("Controls: " + "; ".join(said) + ".") if said else ""

    @staticmethod
    def _not_for_play_act(act: str) -> bool:
        return act in _KEYS_NOT_FOR_PLAY

    # -- kept between sittings ------------------------------------------------------------------------------------

    def as_memory(self) -> dict[str, Any]:
        from core.cognition.a_plan_to_an_end import plan_as_memory

        return {"place": self.place,
                "controls": {k: [c.act, c.source, c.on] for k, c in self.controls.items()},
                "pointer": dict(self.pointer),
                "mechanics": {n: {"evidence": k.evidence[:6], "sources": sorted(k.sources), "in_play": k.in_play}
                              for n, k in self.mechanics.items()},
                "goals": self.goals[:8], "things": dict(list(self.things.items())[:40]),
                "readouts": dict(list(self.readouts.items())[:40]), "not_for_play": self.not_for_play[:20],
                "strategy": self.strategy[:6], "stage": self.stage, "sources": sorted(self.sources),
                "names": {part: names[:6] for part, names in self.names.items()},
                "notes": self.notes.as_memory() if self.notes is not None else {},
                "reading": self.reading.as_memory(),
                # What the place's own words said to do, her plan, and the ways that would not open: known on the next
                # visit before anything is read again.
                "rules_heard": self.rules.heard[-40:], "plan": plan_as_memory(self.plan),
                "locks": locks_as_memory(self.locks), "board": dict(self.board),
                "checked_by_her_sources": self.checked_by_her_sources[:4], "unchecked": self.unchecked[:4]}

    @classmethod
    def from_memory(cls, held: Any, place: str = "") -> Guide:
        from core.cognition.a_plan_to_an_end import plan_from_memory

        guide = cls(place=place)
        if not isinstance(held, dict):
            return guide
        guide.place = str(held.get("place") or place)
        for key, (act, source, *on) in (held.get("controls") or {}).items():
            guide.controls[key] = Control(key, act, source, on=str(on[0]) if on else "")
        guide.pointer = dict(held.get("pointer") or {})
        if str(guide.pointer.get('moves') or '').lower() in ('from', 'between'):
            # Older reads mistook a route preposition for a controlled body.
            guide.pointer.pop('moves', None)
        for name, known in (held.get("mechanics") or {}).items():
            guide.mechanics[name] = Known(name, list(known.get("evidence") or []), set(known.get("sources") or []),
                                          in_play=bool(known.get("in_play", True)))
        guide.goals, guide.things = list(held.get("goals") or []), dict(held.get("things") or {})
        guide.readouts, guide.not_for_play = dict(held.get("readouts") or {}), list(held.get("not_for_play") or [])
        guide.strategy, guide.stage = list(held.get("strategy") or []), str(held.get("stage") or "")
        guide.sources = set(held.get("sources") or [])
        guide.names = {part: list(names) for part, names in (held.get("names") or {}).items()}
        guide.notes = Notebook.from_memory(held.get("notes"))
        guide.reading = WhatThisPlaceIs.from_memory(held.get("reading"))
        guide.rules.hear([str(p) for p in held.get("rules_heard") or []])
        guide.plan = plan_from_memory(held.get("plan"))
        guide.locks = locks_from_memory(held.get("locks"))
        guide.board = dict(held.get("board") or {})
        guide.checked_by_her_sources = [str(x) for x in held.get("checked_by_her_sources") or []][:4]
        guide.unchecked = [str(x) for x in held.get("unchecked") or []][:4]
        if MODEL in guide.sources:
            _what_her_model_filled_in_left(guide)
        return guide


#: Where a place's words name what plays each part: what its controls move ("guide the lander", "help Bloo"), where it
#: is to be brought ("onto the landing platform", "reach the exit"), and what to get, keep clear of and shoot.
_A_NOUN = r"((?:[A-Za-z]+'s\s+)?(?:the\s+|your\s+|a\s+|an\s+)?[A-Za-z][A-Za-z -]{1,32}?)"
_ENDS = (r"(?=\s+(?:onto|to|into|through|around|across|safely|slowly|and|with|by|using|past|so|while|before|without|from|"
         r"back|forth|about|along|over|up|down|left|right|"
         r"in|on|at|as|escape|find|get|reach|save|stop|enjoy|catch|collect|win|land|fly|jump|run|"
         # The control that does it, as the next words: "Control the girls press [1] to switch" (LIVE 2026-10-11 "That's
         # me: the girls press at the top").
         r"press|presses|click|clicks|hold|tap|use|uses|type|switch)\b|[.,!;:)]|$)")
_NAMING = (
    ("me", re.compile(r"\b(?:guide|control|steer|drive|park|ride|fly|pilot|move|help|lead|play as|playing as:?|you are|you're|you play)\s+"
                      + _A_NOUN + _ENDS, re.I)),
    ("goal", re.compile(r"\b(?:onto|land on|reach|get to|into|bring (?:it|them) to)\s+" + _A_NOUN + _ENDS, re.I)),
    ("get", re.compile(r"\b(?:collect|grab|catch|pick up|gather)\s+(?:all\s+|every\s+|as many\s+)?" + _A_NOUN + _ENDS, re.I)),
    ("avoid", re.compile(r"\b(?:avoid|dodge|watch out for|beware of|keep away from|don'?t (?:touch|hit)|escape(?: from)?|"
                         r"flee(?: from)?|run from|get away from|hide from)\s+" + _A_NOUN + _ENDS, re.I)),
    ("friend", re.compile(r"\b(?:rescue|save|protect|free|defend)\s+(?:all\s+|every\s+)?" + _A_NOUN + _ENDS, re.I)),
    ("shoot", re.compile(r"\b(?:shoot|destroy|defeat|blast|zap|stop)\s+(?:all\s+|every\s+)?" + _A_NOUN + _ENDS, re.I)),
)
#: A title that says whose the place is: "Buddy's Big Adventure", "Dexter's Laboratory: Robot Rampage".
_A_TITLE_OWNER = re.compile(r"(?:^|[:\-–]\s*)(?:The\s+)?([A-Z][\w.-]*(?:\s+[A-Z][\w.-]*){0,2})['’]s\s+[A-Z]")
#: Words that make a phrase an act, not a thing: "crashing into obstacles", "landing too hard" (LIVE 2026-10-10 both
#: were said as things that cost her: "The landing too hards cost me").
_OF_AN_ACT = frozenset("into onto too off through very without against".split())
#: Words that are no name for a thing.
_NOT_A_NAME = frozenset("""the a an your you it its them they this that these those what which keys key arrow arrows mouse
    button buttons space spacebar time way ground game screen level points score as many all every each other own
    is are was were be been being will can could would should may might must do does did has have had he she his her
    him we us our my me i who whom whose there here then than so too very just also not no yes up down left right
    in on at of to by for from with into onto out off over under again more most less""".split())


#: Words that join two verbs of one thing ("avoid or shoot the obstacles"): what follows them is no name.
_JOINING = frozenset({"or", "and", "nor", "then"})


def _a_name(said: str) -> str:
    """A thing's name as a place says it, kept to its last few words and lowered: "Tommy's Lunar Lander" is the lunar
    lander; "" where it is no name ("the arrow keys", "it")."""
    words = re.sub(r"^[A-Za-z]+'s\s+", "", str(said or "").strip()).split()
    words = [w for w in words if w.lower() not in ("the", "your", "a", "an")]
    if (not words or words[0].lower() in _JOINING or len(words) > 4 or words[-1].lower() in _NOT_A_NAME or len(words[-1]) < 3
            or not any(w.lower() not in _NOT_A_NAME for w in words) or any(w.lower() in _OF_AN_ACT for w in words)):
        return ""
    return " ".join(w.lower() for w in words[-3:])


#: Words that say nothing of a mechanic, left out of what is learned as a sign of one.
_PLAIN = frozenset("""the and with your you use press hold click keys key arrow arrows mouse button buttons move moves to
    of in on at for from into onto this that then when while each every all any can will get make them they their
    his her its it's""".split())


def _plain_words(text: str) -> list[str]:
    return [w for w in dict.fromkeys(re.findall(r"[a-z][a-z']{3,}", str(text or "").lower())) if w not in _PLAIN]


#: The kinds of mechanic that say how a place behaves, in the order they matter to say; and those said in other parts of
#: the guide, or too general to tell a place by.
_BEHAVES = ("world", "control", "hazard", "resource", "structure", "goal")
_SAID_ELSEWHERE = frozenset({"steering", "menus", "information shown", "decoration", "winning and losing", "score",
                             "levels", "a clock", "clicking things", "choosing from options", "dialogs", "sound controls",
                             "pausing", "menus of a program", "links and pages", "focus and selection", "story",
                             "collecting", "reaching a place", "hazards", "lives", "health", "fuel", "typing"})


def rules_read(guide: Guide, frames: list[Frame]) -> list[str]:
    """What the rules as read change in the guide: a sentence read as saying what the place is for is its goal, first;
    and what the place is, read again from what its words now ask. What to say of it."""
    # What a place is for is something to do: a passage read as only to be read (a page's help, its notices) is not it.
    # LIVE 2026-10-10 an archive page's "Game won't load / Black screen / No sound" was said to be what a game was for.
    from core.cognition.what_this_place_is import read_what_this_place_is

    said_for = list(dict.fromkeys(f.goal() for f in frames if f.is_what_it_is_for and f.act not in (READ, NOTHING)
                                  and f.goal() not in guide.goals))
    news: list[str] = []
    if said_for:
        guide.goals[:0] = said_for
        del guide.goals[8:]
        news += said_for_itself(guide, said_for)
    # What the place is, read again from what its words now ask (core/cognition/what_this_place_is.py).
    read = read_what_this_place_is(guide)
    return [*news, *([read] if read else [])]


def said_for_itself(guide: Guide, goals: list[str]) -> list[str]:
    """What the place says itself it is for, into the reading of what the place is (as the place's own word). What she
    thought of it unchecked, on her model's word (``unchecked``), is put aside where the place's word parts from it, and
    that is said once: LIVE 2026-10-10 her model took a game of traps built from devices for a side-scroller, and said
    so, and the game's own words that she was to build a trap to a cage changed nothing she said."""
    from core.cognition.what_this_place_is import SAID, Reading, _alike_said

    if not goals:
        return []
    guide.reading.take(Reading(doing=goals[0], rests_on=SAID))
    parted = [thought for thought in guide.unchecked if not _alike_said(thought, goals[0])]
    if not parted:
        return []
    guide.unchecked = [thought for thought in guide.unchecked if thought not in parted]
    return [f"It says itself what it's for: {_short(goals[0])} That isn't what I'd thought, so I'm going by it."]


def _what_her_model_filled_in_left(guide: Guide) -> None:
    """A guide kept before 1 December 2026 with what her model said of the place taken in as the place's own words: its
    goals, and things to get or keep clear of ("hesitation", "leaving your back row exposed"). What no passage the place
    showed bears out is left: a goal is kept as what she thinks, unchecked, and a thing is let go. Kept, her model would
    go on deciding what she plays for. Once done, the guide is no longer marked as holding her model's words."""
    from core.cognition.what_this_place_is import _words

    heard = [_words(passage) for passage in guide.rules.heard]

    def borne_out(said: str) -> bool:
        words = _words(said)
        return bool(words) and any(words <= passage for passage in heard)

    left_goals = [goal for goal in guide.goals if not borne_out(goal)]
    left_things = [thing for thing in guide.things if not borne_out(thing)]
    guide.goals = [goal for goal in guide.goals if goal not in left_goals]
    for thing in left_things:
        del guide.things[thing]
    guide.unchecked = list(dict.fromkeys([*guide.unchecked, *left_goals]))[:4]
    guide.sources.discard(MODEL)
    if left_goals or left_things:
        logger.info("what her model said of %s, kept as the place's word, was left: goals %s, things %s", guide.place,
                    [g[:80] for g in left_goals], left_things)


#: What an end screen says of itself, which says nothing of how a round came to end there.
_END_SCREEN_WORDS = re.compile(r"\b(?:game over|play again|try again|you (?:win|lose|lost|won)|the end|your score|"
                               r"your rating|final score|score|congratulations|well done|continue|menu|quit)\b[:!.]*", re.I)


def _says_how(said: str) -> bool:
    """Whether a way a round is won or lost says how, not only what its last screen says: offline 2026-10-12 the guide to
    game after game read out "What loses: Play Again Game Over Your score:", the end screen's labels from its program."""
    rest = _END_SCREEN_WORDS.sub(" ", str(said or ""))
    return len(re.findall(r"[A-Za-z]{2,}", rest)) >= 3


def _short(text: str, most: int = 150) -> str:
    said = " ".join(str(text or "").split()).rstrip(".")
    return (said if len(said) <= most else said[: most - 1].rsplit(" ", 1)[0] + "…") + ("" if said.endswith(("!", "?")) else ".")


def _listed(items: list[str]) -> str:
    items = [str(i) for i in items if i]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


#: The act a sentence names its controls for: "to move", "to jump", "to aim and shoot".
_TO_DO = re.compile(r"\bto ((?:move|walk|run|jump|shoot|fire|throw|aim|steer|guide|drive|fly|glide|attack|stomp|punch|kick|"
                    r"switch|swap|pause|start|launch|dodge|duck|crouch|block|boost|brake|thrust|turn|rotate|land|catch|"
                    r"pick up|use|select|play)(?: and (?:move|jump|shoot|fire|throw|aim|attack))?)\b", re.I)


def _the_act(sentence: str) -> str:
    found = _TO_DO.search(sentence or "")
    return found.group(1).lower() if found else ""


#: Any act a control is said to do ("to open doors", "to talk", "to perform a special move"), where it is none of the
#: acts known by name; and what it is done to.
_NOT_AN_OBJECT = (r"(?:and|or|when|while|after|before|if|to|with|on|in|at|by|for|from|it|them|back|forth|around|about|away|"
                  r"along|over|up|down|left|right)\b")
_NOT_WHAT_ON = frozenset({"it", "them", "that", "this", "something", "things", "around", "about", "away", "back"})
_TO_ANY = re.compile(rf"\bto ((?!(?:the|a|an|your|be|it|them|go|get)\b)[a-z]{{3,}})\b(?:\s+(?:the |a |an |your |any |all )?"
                     rf"((?!{_NOT_AN_OBJECT})[a-z]+(?:\s+(?!{_NOT_AN_OBJECT})[a-z]+)?))?", re.I)


#: An act said to be done by a control ("dodge food by pressing the space bar", "jump by hitting up"): the act, and what
#: it is done to, come before it, at the start of what is said.
_DONE_BY = re.compile(r"(?:^|[.!?:;,]\s*)(?:(?:you|then|and|also|simply|just|can|must)\s+)*([a-z]{3,})\b((?:\s+(?!by\b)"
                      r"[a-z']+){0,3}?)\s+by\s+(?:pressing|hitting|tapping|clicking|holding|using|pushing)\b", re.I)


def _the_act_and_what_on(sentence: str) -> tuple[str, str]:
    """What a control is said to do, and what to, where its words say: ("open", "doors"); ("jump", ""). Where the thing
    is named before the act and the act says "them" ("Click on the doors to open them"), the thing named before. An act
    said to be done by pressing comes before any other: offline 2026-10-11 "HOW TO PLAY THE FOOD FIGHT: DODGE FOOD BY
    PRESSING THE SPACE BAR" gave space to playing, and it was no key of play."""
    done_by = _DONE_BY.search(sentence or "")
    if done_by:
        # What the control is used on, where it says ("by clicking on the ghosts"), before what the act is done to.
        at = re.match(r"\s*(?:on|at)\s+(?:the |a |an |your |any |all )?([a-z]+(?:\s+[a-z]+)?)", sentence[done_by.end():], re.I)
        on = (at.group(1) if at else re.sub(r"^(?:the|a|an|your|any|all)\s+", "", done_by.group(2).strip())).lower()
        return done_by.group(1).lower(), "" if not on or re.match(_NOT_AN_OBJECT, on) or on in _NOT_WHAT_ON else on
    known = _the_act(sentence)
    if known:
        after = re.search(rf"\bto {re.escape(known)}\b\s+(?:the |a |an |your |any |all )?((?!{_NOT_AN_OBJECT})[a-z]+"
                          rf"(?:\s+(?!{_NOT_AN_OBJECT})[a-z]+)?)", sentence or "", re.I)
        act, on = known, after.group(1).lower() if after else ""
    else:
        # The act follows the control ("walk up to people and press space to talk"): read from the control on.
        control = _A_CONTROL_WORD.search(sentence or "")
        found = _TO_ANY.search(sentence or "", control.start() if control else 0) or _TO_ANY.search(sentence or "")
        if not found:
            return "", ""
        act, on = found.group(1).lower(), (found.group(2) or "").lower()
    if not on and re.search(rf"\bto {re.escape(act)}\s+(?:(?:to|with|at|on|up|in)\s+)?(?:it|them|one|ones)\b", sentence or "", re.I):
        before = _NAMED_BEFORE.search(sentence or "")
        on = before.group(1).lower() if before else ""
    return act, "" if on in _NOT_WHAT_ON else on


def _each_controls_own_act(sentence: str) -> dict[str, tuple[str, str]]:
    """Where a sentence names controls in clauses of their own, each with an act ("use the arrow keys to move and SPACE
    to jump"), each control's act is its own clause's, the pointer's under "the pointer" (a click's clause before one
    that only names the mouse); {} where it names them in one clause. A clause with no act of its own runs on into the
    next ("left and right to rotate"). Offline 2026-10-11 space was taken to move."""
    from core.agency.the_controls_a_game_names import controls_named_in

    clauses: list[str] = []
    for part in re.split(r"\s*[,;]\s*", sentence or ""):
        held = ""
        for piece in re.split(r"\s+(?:and then|and|then)\s+", part):
            held = f"{held} and {piece}" if held else piece
            if _the_act_and_what_on(held)[0]:
                clauses.append(held)
                held = ""
        if held and clauses:
            clauses[-1] = f"{clauses[-1]} and {held}"
        elif held:
            clauses.append(held)
    own: dict[str, tuple[str, str]] = {}
    naming = 0
    for clause in clauses:
        keys, pointer = controls_named_in(clause, keys_without_words=(), during_play=True)
        act, on = _the_act_and_what_on(clause)
        if not (keys or pointer) or not act:
            continue
        naming += 1
        for key in keys:
            own.setdefault(key, (act, on))
        if pointer and ("the pointer" not in own or re.search(r"\bclick", clause, re.I)):
            own["the pointer"] = (act, on)
    return own if naming >= 2 else {}


_A_CONTROL_WORD = re.compile(r"\b(?:press|click|tap|hit|hold|use|push|type|touch)\b", re.I)


#: A thing named before what is done to it: "click on the doors to open them", "walk up to people to talk to them".
_NAMED_BEFORE = re.compile(r"\b(?:click|tap|touch|select|hover|point|walk|go|move|stand|get|run)\s+(?:on |over |at |up to "
                           r"|next to |near |to |by )?(?:the |a |an |any |all |your )?((?!(?:the|a|an|it|them|button|key|"
                           r"mouse|bar|arrow|arrows|keys|space|enter|return|shift|up|down|left|right|[a-z])\b)[a-z]+"
                           r"(?: (?!(?:to|and)\b)[a-z]+)?)\s+(?:to|and)\b", re.I)


#: The thing a caption speaks of: "Avoid the spikes", "Collect coins", "Candy: gives you invincibility".
_SPOKEN_OF = re.compile(r"^\W*([A-Za-z][A-Za-z ]{1,24}?)\s*[:\-–]\s|\b(avoid|collect|catch|grab|get|destroy|shoot|"
                        r"dodge|stop|beware of|watch out for|keep away from|rescue|save|free)\s+(?:the |all |all the |"
                        r"any |every |your )?([a-z][a-z ]{1,24}?)(?=[.,!;]| to | and | or | before | while |$)", re.I)


#: Words that are not things: what a caption's verb is followed by when it speaks of no thing.
_NOT_THINGS = frozenset("""to it its you your them him her this that there here away past apart up down out off over
    in on at as by for from with into onto back again more all each every some any the a an no not one ones way time
    while when hint hints tip tips instructions""".split())


#: What a verb says to do about the thing it is said of.
_STANCE_OF_A_VERB = {"avoid": "avoid", "dodge": "avoid", "beware of": "avoid", "watch out for": "avoid",
                     "keep away from": "avoid", "collect": "meet", "catch": "meet", "grab": "meet", "get": "meet",
                     "rescue": "meet", "save": "meet", "free": "meet", "destroy": "shoot", "shoot": "shoot", "stop": "shoot"}


def _things_spoken_of(sentence: str) -> list[tuple[str, str]]:
    """Each thing a sentence speaks of, with the verb said of it ("" for a caption's "Thing: what it does")."""
    out: list[tuple[str, str]] = []
    for found in _SPOKEN_OF.finditer(sentence or ""):
        words = (found.group(1) or found.group(3) or "").strip().lower().split()
        # "Avoid or shoot obstacles" is two verbs of one thing, each read where it stands, not a thing called "or shoot
        # obstacles" (LIVE 2026-10-11 "I'll keep clear of the or shoot obstacles").
        if not words or words[0] in _JOINING or len(words) > 3 or words[0] in _NOT_THINGS or words[-1] in _NOT_THINGS \
                or words[-1].endswith("ing"):
            continue
        out.append((found.group(2) or "", " ".join(words)))
    return out


#: What a press of the pointer may do to her that is no moving of her and no aiming: the mouse button pressed as a key.
_A_BODY_ACT = ("jump", "flap", "hop", "dash", "boost", "duck", "slide", "flip", "glide", "float", "dive", "kick", "punch",
               "swing", "strike", "flap your wings", "fly up", "rise", "thrust")
#: The name of the mouse button pressed as a key (core/skills/screen_pursuit_as_it_happens.py presses it so).
MOUSE_BUTTON = "mouse"


#: The pointer said to move a body, and the body: "use the mouse to move Mac", "move the mouse to control your boat",
#: "Mouse moves Frankie", "steer the boat with the mouse"; not "mouse to aim".
_POINTER_THEN_MOVES = re.compile(
    r"\b(?:mouse|pointer|cursor)\s+(?:to\s+)?(?:move|moves|control|controls|steer|steers|guide|guides|drive|drives|fly|"
    r"flies)\b(?:\s+(?:the\s+|your\s+)?(?P<what>[a-z][\w'-]*))?", re.I)
_MOVES_WITH_THE_POINTER = re.compile(
    r"\b(?:move|steer|control|guide|drive|fly)\s+(?:the\s+|your\s+)?(?P<what>[a-z][\w'-]*)\s+(?:with|using|by)\s+"
    r"(?:the\s+|your\s+)?(?:mouse|pointer|cursor)\b", re.I)
#: Words after a verb of moving that are no body: where it is moved, or the sentence going on.
_NO_BODY = frozenset("and then to or with around about left right up down across along so while".split())


def moved_by_the_pointer(sentence: str) -> str:
    """What a sentence says the pointer moves: a body ("mac", "boat"), "you" where it names none, "" where the pointer
    is not said to move anything. Things moved many at a time ("move the pieces with the mouse") are dragged, not a
    body."""
    from core.agency.the_controls_a_game_names import pointer_motion_text

    motion = pointer_motion_text(sentence)
    found = _POINTER_THEN_MOVES.search(motion) or _MOVES_WITH_THE_POINTER.search(motion)
    if found is None:
        return ""
    what = (found.group("what") or "").lower()
    moved = "you" if not what or what in _NO_BODY else what
    return "" if moved.endswith("s") and not moved.endswith("ss") else moved


def pointer_acts(guide: Any) -> str:
    """What a press of the pointer does to her, where it is an act and not the moving or aiming of her ("click to jump",
    "the pointer to jump"): the mouse button is then a key like any other, and what follows the mouse is no body of
    hers. LIVE 2026-10-10 a runner whose fruit jumped at a click had her take the cursor for herself, three games over;
    "" where the pointer moves or aims her, or is not named."""
    pointer = getattr(guide, "controls", {}).get("the pointer") if guide is not None else None
    act = str(getattr(pointer, "act", "") or "").lower()
    return act if act and any(act == a or act.startswith(a + " ") for a in _A_BODY_ACT) else ""


def crafts_of(guide: Any, most: int = 3) -> list[Any]:
    """The crafts of play (core/agency/the_craft_of_play.py) the place asks for, by everything it has said and the
    mechanics found in it."""
    from core.agency.the_craft_of_play import crafts_for

    said = " ".join([*getattr(guide, "_read", ()), *guide.goals, *guide.win, *guide.lose, *guide.tips, *guide.things,
                     *(f"{c.key} {c.act}" for c in guide.controls.values())])
    return crafts_for(said, [n for n in guide.mechanics if guide.in_play(n)], most=most)


def _registered_to_be_read_again() -> None:
    """How a guide kept in a world's record is read again (core/runtime/what_she_learned_still_holds.py): what play
    showed of the place, a reading made from its words, and its controls each read back as they were kept. A reading
    her model made before 1 December 2026 is left behind on purpose, and is no finding."""
    from core.cognition.what_this_place_is import READ_FROM
    from core.runtime.what_she_learned_still_holds import replays

    @replays("reading")
    def _what_no_longer_holds_of_a_guide(_world: str, record: dict[str, Any]) -> list[str]:
        guide = Guide.from_memory(record)
        kept = record.get("reading") or {}
        wrong = []
        if dict(kept.get("shown") or {}) != guide.reading.shown:
            wrong.append(f"what play showed of it was kept as {kept.get('shown')} and reads back as {guide.reading.shown}")
        if kept.get("read_from") == READ_FROM and kept.get("now") and guide.reading.now is None:
            wrong.append("its reading, made from its words, reads back as nothing")
        if len(record.get("controls") or {}) != len(guide.controls):
            wrong.append(f"{len(record.get('controls') or {})} controls were kept and {len(guide.controls)} read back")
        return wrong


_registered_to_be_read_again()


def guide_of(keep: dict[str, Any], place: str = "") -> Guide:
    """The guide kept for a place in what she keeps of it, made if there is none."""
    guide = keep.get("guide")
    if not isinstance(guide, Guide):
        guide = Guide.from_memory(guide, place) if guide else Guide(place=place)
        keep["guide"] = guide
    return guide


#: The guide to the place she is working in now, set by whoever begins the work there (a hand-over of a thing a page
#: draws sets the one it built); None until then.
THE_GUIDE: contextvars.ContextVar[Guide | None] = contextvars.ContextVar("aura_the_guide", default=None)


def the_guide(run: dict[str, Any] | None = None, place: str = "") -> Guide:
    """The guide to where she is: the one set for this work, else the one this run keeps, made where there is none."""
    guide = THE_GUIDE.get()
    if guide is not None:
        return guide
    if isinstance(run, dict):
        kept = run.get("guide")
        if not isinstance(kept, Guide):
            kept = run["guide"] = Guide(place=place)
        return kept
    return Guide(place=place)


def heard_in_play(texts: Iterable[str], at: float | None = None) -> list[str]:
    """Writing read while play goes on, taken into the guide to where she is, if there is one: what it changed."""
    guide = THE_GUIDE.get()
    if guide is None:
        return []
    guide.playing = True
    return guide.take_in(SCREEN, [str(t) for t in texts if t], at)


#: The guides to the places she has been lately, by place: a site, a program, a thing a page draws.
_GUIDES: dict[str, Guide] = {}
MOST_GUIDES = 32


def guide_for(place: str) -> Guide:
    """The guide to a place she is working in, kept while she works there and across her visits this sitting."""
    key = " ".join(str(place or "").lower().split())
    guide = _GUIDES.pop(key, None) or Guide(place=place)
    _GUIDES[key] = guide
    while len(_GUIDES) > MOST_GUIDES:
        del _GUIDES[next(iter(_GUIDES))]
    return guide


def carry_over(guide: Guide, before: Guide) -> None:
    """What play taught her of the place on an earlier visit: what she came to think, its names, and the tips that
    held; never how it is worked, which the place itself says again."""
    for note in before.notes.theories():
        guide.notes.notes.setdefault(note.key, note)
    for part, names in before.names.items():
        guide.names.setdefault(part, [])
        guide.names[part] += [n for n in names if n not in guide.names[part]]
    guide.tips += [t for t in before.tips if t not in guide.tips][:6]


def confirmed_by(guide: Guide, stretch: dict[str, Any]) -> list[str]:
    """What a stretch of play confirmed of the mechanics the guide holds, and the words this place used for them,
    taught to what she knows of every place (core/agency/mechanics_she_knows.py ``LearnedSigns``): the words that
    became signs anywhere."""
    from core.agency.mechanics_she_knows import learned_signs

    if not guide.place:
        return []
    learned = learned_signs()
    became: list[str] = []
    moved_by = list(stretch.get("keys_that_move_her") or [])
    if stretch.get("hers") and moved_by:
        said = " ".join(guide.named_in.get(key, "") for key in moved_by)
        became += learned.confirmed("steering", _plain_words(said), guide.place)
    counters = [str(name) for name in (stretch.get("counters") or {})]
    if int(stretch.get("gains") or 0) > 0 and counters:
        became += learned.confirmed("score", _plain_words(" ".join(counters)), guide.place)
    return became
