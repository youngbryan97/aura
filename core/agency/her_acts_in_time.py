"""What she has done of an act a message speaks of, what she is doing now, and whether the message takes it up, read from
her records before she answers.

LIVE 20 December 2026 the person's request "Play a game of chess against Stockfish in En Croissant, as White." reached
her as pasted words. Pasted words are not taken up as the person's own, and she answered "I can't actually play a game
against Stockfish. I don't run an engine in the background, I can't make validated moves in real time, and there's no
"En Croissant" mode I have access to." Once that first sentence was taken out, the same message the same way was answered
"Here's the position and my move: 1… Nxc4! ... What's your reply?": a game with the person, which nobody was playing.
Her record held the games she had played against Stockfish in En Croissant with her hands on this Mac, and nothing put
them in front of her turn, nor said that nothing was under way and why the message was not taken up. Bryan, the same
evening: "the system needs to know and say these things".

A message is read for the acts its sentences speak of, each by its verb and what it is done to
(core/language/what_she_is_asked_to_do.act_named_in), against what she has carried out
(core/agency/intention_loop.IntentionLoop.carried_out). For each act on record her turn is given:

- how often she has carried it out, when last, by which of her skills as each declares itself, and what the last came to
  in its own words;
- each thing it names that is an application on this Mac, and each that is a program she has heard from while it ran;
- what is under way at the screen now, or that nothing is;
- where the message is not taken up, why, as her runtime holds it.

Nothing here decides what she says. It is a reading, beside the others her turn carries
(core/brain/what_she_is_given.py).

Not a check of her reply. Held to these acts as lines of her record by the inference reader that checks her replies
(core/epistemics/what_her_record_refutes.py, "Done by me 12 times: play a game ..." and turned over), her 1,583 replies
outside 24-25 November lost 12 sentences in 10 of the 15 that speak of an act on record, and 11 of the 12 wrongly: "2.",
"**", "Absolutely crushingly so.", "The board kept refusing me — 118 moves it rejected before I finally got the game
through." The one it was right on, "I can't actually play a game against Stockfish.", her denial check already takes out
(core/conversation/capability_denial.py). Measured 20 December 2026.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import plistlib
import time
from collections.abc import Collection, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.HerActsInTime")

__all__ = ["HEADER", "OfAnAct", "acts_on_record", "held_for", "hold", "read", "reading", "report", "tell"]

HEADER = "## WHAT I HAVE DONE OF WHAT THIS MESSAGE SPEAKS OF, AND WHAT IS GOING ON NOW"

_READ_ERRORS = (AttributeError, ImportError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError)


@dataclass(frozen=True)
class OfAnAct:
    """An act a message speaks of, and her record of carrying it out."""

    #: The sentence of the message that speaks of it.
    spoken_of: str
    #: The words she was asked it in when she carried it out.
    asked: str
    times: int
    last_at: float
    #: The skills that carried it out, of those she has now.
    tools: tuple[str, ...]
    #: What the last time came to, in its own first sentence.
    came_to: str

    def said(self, *, now: float, describe: dict[str, str]) -> str:
        """The act as her turn reads it, in her first person."""
        by = ", ".join(f"{tool}, which declares: “{describe[tool]}”" if describe.get(tool) else tool
                       for tool in self.tools)
        when = f"; the last {_ago(now - self.last_at)}" if self.last_at > 0 else ""
        line = (f"“{self.asked}” I have carried this out {self.times} time{'s' if self.times != 1 else ''}, asked in "
                f"these words{when}, with {by}.")
        return f"{line} What the last came to: {self.came_to}" if self.came_to else line



def _ago(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{seconds:.0f} s ago"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min ago"
    if seconds < 36 * 3600:
        return f"{seconds / 3600:.1f} h ago"
    return f"{seconds / 86400:.0f} days ago"


def _its_first_sentence(text: str) -> str:
    from core.language.what_she_is_asked_to_do import sentences_of

    sentences = sentences_of(" ".join(str(text or "").split()))
    return sentences[0] if sentences else ""


def acts_on_record(text: str, available: Collection[str] | None = None, *, record: object = None) -> tuple[OfAnAct, ...]:
    """The acts the sentences of ``text`` speak of that she has carried out, each once, newest first.

    ``available``: the skills she has now; an act carried out only by skills she no longer has is not on record as one
    she can do, and is left out. ``record``: her IntentionLoop, the one opened where none is given."""
    from core.language.what_she_is_asked_to_do import act_named_in, sentences_of, words_of_the_act

    if record is None:
        from core.agency.intention_loop import open_intention_loop

        record = open_intention_loop()
    if record is None:
        return ()
    spoken = [sentence for sentence in sentences_of(text) if words_of_the_act(" ".join(sentence.split()))]
    if not spoken:
        return ()
    found: dict[str, OfAnAct] = {}
    for done in record.carried_out():
        if done.asked in found:
            continue
        tools = tuple(tool for tool in done.tools if available is None or tool in available)
        if not tools:
            continue
        sentence = next((one for one in spoken if act_named_in(one, done.asked)), None)
        if sentence is not None:
            found[done.asked] = OfAnAct(sentence, done.asked, done.times, done.last_at, tools,
                                        _its_first_sentence(done.said))
    return tuple(found.values())


def _apps_named(acts: Iterable[OfAnAct]) -> list[tuple[str, str, str]]:
    """Each name in the acts that is an application on this Mac: (name, where it is, its own identifier)."""
    try:
        from core.capabilities.app_registry import get_app_registry
        from core.container import ServiceContainer

        registry = ServiceContainer.get("app_registry", default=None) or get_app_registry()
        apps = {_folded(app.name): app for app in registry.all_apps()}
    except _READ_ERRORS as exc:
        record_degradation("her_acts_in_time", exc, severity="info", action="named no application on this Mac")
        return []
    named: list[tuple[str, str, str]] = []
    for name in _names_in(acts):
        app = apps.get(_folded(name))
        if app is not None and all(name != held for held, _where, _id in named):
            named.append((name, str(app.path), _identifier(str(app.path))))
    return named


def _identifier(path: str) -> str:
    try:
        with open(Path(path) / "Contents" / "Info.plist", "rb") as handle:
            return str(plistlib.load(handle).get("CFBundleIdentifier") or "")
    except (OSError, ValueError, plistlib.InvalidFileException):
        return ""


def _folded(name: str) -> str:
    return "".join(character for character in str(name).casefold() if character.isalnum())


def _names_in(acts: Iterable[OfAnAct]) -> list[str]:
    """The names in the words each act was asked in: runs of proper nouns, as her grammar reads them."""
    from core.language.english_grammar import parse

    names: list[str] = []
    for act in acts:
        document = parse(act.asked)
        if document is None:
            continue
        run: list[str] = []
        for word in (*document, None):
            if word is not None and word.pos_ == "PROPN":
                run.append(word.text)
                continue
            if run and " ".join(run) not in names:
                names.append(" ".join(run))
            run = []
    return names


#: The record of what the programs that ran beside her play said, and what began them (data/board_games).
_HEARD_FROM: dict[str, tuple[float, list[tuple[str, str]]]] = {}


def _programs_heard_from() -> list[tuple[str, str]]:
    """Each program her record holds a conversation with: (where it ran from, the first thing it said). Read from the end
    of the record, where the newest are."""
    from core.config import config

    path = Path(config.paths.project_root) / "data" / "board_games" / "engine_conversation.jsonl"
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return []
    held = _HEARD_FROM.get(str(path))
    if held is not None and held[0] == stamp:
        return held[1]
    programs: dict[str, str] = {}
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - (1 << 21)))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()[1:]
    except OSError as exc:
        record_degradation("her_acts_in_time", exc, severity="info", action="named no program she has heard from")
        return []
    began: dict[str, str] = {}
    for raw in lines:
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        session, said, words = str(line.get("session") or ""), str(line.get("said") or ""), str(line.get("line") or "")
        if said == "began":
            began[session] = words
        elif said == "by" and words.strip() and session in began and began[session] not in programs:
            programs[began[session]] = words.strip()
    found = list(programs.items())
    _HEARD_FROM[str(path)] = (stamp, found)
    return found


def _programs_named(acts: Iterable[OfAnAct], apps: list[tuple[str, str, str]]) -> list[tuple[str, str, str, str]]:
    """Each name in the acts that is a program she has heard from: (name, where it ran from, what it said first, the
    application whose own folder it ran from, if any)."""
    named: list[tuple[str, str, str, str]] = []
    try:
        heard = _programs_heard_from()
    except _READ_ERRORS as exc:
        record_degradation("her_acts_in_time", exc, severity="info", action="named no program she has heard from")
        return []
    for name in _names_in(acts):
        if any(name == app for app, _where, _id in apps):
            continue
        for where, first in heard:
            if _folded(name) in {_folded(part) for part in Path(where).parts} | {_folded(part) for part in Path(where).name.split("-")}:
                kept_by = next((app for app, _path, identifier in apps if identifier and identifier in where), "")
                named.append((name, where, first, kept_by))
                break
    return named


def _skills_now() -> tuple[set[str] | None, dict[str, str]]:
    """The skills she has now, and the first sentence each declares of itself; None where her skills are not here."""
    try:
        from core.container import ServiceContainer

        skills = getattr(ServiceContainer.get("capability_engine", default=None), "skills", None) or {}
    except _READ_ERRORS:
        return None, {}
    if not skills:
        return None, {}
    names = {str(name) for name, meta in skills.items() if getattr(meta, "enabled", True)}
    return names, {name: _its_first_sentence(str(getattr(skills[name], "description", "") or "")) for name in names}


def reading(said: str, *, typed: str | None = None, under_way: str = "", now: float | None = None) -> str:
    """What her records hold of the acts ``said`` speaks of, as a reading for her turn; "" where it speaks of none she has
    carried out. ``typed``: what of the message the person typed, where the surface says (pasted words are somebody
    else's to ask, and are not taken up as theirs). ``under_way``: what she was asked for and is doing at the screen
    now, "" where nothing is."""
    available, describe = _skills_now()
    acts = acts_on_record(said, available)
    if not acts:
        return ""
    stamp = time.time() if now is None else now
    lines = [HEADER, *(f"- {act.said(now=stamp, describe=describe)}" for act in acts)]
    apps = _apps_named(acts)
    lines += [f"- {name}: an application on this Mac, at {where}." for name, where, _identifier in apps]
    for name, where, first, kept_by in _programs_named(acts, apps):
        kept = f", kept in {kept_by}'s own folder" if kept_by else ""
        lines.append(f"- {name}: a program that has run on this Mac, from {where}{kept}. The first thing it said when "
                     f"it began: “{first}”")
    lines.append(f"- Now, at the screen: {under_way}." if under_way else
                 "- Now, at the screen: nothing I was asked to do is under way.")
    typed_words = " ".join(str(typed or "").split())
    if typed is not None and any(" ".join(act.spoken_of.split()) not in typed_words for act in acts):
        lines.append("- This message: the words of it that speak of this were pasted, not typed by the person. Pasted "
                     "words are somebody else's to ask, so I take up nothing they ask until the person says the words "
                     "are theirs.")
    return "\n".join(lines)


def _times(count: int) -> str:
    return "once" if count == 1 else "twice" if count == 2 else f"{count} times"


def _of_the_act(act: OfAnAct, now: float) -> str:
    when = f", the last {_ago(now - act.last_at)}" if act.last_at > 0 else ""
    line = f"“{act.asked}” I have carried this out {_times(act.times)}{when}, with {' and '.join(act.tools)}."
    return f"{line} The last time: {act.came_to}" if act.came_to else line


def _what_it_names(acts: tuple[OfAnAct, ...]) -> list[str]:
    apps = _apps_named(acts)
    lines = []
    for name, where, first, kept_by in _programs_named(acts, apps):
        at = f"it runs from {kept_by}'s own folder" if kept_by else f"it runs from {where}"
        lines.append(f"{name} is a program on this Mac; {at}, and when it starts it says “{first}”")
    return lines


def _at_the_screen(under_way: str) -> str:
    words = " ".join(str(under_way or "").split())
    return f"At the screen now I am in the middle of this: “{words}”" if words else ""


def report(said: str, *, under_way: str = "", not_theirs: Sequence[str] = (), now: float | None = None,
           record: object = None) -> str:
    """What her runtime tells, from its own records, in answer to a message about her acts; "" where they do not answer it.

    Two kinds of message are answered here, and her model is given neither.

    - None of the message was typed by the person, all of it is put to her, and it asks for acts: ``not_theirs``, the
      sentences that ask (interface/routes/chat_what_is_asked._what_words_not_theirs_ask). The runtime took none of it up.
      It says so and why, what is under way at the screen, and what she has carried out of it before.
    - The message puts questions to her about acts she has carried out (``asks_her_of_an_act``), and says nothing else
      that asks a question or names an act. It is answered with her record of each.

    Each act is said as the record holds it: the words it was asked in, how often and when, the skills that carried it
    out, what the last time came to in its own words, and each program it names that she has heard from.
    """
    from core.language.what_she_is_asked_to_do import (
        asks_her_of_an_act,
        puts_a_question,
        sentences_of,
        words_of_the_act,
    )

    stamp = time.time() if now is None else now
    available, _describe = _skills_now()
    asked = [" ".join(str(one).split()) for one in not_theirs if str(one).strip()]
    if asked:
        acts = acts_on_record(said, available, record=record)
        lines = ["I haven't begun " + " or ".join(f"“{one}”" for one in asked) + " None of this message was typed by "
                 "you: it was pasted, and pasted words are someone else's to ask, so I take nothing in them up. If the "
                 "words are yours, send them as yours and I will take them up."]
        lines.append(_at_the_screen(under_way) or "Nothing I was asked to do is under way at the screen now.")
    else:
        questions = []
        for sentence in sentences_of(said):
            words = " ".join(sentence.split())
            if asks_her_of_an_act(words):
                questions.append(words)
            elif puts_a_question(words) or words_of_the_act(words):
                return ""
        acts = acts_on_record(" ".join(questions), available, record=record) if questions else ()
        if not acts:
            return ""
        lines = [line for line in (_at_the_screen(under_way),) if line]
    lines += [_of_the_act(act, stamp) for act in acts]
    lines += [f"{line}." for line in _what_it_names(acts)]
    return "\n\n".join(lines)


async def tell(said: str, *, under_way: str = "", not_theirs: Sequence[str] = ()) -> str:
    """``report``, read off her event loop; "" where her records do not answer the message, or could not be read."""
    try:
        told = await asyncio.to_thread(report, said, under_way=under_way, not_theirs=not_theirs)
    except _READ_ERRORS as exc:
        record_degradation("her_acts_in_time", exc, severity="info",
                           action="her turn went on without her runtime's own account of her acts")
        return ""
    if told:
        logger.info("Her runtime answers from its own record of her acts (%d paragraphs).", told.count("\n\n") + 1)
    return told


#: This turn's reading, held from when it was read until her model is given the turn: (what was said, the reading).
_HELD: ContextVar[tuple[str, str] | None] = ContextVar("aura_her_acts_in_time", default=None)


async def read(said: str, *, typed: str | None = None, under_way: str = "") -> str:
    """What her records hold of what this turn's message speaks of, read off her event loop, as the reading for her turn.
    Held for the turn with ``hold``, in the turn's own context."""
    try:
        block = await asyncio.to_thread(reading, said, typed=typed, under_way=under_way)
    except _READ_ERRORS as exc:
        record_degradation("her_acts_in_time", exc, severity="info",
                           action="her turn went on without what her records hold of the acts it speaks of")
        return ""
    if block:
        logger.info("Her turn reads what she has carried out of what its message speaks of (%d lines).",
                    block.count("\n- ") + 1)
    return block


def hold(said: str, block: str) -> None:
    """Hold this turn's reading until her model is given the turn."""
    _HELD.set((" ".join(str(said or "").split()), block))


def held_for(said: str) -> str:
    """The reading held for the turn whose message is ``said``: "" where none was read for it."""
    held = _HELD.get()
    spoken = " ".join(str(said or "").split())
    if held is None or not spoken or not (held[0] in spoken or spoken in held[0]):
        return ""
    return held[1]


def _read_in_every_turn() -> None:
    from core.brain.what_she_is_given import OF_THIS_TURN

    if held_for not in OF_THIS_TURN:
        OF_THIS_TURN.append(held_for)


_read_in_every_turn()
