"""What her runtime did and did not do of what a message asks or asks about, said by her runtime from its own records.

LIVE 20 December 2026 the person's request "Play a game of chess against Stockfish in En Croissant, as White." reached
her as pasted words. Pasted words are not taken up as the person's own, and she answered "I can't actually play a game
against Stockfish. I don't run an engine in the background, I can't make validated moves in real time, and there's no
"En Croissant" mode I have access to." Her record held the games she had played there with her hands on this Mac.
Given her record as a reading, her model wrote "I'll open En Croissant" and how the game went, of a game nothing began.
Bryan, the same evening: "The system should report it because the system knows its own actions. Not because the llm
decides to interpret what happened."

So her model is given neither kind of message ``report`` answers. A message is read for the acts its sentences speak of,
each by its verb and what it is done to (core/language/what_she_is_asked_to_do.act_named_in), or by a noun the one spoken
to possesses where her record's own account of what the act came to names that thing too, against what she has carried out
(core/agency/intention_loop.IntentionLoop.carried_out).

Not a check of her reply. Held to these acts as lines of her record by the inference reader that checks her replies
(core/epistemics/what_her_record_refutes.py, "Done by me 12 times: play a game ..." and turned over), her 1,583 replies
outside 24-25 November lost 12 sentences in 10 of the 15 that speak of an act on record, and 11 of the 12 wrongly: "2.",
"**", "Absolutely crushingly so.", "The board kept refusing me — 118 moves it rejected before I finally got the game
through." Measured 20 December 2026.
"""
from __future__ import annotations

import asyncio
import logging
import plistlib
import time
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.HerActsInTime")

__all__ = ["OfAnAct", "acts_on_record", "report", "tell"]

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


def _among(words: Iterable[tuple[str, str]], those: Collection[str]) -> bool:
    return all(lemma in those or text in those for lemma, text in words)


def acts_on_record(text: str, available: Collection[str] | None = None, *, record: object = None) -> tuple[OfAnAct, ...]:
    """The acts the sentences of ``text`` speak of that she has carried out, each once, newest first.

    A sentence speaks of an act by its verb and what it is done to (``act_named_in``), or, put as a question, by a noun the
    one spoken to possesses (``her_act_named_by_a_noun``): those words are among the words the act was asked in and what
    it came to, and the noun among those of what it came to, as her record tells it. ``available``: the skills she has now; an act carried
    out only by skills she no longer has is not on record as one she can do, and is left out. ``record``: her
    IntentionLoop, the one opened where none is given."""
    from core.language.what_she_is_asked_to_do import (
        act_named_in,
        her_act_named_by_a_noun,
        sentences_of,
        words_asked_in,
        words_of_the_act,
    )

    if record is None:
        from core.agency.intention_loop import open_intention_loop

        record = open_intention_loop()
    if record is None:
        return ()
    by_verb, by_noun = [], []
    for sentence in sentences_of(text):
        words = " ".join(sentence.split())
        if words_of_the_act(words):
            by_verb.append(words)
        if named := her_act_named_by_a_noun(words):
            by_noun.append((words, named))
    if not (by_verb or by_noun):
        return ()
    found: dict[str, OfAnAct] = {}
    for done in record.carried_out():
        if done.asked in found:
            continue
        tools = tuple(tool for tool in done.tools if available is None or tool in available)
        if not tools:
            continue
        sentence = next((one for one in by_verb if act_named_in(one, done.asked)), None)
        if sentence is None:
            asked_in = words_asked_in(" ".join(done.asked.split()))
            came_to = words_asked_in(" ".join(str(done.said or "").split()))
            told_of = asked_in | came_to
            sentence = next((one for one, named in by_noun if _among(named, told_of) and _among(named[:1], came_to)), None)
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


def _programs_heard_from() -> list[tuple[str, str]]:
    from core.agency.programs_heard_from import programs_heard_from

    return programs_heard_from()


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


def _skills_now() -> set[str] | None:
    """The skills she has now; None where her skills are not here."""
    try:
        from core.container import ServiceContainer

        skills = getattr(ServiceContainer.get("capability_engine", default=None), "skills", None) or {}
    except _READ_ERRORS:
        return None
    if not skills:
        return None
    return {str(name) for name, meta in skills.items() if getattr(meta, "enabled", True)}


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
    return f"At the screen now I am in the middle of this: {words.rstrip('.')}." if words else ""


def report(said: str, *, under_way: str = "", not_theirs: Sequence[str] = (), now: float | None = None,
           record: object = None) -> str:
    """What her runtime tells, from its own records, in answer to a message about her acts; "" where they do not answer it.

    Two kinds of message are answered here, and her model is given neither.

    - None of the message was typed by the person, all of it is put to her, and it asks for acts: ``not_theirs``, the
      sentences that ask (interface/routes/chat_what_is_asked._what_words_not_theirs_ask). The runtime took none of it up.
      It says so and why, what is under way at the screen, and what she has carried out of it before.
    - The message puts questions to her about acts she has carried out (``asks_her_of_an_act``, or
      ``her_act_named_by_a_noun``), and says nothing else that asks a question or names an act. It is answered with her
      record of each.

    Each act is said as the record holds it: the words it was asked in, how often and when, the skills that carried it
    out, what the last time came to in its own words, and each program it names that she has heard from.
    """
    from core.language.what_she_is_asked_to_do import (
        asks_her_of_an_act,
        her_act_named_by_a_noun,
        puts_a_question,
        sentences_of,
        words_of_the_act,
    )

    stamp = time.time() if now is None else now
    available = _skills_now()
    asked = [" ".join(str(one).split()) for one in not_theirs if str(one).strip()]
    if asked:
        acts = acts_on_record(said, available, record=record)
        lines = ["I haven't begun " + " or ".join(f"“{one}”" for one in asked) + " None of this message was typed by "
                 "you: it was pasted, and pasted words are someone else's to ask, so I take nothing in them up. If the "
                 "words are yours, send them as yours and I will take them up."]
        lines.append(_at_the_screen(under_way) or "Nothing I was asked to do is under way at the screen now.")
    else:
        # Every question in it is to be answered by her record, and nothing else in it asks or names an act.
        answered: dict[str, OfAnAct] = {}
        for sentence in sentences_of(said):
            words = " ".join(sentence.split())
            if asks_her_of_an_act(words) or her_act_named_by_a_noun(words):
                of_it = acts_on_record(words, available, record=record)
                if not of_it:
                    return ""
                answered.update((act.asked, act) for act in of_it if act.asked not in answered)
            elif puts_a_question(words) or words_of_the_act(words):
                return ""
        acts = tuple(answered.values())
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
