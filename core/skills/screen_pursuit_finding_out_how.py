"""Finding out how something is done, and trying it: what she does where nothing on the screen shows her the way on.

A person who cannot see how to go on asks how it is done, reads what they are told as steps, and tries the first step
they can see a way to do; where a step does not work, they ask how that step is done. So does she:

- The question is put from where she is: what she is doing now, in the application she is in ("How do I play a game
  against Stockfish in En Croissant?"), and, where a step she read cannot be done, how that step is done ("How do I
  open a new tab with the + button in En Croissant?").
- It is asked as every question of hers is, of her sources (core/cognition/asking_her_sources.py): the web, her library
  and her memories, and what they told her before. Of a web page, what is kept is the part that answers the question,
  read on from the sentence nearest it. What steps she kept from a time they worked is asked first of all. What she
  is told is read as steps (core/language/steps_a_text_gives.py).
- She asks from the start of every task she is given in an application, beside her work, so the answer is there by
  the time she needs it; where nothing she can see leads on, she waits on it.
- Where the person who asked told her how, in the words they asked with, those steps are the ones she follows, read
  and tried as steps from a page are; her sources are asked how a step of theirs is done where she cannot do it.
- At each look, the step she is at is the first one not yet done that names, word for word, a control she can see: a
  person who has done the first steps finds themselves further on. That control is what the step says to press, put
  to her whole mind beside her reading of the controls for what she was asked, and each is weighed by what it has
  come to before. A step she was told is read for its own words; one from a page is a stranger's words for something
  that may not be what she was asked. Where the step she is at names nothing she can see, her reading of the controls
  looks for the way on: for that step where she was told it, for what she was asked where she read it.
- Steps somebody did before her are not done again. A step that names an option chosen already is done. Where what a
  step of a guide brings, by her record of pressing what it names, is on the screen already, and a step after it names
  a control she can see, she is at that later one. Steps she was told are done as told, all but an option chosen already:
  pressing that changes nothing. A box or switch that is on already is not known for a step done, since whether a step
  asks for it on or off is not read here.
- A step whose control was pressed and changed the screen is done. What worked is kept, for this application and what
  she was doing, and asked first the next time. Where she followed steps and what she was doing did not come of them,
  the place they came from is passed over the next time she asks, and steps kept from a time they worked are no longer
  asked first: a person who followed a page and got nowhere reads another.
- Where nothing she can see, has pressed or has found out leads on, the pursuit ends with what she needs to be told:
  how the step she is stuck at is done, and where she read it. Her own turn asks the person it, and their answer goes
  on with the task, its words added to what she was asked (interface/routes/chat_desktop_objective.py).

What a page says never acts: it is read in a record of its own of what was read (content_provenance.turn_scope), apart
from the undertaking that acts, and all it gives back is which of the controls she can see, in the application she
was asked to use, a step names. Nothing from a page is typed, opened or set: a setting's value comes only from what
she was asked.

Nothing here knows an application, a control or a step.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.FindingOutHow")

__all__ = ["BEFORE", "FOUND_OUT", "STEPS_READ", "TOLD", "ask_beside", "find_out_how", "find_out_how_a_step_is_done",
           "found_out_how", "kept_as_not_working", "kept_as_worked", "named_in", "the_question", "the_step_now",
           "the_step_took", "told_how", "what_it_is_part_of", "what_she_is_doing", "what_she_needs_to_be_told", "read_another",
           "how_much_she_has_found_out"]

#: Where what she found out of how things are done is kept: per application, per thing done, the steps that worked
#: and the places whose steps did not.
FOUND_OUT = "how-things-are-done-there"
#: Where the steps she follows came from when she kept them from a time they worked.
BEFORE = "what she found out before"
#: The kind of answer her whole mind hears from what she read of how it is done
#: (core/cognition/a_decision_asked_of_her_mind.py).
STEPS_READ = "what she read of how it is done"
#: Questions one pursuit puts, at most: the first, and one for each step that could not be done.
QUESTIONS_AT_MOST = 4
#: How deep a question about a step of a step goes.
DEEPEST = 2
#: The longest she waits on an answer when nothing else on the screen leads on: as long as her sources are given to
#: answer a question (core/cognition/asking_her_sources.py WITHIN_S), and no longer.
WAITS_AT_MOST_S = 90.0
#: How many applications, and things done in each, are kept.
APPLICATIONS_KEPT, DONE_KEPT = 40, 20


def _plain(text: str) -> str:
    return " ".join(str(text or "").split())


def _application_called(app: str) -> str:
    """The application as words a person writes it in: its name without the marks a program's name joins words by."""
    return _plain(re.sub(r"[-_.]+", " ", str(app or "")))


def the_question(doing: str, app: str) -> str:
    """How ``doing`` is done in ``app``, asked as a person asks it: in the application she is in, where what she is
    doing does not name it already."""
    from .screen_pursuit_a_way_on import _names

    act = _plain(doing).rstrip(".?!")
    if not act:
        return ""
    act = act[:1].lower() + act[1:]
    where = "" if _names(act, app) else f" in {_application_called(app)}"
    return f"How do I {act}{where}?"


#: The ellipsis a control's name ends with where it asks for more before it acts ("Open Folder...", "Save As…").
_ASKS_FOR_MORE = re.compile(r"\s*(?:\.{3}|…)$")


def named_in(step: str, controls: Sequence[Sequence[str]]) -> int | None:
    """The control a step names word for word, by the longest of its runs of words that the step holds; None where it
    names none, or two as fully as each other. A trailing ellipsis is no part of a control's name: it says the control
    asks for more before it acts, and a step that names it leaves it out ("select Open Folder" for "Open Folder...")."""
    said = _plain(step).lower()
    best: list[tuple[int, int]] = []
    for at, runs in enumerate(controls):
        longest = 0
        for run in runs:
            words = _ASKS_FOR_MORE.sub("", _plain(run)).lower()
            if words and re.search(r"(?<![\w])" + re.escape(words) + r"(?![\w])", said):
                longest = max(longest, len(words))
        if longest:
            best.append((longest, at))
    if not best:
        return None
    best.sort(reverse=True)
    if len(best) > 1 and best[1][0] == best[0][0]:
        return None
    return best[0][1]


def _following(keep: dict[str, Any]) -> dict[str, Any]:
    return keep.setdefault("finding_out_how", {"read": {}, "asked": [], "asking": {}})


def found_out_how(keep: dict[str, Any], doing: str) -> dict[str, Any] | None:
    """The steps she holds for ``doing`` in this pursuit, if any."""
    return _following(keep)["read"].get(_plain(doing))


def told_how(keep: dict[str, Any], doing: str) -> bool:
    """Whether the steps she holds for ``doing`` are the ones the person who asked told her, not ones she read."""
    held = found_out_how(keep, doing)
    return bool(held) and held.get("where") == TOLD


def what_it_is_part_of(keep: dict[str, Any], doing: str, index: int) -> str:
    """What the step at ``index`` is done for: the step she was first given that it was looked up in place of, or the
    step itself."""
    held = found_out_how(keep, doing) or {}
    return str((held.get("part_of") or held["steps"])[index])


def _what_it_brings_is_there(step: str, has_come: Mapping[str, bool]) -> bool:
    """Whether the control ``step`` names, of those she has pressed here before, has brought what it brings already."""
    said = _plain(step).lower()
    names = [name for name in has_come if _ASKS_FOR_MORE.sub("", _plain(name)).lower() in said]
    named = named_in(step, [[name] for name in names])
    return named is not None and has_come[names[named]]


def the_step_now(keep: dict[str, Any], doing: str, controls: Sequence[Sequence[str]], *, chosen: Collection[int] = (),
                 has_come: Mapping[str, bool] | None = None) -> tuple[int, str, int | None] | None:
    """The step she is at in what she read of how ``doing`` is done, the words of it, and the control in view it names:
    the first step not yet done that names one she can see; else the first not yet done, naming none. None where she
    holds no steps for it, or has done them all.

    Steps somebody did before her are not hers to do again: ``chosen`` are the controls that are options chosen
    already, and ``has_come`` says of each control she has pressed here before whether what it brings is there."""
    held = found_out_how(keep, doing)
    if not held:
        return None
    steps, done = list(held["steps"]), set(held["done"])
    after = max(done) + 1 if done else 0
    left = [i for i in range(after, len(steps)) if i not in held["cannot"]]
    in_view = {i: control for i in left if (control := named_in(steps[i], controls)) is not None}
    made = {i for i, control in in_view.items() if control in chosen}
    to_press = [i for i in in_view if i not in made]
    if has_come and to_press and held["where"] != TOLD:
        # Only where a later step can be done now: what the last time left on the screen is not how far this time is.
        behind = [i for i in left if to_press[0] <= i < to_press[-1] and _what_it_brings_is_there(steps[i], has_come)]
        if behind:
            done.add(behind[-1])
            logger.info("what %r brings is there already: she goes on from the step after it", steps[behind[-1]][:80])
            to_press = [i for i in to_press if i > behind[-1]]
    # An option chosen already does what its step asks, and says nothing of the steps before it: options come chosen.
    while left and (left[0] in made or (done and left[0] <= max(done))):
        done.add(left.pop(0))
    held["done"] = sorted(done)
    if to_press:
        return to_press[0], steps[to_press[0]], in_view[to_press[0]]
    left = [i for i in left if i not in made]
    return (left[0], steps[left[0]], None) if left else None


def the_step_took(keep: dict[str, Any], doing: str, index: int, took: bool) -> None:
    """What came of trying a step: done where the screen changed for it. One that did not is asked about where she is
    stuck at it (find_out_how_a_step_is_done)."""
    held = found_out_how(keep, doing)
    if not held or not 0 <= index < len(held["steps"]):
        return
    if took:
        held["done"] = sorted(set(held["done"]) | {index})
    logger.info("a step of how to %r %s: %r", doing[:60], "was done" if took else "did not take",
                held["steps"][index][:80])


def _in_her_running_mind() -> bool:
    from core.container import ServiceContainer

    return ServiceContainer.get("global_workspace", default=None) is not None


async def _what_her_sources_say(question: str, passed_over: Sequence[str] = (), *, doing: str = "",
                                app: str = "") -> tuple[list[str], str]:
    """The steps what her sources say of ``question`` gives, and where it was said: the first answer, the web's first,
    that gives any, from a place not ``passed_over``. A page is read for what she is ``doing``, not for the name of the
    application she is doing it in, which every page found for it shares (without_where_it_is_asked); of steps a page
    offers as a choice, she takes the one nearest what she is doing. Asked only inside her running mind, as her other
    questions are, and in a record of what was read of its own: a page's words never stand in the record of the
    undertaking that acts."""
    from core.cognition.asking_her_sources import SOURCES, asked
    from core.language.steps_a_text_gives import steps_in
    from core.security.content_provenance import turn_scope

    if not _in_her_running_mind():
        return [], ""
    with turn_scope():
        told = await asked(question, about=_application_called(app), sources=SOURCES)
    for one in told:
        where = f"{getattr(one, 'source', '')}: {getattr(one, 'where', '')}"
        if where in passed_over:
            continue
        steps = await asyncio.to_thread(steps_in, str(getattr(one, "words", "") or ""), _plain(doing))
        if steps:
            return steps, where
    return [], ""


def _kept_for(app: str, doing: str) -> Mapping[str, Any]:
    from core.runtime.what_she_learned import recall

    held = ((recall(FOUND_OUT) or {}).get(app) or {}).get(_plain(doing))
    return held if isinstance(held, Mapping) else {}


async def _found_out(keep: dict[str, Any], doing: str, app: str, question: str, depth: int) -> bool:
    following = _following(keep)
    kept = await asyncio.to_thread(_kept_for, app, doing)
    # Places whose steps got her nowhere: kept from other pursuits, and passed over in this one (read_another).
    passed_over = [*(kept.get("passed_over") or []), *following.get("passed_over", [])]
    if kept.get("steps") and str(kept.get("where") or "") not in passed_over:
        steps, where, came_from = list(kept["steps"]), BEFORE, str(kept.get("where") or "")
    else:
        logger.info("she asks: %s", question)
        steps, where = await _what_her_sources_say(question, passed_over, doing=doing, app=app)
        came_from = where
    logger.info("how to %r in %r, as %s says: %s", doing[:60], app, where or "nothing", steps)
    if not steps:
        return False
    following["read"][doing] = {"steps": steps, "done": [], "cannot": [], "where": where, "from": came_from,
                                "question": question, "depth": depth}
    return True


def _asked_now(keep: dict[str, Any], doing: str, app: str, depth: int) -> asyncio.Task[bool] | None:
    """The question of how ``doing`` is done in ``app``, set going; None where it was asked already in this pursuit, or
    as many questions as one pursuit gives have been."""
    following = _following(keep)
    doing = _plain(doing)
    question = the_question(doing, app)
    if not question or question in following["asked"] or len(following["asked"]) >= QUESTIONS_AT_MOST:
        return None
    following["asked"].append(question)
    following["app"] = app
    from core.runtime.task_ownership import create_owned_asyncio_task

    task = create_owned_asyncio_task(_found_out(keep, doing, app, question, depth), name="finding out how")
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    following["asking"][doing] = task
    return task


#: Where the steps she follows came from when a person gave them in what they asked of her.
TOLD = "what she was asked"


def what_she_is_doing(keep: dict[str, Any], acts: Sequence[str]) -> str:
    """What the steps she follows in this pursuit are steps of: what she was asked, where it told her how, else the
    first act still to do."""
    return str(_following(keep).get("doing") or _plain(acts[0] if acts else ""))


async def _told_then_asked(keep: dict[str, Any], request: str, first: str, app: str) -> bool:
    """What she was asked, read for the steps it gives her; where it gives more than one, she was told how, and those
    are what she follows. Then how the first thing she is to do is done, asked of her sources."""
    from core.language.steps_a_text_gives import steps_in

    from .screen_pursuit_a_way_on import _done_by_being_in

    following = _following(keep)
    if not _in_her_running_mind():
        return False
    told = [_plain(step) for step in await asyncio.to_thread(steps_in, request) if not _done_by_being_in(step, app)]
    depth = 0
    if len(told) > 1:
        following["doing"] = _plain(request)
        following["read"][following["doing"]] = {"steps": told, "done": [], "cannot": [], "where": TOLD,
                                                 "question": "", "depth": 0}
        logger.info("she was told how, in %d steps", len(told))
        first, depth = told[0], 1
        current = asyncio.current_task()
        if current is not None:
            following["asking"][first] = current
    elif told and told[0] != first:
        # One act, asked about in its own words: without who it was put to or how ("can you"). LIVE 7 December 2026
        # she asked her sources "How do I can you play a game ...?".
        first = following["doing"] = told[0]
        current = asyncio.current_task()
        if current is not None:
            following["asking"][first] = current
    question = the_question(first, app)
    if not question or question in following["asked"] or len(following["asked"]) >= QUESTIONS_AT_MOST:
        return first in following["read"]
    following["asked"].append(question)
    return await _found_out(keep, first, app, question, depth)


def ask_beside(keep: dict[str, Any], goal: str, app: str) -> bool:
    """At the start of a task in an application: how what she was asked is done there, asked beside her work, so the
    answer is there by the time she needs it. Where what she was asked gives its own steps ("open a new tab with the
    + button, then choose Play Chess"), she was told how: those are the steps she follows, and she asks how the first
    of them is done, so where she cannot do it as told she has more to go on. Whether it was set going."""
    from .screen_pursuit_a_setting import without_its_settings
    from .screen_pursuit_a_way_on import _acts_still_to_do

    if not app or not goal:
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # not a failure: with no running loop there is nowhere to set it going, and False says it was not.
        return False
    request = without_its_settings(goal)
    first = _plain(_acts_still_to_do(request, app)[0])
    following = _following(keep)
    following["app"] = app
    following["doing"] = first
    from core.runtime.task_ownership import create_owned_asyncio_task

    task = create_owned_asyncio_task(_told_then_asked(keep, request, first, app), name="finding out how")
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    following["asking"][first] = task
    if _in_her_running_mind():
        # What reads the controls she meets, in by the time she meets them where it had been given back to make room.
        from core.epistemics.what_her_record_refutes import prewarm_reader

        ready = create_owned_asyncio_task(asyncio.to_thread(prewarm_reader), name="readying what reads the controls")
        ready.add_done_callback(lambda done: done.cancelled() or done.exception())
    return True



def stop_asking(keep: dict[str, Any]) -> None:
    """The questions still being asked for a pursuit that ended before it began, given up."""
    for task in (keep.get("finding_out_how") or {}).get("asking", {}).values():
        task.cancel()

async def find_out_how(keep: dict[str, Any], doing: str, app: str, *, wait_s: float = WAITS_AT_MOST_S,
                       depth: int = 0) -> bool:
    """How ``doing`` is done in ``app``: what she kept from a time it worked, else what her sources say, the steps held
    for this pursuit. Waits on a question already set going for it. Whether she holds steps for it now."""
    following = _following(keep)
    doing = _plain(doing)
    if doing in following["read"]:
        return True
    task = following["asking"].get(doing) or _asked_now(keep, doing, app, depth)
    if task is None:
        return False
    try:
        await asyncio.wait_for(asyncio.shield(task), wait_s)
    except (TimeoutError, OSError, RuntimeError, ValueError, ImportError, AttributeError, LookupError) as why:
        logger.info("no answer came to how to %r in %r: %s", doing[:60], app, type(why).__name__)
        return False
    return doing in following["read"]


async def find_out_how_a_step_is_done(keep: dict[str, Any], doing: str, app: str, index: int, *,
                                      wait_s: float = WAITS_AT_MOST_S) -> bool:
    """Where she is stuck at a step of what she read of how ``doing`` is done: how that step is done, asked in turn, and
    its own steps put where it stood. A step nothing answers is one she cannot do, and is passed over. Whether she
    holds steps for it now."""
    held = found_out_how(keep, doing)
    if not held or not 0 <= index < len(held["steps"]) or index in held["cannot"]:
        return False
    step = held["steps"][index]
    inner = None
    opened = held.setdefault("opened", [])
    if (held["depth"] < DEEPEST and step not in opened
            and await find_out_how(keep, step, app, wait_s=wait_s, depth=held["depth"] + 1)):
        inner = found_out_how(keep, step)
    # Steps of it that hold it again do not say how it is done, and a step is put in its own steps' place once. LIVE 7
    # December 2026 asked how a step was done, she was given the page she had read it on: its steps stood where it
    # stood, she was at it again, and her steps grew at every look, so no look was fruitless and the run never ended.
    if inner is not None and _plain(step).casefold() in {_plain(one).casefold() for one in inner["steps"]}:
        inner = None
    if inner is None or inner is held:
        held["cannot"] = sorted(set(held["cannot"]) | {index})
        logger.info("a step of how to %r she cannot do: %r", doing[:60], step[:80])
        return False
    # The step's own steps stand where it stood, and it is done when they are.
    more = len(inner["steps"]) - 1
    opened.append(step)
    part_of = held.get("part_of") or list(held["steps"])
    held["part_of"] = [*part_of[:index], *[part_of[index]] * len(inner["steps"]), *part_of[index + 1:]]
    held["steps"] = [*held["steps"][:index], *inner["steps"], *held["steps"][index + 1:]]
    held["cannot"] = [i + more if i > index else i for i in held["cannot"]]
    return True


def what_she_needs_to_be_told(keep: dict[str, Any]) -> str:
    """What she needs the person to tell her, where nothing she can see, has pressed or has found out leads on, from
    her record of this pursuit: how the step she is stuck at is done (the first she has not done after the last she
    did), which step of how many it is, and where she read it; or how what she is doing is done, where she asked and
    nothing she asked gave steps. Empty where she asked nothing, or has done every step she read.

    Bryan, 6 December 2026: not a blurb, but direct, specific questions about where she is stuck and what she needs to
    do. A pursuit that ran out of ways on ended as "nothing on screen offered a move", which asks nothing of anyone:
    LIVE 7 December 2026 ten ended so after no move, with eight steps tried that did not take and none asked about in
    turn: a run ends after three cycles in a row with nothing to press, and she is stuck where it ends."""
    following = keep.get("finding_out_how") or {}
    doing, app, read = str(following.get("doing") or ""), str(following.get("app") or ""), following.get("read") or {}
    if not doing or not app or not (following.get("asked") or doing in read):
        return ""
    held = read.get(doing)
    if not held:
        return the_question(doing, app)
    done = set(held["done"])
    stuck = max(done) + 1 if done else 0
    if stuck >= len(held["steps"]):
        return ""
    came_from = str(held.get("from") or held.get("where") or "")
    address = re.search(r"\w+://([^/\s]+)", came_from)
    came_from = address.group(1) if address else came_from
    return (f"{the_question(held['steps'][stuck], app)} It is step {stuck + 1} of {len(held['steps'])} of how to "
            f"{doing.rstrip('.?!')}" + (f", as {came_from} gives it" if came_from else ""))


async def read_another(keep: dict[str, Any], doing: str, app: str, *, wait_s: float = WAITS_AT_MOST_S) -> bool:
    """Where every step left of what she read of how ``doing`` is done is one she cannot do: how it is done, asked of her
    sources again with the place those steps came from passed over, as a person who followed a page and got nowhere
    reads another before asking anyone. Steps the person told her are theirs, and she does not read past them. Asked
    within as many questions as one pursuit gives. Whether she holds new steps for it.

    The place was passed over only the next time she asked (kept_as_not_working), so in the pursuit that found it got
    her nowhere she had nothing left but to stop."""
    following = _following(keep)
    doing = _plain(doing)
    held = following["read"].get(doing)
    if not held or held["where"] == TOLD or len(following["asked"]) >= QUESTIONS_AT_MOST:
        return False
    done = set(held["done"])
    if any(i not in held["cannot"] for i in range(max(done) + 1 if done else 0, len(held["steps"]))):
        return False
    following.setdefault("passed_over", []).append(str(held.get("from") or held["where"]))
    following["read"].pop(doing)
    question = the_question(doing, app)
    following["asked"].append(question)
    logger.info("the steps she read of how to %r got her nowhere; she reads another", doing[:60])
    try:
        return await asyncio.wait_for(_found_out(keep, doing, app, question, held["depth"]), wait_s)
    except (TimeoutError, OSError, RuntimeError, ValueError, ImportError, AttributeError, LookupError) as why:
        logger.info("no answer came to how to %r in %r: %s", doing[:60], app, type(why).__name__)
        return False


def how_much_she_has_found_out(keep: dict[str, Any]) -> tuple[Any, ...]:
    """What she has asked and read in this pursuit, as a measure that changes whenever she finds out more: a question
    put, steps read, a step found to be one she cannot do."""
    following = keep.get("finding_out_how") or {}
    return (len(following.get("asked") or ()),
            tuple(sorted((doing, len(held["steps"]), len(held["cannot"]), held.get("from") or held["where"])
                         for doing, held in (following.get("read") or {}).items())))


def kept_as_worked(keep: dict[str, Any]) -> None:
    """What she read of how things are done, kept for the application she read it for, where a step of it was done and
    what she was doing came of it: asked first the next time."""
    from core.runtime.what_she_learned import change

    following = keep.get("finding_out_how") or {}
    app = str(following.get("app") or "")
    worked = {doing: held for doing, held in (following.get("read") or {}).items() if held["done"]}
    if not app or not worked:
        return
    following["worked"] = True

    def kept(record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record or {})
        there = dict(record.pop(app, None) or {})
        for doing, held in worked.items():
            was = dict(there.pop(doing, None) or {})
            came_from = str(held.get("from") or held["where"])
            passed_over = [where for where in was.get("passed_over") or [] if where != came_from]
            there[doing] = {"steps": list(held["steps"]), "where": came_from, "at": time.time(),
                            **({"passed_over": passed_over} if passed_over else {})}
        _within_bounds(record, app, there)
        return record

    change(FOUND_OUT, kept)


def kept_as_not_working(keep: dict[str, Any]) -> None:
    """Steps she followed in this pursuit (one of them done, or all of them kept from a time they worked) where what she
    was doing did not come of it: the place they came from is passed over the next time she asks how it is done, and
    steps kept from a time they worked are asked first no longer. Steps the person who asked told her are theirs to
    change, and stay as they were; so does all she followed where something she was doing came of it in this pursuit.

    LIVE 7 December 2026, steps for installing a chess program, kept as how a game is begun in it before a game had to
    be answered to count as begun, were asked first in every practice after: none of them named anything she could see,
    so none was done, and a pursuit with none done passed nothing over."""
    from core.runtime.what_she_learned import change

    following = keep.get("finding_out_how") or {}
    app = str(following.get("app") or "")
    if not app or following.get("worked"):
        return
    failed = {doing: str(held.get("from") or "") for doing, held in (following.get("read") or {}).items()
              if (held["done"] or held["where"] == BEFORE) and held["where"] != TOLD}
    if not failed:
        return

    def kept(record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record or {})
        there = dict(record.pop(app, None) or {})
        for doing, came_from in failed.items():
            was = dict(there.pop(doing, None) or {})
            passed_over = list(dict.fromkeys([*(was.get("passed_over") or []), *([came_from] if came_from else [])]))
            if passed_over:
                there[doing] = {"passed_over": passed_over, "at": time.time()}
            logger.info("how to %r in %r, as %s said, did not work: passed over the next time she asks",
                        doing[:60], app, came_from or "nowhere she can name")
        _within_bounds(record, app, there)
        return record

    change(FOUND_OUT, kept)


def _within_bounds(record: dict[str, Any], app: str, there: dict[str, Any]) -> None:
    while len(there) > DONE_KEPT:
        there.pop(next(iter(there)))
    record[app] = there
    while len(record) > APPLICATIONS_KEPT:
        record.pop(next(iter(record)))


def _register_what_she_read() -> None:
    from core.cognition.a_decision_asked_of_her_mind import Answer, answers

    from .screen_pursuit_a_way_on import WAY_ON

    @answers(STEPS_READ, kinds=(WAY_ON,))
    def _the_step_names_it(asked: Any) -> Any:
        """The control the step she is at names word for word, where it is one of the options."""
        named = asked.situation.get("step_names")
        if not named or named not in asked.options:
            return None
        return Answer(STEPS_READ, {named: 1.0}, because=f"the step she read names it: {asked.situation.get('step')}")


_register_what_she_read()
