"""The things she could do on her own time, each with what does it and how what came of it is seen.

Every one of these uses what she has already: the engine that carries out what people ask (core/understanding/carrying_out.py),
her record of what things have been worth to her (core/conation/what_she_wants.py), her goals at work
(core/agency/her_goal_at_work.py), her search, and her word in a conversation nobody asked for one in. Nothing here decides
which is done, or that any is.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Awaitable, Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.agency.her_inquiries import Answered, Inquiry, NotNowError
from core.agency.her_own_time import HERSELF, HerOwnTime
from core.agency.what_she_does_next import CameOf, Option
from core.runtime.matched_progress import matched_completion_fraction

__all__ = ["OBJECTIVE", "act_of_a_goal", "begin_her_own_time", "doers_of_her_objectives", "goals_of_hers", "her_own_makes", "left_unmet",
           "reading_into", "things_to_find_out", "things_to_imagine", "things_to_make", "things_to_tell"]

#: A goal that asks for something to be known or found is looked up; one that asks for something to be built or changed is
#: about her, and is worked in her own source. One that asks for anything else is done by whatever in her addresses it. A
#: goal that asks for nothing to be brought about has nothing that does it.
LOOKED_UP: frozenset[str] = frozenset({"known", "found"})
IN_HER_SOURCE: frozenset[str] = frozenset({"program", "program_changed"})
#: What a goal asks for (core/understanding/effects.py): "" where her model is not there to read it.
Asks = Callable[[str], Awaitable[str]]
#: One pass at an inquiry of hers, which says what pages it read (core/agency/her_inquiries.py).
LooksInto = Callable[[Inquiry, Callable[[Any], Any]], Awaitable[Answered | None]]

#: How many of a sort are offered at once: what is wanted most of each.
OF_A_SORT = 4
#: How long a request of somebody's that came to less than was asked is still gone on with unasked, in seconds.
STILL_WANTED_S = 2 * 86400.0
#: How long a turn at going on with something she makes takes, in seconds; trying what else it could be is given as long.
GOING_ON_S = 900.0


#: Where her own time is joined to what does each act: how her pages are found and read, her model asked, and her words said.
_JOINED = "interface/routes/her_own_time.py"
#: What does each sort of act, by its source: where that changes, what came of it before was done another way. LIVE 27
#: November 2026 her inquiries read nothing for days for want of a change in where her own time is joined to her search,
#: and the change made there was not a change in how she finds things out.
DOES: dict[str, tuple[str, ...]] = {
    "carry_on": ("core/understanding/carriers/*.py", "core/making/*.py", "core/making/*.js"),
    "find_out": ("core/agency/her_inquiries.py", _JOINED), "look_up": ("core/agency/her_inquiries.py", _JOINED),
    "goal": ("core/agency/her_goal_at_work.py",), "tell": ("core/agency/what_she_could_do.py", _JOINED),
    "objective": ("core/agency/her_objectives.py", "core/agency/her_inquiries.py", "core/agency/her_goal_at_work.py",
                  "core/understanding/carriers/building.py", _JOINED),
    "make": ("core/understanding/carriers/building.py", "core/making/*.py", "core/making/*.js", _JOINED),
    "try": ("core/agency/what_she_imagines.py", "core/knowledge/local_corpus.py"),
    "imagine": ("core/understanding/carriers/building.py", "core/making/*.py", "core/making/*.js", "core/agency/*.py"),
    "act": ("core/understanding/carriers/turning_to_herself.py", "core/understanding/steps_of_a_promise.py",
            "core/cognition/invoking_herself.py", _JOINED),
    "practise": ("core/agency/practising_between_games.py", "core/cognition/where_practice_pays.py"),
}


@lru_cache(maxsize=16)
def way_of(kind: str) -> str:
    """How a sort of act is done now, as a mark of the source that does it; "" where that cannot be read."""
    root, read = Path(__file__).resolve().parents[2], hashlib.sha256()
    files = sorted(path for pattern in DOES.get(kind, ()) for path in root.glob(pattern))
    try:
        for path in files:
            read.update(path.read_bytes())
    # not a failure: with no source to read beside her, every outcome counts for as much as it did.
    except OSError:
        return ""
    return read.hexdigest()[:16] if files else ""


def _asking(drive: str) -> float:
    """How much a drive is asking now, 0 to 1: its activation where it is a drive her drives integrate, and how far
    its budget or level is below full where it is one of those; nothing where it cannot be read. Read until 29 November
    2026 as ``drives[drive].activation`` off an engine that holds ``_drives``, it was 0.0 for every act she chose
    among. The rest of her state counts beside it (core/agency/as_she_is_now.py)."""
    from core.agency.as_she_is_now import readings

    held = readings()
    if f"drive:{drive}" in held:
        return max(0.0, min(1.0, held[f"drive:{drive}"]))
    for full in (f"budget:{drive}", f"homeostasis:{drive}"):
        if full in held:
            return max(0.0, min(1.0, 1.0 - held[full]))
    return 0.0


def left_unmet(carry_on: Callable[[Any], Awaitable[None]]) -> list[Option]:
    """Requests of people's that came to less than they asked, gone on with; and programs made for them that do not yet hold
    all they are tried by, whatever their request was counted as and however long ago. Bryan, 28 November 2026: "14 of 14 need
    to pass every check and the program needs to be stronger itself". A request counted done with its program holding 35 of
    its 41 checks was never gone on with, and none older than two days was. What a person set aside stays aside."""
    from core.understanding import carrying_out
    from core.understanding.acts_held import get_acts_held
    from core.understanding.requests_of_her import (
        CUT_SHORT,
        PARTLY,
        SET_ASIDE,
        UNMET,
        get_requests_of_her,
    )
    from core.understanding.steps_of_a_promise import can_be_taken

    out = []
    for request in reversed(get_requests_of_her().all()):
        if (request.removed_at or request.stands == SET_ASIDE or request.conversation == HERSELF
                or request.effect not in carrying_out.carriers() or carrying_out.is_under_way(request)
                or carrying_out.is_held(request) or not request.can_resume_admission(observe=True)):
            continue
        holds = _how_much_holds(request)
        short = holds is not None and holds < 1.0
        # A program as far as it goes as it is made is not gone on with again until what makes it changes.
        if short and _at_its_end(request):
            continue
        if not short and request.stands not in {PARTLY, UNMET, CUT_SHORT}:
            continue
        if request.exhausted_basis and request.exhausted_basis == carrying_out.retry_basis(request):
            continue
        age = time.time() - (request.changed_at or request.opened_at)
        if age > STILL_WANTED_S and not short:
            continue
        # One whose act waits for his word waits with it, and one with no step left that could be taken is left.
        if get_acts_held().for_request(request.id) is not None or (request.steps and not can_be_taken(request.steps)):
            continue
        missing, met = len(request.missing()), sum(1 for p in request.parts if p.stands == "met")

        async def does(request: Any = request) -> CameOf:
            if carrying_out.is_held(request):
                return CameOf(put_down=True, what="The person paused this work.")
            environment, checks_before = await asyncio.to_thread(_program_check_outcomes, request)
            held = _checks_fraction(checks_before)
            basis = await asyncio.to_thread(carrying_out.retry_basis, request)
            if carrying_out.is_held(request):
                return CameOf(put_down=True, what="The person paused this work.")
            if not await asyncio.to_thread(request.can_resume_admission, observe=True):
                return CameOf(put_down=True, what="The runtime deferred this work.")
            if request.exhausted_basis == basis:
                return CameOf(put_down=True, what="The saved checks already settled these inputs.")
            before = carrying_out.part_outcomes(request.parts)
            await carry_on(request)
            if carrying_out.is_under_way(request):
                return CameOf(put_down=True, what="Work was still running when its observation window ended.")
            # An interruption carries its own disposition. Changed inputs or
            # changed test sets cannot supply credit for the old objective.
            if request.deferred_until is not None:
                return CameOf(put_down=True, what="The runtime deferred this work.")
            if request.stands in {CUT_SHORT, SET_ASIDE}:
                return CameOf(put_down=True, what="it was put down before it came to anything")
            next_environment, checks_after = await asyncio.to_thread(_program_check_outcomes, request)
            holds = _checks_fraction(checks_after)
            after = carrying_out.part_outcomes(request.parts)
            got = 0.0
            if await asyncio.to_thread(carrying_out.retry_basis, request) == basis and environment == next_environment:
                parts_gain = matched_completion_fraction(before, after) if before else 0.0
                checks_gain = (
                    matched_completion_fraction(checks_before, checks_after) if environment else 0.0
                )
                if parts_gain is not None and checks_gain is not None:
                    got = max(parts_gain, checks_gain)
            now, met = sum(passed for _, passed in after), sum(passed for _, passed in before)
            return CameOf(got=got,
                          what=f"{now} of {len(after)} things asked of it are so, and {met} were" + (f"; {holds:.0%} of what it is tried by holds, and {held:.0%} did" if held is not None and holds is not None else ""))

        why = f"{holds:.0%} of what it is tried by holds" if short and not missing else f"{missing} of what they asked is not so yet"
        # Named by the work, or by the whole of what was asked: never cut off. LIVE 4 December 2026 a request cut at "and it…" was
        # read by her as cut off by whoever asked, and she built what she guessed its end to be.
        out.append(Option(f"carry_on:{request.id}", "carry_on", f"go on with {_the_work(request)}", why,
                          known={"waiting": 1.0 - math.exp(-age / 3600.0), "met": met / max(1, met + missing), "tried": len(request.tries) / (len(request.tries) + 2.0),
                                 **({"holds": holds} if holds is not None else {})},
                          drives={"integrity": _asking("integrity")}, cost_s=900.0, does=does, about=kind_of_request(request)))
        if len(out) >= OF_A_SORT:
            break
    return out


def kind_of_request(request: Any) -> str:
    """What kind of thing a request is for, as her own code names the kinds, and never in anybody's words; "" where it is
    none of them."""
    from core.understanding.effects import BY_NAME

    kind = str(getattr(request, "effect", "") or "")
    return kind if kind in BY_NAME else ""


def _at_its_end(request: Any) -> bool:
    """Whether the program made for a request was last left as far as it goes as the making engine now makes it."""
    from core.making.maker import at_its_end

    page = str(request.made.get("page") or "")
    try:
        return bool(page) and at_its_end(Path(page).parent)
    # not a failure: a program with nothing kept beside it was not left anywhere.
    except (OSError, ValueError):
        return False


def _program_check_outcomes(request: Any) -> tuple[str, tuple[tuple[str, bool], ...]]:
    """Read the last complete test record with the identities used to compare trials."""
    from core.runtime.file_read_gateway import open_stable_readonly_binary

    page = str(request.made.get("page") or "")
    if not page:
        return "", ()
    try:
        with open_stable_readonly_binary(Path(page).parent / "program.json", max_bytes=2 * 1024**2) as (source, _):
            manifest = json.load(source)
    except (OSError, ValueError):
        return "", ()
    tried = manifest.get("tried") if isinstance(manifest, dict) else None
    if not isinstance(tried, list) or not all(
        isinstance(row, dict) and type(row.get("ok")) is bool for row in tried
    ):
        return "", ()
    # Legacy trials describe how many passed. Their names alone do not
    # identify which tests were actually run.
    parts = manifest.get("parts")
    design = manifest.get("design")
    environment = ""
    if isinstance(parts, dict) and isinstance(design, dict) and ("tests" in parts or "cases" in parts):
        material = (design, parts.get("tests"), parts.get("cases"), manifest.get("check_engine"))
        environment = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()
    return environment, tuple(
        (row["name"] if isinstance(row.get("name"), str) else "", row["ok"]) for row in tried
    )


def _checks_fraction(outcomes: tuple[tuple[str, bool], ...]) -> float | None:
    return sum(passed for _, passed in outcomes) / len(outcomes) if outcomes else None


def _how_much_holds(request: Any) -> float | None:
    return _checks_fraction(_program_check_outcomes(request)[1])


async def _look_into(hers: HerOwnTime, looks: LooksInto, of: str, about: str) -> tuple[CameOf, Inquiry]:
    """Track reading progress and credit only what an independent check resolved."""
    from core.conversation.sitting import current_desk_conversation

    desk = current_desk_conversation()
    reply_target = desk.inquiry_delivery_key(about) if desk else ""
    if not await hers.restore():
        return CameOf(put_down=True, what="the retained inquiry could not be read"), Inquiry(about)
    if not hers.begin_inquiry(of):
        return CameOf(put_down=True, what="another task owns this inquiry"), Inquiry(about)
    try:
        inquiry = hers.inquiry(of, about, reply_target=reply_target)
        if inquiry.is_done:
            return CameOf(
                declined=True, what="its checked answer was retained",
                evidence=tuple(_inquiry_addresses(inquiry)), checked_complete=True,
            ), inquiry
        new: list[str] = []
        try:
            one = await looks(inquiry, lambda urls: new.extend(hers.is_new(urls)))
        except NotNowError as away:
            return CameOf(put_down=True, what=f"it could not be gone on with now: {away}"), inquiry
        if one is None:
            return CameOf(declined=True, what=f"there was no open question about {about}"), inquiry
        question = one.question
        evidence = question.evidence
        readings = ()
        if evidence is not None and question.verified and one.got > 0.0:
            readings = tuple(r.address for r in evidence.readings)
            outcome: dict[str, Any] = {"inquiry_evidence": dataclasses.asdict(evidence)}
            if inquiry.reply_target:
                outcome["inquiry_reply_target"] = inquiry.reply_target
            hers.finds(question.question, evidence.answer, ", ".join(readings),
                       outcome=outcome)
            await hers.keep()
        result = "it is answered" if question.credit else "it remains unresolved"
        source = f" from {one.resource}" if one.resource else ""
        return CameOf(got=one.got, advanced=one.advanced, put_down=one.waiting, evidence=readings,
                      checked_complete=inquiry.is_done,
                      what=f"asked “{_whole(question.question)}”, and {result}. Read {len(one.read)} pages{source}, {len(new)} new"), inquiry
    finally:
        hers.end_inquiry(of)


async def reading_into(hers: HerOwnTime, looks: LooksInto, of: str, about: str) -> tuple[CameOf, list[tuple[str, str, str]]]:
    """Look into something as a want to find something out is looked into, under its own key ``of``: what it came to, and
    each page newly read for it as (address, title, what it says nearest what was asked), as a person reading a page for
    one thing finds the place (core/cognition/asking_her_sources.py)."""
    from core.cognition.asking_her_sources import the_part_that_answers

    held = hers.inquiries.get(of)
    before = {url for question in held.questions for url in question.readings} if held is not None and held.about == about else set()
    came, inquiry = await _look_into(hers, looks, of, about)
    read: list[tuple[str, str, str]] = []
    for question in inquiry.questions:
        for page in question.material:
            if page.url in before or any(page.url == url for url, _title, _said in read):
                continue
            said = await asyncio.to_thread(the_part_that_answers, question.question, page.text, about)
            read.append((page.url, page.title, " ".join((said or page.text).split())))
    return came, read


def things_to_find_out(hers: HerOwnTime, looks: LooksInto) -> list[Option]:
    """What she wants to know more of, looked into: each is a thing her own turns have shown is worth going to."""
    from core.conation.what_she_wants import FIND_OUT, get_what_she_wants
    from core.security.search_query_privacy import has_private_search_address

    record, out = get_what_she_wants(), []
    for want in record.wants():
        if want.way not in (FIND_OUT, "web_search") or has_private_search_address(want.label):
            continue

        async def does(want: Any = want) -> CameOf:
            await asyncio.to_thread(record.started, want.thing, "act", label=want.label)
            try:
                came, _inquiry = await _look_into(hers, looks, f"want:{want.thing}", want.label)
            finally:
                await asyncio.to_thread(record.stopped, "act", want.thing)
            if came.put_down or came.declined:
                return came
            await asyncio.to_thread(lambda: record.went(want.thing, FIND_OUT, label=want.label))
            if came.got <= 0.0 and not came.advanced:
                await asyncio.to_thread(record.failed, want.thing)
            return came

        held = hers.inquiries.get(f"want:{want.thing}")
        open_one = held.next() if held is not None else None
        if held is not None and held.about == want.label and held.questions and open_one is None:
            continue
        out.append(Option(f"find_out:{want.thing}", "find_out", f"find out more about {want.label}" + (f": {_whole(open_one.question)}" if open_one is not None else ""), _short(want.why),
                          known={"wanted": max(0.0, min(1.0, float(want.utility))), "new": 1.0 / (1.0 + want.contacts), "unfinished": 1.0 if want.unfinished else 0.0,
                                 "answered": held.met if held is not None else 0.0},
                          drives={"curiosity": _asking("curiosity")}, cost_s=90.0, does=does,
                          origin_refs=getattr(want, "origin_refs", ())))
        if len(out) >= OF_A_SORT:
            break
    return out


def things_to_tell(
    hers: HerOwnTime, tell: Callable[[dict[str, Any]], Awaitable[str | None]], here: Callable[[], float],
    *, fits: Callable[[dict[str, Any]], bool] | None = None,
) -> list[Option]:
    """Offer findings that can reach the audience on the current subject."""
    out = []
    today = time.strftime("%Y-%m-%d")
    for find in reversed(hers.found):
        if find.get("thought") or (fits is not None and not fits(find)):
            continue
        dated = ((find.get("outcome") or {}).get("inquiry_evidence") or {}).get("valid_on")
        if dated and dated != today:
            continue

        async def does(find: dict[str, Any] = find) -> CameOf:
            receipt = await tell(find)
            if not isinstance(receipt, str) or not receipt:
                return CameOf(put_down=True, what="it was not a moment to say it")
            hers.has_told(find)
            return CameOf(got=0.5, what=f"delivered the checked finding about {find['about']}", evidence=(receipt,))

        age = time.time() - float(find.get("at") or 0.0)
        said = f"tell them what she found about {find['about']}"
        out.append(Option(f"tell:{find['about']}", "tell", said, "there is a finding to share",
                          known={"here": here(), "fresh": math.exp(-age / 21600.0)},
                          drives={"social": _asking("social")}, cost_s=30.0, does=does))
        if len(out) >= OF_A_SORT:
            break
    return out


# ── what she makes for herself ───────────────────────────────────────

#: What a thing she makes for herself is asked as: a program, made as anybody's is (core/understanding/carriers/building.py).
HER_PROGRAM = "program"
#: Where a thing she made and let go of is kept: beside what she makes, put away and not destroyed.
PUT_AWAY = "put_away"


def her_own_makes() -> list[Any]:
    """The things she set out to make for herself, the oldest first; those she let go of are not among them."""
    from core.understanding.requests_of_her import get_requests_of_her

    return [r for r in get_requests_of_her().all() if r.conversation == HERSELF and r.effect == HER_PROGRAM and not r.removed_at and not r.made.get(PUT_AWAY)]


def _was_stopped(request: Any) -> bool:
    """Whether something else ended it, as somebody or her being closed does, so it has come to nothing yet. One she put
    down when her time for it was over has come to what there is of it."""
    from core.understanding.requests_of_her import CUT_SHORT, PUT_DOWN, SET_ASIDE

    return request.stands == SET_ASIDE or (request.stands == CUT_SHORT and not (request.tries and request.tries[-1].how == PUT_DOWN))


async def _made(request: Any, make: Callable[[Any], Awaitable[None]], *, began: bool = False) -> CameOf:
    """Carry out a thing she set out to make; what came of it is how much more of what it is tried by holds, or, begun now,
    how much holds."""
    if request.removed_at or request.retained_at:
        return CameOf(put_down=True, what="this project is outside autonomous experiment custody")
    held = None if began else await asyncio.to_thread(_how_much_holds, request)
    if request.removed_at or request.retained_at:
        return CameOf(put_down=True, what="this project is outside autonomous experiment custody")
    await make(request)
    if _was_stopped(request):
        return CameOf(put_down=True, what="it was put down before it came to anything")
    holds = await asyncio.to_thread(_how_much_holds, request)
    met = sum(1 for p in request.parts if p.stands == "met")
    so = met / max(1, len(request.parts))
    got = so if holds is None else holds if held is None or held >= 1.0 else max(0.0, (holds - held) / (1.0 - held))
    view = _what_she_thought_of(request)
    return CameOf(got=max(0.0, min(1.0, got)), what=f"{_the_work(request)}: {met} of {len(request.parts)} things asked of it are so"
                  + (f"; {holds:.0%} of what it is tried by holds" + (f", and {held:.0%} did" if held is not None else "") if holds is not None else "")
                  + (f"; looking at it, she thought: {_short(view, 400)}" if view else ""))


def _what_she_thought_of(request: Any) -> str:
    """What she thought of what she made, as she looked at it (core/making/her_view.py); "" where she did not look."""
    from core.understanding.workbench import get_workbench

    work = get_workbench().get(request.id)
    views = [row for row in (work.seen()["happened"] if work is not None else []) if row.get("what") == "her_view" and not row.get("verdict")]
    return str(views[-1].get("thinks") or "") if views else ""


def _available_interests(ledger: Any) -> list[Any]:
    from core.conation.what_she_wants import get_what_she_wants

    used = {request.experiment_basis for request in ledger.all() if request.experiment_basis}
    return [want for want in get_what_she_wants().wants() if want.thing not in used]


async def _make_something(make: Callable[[Any], Awaitable[None]], want: Any) -> CameOf:
    """Execute a software experiment selected from a measured interest."""
    from core.runtime.disk_budget import DiskBudgetRefusal
    from core.understanding.project_lifecycle import ProjectConflictError, start_experiment
    from core.understanding.requests_of_her import get_requests_of_her

    ledger = get_requests_of_her()
    if not await asyncio.to_thread(lambda: any(w.thing == want.thing for w in _available_interests(ledger))):
        return CameOf(put_down=True, what="this interest no longer has an open experiment")
    what = f"Build a self-contained offline browser experiment to explore {want.label}."
    try:
        request = await start_experiment(ledger, what, effect=HER_PROGRAM, basis=want.thing, purpose=want.why)
    except (ProjectConflictError, DiskBudgetRefusal, OSError) as exc:
        return CameOf(put_down=True, what=str(exc))
    return await _made(request, make, began=True)


def things_to_make(make: Callable[[Any], Awaitable[None]]) -> list[Option]:
    """Offer an admitted experiment or continuation backed by an existing work ID."""
    from core.runtime.disk_budget import DiskBudgetRefusal
    from core.understanding import carrying_out
    from core.understanding.project_lifecycle import ProjectConflictError, require_experiment_room
    from core.understanding.requests_of_her import (
        CUT_SHORT,
        OPEN,
        PARTLY,
        UNMET,
        get_requests_of_her,
    )

    own = her_own_makes()
    if any(carrying_out.is_under_way(r) for r in own):
        return []
    out = []
    for request in reversed(own):
        # What she makes as a step of what she set out to do is gone on with as that step (core/agency/her_objectives.py).
        if not request.experiment or request.retained_at or request.made.get(OBJECTIVE):
            continue
        if request.stands not in {OPEN, PARTLY, UNMET, CUT_SHORT} or time.time() - (request.changed_at or request.opened_at) > STILL_WANTED_S:
            continue
        met = sum(1 for p in request.parts if p.stands == "met")
        out.append(Option(f"make:{request.id}", "make", f"go on making {_the_work(request)}", f"{len(request.missing())} of it is not so yet",
                          known={"met": met / max(1, len(request.parts)), "tried": len(request.tries) / (len(request.tries) + 2.0)},
                          drives={"competence": _asking("competence")}, cost_s=GOING_ON_S, does=lambda request=request: _made(request, make)))
        if len(out) >= OF_A_SORT - 1:
            break
    ledger = get_requests_of_her()
    try:
        require_experiment_room(ledger, new=True)
    except (ProjectConflictError, DiskBudgetRefusal, OSError):
        return out
    interests = _available_interests(ledger)[:OF_A_SORT - len(out)]
    if not interests:
        return out
    held = [h for h in (_how_much_holds(r) for r in own) if h is not None]
    common = {"made": len(own) / (len(own) + 2.0)}
    if held:
        common["held"] = sum(held) / len(held)
    drives = {"competence": _asking("competence"), "curiosity": _asking("curiosity")}
    for want in interests:
        out.append(Option(
            f"make:new:{want.thing}", "make", f"explore {want.label} in a temporary software experiment", _short(want.why),
            known={**common, "interest utility": want.priority}, drives=drives, cost_s=1200.0,
            does=lambda want=want: _make_something(make, want),
            origin_refs=getattr(want, "origin_refs", ()),
        ))
    return out


def _made_on_a_kit(request: Any) -> Path | None:
    """The folder of a program she made that is made on a kit, so that what it is made of can be changed a part at a time;
    None where it is not."""
    from core.making.kits import kit_named

    page = Path(str(request.made.get("page") or ""))
    if not request.made.get("page") or not page.is_file():
        return None
    try:
        design = json.loads((page.parent / "program.json").read_text("utf-8")).get("design") or {}
    # not a failure: a program whose record cannot be read is one there is nothing to change a part of.
    except (OSError, ValueError):
        return None
    return page.parent if design.get("course") and any(kit_named(str(name)) for name in design.get("pieces") or []) else None


def _held_and_not_taken_up(folder: Path) -> list[dict[str, Any]]:
    """The changes to a program she made that held when she imagined them and that she has not taken up."""
    from core.making.maker import WHAT_ELSE

    try:
        rows = json.loads((folder / WHAT_ELSE).read_text("utf-8")).get("tried") or []
    # not a failure: where nothing was kept, she has imagined nothing of it yet.
    except (OSError, ValueError):
        return []
    return [row for row in rows if row.get("held") and not row.get("taken_up") and isinstance(row.get("course"), dict)]


async def _taken_up(request: Any, row: dict[str, Any]) -> CameOf:
    """A change she imagined, taken up as the thing she made: how far it got is whether it held and was kept."""
    from core.runtime.foreground_guard import foreground_activity_reason
    from core.runtime.work_somebody_asked_for import under_way
    from core.understanding.carriers.building import taken_up

    if foreground_activity_reason() or under_way():
        return CameOf(put_down=True, what="somebody's work comes first")
    began = time.monotonic()
    held = await taken_up(request, row["course"])
    if held is None:
        return CameOf(declined=True, what=f"{_the_work(request)} could not be changed so")
    return CameOf(got=1.0 if held else 0.0, seconds=time.monotonic() - began,
                  what=f"{_the_work(request)}, made as {row.get('said')}: " + ("it held, and is kept so" if held else "it did not hold, and was left as it was"))


def _imagined_before(folder: Path) -> tuple[int, int]:
    """How many changes to a program she made were tried when she last imagined what else it could be, and how many held."""
    from core.making.maker import WHAT_ELSE

    try:
        rows = json.loads((folder / WHAT_ELSE).read_text("utf-8")).get("tried") or []
    # not a failure: where nothing was kept, she has not imagined it yet.
    except (OSError, ValueError):
        return 0, 0
    measured = [row for row in rows if row.get("measured", True) is True]
    return len(measured), sum(row.get("held") is True for row in measured)


async def _imagined(request: Any) -> CameOf:
    """What else a thing she made could be, tried (F26): how far it got is how many of the changes tried held."""
    from core.runtime.foreground_guard import foreground_activity_reason
    from core.runtime.work_somebody_asked_for import under_way
    from core.understanding.carriers.building import what_else_it_could_be

    def waits() -> bool:
        return bool(foreground_activity_reason()) or under_way()

    if waits():
        return CameOf(put_down=True, what="somebody's work comes first")
    began = time.monotonic()
    got = await what_else_it_could_be(request, within_s=GOING_ON_S, stop=waits)
    if got is None:
        return CameOf(declined=True, what=f"nothing of {_the_work(request)} could be tried another way")
    tried, held = got
    if not tried:
        return CameOf(declined=True, what=f"no variant of {_the_work(request)} had a complete verdict")
    return CameOf(got=held / tried, seconds=time.monotonic() - began,
                  what=f"what else {_the_work(request)} could be: {held} of {tried} changes tried held, each kept beside it")


def things_to_imagine() -> list[Option]:
    """What else each thing she made on a kit could be, offered beside everything else she could do (F26). No threshold
    makes it an act: she chooses it as she chooses anything, by what came of imagining before."""
    from core.understanding.carrying_out import is_held
    from core.understanding.project_lifecycle import project_is_busy
    from core.understanding.requests_of_her import SET_ASIDE

    out = []
    for request in reversed(her_own_makes()):
        if request.retained_at or request.stands == SET_ASIDE or is_held(request) or project_is_busy(request):
            continue
        folder = _made_on_a_kit(request)
        if folder is None:
            continue
        tried, held = _imagined_before(folder)
        # What held when she imagined it may become what she makes: each is offered as going on making it so.
        for row in _held_and_not_taken_up(folder)[:OF_A_SORT]:
            out.append(Option(f"take_up:{request.id}:{hashlib.sha256(json.dumps(row['course'], sort_keys=True).encode()).hexdigest()[:12]}", "make",
                              f"go on making {_the_work(request)} as {row.get('said')}", "it held when she imagined it",
                              known={"new": float(row.get("far_from_any") or 0) / (float(row.get("far_from_any") or 0) + 2.0)},
                              drives={"competence": _asking("competence"), "curiosity": _asking("curiosity")}, cost_s=GOING_ON_S,
                              does=lambda request=request, row=row: _taken_up(request, row)))
        out.append(Option(f"imagine:{request.id}", "imagine", f"imagine what else {_the_work(request)} could be",
                          "it is made of parts that can each be changed and tried",
                          known={"tried": tried / (tried + 2.0), "held": (held + 1) / (tried + 2.0)},
                          drives={"curiosity": _asking("curiosity")}, cost_s=GOING_ON_S,
                          does=lambda request=request: _imagined(request)))
        if len(out) >= OF_A_SORT:
            break
    return out


async def _hers_to_do() -> list[tuple[str, Any, str]]:
    """Her goals that are under way: each with what she did of it in her own source, and its record in the goal store."""
    from core.agency import her_goal_at_work as goals
    from core.container import ServiceContainer

    worked = {r.slug: r for r in await asyncio.to_thread(goals.all_records)}
    out = {r.slug: (r.goal, r, "") for r in sorted(worked.values(), key=lambda r: -r.last_worked_at) if r.status in {goals.WORKING, goals.STALLED}}
    engine = ServiceContainer.get("goal_engine", default=None)
    if engine is not None:
        held = await engine.get_active_goals_async(limit=30, include_external=False, actionable_only=True)
        stands = {goals.slug_of(str(g.get("objective") or g.get("name") or "")): g for g in held}
        # A goal let go of in the store is not under way because some of it was worked.
        out = {slug: (goal, record, str(stands[slug].get("id") or "")) for slug, (goal, record, _id) in out.items() if slug in stands}
        for slug, goal in stands.items():
            done = worked.get(slug)
            if slug not in out and goal.get("source") != "boot_default" and (done is None or done.status in {goals.WORKING, goals.STALLED}):
                out[slug] = (str(goal.get("objective") or goal.get("name")), done, str(goal.get("id") or ""))
    return list(out.values())


def _asks_for_an_act(asked: str) -> bool:
    """Whether a goal read as asking for this is one that only her parts together do."""
    from core.understanding.effects import ABOUT_WORK_ASKED_FOR, BY_NAME, TALK

    return asked in BY_NAME and asked not in {TALK, *ABOUT_WORK_ASKED_FOR, *LOOKED_UP, *IN_HER_SOURCE}


def _something_to_do(what: str, key: str) -> Any:
    """Something of her own to be done by whatever in her addresses it, kept as any request is. The one known by this
    already, where there is one, so nothing done of it is done again."""
    from core.understanding.requests_of_her import get_requests_of_her
    from core.understanding.what_she_says_she_does import HERS

    ledger = get_requests_of_her()
    request = ledger.get(key) or ledger.asked(what, effect=HERS, conversation=HERSELF, known_as=key)
    request.his = True
    return request


def _can_be_gone_on_with(request: Any) -> bool:
    """Whether any step of something she does could be taken now. Not on the event loop."""
    from core.understanding import carrying_out
    from core.understanding.acts_held import get_acts_held
    from core.understanding.requests_of_her import MET, SET_ASIDE
    from core.understanding.steps_of_a_promise import can_be_taken

    return (
        not request.removed_at
        and request.stands not in {MET, SET_ASIDE}
        and not carrying_out.is_under_way(request)
        and not carrying_out.is_held(request)
        and request.can_resume_admission(observe=True)
        and not (request.exhausted_basis and request.exhausted_basis == carrying_out.retry_basis(request))
        and not (request.steps and not can_be_taken(request.steps))
        and get_acts_held().for_request(request.id) is None
    )


async def _did(request: Any, make: Callable[[Any], Awaitable[None]]) -> CameOf:
    """Do as much of it as can be done now; what came of it is how much more of it is done."""
    from core.understanding.acts_held import get_acts_held
    from core.understanding.requests_of_her import get_requests_of_her

    def done() -> int:
        return sum(1 for part in request.parts if part.stands == "met")

    before = done()
    await get_requests_of_her().keep()
    await make(request)
    if _was_stopped(request):
        return CameOf(put_down=True, what="it was put down before it came to anything")
    now, of = done(), len(request.parts)
    if now <= before and await asyncio.to_thread(get_acts_held().for_request, request.id) is not None:
        return CameOf(put_down=True, what="it waits for Bryan's word")
    return CameOf(got=max(0.0, min(1.0, (now - before) / max(1, of - before))), what=f"{now} of {of} steps of it are done, and {before} were")


async def _by_any_part_of_her(goal: str, slug: str, goal_id: str, make: Callable[[Any], Awaitable[None]] | None) -> Option | None:
    """A goal none of her other ways of working does, done by whatever in her addresses it, a step at a time
    (core/understanding/carriers/turning_to_herself.py). None where no more of it can be done now.

    Until 30 November 2026 nothing did a goal that asked for something to be written, worked out, read, done on the Mac,
    sent to somebody or kept, whatever she was let do. Bryan: "be able to reach beyond mac, use any part of her
    capabilities or mind etc."
    """
    from core.understanding.requests_of_her import MET, get_requests_of_her

    key = f"goal-{slug}"
    held = get_requests_of_her().get(key)
    if make is None or (held is not None and not await asyncio.to_thread(_can_be_gone_on_with, held)):
        if held is not None and held.stands == MET:
            await _is_so_far_done(goal_id, held)  # where she was closed before its goal was told
        return None

    async def acts() -> CameOf:
        request = await asyncio.to_thread(_something_to_do, goal, key)
        if not await asyncio.to_thread(_can_be_gone_on_with, request):
            return CameOf(put_down=True, what="The recorded work has no eligible continuation.")
        came = await _did(request, make)
        await _is_so_far_done(goal_id, request)
        return came

    parts, tries = (len(held.parts), len(held.tries)) if held is not None else (0, 0)
    met = sum(1 for part in held.parts if part.stands == "met") if held is not None else 0
    return Option(f"act:{slug}", "act", f"do what she set herself: {_whole(goal)}", "a goal of hers that asks for something to be done",
                  known={"met": met / max(1, parts), "tried": tries / (tries + 2.0)},
                  drives={"competence": _asking("competence")}, cost_s=900.0, does=acts)


async def _is_so_far_done(goal_id: str, request: Any) -> None:
    """Tell her goal store how far a goal done this way is. It is done where every step of it is."""
    from core.container import ServiceContainer
    from core.understanding.requests_of_her import MET

    engine = ServiceContainer.get("goal_engine", default=None)
    if engine is None or not goal_id or not request.parts:
        return
    met = sum(1 for part in request.parts if part.stands == "met")
    await engine.update_goal_status(goal_id, status="completed" if request.stands == MET else "in_progress",
                                    summary=_short(str(request.made.get("what came back") or ""), 600),
                                    progress=round(met / len(request.parts), 3), evidence=[f"request {request.id}"])


async def act_of_a_goal(goal: str, *, hers: HerOwnTime, asks: Asks, looks: LooksInto, record: Any = None, goal_id: str = "",
                        make: Callable[[Any], Awaitable[None]] | None = None) -> Option | None:
    """What would do a goal of hers, by what it asks to be brought about; None where nothing would.

    LIVE 24 November 2026 "Research the history of quantum error correction." had been her goal for twelve days, chosen again
    and again, and every pass at it offered her the tools that edit her own source.
    """
    from core.agency import her_goal_at_work as goals

    slug = goals.slug_of(goal)
    key = f"goal:{slug}"
    held = hers.inquiries.get(key)
    if held is not None and held.about != goal:
        held = None
    if held is not None and not held.can_continue:
        if goal_id:
            await _is_so_far(goal_id, held)
        return None
    if held is not None:
        asked = "known"
    elif record is not None and record.goal == goal and record.slug == slug:
        asked = "program_changed"
    else:
        asked = await asks(goal)
    if asked in LOOKED_UP:

        async def looked() -> CameOf:
            came, inquiry = await _look_into(hers, looks, key, goal)
            # It is done when what would have to be found out for it has been, and is further on by each that is.
            if goal_id and inquiry.questions:
                await _is_so_far(goal_id, inquiry)
            return came

        return Option(f"look_up:{slug}", "look_up", f"look into what she set herself: {_whole(goal)}", "a goal of hers that asks for something to be known",
                      known={"answered": held.met if held is not None else 0.0},
                      drives={"curiosity": _asking("curiosity")}, cost_s=90.0, does=looked)
    # One she has begun is gone on with where she began it while her model is not there to read it.
    if asked not in IN_HER_SOURCE and not (asked == "" and record is not None and record.steps):
        from core.understanding.requests_of_her import get_requests_of_her

        begun = asked == "" and get_requests_of_her().get(f"goal-{slug}") is not None
        return await _by_any_part_of_her(goal, slug, goal_id, make) if begun or _asks_for_an_act(asked) else None
    record = record or goals.GoalRecord(goal=goal, slug=slug)

    async def works(steps: int = len(record.steps)) -> CameOf:
        after = await goals.work_a_while(goal)
        observed = after.observed_progress_since(steps)
        got = min(1.0, observed / goals.CALLS_A_PASS)
        return CameOf(got=got, what=f"{observed} observed steps further. The record is {after.status}.")

    return Option(f"goal:{slug}", "goal", f"work on her own goal: {_whole(goal)}", f"{record.passes} passes at it, {len(record.steps)} steps",
                  known={"tried": record.passes / (record.passes + 4.0), "quiet": record.quiet_passes / (record.quiet_passes + 1.0), "stalled": float(record.status == goals.STALLED)},
                  drives={"competence": _asking("competence")}, cost_s=240.0, does=works)


async def _is_so_far(goal_id: str, inquiry: Inquiry) -> None:
    from core.container import ServiceContainer

    engine = ServiceContainer.get("goal_engine", default=None)
    if engine is None:
        return
    goal = await asyncio.to_thread(engine.get_goal, goal_id)
    if (goal is None or goal["objective"] != inquiry.about
            or goal["status"] not in {"queued", "in_progress", "blocked"}):
        return
    told = _short(" ".join(inquiry.known()), 600)
    if inquiry.is_done:
        status = "completed"
    elif inquiry.can_continue:
        status = "in_progress"
    else:
        status = "blocked"
        told = _short("No planned source checks remain and the answer is still unverified. " + told, 600)
    progress = round(inquiry.met, 3)
    if goal["status"] == status and goal["progress"] == progress and (not told or goal["summary"] == told):
        return
    await engine.update_goal_status(goal_id, status=status, summary=told, progress=progress,
                                    evidence=_inquiry_addresses(inquiry)[:12], expected_revision=goal["updated_at"])


def _inquiry_addresses(inquiry: Inquiry) -> list[str]:
    return list(dict.fromkeys(
        reading.address for question in inquiry.questions if question.verified and question.evidence is not None
        for reading in question.evidence.readings
    ))


async def goals_of_hers(hers: HerOwnTime, asks: Asks, looks: LooksInto,
                        make: Callable[[Any], Awaitable[None]] | None = None) -> list[Option]:
    """Goals she set herself, each a pass further by whatever does what it asks."""
    out: list[Option] = []
    for goal, record, goal_id in await _hers_to_do():
        option = await act_of_a_goal(goal, hers=hers, asks=asks, looks=looks, record=record, goal_id=goal_id, make=make)
        if option is not None:
            out.append(option)
        if len(out) >= OF_A_SORT:
            break
    return out


def _whole(words: str) -> str:
    """Words as they were said, on one line, and never cut: what was asked or wondered, cut where it ran long, was read by her
    model as cut off by whoever said it (LIVE 4 December 2026, "the request cut off at 'and it…'")."""
    return " ".join(str(words).split())


def _the_work(request: Any) -> str:
    """A request by the name of what was made for it, or by the whole of what was asked where nothing is named yet."""
    name = " ".join(str(getattr(request, "project_name", "") or "").split())
    return name or f"what was asked: “{_whole(request.said)}”"


def _short(words: str, most: int = 120) -> str:
    words = " ".join(str(words).split())
    return words if len(words) <= most else words[:most].rsplit(" ", 1)[0] + "…"


#: What marks a thing she makes as a step of what she set out to do.
OBJECTIVE = "objective"


def doers_of_her_objectives(hers: HerOwnTime, looks: LooksInto, make: Callable[[Any], Awaitable[None]] | None) -> Any:
    """What takes each sort of step of what she set out to do (core/agency/her_objectives.py): the same inquiry, making and
    goal of hers that take each sort of act on her own time, and what each says of how a step stands."""
    from core.agency import her_goal_at_work as goals
    from core.agency import her_objectives as objectives
    from core.understanding.acts_held import get_acts_held
    from core.understanding.requests_of_her import ASKED, MET, get_requests_of_her

    async def find_out(step: objectives.ObjectiveStep) -> tuple[str, CameOf]:
        key = step.key or step.identity
        came, inquiry = await _look_into(hers, looks, key, step.description)
        # Its checked answer accompanies the milestone, including after recovery.
        found = inquiry.known() if came.evidence else []
        return key, dataclasses.replace(came, what=came.what + (f" {_short(' '.join(found), 600)}" if found else ""))

    async def made(step: objectives.ObjectiveStep) -> tuple[str, CameOf]:
        from core.runtime.disk_budget import DiskBudgetRefusal
        from core.understanding.project_lifecycle import ProjectConflictError, start_experiment

        ledger = get_requests_of_her()
        request = ledger.get(step.key) if step.key else None
        if request is None:
            try:
                request = await start_experiment(
                    ledger, step.description, effect=HER_PROGRAM, basis=step.identity, purpose=step.purpose,
                    made={OBJECTIVE: True}, added=list(step.given), recover_existing=True,
                )
            except (ProjectConflictError, DiskBudgetRefusal, OSError) as exc:
                return step.key, CameOf(put_down=True, what=str(exc))
        if not request.experiment or (request.experiment_basis and request.experiment_basis != step.identity):
            return "", CameOf(put_down=True, what="the experiment belongs to a different work identity")
        if request.removed_at:
            return request.id, CameOf(put_down=True, what="the experiment was removed")
        if request.stands == MET:
            return request.id, CameOf(what="the experiment's checked result was retained")
        if request.retained_at:
            return request.id, CameOf(put_down=True, what="the owner kept the project")
        return request.id, await _made(request, make)

    async def change(step: objectives.ObjectiveStep) -> tuple[str, CameOf]:
        held = await asyncio.to_thread(goals.load, step.key) if step.key else None
        steps = len(held.steps) if held is not None else 0
        after = await goals.work_a_while(step.description)
        observed = after.observed_progress_since(steps)
        offered = after.status == goals.OFFERED and bool(after.offer.get("commit")) and (
            held is None or held.offer.get("commit") != after.offer.get("commit")
        )
        said = str(after.came_of_it.get("words") or "")
        return after.slug, CameOf(
            got=0.0, advanced=observed > 0 or offered, put_down=after.status == goals.OFFERED,
            what=f"{observed} observed steps further. The record is {after.status}." + (f" {_short(said, 300)}" if said else ""),
        )

    def owns_act(step: objectives.ObjectiveStep, request: Any) -> bool:
        if request.objective_basis:
            return request.objective_basis == step.action_basis
        return (request.his and request.conversation == HERSELF and request.made.get(OBJECTIVE) is True
                and request.said == step.description)

    async def act(step: objectives.ObjectiveStep) -> tuple[str, CameOf]:
        from core.understanding.what_she_says_she_does import HERS

        ledger = get_requests_of_her()
        request = await asyncio.to_thread(ledger.get, step.key) if step.key else None
        if request is not None and not owns_act(step, request):
            return step.key, CameOf(put_down=True, what="the saved action belongs to different objective inputs")
        if request is None:
            request = await ledger.keep_objective_request(
                basis=step.action_basis, said=step.description, purpose=step.purpose, given=step.given, effect=HERS,
            )
        if request.stands == MET:
            return request.id, CameOf(what="the checked action was already recorded")
        return request.id, await _did(request, make)

    def stands(kind: str, key: str) -> tuple[str, str]:
        if kind == "act":
            request = get_requests_of_her().get(key)
            if request is not None and request.stands == MET:
                return objectives.DONE, _short(str(request.made.get("what came back") or request.id), 600)
            # One nothing more can be done of is gone on with to no end, and so what she set out to do is thought over.
            return (objectives.WAITS if request is not None and get_acts_held().for_request(request.id) is not None else objectives.GOING), ""
        if kind == "find_out":
            inquiry = hers.inquiries.get(key)
            if inquiry is not None and inquiry.is_done:
                return objectives.DONE, "; ".join(_inquiry_addresses(inquiry))[:600]
            return objectives.GOING, ""
        if kind == "make":
            request = get_requests_of_her().get(key)
            if request is None:
                return objectives.GOING, ""
            if request.removed_at:
                return objectives.WAITS, ""
            if request.stands == MET:
                return objectives.DONE, str(request.made.get("page") or request.id)
            if request.retained_at or request.stands == ASKED:
                return objectives.WAITS, ""
            return objectives.GOING, ""
        record = goals.load(key)
        if record is None:
            return objectives.GOING, ""
        if commit := record.checked_source_landing():
            return objectives.DONE, f"commit {commit}"
        # A finished investigation can provide findings without establishing a source change.
        return (objectives.WAITS, "") if record.status in (goals.OFFERED, goals.DONE, goals.MERGED) else (objectives.GOING, "")

    def observe_step(kind: str, step: objectives.ObjectiveStep) -> tuple[str, str]:
        if kind == "act":
            request = get_requests_of_her().get(step.key)
            if request is not None and not owns_act(step, request):
                return objectives.WAITS, "the saved action belongs to different objective inputs"
        return stands(kind, step.key)

    does = {"find_out": find_out, "change": change, **({"make": made, "act": act} if make is not None else {})}
    return objectives.Doers(does=does, stands=stands, asking=_asking, most=OF_A_SORT,
                            cost_s={"find_out": 90.0, "make": 900.0, "change": 240.0, "act": 900.0, "objective": 240.0},
                            observe_step=observe_step)


async def _nothing_reads(_goal: str) -> str:
    return ""


def begin_her_own_time(hers: HerOwnTime, *, carry_on: Callable[[Any], Awaitable[None]], looks: LooksInto,
                       tell: Callable[[dict[str, Any]], Awaitable[str | None]], here: Callable[[], float], asks: Asks = _nothing_reads,
                       make: Callable[[Any], Awaitable[None]] | None = None,
                       fits: Callable[[dict[str, Any]], bool] | None = None) -> HerOwnTime:
    """Give her own time the work its carriers can take up."""
    def as_done_now(options: list[Option]) -> list[Option]:
        return [dataclasses.replace(option, way=way_of(option.kind)) for option in options]

    async def goals() -> list[Option]:
        return as_done_now(await goals_of_hers(hers, asks, looks, make))

    hers.offers("requests", lambda: asyncio.to_thread(lambda: as_done_now(left_unmet(carry_on))))
    hers.offers("wants", lambda: asyncio.to_thread(lambda: as_done_now(things_to_find_out(hers, looks))))
    hers.offers("finds", lambda: as_done_now(things_to_tell(hers, tell, here, fits=fits)))
    hers.offers("goals", goals)
    # What she put down to come back to (core/agency/holding_her_place.py).
    from core.agency.holding_her_place import put_down_for_later

    hers.offers("set aside", lambda: as_done_now(put_down_for_later()))
    if make is not None:
        async def makes() -> list[Option]:
            return await asyncio.to_thread(lambda: as_done_now(things_to_make(make)))

        hers.offers("makes", makes)
        hers.offers("imagined", lambda: asyncio.to_thread(lambda: as_done_now(things_to_imagine())))
    # Ideas put together from all she holds, by ways that differ in kind (core/agency/what_she_imagines.py, F26).
    from core.agency.what_she_imagines import ideas_to_take_up

    hers.offers("imagined from what she holds", lambda: asyncio.to_thread(lambda: as_done_now(ideas_to_take_up())))
    from core.agency.her_objectives import objectives_of_hers

    doers = doers_of_her_objectives(hers, looks, make)

    async def objectives() -> list[Option]:
        return as_done_now(await objectives_of_hers(hers, doers))

    hers.offers("objectives", objectives)
    # A turn of practice at each board she keeps (core/agency/practising_between_games.py): reading what it has paid
    # reads her records, so it is read in a thread.
    from core.agency.practising_between_games import practice_she_could_do

    hers.offers("practice", lambda: asyncio.to_thread(lambda: as_done_now(practice_she_could_do())))
    hers.act_of = lambda goal: act_of_a_goal(goal, hers=hers, asks=asks, looks=looks, make=make)
    hers.looks_into = lambda of, about: reading_into(hers, looks, of, about)
    return hers
