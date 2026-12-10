"""Her own time: what she could do when nothing is asked of her, done, and what came of it.

Each thing she could do is offered by a part of her that can do it, as an act with a name and an end: a request of somebody's
she left unmet, a thing she wants found out, a goal she set herself, something she found that somebody here would want. What
she does of them is hers to choose (core/agency/what_she_does_next.py), and what came of it is measured where it can be seen:
the parts of a request that are met now and were not, the pages read that had not been, the calls a goal's pass made, whether
somebody answered what she told them.

What is owed is not weighed: something she was in the middle of for somebody when she was closed is gone on with as soon as
she is up (core/understanding/carrying_out.py). And what she was doing is kept, so the next time she is opened she knows.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.affect.what_an_act_was_worth import as_she_is, what_it_was_worth
from core.agency.her_inquiries import KEPT, Inquiry
from core.agency.what_she_does_next import KEPT as CHOICES_KEPT
from core.agency.what_she_does_next import CameOf, Chosen, Option, WhatSheDoesNext, get_what_she_does_next
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_async_lock, checked_lock
from core.understanding.requests_of_her import HERSELF  # noqa: F401 - who her own requests are from, as her own time names it

logger = logging.getLogger("Aura.HerOwnTime")

__all__ = ["HerOwnTime", "Offers", "Thought", "get_her_own_time", "reset_for_test"]

_RECOVERABLE = (ImportError, AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError, TimeoutError, LookupError)

#: A part of her that can do something: what it could do now.
Offers = Callable[[], Iterable[Option] | Awaitable[Iterable[Option]]]

#: The longest one act of hers goes on before what it came to so far is what it came to, in seconds.
AN_ACT_S = 1800.0
#: How long somebody has to answer what she told them before she takes it that they will not, in seconds.
ANSWERED_WITHIN_S = 1800.0
#: How many things she found are held to be told, and how many pages she has read are known for read.
HELD, READ = 24, 4000
#: How many of her thoughts on what she did are kept, and how long she is given to think of one, in seconds.
THOUGHTS, THINKING_S = 24, 300.0
THOUGHT_CHARS = 1600
_SENTENCE_END = re.compile(r"[.!?][\"”’\)\]]*(?=\s|$)")


def _complete_excerpt(text: str, limit: int) -> str:
    """Keep complete sentences when storage has to shorten a reflection."""
    words = " ".join(str(text or "").split())
    if len(words) <= limit:
        return words
    end = max((match.end() for match in _SENTENCE_END.finditer(words) if match.end() <= limit), default=0)
    return words[:end]


def recorded_action_account(thought: dict[str, Any]) -> str:
    """Read a retained decision and its observed outcome for inspection."""
    outcome = thought.get("outcome")
    if not isinstance(outcome, dict) or not isinstance(outcome.get("decision"), dict):
        return ""
    choice = outcome["decision"]
    what, why, came = (outcome.get(key) for key in ("what_you_did", "why_you_did_it", "what_came_of_it"))
    if (not choice.get("id") or not choice.get("at") or not all(isinstance(part, str) and part.strip() for part in (what, why, came))):
        return ""
    return f"I chose to {what.rstrip('.!?')}. {why} I recorded this outcome. {came[:1].upper() + came[1:].rstrip('.!?')}."


class Thought(BaseModel):
    """What she makes of something she did on her own time, put into words. What it was worth to her is read off her
    (core/affect/what_an_act_was_worth.py), and whether she tells anybody is one of the things she chooses among. Until 30
    November 2026 her model wrote both here."""

    thinks: str = Field(default="", description="What you make of it, in your own words; nothing where you have nothing to say of it.")


#: Her model, asked to put into words what she makes of something she did: given what she did and what came of it.
Reflects = Callable[[dict[str, Any]], Awaitable[Thought | None]]


class HerOwnTime:
    """What she could do, what she does of it, and what she keeps between one start and the next."""

    def __init__(self, chooser: WhatSheDoesNext | None = None, path: Path | None = None) -> None:
        self.chooser = chooser or get_what_she_does_next()
        self._path = path
        self._lock = checked_lock("agency.her_own_time")
        self._journal_writer = checked_async_lock("agency.her_own_time.journal_writer")
        self._offers: dict[str, Offers] = {}
        #: What she is doing, what she has found and not told, what she told and waits on, and the pages she has read.
        self.doing: dict[str, Any] = {}
        self.found: list[dict[str, Any]] = []
        self.told: dict[str, Any] | None = None
        self._read: dict[str, float] = {}
        #: Up to when she has read what her agents came back with (core/agency/her_agents.py).
        self.agents_read_until = 0.0
        #: What she is finding out, by what it is for.
        self.inquiries: dict[str, Inquiry] = {}
        self._active_inquiries: set[str] = set()
        self.before: dict[str, Any] = {}
        #: What there was to do when it was last looked for.
        self._there: list[Option] = []
        #: Whether an act may be done: her Will's to say.
        self.may: Callable[[Option], Awaitable[bool]] | None = None
        #: What would do a goal of hers, where something would.
        self.act_of: Callable[[str], Awaitable[Option | None]] | None = None
        #: Something looked into as a want to find something out is, under a key of its own: what it came to, and each page
        #: newly read for it as (address, title, what it says nearest what was asked).
        self.looks_into: Callable[[str, str], Awaitable[tuple[CameOf, list[tuple[str, str, str]]]]] | None = None
        #: What she makes of what she did, asked of her once it is done; and what she has made of what she did.
        self.reflects: Reflects | None = None
        self.thoughts: list[dict[str, Any]] = []
        #: How many times somebody has spoken to her, so that an act can tell whether anybody did while it went on.
        self._spoken_to = 0
        self._loaded = False
        self._going = False

    def offers(self, name: str, what: Offers) -> None:
        """A part of her that can do something says what it could do."""
        self._offers[name] = what

    async def options(self) -> list[Option]:
        """Everything she could do now, each weighed by her whole state as well as what it feeds
        (core/agency/as_she_is_now.py). A part that cannot say is left out, and said to be."""
        from core.agency.as_she_is_now import as_she_is_now

        out: list[Option] = []
        for name, offered in list(self._offers.items()):
            try:
                given = offered()
                out += list(await given if isinstance(given, Awaitable) else given)
            except _RECOVERABLE as exc:
                record_degradation("her_own_time", exc, severity="info", action=f"what she could do by {name} is not among her options this time")
        try:
            state = await asyncio.to_thread(as_she_is_now)
        except _RECOVERABLE as exc:
            record_degradation("her_own_time", exc, severity="info", action="her state is not among what her options are weighed by this time")
            state = {}
        from core.agency.holding_her_place import waits_on_her

        # And by how much she has set aside that waits on her.
        waiting = waits_on_her()
        out = [dataclasses.replace(option, drives={**dict(option.drives), **state},
                                   known={**dict(option.known), "waits on her": waiting}) for option in out]
        self._there = out
        return out

    def there_was(self) -> list[Option]:
        """What there was to do when it was last looked for."""
        return list(self._there)

    def that_feeds(self, drive: str) -> str:
        """Of what there was to do, the act that would feed a drive and is expected to be worth most; "" where there is none."""
        feeding = [option for option in self._there if drive in option.drives]
        best = max(feeding, key=lambda option: self.chooser.expected(option)[0], default=None)
        return best.what if best is not None and self.chooser.expected(best)[0] >= 0.0 else ""

    async def once(self) -> dict[str, Any] | None:
        """Choose something and do it; the choice and what came of it. None where she rests, or is doing something already."""
        with self._lock:
            if self._going:
                return None
            self._going = True
        try:
            if not await self.restore():
                return None
            await asyncio.to_thread(self.nobody_answered_in_time)
            await asyncio.to_thread(self.reads_what_her_agents_found)
            options = await self.options()
            picked = await asyncio.to_thread(self.chooser.choose, options)
            if picked is None:
                await self._feel_resting(list(getattr(self.chooser, "rest_passed_over", None) or []))
                return None
            option, chosen = picked
            assert option.does is not None
            if self.may is not None and not await self.may(option):
                await asyncio.to_thread(
                    self.chooser.learn, chosen, CameOf(put_down=True, what="her Will refused it"), cost_s=option.cost_s,
                )
                logger.info("Her Will refused it: %s", option.what[:160])
                # Refused, nothing came of it: where she expected it to be worth something, that is frustrating.
                if chosen.expected > 0.0:
                    await self._feel(chosen, 0.0)
                return None
            why = ("I was already committed to this work." if option.owed else
                   "It ranked first on a draw from my estimates of what the available actions were worth.")
            decision = {"id": chosen.id, "at": chosen.at, "expected": chosen.expected, "uncertainty": chosen.unsure,
                        "drawn": chosen.drawn, "counted": chosen.counted, "owed": option.owed}
            self.doing = {"id": option.id, "kind": option.kind, "what": option.what, "why": why,
                          "offered_because": option.why, "decision": decision, "since": time.time()}
            await self.keep()
            began = time.monotonic()
            spoken_to, as_it_began = self._spoken_to, await asyncio.to_thread(as_she_is)
            try:
                came = await asyncio.wait_for(option.does(), timeout=AN_ACT_S)
            except TimeoutError:
                came = CameOf(got=0.0, what=f"it was still going after {AN_ACT_S / 60:.0f} minutes")
            except asyncio.CancelledError:
                await asyncio.to_thread(
                    self.chooser.learn, chosen, CameOf(put_down=True, what="she was stopped"), cost_s=option.cost_s,
                )
                raise
            except _RECOVERABLE as exc:
                record_degradation("her_own_time", exc, severity="info", action=f"what she chose to do broke off: {option.what[:80]}")
                came = CameOf(got=0.0, what=f"it broke off: {type(exc).__name__}: {exc}"[:200])
            if not came.seconds:
                came = dataclasses.replace(came, seconds=time.monotonic() - began)
            completed = {**self.doing, "came": came.what, "got": came.got, "advanced": came.advanced, "ended": time.time()}
            checkpoint = asyncio.create_task(self._keep_completed(
                chosen, came, completed, cost_s=option.cost_s, spoken_to=spoken_to, as_it_began=as_it_began,
            ))
            try:
                came, reward = await asyncio.shield(checkpoint)
            except asyncio.CancelledError:
                # The action has already returned. Finish its checkpoint before handing off the action slot.
                await checkpoint
                raise
            # Where she put something down for what she did next, what this came to is what putting it down came to.
            from core.agency.in_the_middle_of_something import what_came_next

            await asyncio.to_thread(what_came_next, reward)
            logger.info("What came of it (%s): %s; %s", "put down" if reward is None else f"{reward:+.2f}", came.what[:200] or "nothing that can be seen", option.what[:120])
            thought = await self._thought_of(chosen, came, completed)
            if thought is not None and thought["thinks"]:
                await self.keep()
            return {"what": option.what, "kind": option.kind, "why": chosen.says(), "came": came.what, "got": came.got,
                    "advanced": came.advanced, "reward": reward,
                    "thinks": thought["thinks"] if thought is not None else ""}
        finally:
            with self._lock:
                self._going = False

    async def _keep_completed(
        self, chosen: Chosen, came: CameOf, completed: dict[str, Any], *,
        cost_s: float, spoken_to: int, as_it_began: dict[str, float] | None,
    ) -> tuple[CameOf, float | None]:
        """Persist the observed result and its learned value before asking for reflection."""
        try:
            if came.worth is None and not (came.put_down or came.declined) and self._spoken_to == spoken_to:
                worth = await asyncio.to_thread(what_it_was_worth, as_it_began, await asyncio.to_thread(as_she_is))
                came = dataclasses.replace(came, worth=worth)
            reward = await asyncio.to_thread(self.chooser.learn, chosen, came, cost_s=cost_s)
            if reward is not None:
                await self._feel(chosen, reward)
        finally:
            # An accounting failure cannot undo a completed action.
            with self._lock:
                self.before = completed
                self.doing = {}
            await self.keep()
        return came, reward

    @staticmethod
    async def _feel(chosen: Chosen, reward: float) -> None:
        """Carry what an act came to against what she expected of it when she chose it into her affect: joy where it went
        better, disappointment where it went worse (core/affect/joy.py)."""
        from core.affect.joy import feel

        try:
            await feel(f"own_time:{chosen.id}:{chosen.at:.3f}", chosen.what, reward, chosen.expected)
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("her_own_time", exc, severity="info", action="what the act came to was not felt")

    @staticmethod
    async def _feel_resting(passed_over: list[tuple[float, float]]) -> None:
        """Carry what resting gives up of what trying something could come to into her affect, as boredom (core/affect/joy.py)."""
        if not passed_over:
            return
        from core.affect.joy import feel_resting

        try:
            await feel_resting(f"own_time:resting:{time.time():.3f}", passed_over)
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("her_own_time", exc, severity="info", action="what resting gave up was not felt")

    async def _thought_of(self, chosen: Chosen, came: CameOf, completed: dict[str, Any]) -> dict[str, Any] | None:
        """Keep a reflection attached to its own observed action and outcome."""
        if self.reflects is None or came.declined or came.put_down:
            return None
        # What came of it is given in words. How far it got is her chooser's reckoning, and is not handed to her model as a number to
        # read: LIVE 4 December 2026 "how_far_it_got": 0.0 beside "16 of 17 things asked of it are so" came back to Bryan as "the
        # metric is a binary gate ... the whole thing reads as 0.0 to whatever's tracking it".
        facts = {"what_you_did": chosen.what, "why_you_did_it": completed["why"], "what_came_of_it": came.what}
        try:
            got = await asyncio.wait_for(self.reflects(facts), timeout=THINKING_S)
        except (TimeoutError, *_RECOVERABLE) as exc:
            logger.info("What she makes of it was not asked: %s", exc)
            return None
        if got is None:
            return None
        thinks = _complete_excerpt(got.thinks, THOUGHT_CHARS)
        outcome = {**facts, "decision": completed["decision"], "checked_complete": came.checked_complete,
                   "evidence": tuple(came.evidence)}
        thought = {"at": time.time(), "of": chosen.what, "kind": chosen.kind, "thinks": thinks, "worth": came.worth,
                   "outcome": outcome, "got": came.got}
        if thinks:
            with self._lock:
                self.thoughts.append(thought)
                del self.thoughts[:-THOUGHTS]
            logger.info("What she makes of it (%s): %s", "its worth not read" if came.worth is None else f"{came.worth:+.2f}", thinks[:200])
        return thought

    # ── what she found, and telling it ───────────────────────────────

    def is_new(self, pages: Iterable[str]) -> list[str]:
        """Those of some pages she has not read before; read from now on."""
        with self._lock:
            new = [page for page in dict.fromkeys(str(p) for p in pages if p) if page not in self._read]
            now = time.time()
            for page in new:
                self._read[page] = now
            for page in sorted(self._read, key=lambda p: self._read[p])[: max(0, len(self._read) - READ)]:
                del self._read[page]
        return new

    def finds(
        self, about: str, what: str, where: str = "", *, outcome: dict[str, Any] | None = None,
    ) -> None:
        """Keep a finding from the work itself available to her sharing choice."""
        with self._lock:
            self.found.append({"about": " ".join(str(about).split())[:600], "what": " ".join(str(what).split())[:600],
                               "where": str(where)[:300], "at": time.time(),
                               **({"outcome": dict(outcome)} if outcome is not None else {})})
            del self.found[:-HELD]

    def reads_what_her_agents_found(self) -> int:
        """What her agents came back with since she last read them (core/agency/her_agents.py), each something she found;
        how many runs. Reads her files: call it off her event loop."""
        from core.agency.her_agents import found_since

        try:
            runs = found_since(self.agents_read_until)
        except (OSError, ValueError, TypeError) as exc:
            record_degradation("her_own_time", exc, severity="info", action="what her agents came back with is read next time")
            return 0
        for run in runs:
            said = run.get("said") if run.get("ok") else f"it failed: {run.get('error')}"
            self.finds(f"what her agent {run['agent']} came back with", f"{run['purpose']}: {said}", run["where"])
            self.agents_read_until = max(self.agents_read_until, float(run.get("at") or 0.0))
        return len(runs)

    def has_told(self, find: dict[str, Any]) -> None:
        """Something she found was told to somebody here: whether they answer is what telling it came to. What she told
        before it, with no answer yet, was not answered.

        Until 9 December 2026 the new telling took the old one's place unlearned, and whether anybody answered was
        learned only when somebody next spoke. Silence cost telling nothing and any reply paid it, so her chooser learned
        that telling works: 302 times from 5 to 9 December she told whoever was here what she had just done."""
        with self._lock:
            self.found = [f for f in self.found if f is not find]
            choices = self.chooser.choices(1)
            before, self.told = self.told, {"at": time.time(), "about": find.get("about"),
                                            "choice": choices[-1].at if choices else 0.0}
        if before is not None:
            self._telling_came_to(before, answered=False)

    def somebody_spoke(self) -> None:
        """Somebody spoke to her: where she had told them something a little before, they answered it."""
        self._spoken_to += 1
        with self._lock:
            told, self.told = self.told, None
        if told is not None:
            self._telling_came_to(told, answered=time.time() - float(told["at"]) <= ANSWERED_WITHIN_S)

    def nobody_answered_in_time(self) -> None:
        """What she told somebody, once the time to answer it has gone by with no answer, was not answered."""
        with self._lock:
            told = self.told
            if told is None or time.time() - float(told["at"]) <= ANSWERED_WITHIN_S:
                return
            self.told = None
        self._telling_came_to(told, answered=False)

    def _telling_came_to(self, told: dict[str, Any], *, answered: bool) -> None:
        # Among every choice kept: until 9 December 2026 only the last 40, three or four hours of hers, so somebody who
        # spoke later than that taught telling nothing. None of the 53 tellings kept on 8 and 9 December was learned from.
        for chosen in self.chooser.choices(CHOICES_KEPT):
            if chosen.at == told["choice"]:
                self.chooser.learn(chosen, CameOf(got=1.0 if answered else 0.0, worth=0.5 if answered else -0.3,
                                                  what="they answered" if answered else "nobody answered"), cost_s=30.0)

    def begin_inquiry(self, key: str) -> bool:
        """Reserve an inquiry across own time and the task engine."""
        with self._lock:
            if key in self._active_inquiries:
                return False
            self._active_inquiries.add(key)
            return True

    def end_inquiry(self, key: str) -> None:
        with self._lock:
            self._active_inquiries.remove(key)

    def inquiry(self, of: str, about: str) -> Inquiry:
        """What she is finding out about something, begun where it is not."""
        with self._lock:
            held = self.inquiries.get(of)
            if held is None or held.about != about:
                held = self.inquiries[of] = Inquiry(about, changed_at=time.time())
            for old in sorted(self.inquiries, key=lambda k: self.inquiries[k].changed_at)[: max(0, len(self.inquiries) - KEPT)]:
                if old != of and old not in self._active_inquiries:
                    del self.inquiries[old]
            return held

    # ── between one start and the next ───────────────────────────────

    def where_she_is(self, now: float | None = None) -> str:
        """What she is in the middle of and was doing last, in a line, for her to read."""
        now = time.time() if now is None else now
        parts = []
        if self.doing:
            parts.append(f"now {self.doing['what']}")
        if self.before and now - float(self.before.get("ended") or 0.0) < 2 * 86400:
            at = time.strftime("%H:%M", time.localtime(self.before["ended"]))
            parts.append(f"last {self.before['what']} (until {at}" + (f", {self.before['came']}" if self.before.get("came") else "") + ")")
            decision = self.before.get("decision")
            recent = next((thought for thought in reversed(self.thoughts)
                           if decision and (thought.get("outcome") or {}).get("decision") == decision), None)
            if recent is not None and (thought := _complete_excerpt(recent["thinks"], 300)):
                parts.append(f"what you made of it: {thought}")
        return "; ".join(" ".join(str(p).split()) for p in parts)[:760]

    def _where(self) -> Path:
        if self._path is None:
            from core.runtime.state_ownership import state_root

            self._path = state_root() / "data" / "agency" / "her_own_time.json"
        return Path(self._path)

    def _load(self) -> bool:
        with self._lock:
            if self._loaded:
                return True
        try:
            try:
                kept = json.loads(self._where().read_text(encoding="utf-8"))
            except FileNotFoundError:
                kept = {}
            if not isinstance(kept, dict):
                raise ValueError("the own-time journal is not an object")
            # Earlier versions copied thoughts to the delivery queue. The
            # reflection remains visible in the retained thought journal.
            found = [entry for entry in (kept.get("found") or [])
                     if isinstance(entry, dict) and not entry.get("thought")]
            read = {str(page): float(at) for page, at in dict(kept.get("read") or {}).items()}
            inquiries = {str(key): Inquiry.of(row) for key, row in dict(kept.get("inquiries") or {}).items()}
            thoughts = list(kept.get("thoughts") or [])
            agents_read_until = float(kept.get("agents_read_until") or 0.0)
            told = kept.get("told") if isinstance(kept.get("told"), dict) else None
            doing = dict(kept.get("doing") or {})
            before = dict(kept.get("before") or {})
            if doing:
                before = {**doing, "came": "left off when she was closed", "got": 0.0, "ended": float(kept.get("at") or 0.0)}
        except (OSError, TypeError, ValueError) as exc:
            record_degradation("her_own_time", exc, severity="warning", action="what she was doing before this start is not held")
            return False
        with self._lock:
            if self._loaded:
                return True
            self.found = [*found, *self.found][-HELD:]
            self._read = {**read, **self._read}
            self.inquiries = {**{key: one for key, one in inquiries.items() if one is not None}, **self.inquiries}
            self.thoughts = [*thoughts, *self.thoughts][-THOUGHTS:]
            self.agents_read_until = max(self.agents_read_until, agents_read_until)
            self.told = self.told or told
            self.before = self.before or before
            self._loaded = True
        return True

    async def restore(self) -> bool:
        """Restore continuity for readers without waiting for an own-time action."""
        return self._loaded or await asyncio.to_thread(self._load)

    async def keep(self) -> None:
        """Write what she is doing and has found."""
        from core.rebuilding.her_build_writes import governed

        if not self._loaded and not await self.restore():
            return
        def write() -> None:
            with self._lock:
                kept = {"at": time.time(), "doing": self.doing.copy(), "before": self.before.copy(),
                        "found": self.found.copy(), "read": self._read.copy(), "thoughts": self.thoughts.copy(),
                        "agents_read_until": self.agents_read_until, "told": dict(self.told) if self.told else None,
                        "inquiries": {of: one.kept() for of, one in self.inquiries.items()}}
            governed("ensure_directory", self._where().parent, source="agency.her_own_time")
            governed("write_text", self._where(), json.dumps(kept, ensure_ascii=False), source="agency.her_own_time")
            self.chooser.keep()

        async def write_in_order() -> None:
            async with self._journal_writer:
                try:
                    await asyncio.to_thread(write)
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    record_degradation("her_own_time", exc, severity="warning", action="what she is doing was not written down")

        pending = asyncio.create_task(write_in_order())
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Cancelling the waiter does not stop a write in its worker.
            # Let it release the single-writer slot after it reaches disk.
            await pending
            raise


_HERS: HerOwnTime | None = None
_HERS_LOCK = checked_lock("agency.her_own_time.singleton")


def get_her_own_time() -> HerOwnTime:
    global _HERS
    with _HERS_LOCK:
        if _HERS is None:
            _HERS = HerOwnTime()
        return _HERS


def reset_for_test() -> None:
    global _HERS
    with _HERS_LOCK:
        _HERS = None
