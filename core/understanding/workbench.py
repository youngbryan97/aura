"""Her work as it goes: what she is doing, what she has written, what holds and what does not, and a word in while it does.

A request that is being carried out has a work here. It keeps what happens in order (a step begun, what she says of it,
code as it is written, what trying it showed, a wait and what it waits on) so that it can be watched as it happens and
read afterwards, and it says when nothing has happened and why. A person can speak to it, stop it, hold it and let it go
on: what they say reaches the work at its next step, and what she is in the middle of writing is put down for it.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from core.runtime.a_word_in import spoken_to
from core.runtime.lockdep import CheckedThreadSemaphore, checked_lock
from core.understanding.requests_of_her import WorkChatAnchor

logger = logging.getLogger("Aura.Understanding.Workbench")

__all__ = ["AT_THE_SCREEN", "PutDown", "Work", "Workbench", "get_workbench", "this_work", "working_on"]

#: How many happenings a work keeps, how many works, and the most of one piece of writing that is kept.
KEPT, WORKS, MOST_WRITTEN = 1200, 40, 60000
#: The kind of work that is done at the screen, with her hands, and goes on beside the conversation.
AT_THE_SCREEN = "at_the_screen"
#: How many works, and how many happenings of each, are kept for when she is next opened.
KEPT_WORKS, KEPT_ROWS = 20, 500
#: How long with nothing written before a work that is writing is said to have stalled.
STALLED_S = 45.0
#: How often work that is held looks whether it is let go on, in seconds.
HELD_LOOKS_S = 0.2


class PutDown(Exception):
    """What was being written was put down, because somebody spoke to the work or stopped it."""


@dataclass(frozen=True, slots=True)
class SavedProgramChecks:
    passed: int
    total: int
    unchecked: int = 0

    @classmethod
    def recorded(cls, passed: object, total: object, unchecked: object = 0) -> SavedProgramChecks | None:
        if (type(passed) is int and type(total) is int and type(unchecked) is int
                and passed >= 0 and unchecked >= 0 and passed + unchecked <= total):
            return cls(passed, total, unchecked)
        return None

    def evidence(self) -> dict[str, int]:
        return {"passing": self.passed, "total": self.total,
                **({"unchecked": self.unchecked} if self.unchecked else {})}


@dataclass(frozen=True, slots=True)
class PendingWorkResult:
    """A finished result waiting to be appended to its owner exchange."""

    anchor: WorkChatAnchor
    words: str
    action_episode: dict[str, Any] | None

    def occurrence_id(self, work_id: str) -> str:
        return sha256(f"{work_id}:{self.anchor.exchange_id}".encode()).hexdigest()[:32]

    @classmethod
    def from_record(cls, record: object) -> PendingWorkResult | None:
        if not isinstance(record, dict) or not isinstance(record.get("anchor"), dict):
            return None
        anchor = record["anchor"]
        session, digest, exchange = (anchor.get(name) for name in ("session_id", "principal_digest", "exchange_id"))
        words, episode = record.get("words"), record.get("action_episode")
        if (not all(isinstance(value, str) and 0 < len(value) <= 64 for value in (session, digest, exchange))
                or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)
                or not isinstance(words, str) or not words.strip() or (episode is not None and not isinstance(episode, dict))):
            return None
        return cls(WorkChatAnchor(session, digest, exchange), words, episode)


@dataclass
class Work:
    id: str
    title: str
    kind: str = ""
    #: ``going``, ``held``, ``done`` or ``stopped``.
    state: str = "going"
    began: float = field(default_factory=lambda: time.time())
    ended: float = 0.0
    #: What is happening now: what, since when, what it waits on, and what is being written.
    now: dict[str, Any] = field(default_factory=dict)
    _n: int = 0
    _happened: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=KEPT))
    _event_lock: Any = field(default_factory=lambda: checked_lock("understanding.workbench.events"), repr=False, compare=False)
    _said: list[str] = field(default_factory=list)
    #: Told of what is asked, to take it to them.
    when_asked: Any = None
    #: Set while it is not held. It is held and let go on in the window's loop, and what acts for it can be on another.
    _go: threading.Event = field(default_factory=threading.Event)
    _stop: bool = False
    #: Whether it was put down to be gone on with, as she does with work of her own, and not stopped by somebody.
    for_later: bool = False
    #: Whether there is no step of its own to wait for when it is told to stop: a game is mostly the other side's turn,
    #: and what she learned of it is put away however it ends.
    ends_where_it_is: bool = False
    result_to_deliver: PendingWorkResult | None = None

    def __post_init__(self) -> None:
        if self.state != "held":
            self._go.set()

    # ── what happens ─────────────────────────────────────────────────

    def happened(self, what: str, **facts: Any) -> dict[str, Any]:
        # Stream readers advance by sequence number. Allocate the number and
        # append in one operation across browser, model and work threads.
        with self._event_lock:
            self._n += 1
            row = {**facts, "n": self._n, "at": time.time(), "what": what}
            self._happened.append(row)
        return row

    def step(self, title: str) -> None:
        """Something is begun."""
        self.now = {"what": title, "since": time.time()}
        self.happened("step", title=title)
        logger.info("%s: %s", self.title, title)

    def says(self, words: str) -> None:
        """What she says of what she is doing, in her words."""
        words = " ".join(str(words or "").split())
        if words:
            self.happened("says", words=words[:2000])

    def wrote(self, name: str, code: str, language: str = "javascript") -> None:
        """A piece of code as it stands."""
        self.happened("code", name=name, language=language, code=str(code)[:MOST_WRITTEN], lines=str(code).count("\n") + 1)

    def tried(self, what: str, results: list[dict[str, Any]]) -> None:
        """What trying it showed."""
        good = sum(r.get("ok") is True and r.get("measured") is not False for r in results)
        unchecked = sum(r.get("measured") is False for r in results)
        self.happened("tried", title=what, good=good, of=len(results), results=results[:80], unchecked=unchecked)
        logger.info("%s: %s: %d of %d hold.", self.title, what, good, len(results))

    def asks(self, words: str, goes_with: str = "", *, about: str = "which") -> None:
        """Something of it to be asked of whoever it is for, and what is gone on with until they say."""
        self.happened("asks", words=" ".join(str(words).split())[:400], goes_with=" ".join(str(goes_with).split())[:300],
                      **({"about": about} if about != "which" else {}))
        if self.when_asked is not None:
            self.when_asked(str(words), str(goes_with), **({"about": about} if about != "which" else {}))

    def trouble(self, why: str) -> None:
        self.happened("trouble", why=str(why)[:1200])
        logger.info("%s: %s", self.title, str(why)[:300])

    def investigated(self, asked: str, tried: str, found: str) -> None:
        """Something found out about what fails: the question, what was tried to answer it, and what that showed."""
        self.happened("investigated", asked=" ".join(str(asked).split())[:400], tried=" ".join(str(tried).split())[:800],
                      found=" ".join(str(found).split())[:1200])
        logger.info("%s: %s %s", self.title, str(asked)[:200], str(found)[:300])

    def made(self, what: str, where: str) -> None:
        self.happened("made", title=what, where=where)

    def kept(self, holds: int, of: int, *, unchecked: int = 0) -> None:
        """What it makes is on disk, as it stands."""
        self.happened("kept", holds=holds, of=of, unchecked=unchecked)

    def saved_checks(self, events: deque[dict[str, Any]] | None = None) -> SavedProgramChecks | None:
        """Read the trial that was saved with the program."""
        for event in reversed(self._happened.copy() if events is None else events):
            if event["what"] == "kept":
                return SavedProgramChecks.recorded(event.get("holds"), event.get("of"), event.get("unchecked", 0))
        return None

    def painted(self, name: str, shows: str) -> None:
        """A picture she made for it."""
        self.happened("painted", name=name, shows=str(shows)[:300])

    def waits(self, on: str) -> None:
        """What she is waiting on; "" for nothing."""
        if on != self.now.get("waits"):
            self.now["waits"] = on
            if on:
                self.now["waits_since"] = time.time()

    def writing(self, text: str, tokens: int) -> None:
        """What she has written so far of what she is writing."""
        now = time.time()
        if self.now.get("writing") is None:
            self.now["writing_since"] = now
        if text != self.now.get("writing"):
            self.now["last_wrote"] = now
        self.now.pop("reading", None)
        self.now.update({"writing": text[-MOST_WRITTEN:], "tokens": int(tokens), "waits": ""})

    def reading(self, read: int, of: int) -> None:
        """How much of what her model was given it has read, before it writes anything."""
        self.now["reading"] = [int(read), int(of)]
        self.now["last_wrote"] = time.time()

    def wrote_it(self) -> None:
        for key in ("writing", "writing_since", "last_wrote", "tokens", "reading"):
            self.now.pop(key, None)

    def finished(self, state: str) -> None:
        self.state, self.ended = state, time.time()
        self.now = {}

    # ── a word in ────────────────────────────────────────────────────

    def say(self, words: str) -> None:
        """Something a person says to the work."""
        self._said.append(str(words))
        self.happened("said", words=str(words)[:4000])

    def heard(self) -> list[str]:
        """What has been said to it since it was last asked, and is now heard."""
        said, self._said = self._said, []
        return said

    def somebody_spoke(self) -> bool:
        return bool(self._said)

    def hold(self) -> None:
        if self.state == "held":
            return
        self._go.clear()
        self.state = "held"
        self.happened("held")

    def go_on(self) -> None:
        self._go.set()
        if self.state == "held":
            self.state = "going"
            self.happened("goes on")

    def stop(self) -> None:
        # Told to stop after she put it down for now, it is stopped.
        self._stop, self.for_later = True, False
        self._go.set()
        self.happened("told to stop")

    def put_down(self) -> None:
        """Stop it for now, as stopping it does, to be gone on with another time."""
        if not self._stop:
            self.for_later, self._stop = True, True
            self._go.set()
            self.happened("put down for now")

    @property
    def stopped(self) -> bool:
        return self._stop

    async def until_let_go(self) -> None:
        """Until it is not held. A hold is a person's and lasts as long as they hold it, and stopping the work lets it go.
        It is looked at, not waited on, so that any loop can: an event of one loop's cannot be waited on from another, and
        until 30 November 2026 work that acted on another would have broken off as it was held."""
        if not self._go.is_set():
            self.waits("you, since you held it")
        while not self._go.is_set():  # noqa: ASYNC110 - it can be set from another loop, which no asyncio event can be
            await asyncio.sleep(HELD_LOOKS_S)

    async def may_go_on(self) -> None:
        """Until it is not held; raises ``PutDown`` where it was stopped."""
        await self.until_let_go()
        if self._stop:
            raise PutDown("it was stopped")

    # ── seen ─────────────────────────────────────────────────────────

    def stalled(self) -> str:
        """Why nothing is happening, where nothing is; "" where something is."""
        if self.state != "going" or not self.now:
            return ""
        now = time.time()
        if self.now.get("waits"):
            return f"waiting for {self.now['waits']}, {now - self.now.get('waits_since', now):.0f} s"
        last = self.now.get("last_wrote")
        if last and now - last > STALLED_S:
            return f"nothing written for {now - last:.0f} s"
        return ""

    def seen(self, after: int = 0) -> dict[str, Any]:
        now = dict(self.now)
        since = now.get("writing_since")
        if since and now.get("tokens"):
            now["a_second"] = round(now["tokens"] / max(0.1, time.time() - since), 1)
        events = self._happened.copy()
        saved = self.saved_checks(events)
        progress = {}
        if self.kind == AT_THE_SCREEN and self.state == "done":
            # The status is still needed when the caller already saw the last event.
            outcome = next((row.get("progress") for row in reversed(events) if row["what"] == "completion"), None)
            progress["progress"] = outcome if outcome in ("met", "partly", "unmet") else "unverified"
        return {"id": self.id, "title": self.title, "kind": self.kind, "state": self.state, "began": self.began,
                "ended": self.ended, "now": now, "stalled": self.stalled(), **progress,
                "saved_checks": saved.evidence() if saved is not None else None,
                "happened": [row for row in events if row["n"] > after]}


def _retained_works(works: list[Work], limit: int) -> list[Work]:
    """Keep ongoing work and spend the remaining slots on recent endings."""
    open_ids = {work.id for work in works if work.state in {"going", "held"}}
    closed = [work for work in works if work.id not in open_ids]
    remaining = max(0, limit - len(open_ids))
    # A result can finish before its conversation acknowledgement commits.
    # Keep pending deliveries ahead of ordinary history within the same cap.
    closed.sort(key=lambda item: (item.result_to_deliver is not None, item.ended), reverse=True)
    kept_ids = open_ids | {work.id for work in closed[:remaining]}
    return [work for work in works if work.id in kept_ids]


def _restore_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Earlier maker layers wrote their part number over the stream cursor.
    # Infer the suffix's first sequence number from its first intact event.
    legacy = {index for index, event in enumerate(events) if event["what"] == "layer" and "part" not in event}
    if not legacy:
        return events
    first = next((event["n"] - index for index, event in enumerate(events) if index not in legacy), 1)
    return [
        {**event, **({"part": event["n"]} if index in legacy else {}), "n": max(1, first) + index}
        for index, event in enumerate(events)
    ]


class Workbench:
    """The works, the newest last; and kept, so that they are there after she has been closed."""

    def __init__(self, path: Path | None = None) -> None:
        self._lock, self._path = checked_lock("understanding.workbench"), path
        self._writer = CheckedThreadSemaphore("understanding.workbench.writer", value=1)
        self._works: OrderedDict[str, Work] = OrderedDict()
        self._kept_at: dict[str, tuple[int, str, float, bool]] = {}

    def keep(self) -> bool:
        """Write the works, where anything has happened in any of them since; whether it was written. Not on the event loop."""
        from core.rebuilding.her_build_writes import governed

        if self._path is None:
            return False
        if not self._writer.acquire():
            raise TimeoutError("The Workbench writer did not release its lane.")
        try:
            rows = []
            for work in _retained_works(self.all(), KEPT_WORKS):
                events = work._happened.copy()
                notice = work.result_to_deliver
                rows.append({
                    "id": work.id, "title": work.title, "kind": work.kind,
                    "state": work.state, "began": work.began, "ended": work.ended,
                    "n": events[-1]["n"] if events else 0, "happened": _for_keeping(list(events)),
                    **({"result_to_deliver": asdict(notice)} if notice is not None else {}),
                })
            stands = {row["id"]: (row["n"], row["state"], row["ended"], "result_to_deliver" in row) for row in rows}
            if stands == self._kept_at:
                return False
            governed("ensure_directory", self._path.parent, source="understanding.workbench")
            governed("write_text", self._path, json.dumps({"works": rows}, ensure_ascii=False), source="understanding.workbench")
            self._kept_at = stands
            return True
        finally:
            self._writer.release()

    def load(self) -> None:
        """The works as they were kept. What was going when she was closed was left off."""
        if self._path is None or not self._path.is_file():
            return
        try:
            rows = json.loads(self._path.read_text(encoding="utf-8")).get("works") or []
            for row in rows:
                work = Work(str(row["id"]), str(row["title"]), str(row.get("kind") or ""), state=str(row["state"]),
                            began=float(row["began"]), ended=float(row.get("ended") or 0.0))
                work._happened.extend(_restore_events(row.get("happened") or []))
                work._n = max(int(row.get("n") or 0), work._happened[-1]["n"] if work._happened else 0)
                if work.kind == AT_THE_SCREEN and work.state == "done":
                    work.result_to_deliver = PendingWorkResult.from_record(row.get("result_to_deliver"))
                if work.state == "going":
                    work.state, work.ended = "stopped", self._path.stat().st_mtime
                    work.happened("left off", why="she was closed")
                self._works.setdefault(work.id, work)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("The works that were kept are not read (%s); it begins again.", exc)

    def begin(self, work_id: str, title: str, kind: str = "") -> Work:
        with self._lock:
            work = self._works.get(work_id)
            if work is None:
                work = Work(work_id, title, kind)
                self._works[work_id] = work
            else:  # taken up again: it goes on in the same place
                work.state, work._stop, work.ended = "going", False, 0.0
                work.for_later = False
                work._go.set()
                work.happened("taken up again")
                self._works.move_to_end(work_id)
            if len(self._works) > WORKS:
                self._works = OrderedDict((item.id, item) for item in _retained_works(list(self._works.values()), WORKS))
            return work

    def take_in(self, work: Work) -> None:
        """Put work already begun among the works: what turned out to take long enough to be watched and spoken to."""
        with self._lock:
            self._works[work.id] = work
            if len(self._works) > WORKS:
                self._works = OrderedDict((item.id, item) for item in _retained_works(list(self._works.values()), WORKS))

    def get(self, work_id: str) -> Work | None:
        with self._lock:
            return self._works.get(str(work_id))

    def all(self) -> list[Work]:
        with self._lock:
            return list(self._works.values())

    def going(self) -> list[Work]:
        return [work for work in self.all() if work.state in {"going", "held"}]


_THIS: contextvars.ContextVar[Work | None] = contextvars.ContextVar("aura_this_work", default=None)


def this_work() -> Work | None:
    """The work the code running here belongs to, where it belongs to one."""
    return _THIS.get()


class working_on:  # noqa: N801 - read as "with working_on(work):"
    """What runs in here is done for the work, and what acts in here can be spoken to (core/runtime/a_word_in.py)."""

    def __init__(self, work: Work) -> None:
        self.work, self._token, self._acts = work, None, spoken_to(work)

    def __enter__(self) -> Work:
        self._token = _THIS.set(self.work)
        self._acts.__enter__()
        return self.work

    def __exit__(self, *exc: Any) -> None:
        self._acts.__exit__(*(exc or (None, None, None)))
        if self._token is not None:
            _THIS.reset(self._token)


def _for_keeping(happened: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What happened, as it is kept: the last of it, and of the code only how each piece stood at the end."""
    last_of = {row["name"]: row["n"] for row in happened if row["what"] == "code"}
    return [row if row["what"] != "code" or last_of.get(row["name"]) == row["n"] else {**row, "code": ""} for row in happened[-KEPT_ROWS:]]


_BENCH: Workbench | None = None
_BENCH_LOCK = checked_lock("understanding.workbench.singleton")


def get_workbench() -> Workbench:
    global _BENCH
    if _BENCH is not None:
        return _BENCH
    from core.runtime.state_ownership import state_root

    restored = Workbench(state_root() / "data" / "understanding" / "workbench.json")
    restored.load()
    with _BENCH_LOCK:
        if _BENCH is None:
            _BENCH = restored
        return _BENCH
