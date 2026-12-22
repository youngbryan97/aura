"""Acts of hers that wait for Bryan's word: each kept exactly as she would do it, and not done until he says.

Bryan, 30 November 2026: "My yes should only be needed for a very select few things. ... The yes is really for like...
Network jumping. 'Can I connect to [blank] device' or something (again. General)". So what waits is an act that would go
into a device or network she has not been let into (core/skills/where_it_goes.py), one that nothing can tell, and one
beyond what she may do for somebody else who asks. He said yes that day to her changing the system without asking. Until then any act on his screen or outside
the Mac waited where what it came from could have been anybody's words. "For anything else, ask permission", on the
29th, was of networks and devices that are not his, and had been taken to be of everything.

- What is held is what is done. An act is known by its digest, over the skill, all its inputs and where it goes. He is
  shown that act, his yes names its digest, and it is taken once. Changed in any way it is another, and waits for another
  yes. Once he has said yes to a place, she is not asked about it again.
- Nothing anybody says is an answer. A request that waits for one takes the next thing asked for as a yes
  (core/understanding/taking_up.py), and an act here waits for the owner at the Mac
  (core/capabilities/the_owner_confirms.py).
- It is kept across a restart. One that was being done as she was closed is not done again: it may have been done.

Its inputs can hold anybody's words. They are kept with her other records and shown to him, and none is in her log.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_async_lock, checked_lock

logger = logging.getLogger("Aura.Understanding.ActsHeld")

__all__ = ["DENIED", "DOING", "DONE", "FAILED", "ActsHeld", "HeldAct", "UNKNOWN", "WAITS", "digest_of", "get_acts_held"]

#: How an act stands. ``UNKNOWN`` is one that broke off, or was being done when she was closed: it may have been done.
WAITS, DOING, DONE, FAILED, DENIED, UNKNOWN = "waits", "doing", "done", "failed", "denied", "unknown"
#: How many that no longer wait are kept, the latest last.
KEPT = 50


def digest_of(skill: str, params: Mapping[str, Any], into: Sequence[Mapping[str, str]] = ()) -> str:
    """What an act is known by: its skill, every input of it, and each place it goes into. ValueError or TypeError where
    an input cannot be written as it is, since what cannot be shown whole cannot be said yes to."""
    act: dict[str, Any] = {"skill": skill, "params": dict(params)}
    if into:
        act["into"] = [dict(place) for place in into]
    written = json.dumps(act, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(written.encode("utf-8")).hexdigest()


@dataclass
class HeldAct:
    """One act, as she would do it."""

    id: str
    skill: str
    params: dict[str, Any]
    digest: str
    #: What the skill says it is for, and the most this use of it does (core/skills/action_scope.py).
    what_for: str = ""
    scope: str = ""
    #: The request it is for.
    request_id: str = ""
    at: float = field(default_factory=lambda: time.time())
    stands: str = WAITS
    #: Each place it goes into that she has not been let into (core/skills/where_it_goes.py Place).
    into: list[dict[str, str]] = field(default_factory=list)
    settled_at: float = 0.0
    result_text: str = ""

    @property
    def code(self) -> str:
        """A short form of its digest, on its card and in the system's window, so that the two can be seen to be of one act."""
        return self.digest[:6].upper()

    def __str__(self) -> str:
        return f"{self.skill} waits for their word"


class ActsHeld:
    """The acts that wait, and the last of those that no longer do."""

    def __init__(self, path: Path | None = None) -> None:
        self._path, self._loaded = path, False
        self._held: dict[str, HeldAct] = {}
        self._lock = checked_lock("understanding.acts_held")
        self._writing = checked_async_lock("understanding.acts_held.write")

    def _where(self) -> Path:
        if self._path is None:
            from core.runtime.state_ownership import state_root

            self._path = Path(state_root()) / "data" / "understanding" / "acts_held.json"
        return self._path

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self._where()
        if not path.is_file():
            return
        try:
            for row in json.loads(path.read_text(encoding="utf-8")).get("acts") or []:
                act = HeldAct(**{name: value for name, value in row.items() if name in HeldAct.__dataclass_fields__})
                if act.digest != digest_of(act.skill, act.params, act.into):
                    # It is not the act it was held as.
                    logger.warning("a held act is not as it was kept, so it is not held any more (%s)", act.skill)
                    continue
                if act.stands == DOING:
                    act.stands = UNKNOWN
                self._held[act.id] = act
        except (OSError, TypeError, ValueError, AttributeError) as exc:
            record_degradation("acts_held", exc, severity="warning", action="the acts that waited for his word are not held")

    def _keep(self, act: HeldAct) -> dict[str, HeldAct]:
        """Write the prospective state without holding the reader lock."""
        from core.rebuilding.her_build_writes import governed

        with self._lock:
            kept = {**self._held, act.id: act}
        over = [row.id for row in kept.values() if row.stands not in (WAITS, DOING)]
        for expired in over[:-KEPT]:
            del kept[expired]
        written = json.dumps({"acts": [asdict(row) for row in kept.values()]}, ensure_ascii=False)
        governed("ensure_directory", self._where().parent, source="understanding.acts_held")
        governed("write_text", self._where(), written, source="understanding.acts_held")
        return kept

    async def _commit(self, act: HeldAct) -> asyncio.CancelledError | None:
        from core.runtime.task_ownership import drain_owned_awaitable

        finished = await drain_owned_awaitable(
            asyncio.to_thread(self._keep, act), name="HeldActLedgerWrite",
            owner="understanding.acts_held", allow_during_shutdown=True,
        )
        saved = finished.task.result()
        with self._lock:
            self._held = saved
        return finished.cancellation

    def _offer(self, skill: str, params: Mapping[str, Any], what_for: str, scope: str, request_id: str,
               into: Sequence[Mapping[str, str]]) -> tuple[HeldAct, bool]:
        # A copy of its own: what is held cannot be changed by whoever made it.
        own = json.loads(json.dumps(dict(params), allow_nan=False))
        places = [dict(place) for place in into]
        digest = digest_of(skill, own, places)
        with self._lock:
            self._load()
            same = next((act for act in self._held.values() if act.digest == digest and act.request_id == request_id and act.stands == WAITS), None)
            if same is not None:
                return same, False
            act = HeldAct(secrets.token_hex(8), skill, own, digest, what_for, scope, request_id, into=places)
        return act, True

    async def hold(self, skill: str, params: Mapping[str, Any], *, what_for: str = "", scope: str = "",
                   request_id: str = "", into: Sequence[Any] = ()) -> HeldAct | None:
        """Hold an act, exactly as it is. The same one for the same request is held once. None where it cannot be shown
        whole. ``into`` is each Place it goes into that she has not been let into."""
        async with self._writing:
            try:
                places = [asdict(place) for place in into]
                act, new = await asyncio.to_thread(self._offer, skill, params, what_for, scope, request_id, places)
            except (TypeError, ValueError) as why:
                logger.info("an act that cannot be shown whole is not held: %s (%s)", skill, type(why).__name__)
                return None
            if new:
                if cancellation := await self._commit(act):
                    raise cancellation
                logger.info("an act waits for his word: %s (%s)", skill, scope)
            return act

    def for_request(self, request_id: str) -> HeldAct | None:
        """The act a request waits on, or is having done now; None where it waits on none. Not on the event loop."""
        with self._lock:
            self._load()
            return next((act for act in self._held.values() if request_id and act.request_id == request_id
                         and act.stands in (WAITS, DOING)), None)

    def like_it(self, skill: str, params: Mapping[str, Any], into: Sequence[Any] = ()) -> HeldAct | None:
        """The act just like this one, for any request, that waits or that he said no to; None where there is none. Not
        on the event loop."""
        try:
            digest = digest_of(skill, params, [asdict(place) for place in into])
        except (TypeError, ValueError):
            return None
        with self._lock:
            self._load()
            same = [act for act in self._held.values() if act.digest == digest and act.stands in (WAITS, DENIED)]
            return max(same, key=lambda act: (act.stands == WAITS, act.at)) if same else None

    def waiting(self) -> list[HeldAct]:
        """Those that wait, the oldest first. Not on the event loop."""
        with self._lock:
            self._load()
            return [act for act in self._held.values() if act.stands == WAITS]

    def get(self, act_id: str) -> HeldAct | None:
        """One of them. Not on the event loop."""
        with self._lock:
            self._load()
            return self._held.get(act_id)

    def before(self, act: HeldAct) -> str:
        """How the last act just like this one, for the same request, stands; "" where there was none. One that was being
        done when she was closed may have been done. Not on the event loop."""
        with self._lock:
            self._load()
            same = [one for one in self._held.values() if one.id != act.id and one.digest == act.digest
                    and one.request_id == act.request_id]
            return max(same, key=lambda one: one.at).stands if same else ""

    def _revision(self, act_id: str, digest: str, was: str, now: str, result_text: str) -> HeldAct | None:
        with self._lock:
            self._load()
            act = self._held.get(act_id)
            if act is None or act.stands != was or not secrets.compare_digest(act.digest, str(digest)) or act.digest != digest_of(act.skill, act.params, act.into):
                return None
            return replace(act, stands=now, settled_at=0.0 if now == DOING else time.time(),
                           result_text=result_text)

    async def _moved(self, act_id: str, digest: str, was: str, now: str, *, result_text: str = "") -> HeldAct | None:
        async with self._writing:
            revision = await asyncio.to_thread(self._revision, act_id, digest, was, now, result_text)
            if revision is None:
                return None
            if cancellation := await self._commit(revision):
                if now == DOING:
                    # The reservation was never handed to an executor.
                    await self._commit(replace(revision, stands=was))
                raise cancellation
            return revision

    async def take(self, act_id: str, digest: str) -> HeldAct | None:
        """The act, to be done now and only this once; None where it does not wait, or is not the act ``digest`` names."""
        return await self._moved(act_id, digest, WAITS, DOING)

    async def deny(self, act_id: str, digest: str) -> HeldAct | None:
        """The act, never to be done; None where it does not wait, or is not the act ``digest`` names."""
        return await self._moved(act_id, digest, WAITS, DENIED)

    async def came(self, act: HeldAct, done: bool | None, *, result_text: str = "") -> HeldAct | None:
        """What came of an act that was taken. None where that is not known."""
        return await self._moved(act.id, act.digest, DOING, UNKNOWN if done is None else DONE if done else FAILED,
                                 result_text=result_text if done else "")


_HELD: ActsHeld | None = None
_HELD_LOCK = checked_lock("understanding.acts_held.singleton")


def get_acts_held() -> ActsHeld:
    global _HELD
    with _HELD_LOCK:
        if _HELD is None:
            _HELD = ActsHeld()
        return _HELD
