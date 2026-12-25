"""What people have asked her to bring about, and how each stands, from the work itself.

A request is opened when a turn is read as asking for something to be brought about, and it is closed by a check of the
world and by nothing else: not by her saying so, not by a step returning, not by time. Between, it holds what was tried,
what each try came to, and every part that is still missing, so that "where is it?" and "try again" have an answer that
is about the work.

LIVE 23 November 2026: asked to build a game, a lane made an empty folder and said it was done; "where's the game?" and
"why didn't you build it?" were answered from nothing, because nothing was kept of what had been asked.

Kept on disk as it changes. Work that was under way when she stopped is read back as cut short.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.runtime.chat_delivery_journal import DeliveryIdentity, DeliveryRecord, DeliveryState
from core.runtime.matched_progress import CheckRun, MatchedProgress
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_async_lock, checked_lock

if TYPE_CHECKING:
    from core.understanding.acts_held import HeldAct

logger = logging.getLogger("Aura.Understanding")

__all__ = ["HERSELF", "LEFT_OFF", "PUT_DOWN", "ASKED", "Ask", "Part", "Request", "RequestsOfHer", "Try", "get_requests_of_her", "line_of"]

#: Who her own requests are from, in place of a conversation.
HERSELF = "herself"
#: How a request stands. ``met`` and ``partly`` and ``unmet`` are what a check found; ``cut_short`` is work that stopped
#: before a check; ``set_aside`` is the person's own word.
OPEN, WORKING, MET, PARTLY, UNMET, CUT_SHORT, SET_ASIDE = (
    "open", "working", "met", "partly", "unmet", "cut_short", "set_aside")
#: Ways of standing that leave something to do.
#: Asked about first, and waiting for an answer.
ASKED = "asked"
OFFERED = "offered"
UNFINISHED = frozenset({OPEN, WORKING, PARTLY, UNMET, CUT_SHORT, ASKED})
#: How many requests are kept, and how many gifts of files a conversation.
KEPT, KEPT_GIVEN = 400, 20


@dataclass
class Part:
    """One thing the request asked for, and what shows whether it is so."""

    what: str
    #: ``met``, ``unmet`` or ``unknown``.
    stands: str = "unknown"
    shown_by: str = ""


@dataclass
class Step:
    """One step of what she said she would do (core/understanding/steps_of_a_promise.py)."""

    #: What is done in it; "" where it is all of what she said.
    do: str
    #: Its prerequisite steps, by their places, where the first is 0.
    goes_on_from: list[int] = field(default_factory=list)
    stands: str = "open"
    #: What she turned to for it last, what that said, and what she has turned to for it that did not do it.
    way: str = ""
    says: str = ""
    tried: list[str] = field(default_factory=list)
    #: Whether the act last begun for it could reach outside the Mac or use the screen, kept before it is begun.
    reaches: bool = False
    #: Typed calls supplied by a trusted caller when it creates this step.
    skill_arguments: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Exact owner confirmation card for this step, when the runtime has issued one.
    held_act_id: str = ""
    #: A verified local image address from this step, never extracted from its summary.
    generated_image: str = ""


@dataclass
class Try:
    at: float
    how: str
    came_to: str = ""
    missing: list[str] = field(default_factory=list)


@dataclass
class Ask:
    """Something she asked whoever made a request, held until they answer it."""

    words: str
    #: What it is about: ``wanted`` (whether it was asked for at all), ``offered`` (whether they want what she offered), or
    #: ``which`` (something that changes what is made).
    about: str = "which"
    #: What she goes on with until they say; empty where she waits for them.
    goes_with: str = ""
    at: float = 0.0
    answer: str = ""


@dataclass(frozen=True)
class WorkChatAnchor:
    """The owner exchange that acknowledged this work."""

    session_id: str
    principal_digest: str
    exchange_id: str

    def belongs_to(self, principal: str) -> bool:
        return self.principal_digest == hashlib.sha256(" ".join(principal.split()).encode()).hexdigest()


@dataclass(frozen=True)
class WorkAdmission:
    """A saved Work launch tied to one generation of its initiating chat."""

    identity: DeliveryIdentity
    turn_id: str
    generation: int
    basis: str

    def marker(self, request_id: str) -> dict[str, str]:
        return {"request_id": request_id, "basis": self.basis}

    def accepts_payload(self, payload: Mapping[str, Any], request_id: str) -> bool:
        return (
            payload.get("status") == "work_admitted"
            and payload.get("delivery_state") == DeliveryState.COMPLETED.value
            and payload.get("turn_id") == self.turn_id
            and payload.get("idempotency_key") == self.identity.idempotency_key
            and payload.get("delivery_generation") == self.generation
            and bool(str(payload.get("response") or "").strip())
            and payload.get("work_admission") == self.marker(request_id)
        )

    def is_sealed(self, delivery: DeliveryRecord | None, request_id: str) -> bool:
        if (delivery is None or delivery.identity != self.identity or delivery.turn_id != self.turn_id
                or delivery.generation != self.generation or delivery.state is not DeliveryState.COMPLETED):
            return False
        return self.accepts_payload(delivery.response or {}, request_id)

    def chat_anchor(self, payload: Mapping[str, Any]) -> WorkChatAnchor | None:
        """Read the exact exchange attached to an already checked acknowledgement."""
        exchange_id = payload.get("history_exchange_id")
        if not isinstance(exchange_id, str) or not exchange_id or len(exchange_id) > 64:
            return None
        return WorkChatAnchor(self.identity.session_id, self.identity.principal_digest, exchange_id)


@dataclass
class Request:
    id: str
    conversation: str
    said: str
    effect: str
    stands: str = OPEN
    materials: list[str] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    tries: list[Try] = field(default_factory=list)
    #: What was made or found: paths, links, names.
    made: dict[str, Any] = field(default_factory=dict)
    #: What was said about it since, in order: answers to a question of hers, corrections, more to go on.
    added: list[str] = field(default_factory=list)
    #: Where it goes on from what was said before it, what of that is theirs: what they asked for, and the addresses they
    #: named (core/understanding/what_is_meant.py).
    theirs: list[str] = field(default_factory=list)
    #: How many turns an offer of hers has waited through.
    waited: int = 0
    #: What she has asked them of it.
    asks: list[Ask] = field(default_factory=list)
    #: The steps it is taken in, where it is something she said she would do.
    steps: list[Step] = field(default_factory=list)
    #: The sealed reply accompanying admission, retained as conversation history.
    told: str = ""
    chat_admission: WorkAdmission | None = None
    chat_anchor: WorkChatAnchor | None = None
    held_act_continuation: str = ""
    #: Whether it is for the owner, or for her own ends, and not for somebody else who asked.
    his: bool = False
    purpose: str = ""
    project_name: str = ""
    project_about: str = ""
    experiment_basis: str = ""
    experiment: bool = False
    objective_basis: str = ""
    retained_at: float = 0.0
    removed_at: float = 0.0
    removed_with: str = ""
    removal_paths: dict[str, list[int]] = field(default_factory=dict)
    installed_copy_left: bool = False
    #: None leaves older work records to the saved Work state.
    user_held: bool | None = None
    #: Basis of a settled attempt that its carrier says cannot gain by repetition.
    exhausted_basis: str = ""
    #: A deferred admission may name a retry time or a resource requirement.
    deferred_until: float | None = None
    deferred_capacity: dict[str, Any] | None = None
    sandbox_progress_frontier: dict[str, CheckRun] = field(default_factory=dict)
    now: str = ""
    opened_at: float = 0.0
    changed_at: float = 0.0

    @property
    def whole(self) -> str:
        """Everything the person said of it."""
        return "\n".join([self.said, *self.added])

    def retry_basis(self) -> str:
        """Identify the current request inputs independently of its latest outcome."""
        basis = (self.effect, self.said, self.added, self.materials, self.theirs)
        return hashlib.sha256(json.dumps(basis, ensure_ascii=False).encode()).hexdigest()

    def can_resume_admission(self, *, explicit: bool = False, observe: bool = False) -> bool:
        if self.deferred_until is None:
            return True
        if self.deferred_until > 0:
            return time.time() >= self.deferred_until
        if explicit:
            return True
        if not isinstance(self.deferred_capacity, dict):
            return False
        from core.runtime.service_access import optional_service

        controller = optional_service("resource_admission")
        return controller is not None and controller.retry_ready(self.deferred_capacity, observe=observe)

    @property
    def waiting_for_admission(self) -> bool:
        return self.deferred_until is not None and self.stands in {PARTLY, UNMET}

    def admission_basis(self) -> str:
        """Identify what a saved work acknowledgement actually admitted."""
        steps = [(step.do, step.goes_on_from, step.skill_arguments) for step in self.steps]
        basis = (self.conversation, self.retry_basis(), steps)
        return hashlib.sha256(json.dumps(basis, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    @property
    def what(self) -> str:
        """What it is to do, in words: its steps where they say so, and otherwise what was said."""
        return " and ".join(step.do for step in self.steps if step.do) or self.said

    def waits_on(self) -> Ask | None:
        """What she asked of it that has not been answered, the latest first."""
        return next((ask for ask in reversed(self.asks) if not ask.answer), None)

    @property
    def legacy_model_offer(self) -> bool:
        return any(ask.about == OFFERED for ask in self.asks)

    def ask(self, words: str, *, about: str = "which", goes_with: str = "") -> Ask:
        """Something to ask them, held until it is answered."""
        ask = Ask(" ".join(str(words).split()), about, " ".join(str(goes_with).split()), time.time())
        self.asks.append(ask)
        return ask

    def missing(self) -> list[Part]:
        return [part for part in self.parts if part.stands != "met"]

    def account(self) -> list[str]:
        """How it stands, as facts, for her to speak of."""
        lines = [f"{'Of her own, from' if self.conversation == HERSELF else 'Asked'} {_when(self.opened_at)}: {_short(self.said)}"]
        stands = {OPEN: "not started", WORKING: "being worked on now", MET: "done, and checked",
                  PARTLY: "partly done", UNMET: "tried, and not done", CUT_SHORT: "cut short before it was finished",
                  SET_ASIDE: "set aside", ASKED: "not begun: waiting for their answer"}[self.stands]
        lines.append(f"It stands: {stands}" + (f" ({self.now})" if self.now and self.stands == WORKING else "") + ".")
        lines += [f"Made: {name}: {value}" for name, value in self.made.items() if value]
        for part in self.parts:
            mark = {"met": "done", "unmet": "not done", "unknown": "not checked"}[part.stands]
            lines.append(f"- {part.what}: {mark}" + (f" ({part.shown_by})" if part.shown_by else ""))
        lines += [f"Asked them: {ask.words}" + (f" They said: {_short(ask.answer)}" if ask.answer else " (not answered yet"
                  + (f"; going on with {ask.goes_with}" if ask.goes_with else "") + ")") for ask in self.asks[-3:]]
        for attempt in self.tries[-3:]:
            lines.append(f"Tried {_when(attempt.at)}: {attempt.how}. " + (f"Came to: {attempt.came_to}" if attempt.came_to else ""))
        return lines


#: How a try ended that was going when she was closed, and how one did that she put down herself, to go on with.
LEFT_OFF, PUT_DOWN = "it was under way when she stopped running", "she put it down for now"


def _short(text: str, room: int = 240) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= room else f"{text[:room].rsplit(' ', 1)[0]} …"


#: How her window names a conversation: who it is with, when she was started, and when the talk was. Who it is with is what
#: stays the same.
_OF_ONE_START = re.compile(r"^(?P<who>.+):[0-9a-f]{8}:[0-9a-f]{8}$")


def line_of(conversation: str) -> str:
    """Who a conversation is with, as it is the same from one start of hers to the next. LIVE 24 November 2026 a person who
    asked after a restart how it was going was asking in a conversation that had been asked for nothing."""
    found = _OF_ONE_START.match(str(conversation))
    return found.group("who") if found else str(conversation)


def _when(at: float) -> str:
    return time.strftime("%H:%M on %d %B", time.localtime(at or time.time()))


class RequestsOfHer:
    """The requests, in the order they were made."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = checked_lock("understanding.requests_of_her")
        self._held: dict[str, Request] = {}
        self._reserved_ids: set[str] = set()
        #: For each conversation, what was given in it, in order: the words it came with and the files.
        self._gave: dict[str, list[dict[str, Any]]] = {}
        self._loaded = False
        self._writing = checked_async_lock("understanding.requests_of_her.writing")

    def _where(self) -> Path:
        if self._path is None:
            from core.runtime.state_ownership import state_root

            self._path = state_root() / "data" / "understanding" / "requests.json"
        return self._path

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self._where()
        if not path.is_file():
            return
        try:
            kept = json.loads(path.read_text(encoding="utf-8"))
            for c, g in dict(kept.get("gave") or {}).items():
                self._gave.setdefault(line_of(c), []).extend(g)
            for row in kept.get("requests") or []:
                row = dict(row)
                row["parts"] = [Part(**part) for part in row.get("parts") or ()]
                row["tries"] = [Try(**attempt) for attempt in row.get("tries") or ()]
                row["asks"] = [Ask(**ask) for ask in row.get("asks") or ()]
                row["steps"] = [Step(**step) for step in row.get("steps") or ()]
                if (admission := row.get("chat_admission")) is not None:
                    try:
                        row["chat_admission"] = WorkAdmission(
                            DeliveryIdentity(**admission["identity"]),
                            admission["turn_id"], admission["generation"], admission["basis"],
                        )
                    except (TypeError, KeyError, ValueError) as exc:
                        record_degradation("requests_of_her", exc, action="discarded an invalid work admission")
                        row["chat_admission"] = None
                if (anchor := row.get("chat_anchor")) is not None:
                    try:
                        row["chat_anchor"] = WorkChatAnchor(**anchor)
                    except (TypeError, ValueError) as exc:
                        record_degradation("requests_of_her", exc, action="discarded an invalid Work exchange anchor")
                        row["chat_anchor"] = None
                frontier = {}
                stored_frontier = row.get("sandbox_progress_frontier")
                for run in stored_frontier.values() if isinstance(stored_frontier, dict) else ():
                    try:
                        checked = CheckRun(run["environment"], run["candidate"],
                                           tuple(tuple(outcome) for outcome in run["outcomes"]))
                    except (TypeError, KeyError, ValueError) as exc:
                        record_degradation("requests_of_her", exc, action="skipped an invalid sandbox check record")
                    else:
                        frontier[checked.environment] = checked
                row["sandbox_progress_frontier"] = frontier
                request = Request(**{name: value for name, value in row.items() if name in Request.__dataclass_fields__})
                request.conversation = line_of(request.conversation)
                if request.stands == WORKING:
                    request.stands = CUT_SHORT
                    request.tries.append(Try(at=time.time(), how=LEFT_OFF, came_to="cut short"))
                self._held[request.id] = request
        except (OSError, ValueError, TypeError, KeyError) as exc:
            record_degradation("requests_of_her", exc, severity="warning",
                               action="what was asked before this start is not held")

    def _snapshot(self, extra: Request | None = None, *, replacing: tuple[Request, ...] = ()) -> dict[str, Any]:
        self._load()
        replacements = {revision.id: revision for revision in replacing}
        requests = [asdict(replacements.get(request.id, request)) for request in self._held.values()]
        if extra is not None:
            requests.append(asdict(extra))
        return {
            "requests": requests,
            "gave": {c: given[-KEPT_GIVEN:] for c, given in list(self._gave.items())[-KEPT:]},
        }

    async def _write_snapshot(self, kept: dict[str, Any]) -> None:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        payload = await asyncio.to_thread(json.dumps, kept, ensure_ascii=False)
        with local_internal_governed_scope("understanding.requests", domain="file_write"):
            await get_file_write_gateway().write_text_async(
                self._where(), payload, source="understanding.requests",
            )

    def _snapshot_current(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot()

    async def keep(self) -> None:
        """Write a consistent Work snapshot without copying the ledger on the event loop."""
        async with self._writing:
            kept = await asyncio.to_thread(self._snapshot_current)
            await self._commit_snapshot(kept)

    async def _commit_snapshot(
        self, kept: dict[str, Any], *, publish: Callable[[], None] | None = None,
    ) -> None:
        """Keep the writer until the committed snapshot is also visible in memory."""
        from core.runtime.task_ownership import drain_owned_awaitable

        completion = await drain_owned_awaitable(
            self._write_snapshot(kept), name="WorkRequestLedgerWrite",
            owner="understanding.requests_of_her", allow_during_shutdown=True,
        )
        completion.task.result()
        if publish is not None:
            with self._lock:
                publish()
        if completion.cancellation is not None:
            raise completion.cancellation

    async def keep_work_hold(self, request: Request, *, held: bool, stopped: bool = False) -> None:
        """Persist the user's instruction independently of the running attempt."""
        async with self._writing:
            with self._lock:
                self._load()
                if self._held.get(request.id) is not request or request.removed_at:
                    raise ValueError("work control requires the current request")
                revision = replace(request, user_held=held, stands=SET_ASIDE if stopped else request.stands,
                                   held_act_continuation="" if stopped else request.held_act_continuation)
                kept = self._snapshot(replacing=(revision,))

            def publish() -> None:
                request.user_held = held
                if stopped:
                    request.stands = SET_ASIDE
                    request.held_act_continuation = ""

            await self._commit_snapshot(kept, publish=publish)

    async def keep_project_retention(self, request: Request, *, retained_at: float | None = None,
                                     removal_completed: bool = False) -> None:
        """Publish a retention change only after the ledger snapshot commits."""
        async with self._writing:
            with self._lock:
                self._load()
                if self._held.get(request.id) is not request:
                    raise ValueError("project retention requires the current ledger record")
                revision = replace(
                    request,
                    retained_at=request.retained_at if retained_at is None else retained_at,
                    removal_paths={} if removal_completed else request.removal_paths,
                )
                kept = self._snapshot(replacing=(revision,))

            def publish() -> None:
                request.retained_at = revision.retained_at
                request.removal_paths = revision.removal_paths

            await self._commit_snapshot(kept, publish=publish)

    async def keep_project_removal(
        self, request: Request, aliases: tuple[Request, ...], paths: dict[str, list[int]], *,
        installed_copy_left: bool,
    ) -> None:
        """Commit one removal plan for the project and the work that revised it."""
        async with self._writing:
            with self._lock:
                self._load()
                originals = (request, *aliases)
                if any(self._held.get(item.id) is not item or item.removed_at for item in originals):
                    raise ValueError("project removal requires the current ledger records")
                at = time.time()
                revisions = (
                    replace(request, removed_at=at, removal_paths=paths, installed_copy_left=installed_copy_left),
                    *(replace(item, removed_at=at, removed_with=request.id) for item in aliases),
                )
                kept = self._snapshot(replacing=revisions)

            def publish() -> None:
                for item, revision in zip(originals, revisions, strict=True):
                    item.removed_at = revision.removed_at
                    item.removed_with = revision.removed_with
                    item.removal_paths = revision.removal_paths
                    item.installed_copy_left = revision.installed_copy_left

            await self._commit_snapshot(kept, publish=publish)

    async def keep_sandbox_result(
        self, request: Request, progress: MatchedProgress, *, stands: str,
    ) -> MatchedProgress | None:
        """Publish a result and advance its verified progress frontier together."""
        async with self._writing:
            with self._lock:
                self._load()
                if self._held.get(request.id) is not request:
                    raise ValueError("sandbox progress requires the current ledger record")
                frontier = dict(request.sandbox_progress_frontier)
                made = dict(request.made)
                admitted = None
                if (request.conversation == HERSELF and request.experiment and not request.retained_at
                        and not request.removed_at and progress.gained and not progress.lost):
                    previous = frontier.get(progress.after.environment)
                    if previous is None:
                        # The old ledger retained the receipt alone. A replay
                        # supplies the run needed to recover its frontier.
                        frontier[progress.after.environment] = progress.after
                        if made.get("sandbox_progress_receipt") != progress.receipt:
                            admitted = progress
                    elif previous.candidate != progress.after.candidate:
                        try:
                            comparison = MatchedProgress(previous, progress.after)
                        except ValueError as exc:
                            record_degradation("requests_of_her", exc, action="kept the result without comparing different checks")
                        else:
                            if comparison.gained and not comparison.lost:
                                frontier[progress.after.environment] = progress.after
                                admitted = comparison
                    if admitted is not None:
                        made["sandbox_progress_receipt"] = admitted.receipt
                revision = replace(request, stands=stands, now="", changed_at=time.time(),
                                   sandbox_progress_frontier=frontier, made=made)
                kept = self._snapshot(replacing=(revision,))

            def publish() -> None:
                request.stands, request.now, request.changed_at = revision.stands, revision.now, revision.changed_at
                request.sandbox_progress_frontier = revision.sandbox_progress_frontier
                if admitted is not None:
                    request.made["sandbox_progress_receipt"] = admitted.receipt

            await self._commit_snapshot(kept, publish=publish)
            return admitted

    def _unused_id(self) -> str:
        while (request_id := secrets.token_hex(4)) in self._held or request_id in self._reserved_ids:
            pass
        return request_id

    async def keep_experiment(
        self, said: str, *, effect: str, basis: str, purpose: str,
        made: dict[str, Any] | None = None, added: list[str] | None = None,
    ) -> Request:
        """Publish the new request only after its complete ownership record is written."""
        async with self._writing:
            with self._lock:
                self._load()
                now = time.time()
                request = Request(
                    id=self._unused_id(), conversation=HERSELF, said=said, effect=effect,
                    experiment=True, experiment_basis=basis, purpose=purpose, opened_at=now,
                    changed_at=now, made=dict(made or {}), added=list(added or []),
                )
                kept = self._snapshot(request)
                self._reserved_ids.add(request.id)

            def publish() -> None:
                self._held[request.id] = request

            try:
                await self._commit_snapshot(kept, publish=publish)
            finally:
                with self._lock:
                    self._reserved_ids.discard(request.id)
            return request

    async def keep_objective_request(
        self, *, basis: str, said: str, purpose: str, given: tuple[str, ...], effect: str,
    ) -> Request:
        """Open a planned action durably under the milestone that owns it."""
        request_id = f"objective-{basis}"
        async with self._writing:
            with self._lock:
                self._load()
                previous = self._held.get(request_id)
                if previous is not None:
                    if (previous.objective_basis != basis or previous.conversation != HERSELF
                            or previous.effect != effect or previous.said != said or previous.purpose != purpose):
                        raise ValueError("the request ID belongs to different objective inputs")
                    return previous
                now = time.time()
                request = Request(
                    id=request_id, conversation=HERSELF, said=said, effect=effect, his=True,
                    objective_basis=basis, purpose=purpose, added=list(given),
                    opened_at=now, changed_at=now, made={"objective": True},
                )
                kept = self._snapshot(request)
                self._reserved_ids.add(request_id)

            def publish() -> None:
                self._held[request_id] = request

            try:
                await self._commit_snapshot(kept, publish=publish)
            finally:
                with self._lock:
                    self._reserved_ids.discard(request_id)
            return request

    def gave(self, conversation: str, said: str, files: list[str]) -> None:
        """What a person gave with a turn, held for the turns after it."""
        if not files:
            return
        with self._lock:
            self._load()
            self._gave.setdefault(line_of(conversation), []).append(
                {"said": str(said), "files": list(files), "at": time.time()})

    def given(self, conversation: str, *, with_words: list[str] | None = None) -> list[str]:
        """The files last given in a conversation; with ``with_words``, only those given with one of those turns."""
        with self._lock:
            self._load()
            held = list(self._gave.get(line_of(conversation)) or [])
        if with_words is not None:
            wanted = {" ".join(str(words).split()) for words in with_words}
            held = [row for row in held if " ".join(str(row.get("said") or "").split()) in wanted]
        return list(held[-1].get("files") or []) if held else []

    def asked(self, said: str, *, effect: str, conversation: str, materials: list[str] | None = None, known_as: str = "") -> Request:
        with self._lock:
            self._load()
            previous = self._held.get(known_as)
            if known_as in self._reserved_ids or (previous is not None and (previous.experiment or previous.objective_basis)):
                raise ValueError(f"request ID {known_as} already belongs to durable work")
            request = Request(id=known_as or self._unused_id(), conversation=line_of(conversation), said=str(said),
                              effect=effect, materials=list(materials or ()), opened_at=time.time(), changed_at=time.time())
            self._held[request.id] = request
            # Project ownership outlives the conversation request window.
            ordinary = [key for key, item in self._held.items()
                        if not (item.experiment or item.objective_basis or item.made.get("page") or item.removed_at)]
            for key in ordinary[:-KEPT]:
                self._held.pop(key)
        return request

    def get(self, request_id: str) -> Request | None:
        with self._lock:
            self._load()
            return self._held.get(str(request_id))

    def of(self, conversation: str) -> list[Request]:
        """The requests of a conversation, the latest last."""
        with self._lock:
            self._load()
            line = line_of(conversation)
            return [r for r in self._held.values() if r.conversation == line and not r.removed_at]

    def all(self) -> list[Request]:
        with self._lock:
            self._load()
            return list(self._held.values())

    def left_off(self) -> list[Request]:
        """What she was in the middle of when she stopped running, the oldest first."""
        return [r for r in self.all() if not r.removed_at and not r.user_held
                and r.stands == CUT_SHORT and r.tries and r.tries[-1].how == LEFT_OFF]

    def unfinished(self, conversation: str) -> Request | None:
        """The latest request of a conversation that leaves something to do."""
        return next((r for r in reversed(self.of(conversation)) if r.stands in UNFINISHED), None)

    def latest(self, conversation: str, *effects: str) -> Request | None:
        return next((r for r in reversed(self.of(conversation)) if not effects or r.effect in effects), None)

    async def keep_held_act_outcome(self, request: Request, act: HeldAct, *, legacy: bool = False) -> bool:
        """Project one durable, exact approval outcome into its Work step."""
        from core.understanding.doing_what_he_said_yes_to import work_after_held_act

        async with self._writing:
            with self._lock:
                self._load()
                if self._held.get(request.id) is not request:
                    return False
                revision = work_after_held_act(request, act, legacy=legacy)
                if revision is None:
                    return False
                kept = self._snapshot(replacing=(revision,))

            def publish() -> None:
                request.steps, request.parts, request.tries = revision.steps, revision.parts, revision.tries
                request.stands, request.now, request.changed_at = revision.stands, revision.now, revision.changed_at
                request.made, request.held_act_continuation = revision.made, revision.held_act_continuation

            await self._commit_snapshot(kept, publish=publish)
        return True

    async def changed(self, request: Request, *, stands: str | None = None, now: str | None = None) -> None:
        async with self._writing:
            with self._lock:
                self._load()
                if self._held.get(request.id) is not request:
                    raise ValueError("a status change requires the current request")
                revision = replace(request, stands=request.stands if stands is None else stands,
                                   now=request.now if now is None else now, changed_at=time.time(),
                                   held_act_continuation="" if stands in {WORKING, SET_ASIDE} else request.held_act_continuation)
                kept = self._snapshot(replacing=(revision,))

            def publish() -> None:
                request.stands, request.now, request.changed_at = revision.stands, revision.now, revision.changed_at
                request.held_act_continuation = revision.held_act_continuation

            await self._commit_snapshot(kept, publish=publish)


_REQUESTS: RequestsOfHer | None = None
_REQUESTS_LOCK = checked_lock("understanding.requests_of_her.singleton")


def get_requests_of_her() -> RequestsOfHer:
    global _REQUESTS
    if _REQUESTS is not None:
        return _REQUESTS
    restored = RequestsOfHer()
    restored._load()
    with _REQUESTS_LOCK:
        if _REQUESTS is None:
            _REQUESTS = restored
        return _REQUESTS
