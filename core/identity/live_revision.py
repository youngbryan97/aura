"""Custody of persona guidance and self-authored identity revisions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from core.governance_context import (
    get_active_governance,
    governed_scope_sync,
    local_internal_governed_scope,
)
from core.runtime.atomic_writer import (
    FileDurabilityError,
    confirm_file_durability,
    interprocess_file_lock,
)
from core.runtime.errors import record_degradation
from core.runtime.file_read_gateway import StableFileReadError, open_stable_readonly_binary
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.lockdep import checked_lock
from core.runtime.state_ownership import state_root
from core.runtime.turn_outcome import current_turn
from core.utils.paths import DATA_DIR
from core.verify.invariants import Violation, invariant

from .entity_key import EntityIdentity
from .identity_content_guard import MAX_EVOLVED_CHARS, inspect_identity_text

PACKAGED_SPEC = Path(__file__).with_name("personality_spec.txt")
FALLBACK_SPEC = (
    "You are Aura Luna — a persistent local cognitive runtime. Sharp, direct, "
    "opinionated, and evidence-grounded."
)
_SCHEMA = "aura.live_identity.v1"
_MAX_HISTORY = 24
_MAX_TEXT_BYTES = MAX_EVOLVED_CHARS * 4
# The gateway emits ASCII JSON. One Unicode scalar can take two escapes.
_MAX_LEDGER_BYTES = _MAX_HISTORY * (24 * MAX_EVOLVED_CHARS + 1024) + 1024
_BASELINE = "baseline"
_REFRESH_WAIT_S = 0.35
_WRITE_RETRY_S = 1.0
_PROCESS = uuid4().hex
_SOURCES = {"personality_spec", "self_reflection", "legacy_reflection"}
_READ_ERRORS = (OSError, TypeError, ValueError, RuntimeError, AttributeError, ImportError)


def _text(path: Path, limit: int) -> str:
    with open_stable_readonly_binary(path, max_bytes=limit) as (stream, identity):
        body = stream.read(limit + 1)
        if len(body) != identity.size:
            raise StableFileReadError("identity_file_changed_during_read", path)
    return body.decode("utf-8")


def _stamp(path: Path) -> tuple[int, ...]:
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return ()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _checked_text(body: str) -> str:
    if not isinstance(body, str):
        raise TypeError("identity text must be a string")
    body = body.strip()
    verdict = inspect_identity_text(body)
    if not verdict.accepted or verdict.warnings:
        raise ValueError("identity text refused: " + ", ".join((*verdict.reasons, *verdict.findings)))
    return body


@dataclass(frozen=True, slots=True)
class IdentityRevision:
    previous: str
    previous_spec_sha256: str
    previous_reflection_sha256: str
    sequence: int
    source: str
    authority_receipt: str
    spec: str
    reflection: str
    process: str
    pid: int
    at: float
    signer: str = ""
    signature: str = ""

    def payload(self) -> bytes:
        fields = asdict(self)
        fields.pop("signature")
        fields.pop("signer")
        return json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    @property
    def revision_id(self) -> str:
        return hashlib.sha256(bytes.fromhex(self.signature)).hexdigest()

    def receipt(self) -> dict:
        return {
            "revision_id": self.revision_id,
            "previous_revision": self.previous,
            "previous_spec_sha256": self.previous_spec_sha256,
            "previous_reflection_sha256": self.previous_reflection_sha256,
            "sequence": self.sequence,
            "source": self.source,
            "authority_receipt": self.authority_receipt,
            "committed_at": self.at,
            "committed_in_this_process": self.process == _PROCESS,
            "pid": self.pid,
            "signer": self.signer,
        }


@dataclass(frozen=True, slots=True)
class IdentitySnapshot:
    spec: str = FALLBACK_SPEC
    reflection: str = ""
    revision: IdentityRevision | None = None
    installed_persona: bool = False
    adopted_live: bool = False

    @property
    def revision_id(self) -> str:
        return self.revision.revision_id if self.revision else _BASELINE

    def receipt(self) -> dict:
        receipt = self.revision.receipt() if self.revision else {"revision_id": _BASELINE}
        return {
            **receipt,
            "installed_persona": self.installed_persona,
            "adopted_live": self.adopted_live,
            "spec_sha256": _digest(self.spec),
            "reflection_sha256": _digest(self.reflection),
        }


@dataclass(frozen=True, slots=True)
class IdentityStatus:
    snapshot: IdentitySnapshot = IdentitySnapshot()
    history: tuple[IdentityRevision, ...] = ()
    error: str | None = None

    def receipt(self) -> dict:
        return {
            **self.snapshot.receipt(), "error": self.error,
            "recent": [entry.receipt() for entry in self.history],
        }


class LiveIdentity:
    """One immutable head for readers, with disk transactions on worker threads."""

    def __init__(
        self, directory: Path, *, packaged_spec: Path = PACKAGED_SPEC,
        legacy_path: Path | None = None,
    ) -> None:
        self.directory = directory
        self.packaged_spec = packaged_spec
        self.legacy_path = legacy_path
        self.override = directory / "personality_spec.txt"
        self.journal = directory / "live_revisions.json"
        self.key_path = directory / "entity_key.json"
        self._transaction_path = directory / "live_revisions.lock"
        self.status = IdentityStatus()
        self._last_dispatch_sequence = 0
        self._pending_refresh: asyncio.Task[IdentitySnapshot] | None = None
        self._stamps: tuple | None = None
        self._write_retry_at = 0.0
        self._initialized = False
        self._has_read = False
        self._seen_durable_head: IdentityRevision | None = None
        self._durable_key_stamp: tuple[int, ...] = ()

    @property
    def snapshot(self) -> IdentitySnapshot:
        return self.status.snapshot

    def _spec(self, path: Path) -> str:
        return _checked_text(_text(path, _MAX_TEXT_BYTES))

    def _read(self, key: EntityIdentity) -> tuple[IdentityRevision, ...]:
        document = json.loads(_text(self.journal, _MAX_LEDGER_BYTES))
        if (
            not isinstance(document, dict)
            or document.get("schema") != _SCHEMA
            or document.get("schema_version") != 1
            or not isinstance(records := document.get("payload"), list)
            or not 1 <= len(records) <= _MAX_HISTORY
        ):
            raise ValueError("invalid identity revision journal")
        history: list[IdentityRevision] = []
        for record in records:
            revision = IdentityRevision(**record)
            if (
                type(revision.sequence) is not int or revision.sequence < 1
                or revision.source not in _SOURCES
                or type(revision.pid) is not int or revision.pid < 1
                or type(revision.at) not in (int, float) or not math.isfinite(revision.at)
                or not isinstance(revision.authority_receipt, str)
                or not revision.authority_receipt or len(revision.authority_receipt) > 200
                or not key.verify_identity_revision(revision.payload(), revision.signer, revision.signature)
            ):
                raise ValueError("invalid identity revision signature or metadata")
            if _checked_text(revision.spec) != revision.spec or (
                revision.reflection and _checked_text(revision.reflection) != revision.reflection
            ):
                raise ValueError("invalid identity revision content")
            if history:
                parent = history[-1]
                if (
                    revision.previous != parent.revision_id or revision.sequence != parent.sequence + 1
                    or revision.previous_spec_sha256 != _digest(parent.spec)
                    or revision.previous_reflection_sha256 != _digest(parent.reflection)
                ):
                    raise ValueError("broken identity revision ancestry")
            elif revision.sequence == 1 and revision.previous != _BASELINE:
                raise ValueError("invalid first identity revision")
            history.append(revision)
        seen = self._seen_durable_head
        if seen is not None:
            head = history[-1]
            if head.sequence < seen.sequence or (
                head.sequence == seen.sequence and head.revision_id != seen.revision_id
            ):
                raise ValueError("identity revision journal moved backward or forked")
            matching = [rev for rev in history if rev.sequence == seen.sequence]
            if not matching or matching[0].revision_id != seen.revision_id:
                raise ValueError("identity revision journal forked")
        return tuple(history)

    def _confirm_key(self) -> None:
        stamp = _stamp(self.key_path)
        if not stamp:
            raise ValueError("identity revision has no durable entity key")
        if stamp != self._durable_key_stamp:
            confirm_file_durability(self.key_path, max_bytes=_MAX_LEDGER_BYTES, power_safe=True)
            self._durable_key_stamp = stamp

    def _load_journal(self) -> tuple[IdentityRevision, ...]:
        if not _stamp(self.journal):
            if self._seen_durable_head is not None:
                raise ValueError("identity revision journal disappeared")
            return ()
        if not _stamp(self.key_path):
            raise ValueError("identity revision journal has no entity key")
        history = self._read(EntityIdentity(self.directory, create=False))
        self._confirm_key()
        if history[-1] != self._seen_durable_head:
            # A rename can be visible even if the directory sync failed.
            confirm_file_durability(self.journal, max_bytes=_MAX_LEDGER_BYTES, power_safe=True)
        return history

    def _publish(self, history: tuple[IdentityRevision, ...], *, baseline: str) -> None:
        snapshot = self.snapshot
        if history:
            head = history[-1]
            self._seen_durable_head = head
            if head.revision_id != snapshot.revision_id:
                snapshot = IdentitySnapshot(head.spec, head.reflection, head, adopted_live=self._has_read)
        else:
            snapshot = IdentitySnapshot(baseline)
        self.status = IdentityStatus(snapshot, history, self.status.error)

    def _commit(
        self,
        history: tuple[IdentityRevision, ...],
        *,
        spec: str,
        reflection: str,
        source: str,
        authority_receipt: str,
    ) -> None:
        parent = history[-1] if history else None
        revision = IdentityRevision(
            previous=parent.revision_id if parent else _BASELINE,
            previous_spec_sha256=_digest(self.snapshot.spec),
            previous_reflection_sha256=_digest(self.snapshot.reflection),
            sequence=parent.sequence + 1 if parent else 1,
            source=source,
            authority_receipt=authority_receipt,
            spec=spec,
            reflection=reflection,
            process=_PROCESS,
            pid=os.getpid(),
            at=time.time(),
        )
        key = EntityIdentity(self.directory, create=not bool(_stamp(self.key_path)))
        self._confirm_key()
        signer, signature = key.sign_identity_revision(revision.payload())
        signed = replace(revision, signer=signer, signature=signature)
        proposed = (*history, signed)[-_MAX_HISTORY:]
        get_file_write_gateway().write_json(
            self.journal, [asdict(entry) for entry in proposed],
            schema_version=1, schema_name=_SCHEMA, indent=None, power_safe=True, require_sync=True,
            source="live_identity.commit",
        )
        self._publish(proposed, baseline=spec)

    def _input_stamps(self) -> tuple:
        override = _stamp(self.override)
        source = self.override if override else self.packaged_spec
        legacy = _stamp(self.legacy_path) if self.legacy_path else ()
        return source, override or _stamp(source), _stamp(self.journal), _stamp(self.key_path), legacy

    def _cache_matches(self, stamps: tuple) -> bool:
        return stamps == self._stamps and (
            not self._write_retry_at or time.monotonic() < self._write_retry_at
        )

    def refresh(self) -> IdentitySnapshot:
        """Observe inputs and commit any eligible change on the I/O worker."""
        try:
            if self._cache_matches(self._input_stamps()):
                return self.snapshot
        except OSError:
            # Recheck under the transaction lock so a read error belongs to
            # the inputs that were current when the worker acquired custody.
            pass
        try:
            # The file transaction lock serializes both threads and processes.
            # Turn readers take the published snapshot without this lock.
            with interprocess_file_lock(self._transaction_path):
                return self._refresh_in_transaction()
        except _READ_ERRORS as exc:
            record_degradation(
                "live_identity", exc, severity="warning",
                action="could not acquire or release the identity file transaction",
            )
            return self.snapshot

    def _refresh_in_transaction(self) -> IdentitySnapshot:
        stamps = None
        writing = False
        try:
            stamps = self._input_stamps()
            if self._cache_matches(stamps):
                return self.snapshot
            source, source_stamp, _, _, legacy_stamp = stamps
            if not self._initialized:
                if _stamp(self.packaged_spec):
                    self.status = IdentityStatus(IdentitySnapshot(self._spec(self.packaged_spec)))
                self._initialized = True
            history = self._load_journal()
            self._publish(history, baseline=self.snapshot.spec)
            spec = self._spec(source) if source_stamp else self.snapshot.spec
            legacy = ""
            if not history and legacy_stamp:
                old_text = _text(self.legacy_path, _MAX_TEXT_BYTES).strip()
                if old_text and old_text != "No evolved traits yet.":
                    legacy = _checked_text(old_text)
            if legacy:
                writing = True
                with local_internal_governed_scope("identity.legacy_reflection") as token:
                    self._commit(
                        history, spec=self.snapshot.spec, reflection=legacy,
                        source="legacy_reflection", authority_receipt=token.receipt_id,
                    )
                history = self.status.history
            if spec != self.snapshot.spec:
                writing = True
                with local_internal_governed_scope("identity.personality_spec") as token:
                    self._commit(
                        history, spec=spec, reflection=self.snapshot.reflection,
                        source="personality_spec", authority_receipt=token.receipt_id,
                    )
            if writing:
                # A stamp sampled before committing cannot attest to the write.
                stamps = None
            self._write_retry_at = 0.0
            self.status = replace(self.status, error=None)
        except _READ_ERRORS as exc:
            retry = writing or isinstance(exc, FileDurabilityError)
            self._write_retry_at = time.monotonic() + _WRITE_RETRY_S if retry else 0.0
            self.status = replace(self.status, error=str(exc))
            record_degradation(
                "live_identity", exc, severity="warning",
                action="retained the last verified identity revision",
            )
        self._stamps = stamps if self._initialized else None
        self._has_read = True
        return self.snapshot

    async def refresh_before_turn(self) -> IdentitySnapshot:
        """Give a shared worker a bounded chance to publish before admission."""
        task = self._pending_refresh
        if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
            task = asyncio.create_task(asyncio.to_thread(self.refresh), name="identity-refresh")
            self._pending_refresh = task
        try:
            async with asyncio.timeout(_REFRESH_WAIT_S):
                return await asyncio.shield(task)
        except TimeoutError:
            return self.snapshot

    def first_dispatch(self, snapshot: IdentitySnapshot) -> bool:
        revision = snapshot.revision
        if revision is None or not snapshot.adopted_live:
            return False
        # Shares no lock with disk transactions. Each request keeps its answer
        # to this check for retries.
        with _STORES_LOCK:
            if revision.sequence <= self._last_dispatch_sequence:
                return False
            self._last_dispatch_sequence = revision.sequence
            return True

    def revise_reflection(
        self, reflection: str, *, expected_revision: str,
    ) -> bool:
        """Commit an authorized self revision against the identity it was based on."""
        reflection = _checked_text(reflection)
        authority = get_active_governance()
        if (
            authority is None or not authority.authorizes or authority.domain != "state_mutation"
            or authority.source != "identity_reflection"
        ):
            raise ValueError("identity reflection requires an active state-mutation grant")
        self.refresh()
        with interprocess_file_lock(self._transaction_path):
            history = self._load_journal()
            self._publish(history, baseline=self.snapshot.spec)
            if reflection == self.snapshot.reflection:
                return True
            if expected_revision != self.snapshot.revision_id:
                return False
            self._commit(
                history, spec=self.snapshot.spec, reflection=reflection,
                source="self_reflection", authority_receipt=authority.receipt_id,
            )
            self.status = replace(self.status, error=None)
            self._stamps = None
            return True


_STORES_LOCK = checked_lock("identity_revision_stores")
_STORES: dict[Path, LiveIdentity] = {}


@dataclass(slots=True)
class _IdentityBinding:
    snapshot: IdentitySnapshot
    active: bool = True
    first_dispatch: bool | None = None


_BOUND: ContextVar[_IdentityBinding | None] = ContextVar("live_identity_turn", default=None)


def live_identity() -> LiveIdentity:
    directory = state_root() / "identity"
    with _STORES_LOCK:
        if directory not in _STORES:
            _STORES[directory] = LiveIdentity(directory, legacy_path=DATA_DIR / "identity_evolved.txt")
        return _STORES[directory]


def _persona_snapshot(snapshot: IdentitySnapshot) -> IdentitySnapshot:
    # Peek cannot construct a personality engine or latch a test registration.
    from core.container import ServiceContainer

    registered = ServiceContainer.peek("personality_engine", default=None)
    if registered is None or getattr(registered, "uses_live_identity", False) is True:
        return snapshot
    prompt = getattr(registered, "get_personality_prompt", None)
    if callable(prompt):
        try:
            guidance = _checked_text(prompt())
            return replace(snapshot, spec=guidance, installed_persona=True)
        except _READ_ERRORS as exc:
            record_degradation("live_identity", exc, severity="warning",
                               action="retained identity after the installed persona failed validation")
    return snapshot


def current_identity() -> IdentitySnapshot:
    bound = _BOUND.get()
    if bound is not None and bound.active:
        return bound.snapshot
    return _persona_snapshot(live_identity().snapshot)


async def prepare_identity() -> IdentitySnapshot:
    bound = _BOUND.get()
    if bound is not None and bound.active:
        return bound.snapshot
    return _persona_snapshot(await live_identity().refresh_before_turn())


@contextmanager
def bind_identity(snapshot: IdentitySnapshot):
    bound = _BOUND.get()
    if bound is not None and bound.active:
        yield bound.snapshot
        return
    binding = _IdentityBinding(snapshot)
    token = _BOUND.set(binding)
    try:
        outcome = current_turn()
        if outcome is not None and (snapshot.revision or snapshot.installed_persona):
            outcome.record_receipt("identity_revision", snapshot.receipt())
        yield snapshot
    finally:
        binding.active = False
        _BOUND.reset(token)


@asynccontextmanager
async def identity_turn():
    """Pin one verified revision across inference, retries and delivery."""
    with bind_identity(await prepare_identity()) as snapshot:
        yield snapshot


def revision_reading(*, about_self: bool) -> str:
    """Bound data for the resident model's existing runtime evidence role."""
    binding = _BOUND.get()
    if binding is None or not binding.active:
        return ""
    snapshot = binding.snapshot
    revision = snapshot.revision
    if revision is None or snapshot.installed_persona:
        return ""
    if binding.first_dispatch is None:
        binding.first_dispatch = live_identity().first_dispatch(snapshot)
    if not (about_self or binding.first_dispatch):
        return ""
    reading = {
        "revision": revision.revision_id,
        "previous": revision.previous,
        "source": revision.source,
        "adopted_during_this_process": snapshot.adopted_live,
        "self_reflection_excerpt": snapshot.reflection[:600],
    }
    if revision.source == "personality_spec":
        reading["spec_excerpt"] = snapshot.spec[:600]
    return "## IDENTITY REVISION\n" + json.dumps(reading, ensure_ascii=False).replace("<", "\\u003c")


def evolve_identity(
    reflection: str, *, expected_revision: str | None = None, reason: str = "identity_reflection",
) -> bool:
    """Use the ordinary Will and bind approval to the exact proposed content."""
    from core.governance.authority_gateway import authorize_identity_reflection

    try:
        reflection = _checked_text(reflection)
        store = live_identity()
        if expected_revision is None:
            expected_revision = store.refresh().revision_id
        digest = _digest(reflection)
        decision = authorize_identity_reflection(f"{reason}: {expected_revision} -> {digest}")
        if not decision.is_approved():
            return False
        with governed_scope_sync(decision):
            return store.revise_reflection(reflection, expected_revision=expected_revision)
    except _READ_ERRORS as exc:
        record_degradation(
            "live_identity", exc, severity="warning",
            action="refused the self revision and retained the last verified identity",
        )
        return False


@invariant(
    "identity.published_revision_matches_verified_head",
    scope="identity",
    owner="core/identity/live_revision.py",
    description="the published identity and its journal head refer to the same revision",
)
def verify_published_identity():
    status = live_identity().status
    if status.history:
        latest = status.history[-1]
        if (
            status.snapshot.revision != latest
            or status.snapshot.spec != latest.spec
            or status.snapshot.reflection != latest.reflection
        ):
            yield Violation(subject="live_identity", message="published identity differs from verified head")
    elif status.snapshot.revision:
        yield Violation(subject="live_identity", message="published revision has no journal head")
