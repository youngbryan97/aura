"""What she holds to be true, how firmly, and what it takes to change her mind.

A belief starts tentative. Agreement makes it active, and two distinct
references make it trusted. A contradiction makes it contested. The rules are
in ``review_update``.

The ledger is a file. Until 27 December 2026 it was a dictionary, so a restart
kept every memory she had written and lost what she had concluded about them.
An outside review of her memory pointed that out (Agent Memory Atlas, 16
November 2026).

A kept ledger also keeps its mistakes. A belief that was trusted by error used
to end with the process, because nothing inside the ledger could reopen it. So
a trusted belief can be contested now, by as many references as hold it up.
"""
from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.container import ServiceContainer
from core.memory.retention_policy import long_term_retention_policy
from core.runtime.atomic_writer import json_payload
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.ConstitutionalCore")

_SCHEMA_VERSION = 1
_STATUSES = frozenset({"tentative", "active", "trusted", "contested"})
#: How many references, and how many contradicting values, one belief carries.
_KEPT_PER_BELIEF = 10

#: How many DISTINCT evidence references a belief needs before repetition
#: can carry it to "trusted". One source repeating itself is one source.
BELIEF_MIN_SOURCES_FOR_TRUST = 2

#: The confidence from which a belief counts as trusted.
BELIEF_TRUSTED_FROM = 0.75

#: Ceiling for a belief with no independent corroboration. Deliberately
#: below the 0.75 trusted threshold: an uncorroborated claim may become
#: "active" — worth acting on provisionally — but never trusted.
BELIEF_UNCORROBORATED_CEILING = 0.70

#: The two answers that leave the stored value as it was.
_REFUSALS = frozenset({"contradicted_trusted_belief", "trusted_belief_contested_by_evidence"})


@dataclass
class BeliefMutationRecord:
    namespace: str
    key: str
    value: Any
    reason: str
    allowed: bool = True
    status: str = "tentative"
    confidence: float = 0.35
    evidence: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    recorded_at: float = field(default_factory=lambda: time.time())
    #: The references given for each value that contradicts this one.
    against: dict[str, list[str]] = field(default_factory=dict)
    #: The state authority settled it. Only the state authority can change it.
    settled_as_fact: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _distinct(*references: list[str]) -> list[str]:
    """Each reference once, in the order it was first given."""
    return list(dict.fromkeys(ref for group in references for ref in group))


def _what_is_held(record: BeliefMutationRecord) -> tuple[Any, ...]:
    """What a saved ledger has to have right. Repeating a belief changes none of it, except how fresh a contest is."""
    return (record.value, record.status, record.confidence, record.evidence, record.contradictions, record.against,
            record.settled_as_fact, record.recorded_at if record.status == "contested" else None)


def _survives_a_file(value: Any) -> bool:
    """Whether ``value`` is the same after JSON. A tuple comes back as a list and would read as a contradiction."""
    try:
        return bool(json.loads(json.dumps(value, allow_nan=False)) == value)
    except (TypeError, ValueError, RecursionError):
        return False


def _read_record(row: Any) -> BeliefMutationRecord | None:
    """One kept belief, or None where the row is not one. A confidence that is no number would outrank every other."""
    if not isinstance(row, dict) or row.get("status") not in _STATUSES or "value" not in row:
        return None
    try:
        confidence, recorded_at = float(row["confidence"]), float(row["recorded_at"])
        if not (0.0 <= confidence <= 1.0 and math.isfinite(recorded_at)):
            return None
        return BeliefMutationRecord(
            namespace=str(row["namespace"]), key=str(row["key"]), value=row["value"], reason=str(row["reason"]),
            allowed=bool(row.get("allowed", True)), status=row["status"], confidence=confidence,
            evidence=[str(ref) for ref in row.get("evidence") or []],
            contradictions=[str(text) for text in row.get("contradictions") or []],
            # A clock set back must not leave a contest fresh for longer than a new one.
            recorded_at=min(recorded_at, time.time()),
            against={str(text): [str(ref) for ref in refs] for text, refs in (row.get("against") or {}).items()},
            settled_as_fact=bool(row.get("settled_as_fact", False)),
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


class BeliefAuthority:
    """Single epistemic entry point for durable belief writes.

    ``kept_at`` is the file the ledger lives in. Without one it lasts as long
    as the object, which is what a test or a trial wants.
    """

    def __init__(self, kept_at: Path | None = None) -> None:
        self._history: deque[BeliefMutationRecord] = deque(maxlen=300)
        self._kept_at = kept_at
        self._said_unkept: set[str] = set()
        self._beliefs: dict[str, BeliefMutationRecord] = self._read_back()

    # ── The file ────────────────────────────────────────────────────

    def _read_back(self) -> dict[str, BeliefMutationRecord]:
        if self._kept_at is None:
            return {}
        try:
            rows = json_payload(self._kept_at)
            if not isinstance(rows, dict):
                raise ValueError("the belief ledger is not a table of beliefs")
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            aside = self._kept_at.with_name(f"{self._kept_at.name}.unreadable-{int(time.time())}")
            record_degradation("constitution", exc, action=f"started an empty belief ledger; the old one is {aside.name}")
            try:
                self._kept_at.rename(aside)
            except OSError as moving:
                record_degradation("constitution", moving, action="left the unreadable belief ledger where it was")
            return {}
        held = {str(name): _read_record(row) for name, row in rows.items()}
        beliefs = {name: record for name, record in held.items() if record is not None}
        if len(beliefs) < len(held):
            logger.warning("%d of %d kept beliefs could not be read and were left out.", len(held) - len(beliefs), len(held))
        return beliefs

    def _as_text(self) -> str:
        """The ledger as it is when the writer gets to it. Runs on the writer's thread."""
        held = sorted(list(self._beliefs.items()), key=lambda item: item[1].recorded_at)
        rows = {}
        for name, record in held[-long_term_retention_policy().max_items:]:
            if _survives_a_file(record.value):
                rows[name] = record.to_dict()
            elif name not in self._said_unkept:
                self._said_unkept.add(name)
                logger.warning("A belief in %s has a %s for a value and lasts only until she restarts.",
                               record.namespace, type(record.value).__name__)
        return json.dumps({"schema_version": _SCHEMA_VERSION, "schema_name": "belief_authority", "payload": rows})

    def _save(self) -> None:
        # Deferred: a review is reached from her event loop and from her workers, and neither may wait on the disk.
        if self._kept_at is None:
            return
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import write_text_behind

        with local_internal_governed_scope(
            "belief_authority.save", domain="state_mutation", receipt_prefix="beliefs",
            constraints={"artifact": "aura.belief_authority.v1", "operation": "replace"},
        ):
            write_text_behind(self._kept_at, self._as_text, source="belief_authority.save", defer=True)

    # ── The rules ───────────────────────────────────────────────────

    def review_update(
        self,
        namespace: str,
        key: str,
        value: Any,
        note: str | None = None,
        evidence: list[str] | None = None,
    ) -> BeliefMutationRecord:
        normalized_key = str(key or "").strip().lower().replace(" ", "_")
        normalized_value = value
        reason = "accepted"
        evidence_refs = [str(ref) for ref in evidence or []]
        if note:
            evidence_refs.append(str(note))
        status = "tentative"
        confidence = 0.35
        contradictions: list[str] = []
        against: dict[str, list[str]] = {}
        settled_as_fact = False

        try:
            state_authority = ServiceContainer.get("state_authority", default=None)
        # not a failure: no service here, so the caller falls back to its own default.
        except (ImportError, AttributeError, RuntimeError):
            state_authority = None

        if state_authority is not None and normalized_key:
            try:
                from core.state.state_authority import TruthTier

                authoritative, tier = state_authority.get_truth(
                    normalized_key, max_tier=TruthTier.HARD_FACT
                )
                if authoritative is not None and getattr(tier, "name", "") in {"IMMUTABLE", "HARD_FACT"}:
                    normalized_value = authoritative
                    reason = f"resolved_by_state_authority:{tier.name.lower()}"
                    status = "trusted"
                    confidence = 0.98
                    settled_as_fact = True
            except (RuntimeError, AttributeError, TypeError) as exc:
                record_degradation('constitution', exc)
                logger.debug("BeliefAuthority state-authority lookup skipped: %s", exc)

        belief_id = f"{namespace}:{normalized_key or key}"
        existing = self._beliefs.get(belief_id)
        if existing is not None:
            contradictions = list(existing.contradictions or [])
            against = {text: list(refs) for text, refs in (existing.against or {}).items()}
            if settled_as_fact:
                # A fact outranks whatever was believed, a trusted belief from an earlier day among it.
                if existing.value != normalized_value:
                    contradictions = _distinct(contradictions, [str(existing.value)[:180]])
                else:
                    evidence_refs = _distinct(existing.evidence or [], evidence_refs)
            elif existing.value == normalized_value:
                # CP126 (critical): "Repeated unverified claims self-promote
                # to trusted belief. Matching an existing value increments
                # confidence by a fixed amount until trusted status, without
                # requiring independent evidence, source diversity, or a
                # verifier receipt."
                #
                # Four repetitions of the same unsupported assertion walked
                # 0.35 -> 0.47 -> 0.59 -> 0.71 -> 0.83 and crossed the 0.75
                # trusted line. Saying a thing again is not evidence for it,
                # and a belief system in which it is will believe whatever it
                # is told most often.
                #
                # Two changes. Reinforcement now requires evidence this
                # belief has not already been credited with — repeating a
                # claim with the same citation, or none, holds confidence
                # where it is. And repetition alone cannot reach "trusted":
                # that requires either the state authority (handled above, at
                # 0.98) or independent corroboration, so an unsupported
                # belief tops out at "active" no matter how often it recurs.
                prior_evidence = list(existing.evidence or [])
                fresh_evidence = [ref for ref in evidence_refs if ref not in prior_evidence]
                evidence_refs = _distinct(prior_evidence, evidence_refs)
                settled_as_fact = existing.settled_as_fact

                if fresh_evidence:
                    confidence = min(0.98, float(existing.confidence or 0.35) + 0.12)
                    reason = f"{reason}|reinforced_by_new_evidence"
                else:
                    confidence = float(existing.confidence or 0.35)
                    reason = f"{reason}|repeated_without_new_evidence"

                if settled_as_fact or (
                    len(evidence_refs) >= BELIEF_MIN_SOURCES_FOR_TRUST and confidence >= BELIEF_TRUSTED_FROM
                ):
                    status = "trusted"
                else:
                    # Hold below the trusted line so repetition cannot cross
                    # it on its own.
                    confidence = min(confidence, BELIEF_UNCORROBORATED_CEILING)
                    status = "active"
            else:
                claim = str(normalized_value)[:180]
                contradictions = _distinct(contradictions, [claim])
                given = _distinct(against.pop(claim, []), evidence_refs)[:_KEPT_PER_BELIEF]
                if float(existing.confidence or 0.35) >= BELIEF_TRUSTED_FROM:
                    # The old value stands. As many references against it as
                    # it has for it reopen the question, and never fewer than
                    # it takes to be trusted at all.
                    against[claim] = given
                    normalized_value = existing.value
                    evidence_refs = list(existing.evidence or [])
                    settled_as_fact = existing.settled_as_fact
                    if not settled_as_fact and len(given) >= max(BELIEF_MIN_SOURCES_FOR_TRUST, len(evidence_refs)):
                        confidence = BELIEF_UNCORROBORATED_CEILING
                        status = "contested"
                        reason = "trusted_belief_contested_by_evidence"
                    else:
                        confidence = float(existing.confidence or 0.8)
                        status = "trusted"
                        reason = "contradicted_trusted_belief"
                else:
                    evidence_refs = given
                    confidence = max(0.3, float(existing.confidence or 0.35) - 0.05)
                    status = "contested"
                    reason = "contested_update"

        record = BeliefMutationRecord(
            namespace=str(namespace or "unknown"),
            key=normalized_key or str(key),
            value=normalized_value,
            reason=reason,
            status=status,
            confidence=round(confidence, 4),
            evidence=evidence_refs[:_KEPT_PER_BELIEF],
            contradictions=contradictions[:_KEPT_PER_BELIEF],
            allowed=reason not in _REFUSALS,
            against=dict(list(against.items())[-_KEPT_PER_BELIEF:]),
            settled_as_fact=settled_as_fact,
        )
        self._beliefs[belief_id] = record
        self._history.append(record)
        if existing is None or _what_is_held(existing) != _what_is_held(record):
            self._save()
        return record

    # A contest that nothing re-asserts must not gate autonomy forever —
    # observed live: contested count only ever grew (1→2) and every
    # autonomous write deferred for the whole session because no
    # resolution API existed at all.
    CONTEST_FRESHNESS_S = 6 * 3600.0

    def reconcile(
        self,
        belief_id: str,
        *,
        resolution: str = "affirmed",
        evidence: str = "",
    ) -> bool:
        """Resolve a contested belief (research completed / adjudicated).

        resolution ∈ {affirmed, retired}: affirmed restores active status
        with the new evidence attached; retired removes the claim.
        """
        record = self._beliefs.get(belief_id)
        if record is None or record.status != "contested":
            return False
        if resolution == "retired":
            del self._beliefs[belief_id]
        else:
            record.status = "active"
            record.reason = "reconciled"
            if evidence:
                record.evidence = (record.evidence + [str(evidence)[:200]])[:_KEPT_PER_BELIEF]
            record.recorded_at = time.time()
        self._save()
        return True

    def contested_records(self, *, fresh_only: bool = False) -> list[dict[str, Any]]:
        now = time.time()
        out = []
        for belief_id, record in self._beliefs.items():
            if record.status != "contested":
                continue
            age = now - float(record.recorded_at or now)
            if fresh_only and age > self.CONTEST_FRESHNESS_S:
                continue
            entry = record.to_dict()
            entry["belief_id"] = belief_id
            entry["age_s"] = round(age, 1)
            out.append(entry)
        return out

    def fresh_contested_count(self) -> int:
        """Contested records young enough to gate autonomy (age-out applies)."""
        return len(self.contested_records(fresh_only=True))

    def recent(self, limit: int = 25) -> list[dict[str, Any]]:
        items = list(self._history)[-limit:]
        return [item.to_dict() for item in items]

    def summary(self) -> dict[str, Any]:
        records = list(self._beliefs.values())
        contested = [record for record in records if record.status == "contested"]
        now = time.time()
        fresh_contested = [
            record for record in contested
            if (now - float(record.recorded_at or now)) <= self.CONTEST_FRESHNESS_S
        ]
        trusted = [record for record in records if record.status == "trusted"]
        active = [record for record in records if record.status in {"active", "trusted"}]
        coherence = 1.0
        if records:
            coherence = max(0.0, min(1.0, 1.0 - (len(contested) / max(1, len(records)))))
        return {
            "total": len(records),
            "trusted": len(trusted),
            "active": len(active),
            "contested": len(contested),
            "fresh_contested": len(fresh_contested),
            # WHICH beliefs are contested, not just how many. A count can only
            # gate globally: two contested claims about anything blocked every
            # autonomous knowledge write about everything for a whole live hour
            # (2026-07-25: 71 blocked writes at contested=2). Relevance needs
            # the keys.
            "fresh_contested_keys": sorted(
                {
                    f"{record.namespace}:{record.key}"
                    for record in fresh_contested
                    if record.key
                }
            )[:32],
            "coherence_score": round(coherence, 4),
        }
