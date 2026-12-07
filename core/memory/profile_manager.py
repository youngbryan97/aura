"""Exact-agent profile learning from explicit user-origin conversation evidence.

What a person tells her of themselves and of what they like is read by her readers (core/cognition/what_a_person_tells.py)
and kept as they said it. A newer word replaces what it contradicts of what they told her earlier, read both ways by her
inference reader, and nothing else: one that only adds to it is kept beside it. Until 6 December 2026 patterns of words
pulled pieces out of a sentence ("I prefer X") and a correction took the place of whatever kept fact shared a word with
it. On 26 pairs of a thing told and a thing said later, written before this was built (13 where the later replaces the
earlier), the patterns kept something of the first in 8 and replaced 2 rightly, 1 wrongly. Told the same, this keeps the
first in 21 and replaces 9 rightly, none wrongly. The second 12 pairs were looked at while her tellings reader was
settled. Where it does no better: a correction her tellings reader does not read as a telling replaces nothing."""
from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any

from core.cognition.what_a_person_tells import DISLIKES, LIKES, SELF
from core.memory.user_profile import UserProfile
from core.runtime.errors import record_degradation
from core.social.relational_memory import (
    RelationalMemoryAuthority,
    get_relational_memory_authority,
)

logger = logging.getLogger("Memory.ProfileManager")

#: Where a telling of each kind is kept in her profile of the person; a claim about the world is not theirs to keep here.
_KEPT_AS = {LIKES: "preferences", DISLIKES: "preferences", SELF: "characteristics"}

_PROFILE_MANAGER_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
    OSError,
)


def _normalize_user_id(value: Any) -> str:
    return " ".join(str(value or "").strip().split())[:160]


def _telling_digest(user_id: str, session_id: str, kind: str, said: str) -> str:
    material = "\n".join((user_id, str(session_id or "")[:120], kind[:80], " ".join(said.split())[:320]))
    return hashlib.sha256(material.encode("utf-8", errors="replace")).hexdigest()


def _how_sure() -> float:
    """How surely a telling her readers keep is one: of those they kept when measured, the share right, counted with one
    more right and one more wrong."""
    from core.cognition.what_a_person_tells import MEASURED

    right, wrong, _told = MEASURED["this, weighed whole"]
    return (right + 1) / (right + wrong + 2)


def _read(said: str, by: str, kept: list[tuple[str, str, str]]) -> list[tuple[Any, list[tuple[str, str]]]]:
    """What ``by`` told her of themselves in ``said``, each with the facts of theirs she keeps (category, key, value) it
    replaces. Blocking: her readers load models."""
    from core.cognition.what_a_person_tells import what_a_person_tells, what_it_replaces

    out: list[tuple[Any, list[tuple[str, str]]]] = []
    for telling in what_a_person_tells(said, by=by):
        if telling.kind not in _KEPT_AS:
            out.append((telling, []))
            continue
        replaced = what_it_replaces(telling.said, [value for _category, _key, value in kept]) or []
        out.append((telling, [(kept[at][0], kept[at][1]) for at in replaced]))
    return out


class ProfileManager:
    """Projects explicit user statements into the canonical relational authority."""

    _instance: ProfileManager | None = None
    _lock = asyncio.Lock()

    def __init__(
        self,
        *,
        authority: RelationalMemoryAuthority | None = None,
        user_profile: UserProfile | None = None,
    ) -> None:
        self._authority = authority or get_relational_memory_authority()
        self._read = _read
        self._user_profile: UserProfile | None = user_profile
        self._learning_attempts = 0
        self._learning_failures = 0
        self._fact_processing_failures = 0
        self._identity_skips = 0
        self._consent_skips = 0
        self._unsupported_fact_skips = 0
        self._last_failure_reason = ""

    def _record_learning_failure(
        self,
        exc: BaseException,
        *,
        fact_level: bool = False,
    ) -> None:
        self._learning_failures += 1
        if fact_level:
            self._fact_processing_failures += 1
        self._last_failure_reason = f"{type(exc).__name__}: {exc}"
        record_degradation("profile_manager", exc)

    @classmethod
    async def get_instance(cls) -> ProfileManager:
        if cls._instance is None:
            async with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
                    await cls._instance._initialize()
        return cls._instance

    async def _initialize(self) -> None:
        try:
            if self._user_profile is None:
                self._user_profile = await UserProfile.get_instance()
            logger.debug("ProfileManager initialized with exact-agent user authority")
        except _PROFILE_MANAGER_RECOVERABLE_ERRORS as exc:
            self._record_learning_failure(exc)
            logger.warning("ProfileManager initialization failed: %s", exc)

    async def learn_from_turn(
        self,
        user_id: str,
        user_message: str,
        aura_response: str,
        session_id: str,
    ) -> tuple[int, int]:
        """Learn only explicit exact-agent facts; returns `(user_facts, self_facts)`."""
        normalized_user_id = _normalize_user_id(user_id)
        if not normalized_user_id:
            self._identity_skips += 1
            record_degradation(
                "profile_manager.identity",
                ValueError("profile learning skipped without exact user identity"),
                severity="warning",
                action="skipped unscoped profile inference",
            )
            return (0, 0)
        if not self._authority.allows(normalized_user_id, "derived_profile", "recall"):
            self._consent_skips += 1
            return (0, 0)
        if self._user_profile is None:
            self._record_learning_failure(RuntimeError("user profile adapter is unavailable"))
            return (0, 0)

        self._learning_attempts += 1
        learned = 0
        profile = self._user_profile
        try:
            kept = [(category, fact.key, fact.value)
                    for category in sorted(set(_KEPT_AS.values()))
                    for fact in profile.get_facts_by_category(normalized_user_id, category)]
            read = await asyncio.to_thread(self._read, user_message, normalized_user_id, kept)
            session_digest = hashlib.sha256(
                str(session_id or "").encode("utf-8", errors="replace")
            ).hexdigest()
            sure = _how_sure()
            for telling, replaces in read:
                category = _KEPT_AS.get(telling.kind)
                said = " ".join(str(telling.said).split())
                if category is None or not said:
                    self._unsupported_fact_skips += 1
                    continue
                evidence_digest = _telling_digest(normalized_user_id, session_id, telling.kind, said)
                key = f"{telling.kind}:{hashlib.sha256(said.casefold().encode('utf-8', errors='replace')).hexdigest()[:16]}"
                try:
                    changed = profile.add_or_update_fact(
                        normalized_user_id,
                        category=category,
                        key=key,
                        value=said,
                        confidence=sure,
                        source_fact_id=f"told-{evidence_digest[:24]}",
                        evidence_digest=evidence_digest,
                        metadata={
                            "source_role": "user",
                            "explicit_user_statement": True,
                            "predicate": telling.kind,
                            "session_digest": session_digest,
                            "correction": bool(replaces),
                        },
                        replaces=replaces,
                    )
                    learned += int(changed)
                except _PROFILE_MANAGER_RECOVERABLE_ERRORS as exc:
                    self._record_learning_failure(exc, fact_level=True)
                    logger.debug("Failed to keep what a person told of themselves: %s", exc)
            if learned:
                logger.info(
                    "Learned %d consented explicit facts for exact agent %s",
                    learned,
                    hashlib.sha256(normalized_user_id.encode("utf-8")).hexdigest()[:12],
                )
            return (learned, 0)
        except _PROFILE_MANAGER_RECOVERABLE_ERRORS as exc:
            self._record_learning_failure(exc)
            logger.warning("Profile learning failed: %s", exc)
            return (0, 0)

    async def get_context_injection(self, user_id: str) -> str:
        normalized_user_id = _normalize_user_id(user_id)
        if not normalized_user_id or self._user_profile is None:
            return ""
        try:
            return self._user_profile.to_context_block(normalized_user_id)
        except _PROFILE_MANAGER_RECOVERABLE_ERRORS as exc:
            self._record_learning_failure(exc)
            logger.debug("Failed to generate exact-agent profile context: %s", exc)
            return ""

    def get_user_profile(self) -> UserProfile | None:
        return self._user_profile

    def get_aura_profile(self) -> None:
        """Generated conversation text is not an authoritative self-learning source."""
        return None

    def get_status(self) -> dict[str, object]:
        return {
            "initialized": self._user_profile is not None,
            "learning_attempts": self._learning_attempts,
            "learning_failures": self._learning_failures,
            "fact_processing_failures": self._fact_processing_failures,
            "identity_skips": self._identity_skips,
            "consent_skips": self._consent_skips,
            "unsupported_fact_skips": self._unsupported_fact_skips,
            "last_failure_reason": self._last_failure_reason,
            "canonical_owner": "relational_memory",
        }


async def learn_from_turn_auto(
    user_id: str,
    user_message: str,
    aura_response: str,
    session_id: str,
) -> tuple[int, int]:
    try:
        manager = await ProfileManager.get_instance()
        return await manager.learn_from_turn(
            user_id=user_id,
            user_message=user_message,
            aura_response=aura_response,
            session_id=session_id,
        )
    except _PROFILE_MANAGER_RECOVERABLE_ERRORS as exc:
        record_degradation("profile_manager", exc)
        logger.warning("Auto-learning failed: %s", exc)
        return (0, 0)
