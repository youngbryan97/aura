"""What she can do *right now*, in a form she can talk about.

Aura's capability engine already knows, per skill, whether it is available,
what state it is in, and why it is not — `_catalog_item_for_skill` computes
exactly that. None of it ever reached the part of her that speaks. So when a
skill was down she fell back to a string somebody wrote months earlier:

    I can't access external data right now, but based on what I know...

Three things are wrong with that. Somebody else wrote it. It is fixed at a
moment that has nothing to do with this moment. And it collapses a
distinction that matters enormously to a person:

    "I can't search, there's no network"      — true now, false in a minute
    "I don't have a way to search at all"     — true until someone builds it

Bryan's framing, and it is the right one: awareness of a failed event is not
a catastrophe, it is communication. What she can do at one minute may not be
what she can do the next; she has to notice, say so in her own words, and
carry on.

This module is the evidence side of that. It reads the live catalog and
answers one question — for the capability this turn needs, what is true right
now — as a compact block the model can speak from. It deliberately produces
FACTS, not sentences: the moment this file starts writing prose, it becomes
the canned reply it exists to replace.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable

logger = logging.getLogger("Aura.CapabilityCondition")

__all__ = [
    "CapabilityStanding",
    "CapabilityCondition",
    "capability_condition_evidence",
    "condition_for",
    "needed_capabilities",
]


class CapabilityStanding(str, Enum):
    """The distinction a person actually cares about."""

    READY = "ready"
    #: Registered, but something about *now* is wrong. Recoverable.
    UNAVAILABLE_NOW = "unavailable_now"
    #: Nothing in the runtime provides this. Not a bad minute — a missing limb.
    ABSENT = "absent"
    #: She HAS the faculty and the world is not currently supplying what it
    #: needs. A person who knows how to search does not forget how when the
    #: wifi drops; they say "there's no internet". This is that state, and it
    #: is derived — capability AND preconditions — never asserted.
    BLOCKED_BY_PRECONDITION = "blocked_by_precondition"


@dataclass(frozen=True)
class CapabilityCondition:
    name: str
    standing: CapabilityStanding
    reason: str = ""
    detail: str = ""

    #: What the world is failing to supply, when that is the reason.
    missing_preconditions: tuple[str, ...] = ()

    @property
    def is_transient(self) -> bool:
        return self.standing in (
            CapabilityStanding.UNAVAILABLE_NOW,
            CapabilityStanding.BLOCKED_BY_PRECONDITION,
        )

    @property
    def faculty_intact(self) -> bool:
        """She has this capability, whatever the world is doing."""
        return self.standing is not CapabilityStanding.ABSENT


#: What each kind of thing somebody can want brought about is done with (core/understanding/effects.py), by the names in her catalog of skills.
_DONE_WITH: dict[str, tuple[str, ...]] = {
    "known": ("web_search",),
    "found": ("web_search",),
    "document_read": ("file_operation",),
    "computed": ("code_execution",),
    "on_machine": ("desktop_task", "computer_use"),
    "sent": ("email_adapter",),
}
#: The kinds that are met by finding something out, wherever it is found.
_LOOKED_UP = frozenset({"known", "found"})


def needed_capabilities(user_message: Any) -> tuple[str, ...]:
    """What this turn reaches for: what it asks whether she can do, then what doing what it asks takes.

    Both are read of the turn by her model's states at its end (core/understanding), once, before anything acts on it. A
    list of words stood here until 24 December 2026, and "The ferry was in the news in 1912" was a request to search. A
    turn that was not read reaches for the desktop or for nothing.
    """
    from core.conversation.supporting_evidence import has_supporting_reply_evidence
    from core.runtime.desktop_objective_intent import looks_like_desktop_objective
    from core.runtime.what_this_turn_asks import asked_by
    from core.self.how_she_does_it import abilities_about

    if not str(user_message or "").strip():
        return ()
    asked = asked_by(user_message)
    found: list[str] = []
    if asked is not None:
        found += abilities_about()
        # What was to be looked up may be found by now, in her library or by one of her own engines, and then nothing is
        # reached for. A search that failed has a line of its own (supporting_evidence.public_search_gap).
        if asked.decision != "talk" and not (asked.effect in _LOOKED_UP and has_supporting_reply_evidence()):
            found += _DONE_WITH.get(asked.effect, ())
    # The router that decides a turn is a desktop objective is asked and not copied, so the two can never disagree. "Open the
    # Notes app and write a new note" once carried no evidence, and she denied what she was about to do.
    if looks_like_desktop_objective(user_message):
        found += _DONE_WITH["on_machine"]
    return tuple(dict.fromkeys(found))


def _initiative_evidence() -> str:
    """What her own initiative has actually done, as a fact she can speak.

    She told Bryan "I respond to prompts, not initiate them unprompted... not
    independent thought generation", and produced a JSON block claiming
    {"initiative": false}. The log at that moment carried her own unprompted
    goal updates, and an hour earlier she had opened a conversation with "I
    noticed you went quiet. Everything alright?" — which he received.
    Believing a false thing about herself is the defect; the record is the
    correction.
    """
    try:
        from core.autonomy.proactive_presence import initiative_record

        record = initiative_record()
    except (ImportError, RuntimeError, AttributeError) as exc:
        logger.debug("Initiative record unavailable: %s", exc)
        return ""

    if record.get("has_spoken_unprompted"):
        count = int(record.get("count", 0))
        gap = record.get("seconds_since_last")
        when = (
            f" the most recent about {int(gap // 60)} minutes ago"
            if isinstance(gap, (int, float)) and gap >= 60
            else " the most recent just now"
            if isinstance(gap, (int, float))
            else ""
        )
        last = str(record.get("last_text") or "").strip()
        quoted = f' It began: "{last[:120]}"' if last else ""
        return (
            f"- initiative: YOU HAVE STARTED {count} CONVERSATION(S) YOURSELF "
            f"this session,{when}.{quoted} You have a proactive-presence "
            f"faculty that speaks from your own goals and state without being "
            f"asked. Do not claim you only respond to prompts — the record "
            f"says otherwise."
        )
    return (
        "- initiative: you have a proactive-presence faculty that can start a "
        "conversation from your own goals and state. It has not fired yet in "
        "this session, which is a fact about this session, not about whether "
        "you have it."
    )


def _catalog_rows(capability_engine: Any) -> Iterable[dict[str, Any]]:
    if capability_engine is None:
        return ()
    for attr in ("iter_tool_catalog", "get_tool_catalog"):
        reader = getattr(capability_engine, attr, None)
        if not callable(reader):
            continue
        try:
            rows = reader(include_inactive=True)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Capability catalog read failed via %s: %s", attr, exc)
            continue
        if rows is None:
            continue
        return rows
    return ()


def condition_for(name: str, *, capability_engine: Any = None) -> CapabilityCondition:
    """The live standing of one capability.

    ABSENT is reserved for "nothing here provides this". A registry that could
    not be read is NOT absence — reporting a missing limb because a lookup
    failed would be a confident lie about herself, so that case reports
    UNAVAILABLE_NOW with the read failure as its reason.
    """
    wanted = str(name or "").strip()
    if not wanted:
        return CapabilityCondition("", CapabilityStanding.ABSENT, "no_capability_named")

    if capability_engine is None:
        try:
            from core.container import ServiceContainer

            capability_engine = ServiceContainer.get("capability_engine", default=None)
        except (ImportError, RuntimeError, AttributeError) as exc:
            logger.debug("Capability engine unavailable: %s", exc)
            capability_engine = None

    if capability_engine is None:
        return CapabilityCondition(
            wanted,
            CapabilityStanding.UNAVAILABLE_NOW,
            "capability_registry_unreadable",
        )

    # The world's side, computed first: a capability whose preconditions are
    # missing cannot work no matter how healthy the registry says it is.
    # Composed here rather than described in a prompt, so unplugging the
    # network changes the conclusion by itself.
    try:
        from core.conversation.capability_preconditions import failing_preconditions

        blocked_by = failing_preconditions(wanted)
    except (ImportError, RuntimeError, AttributeError) as exc:
        logger.debug("Precondition probe unavailable for %s: %s", wanted, exc)
        blocked_by = ()

    seen_any = False
    for row in _catalog_rows(capability_engine):
        if not isinstance(row, dict):
            continue
        seen_any = True
        row_name = str(row.get("name") or row.get("skill") or "").strip()
        if row_name.casefold() != wanted.casefold():
            continue
        if bool(row.get("available")):
            if blocked_by:
                return CapabilityCondition(
                    wanted,
                    CapabilityStanding.BLOCKED_BY_PRECONDITION,
                    "; ".join(state.fact for state in blocked_by),
                    missing_preconditions=tuple(state.name for state in blocked_by),
                )
            return CapabilityCondition(wanted, CapabilityStanding.READY)
        return CapabilityCondition(
            wanted,
            CapabilityStanding.UNAVAILABLE_NOW,
            str(row.get("availability_reason") or row.get("state") or "unavailable"),
            str(row.get("policy_state") or ""),
        )

    if not seen_any:
        return CapabilityCondition(
            wanted,
            CapabilityStanding.UNAVAILABLE_NOW,
            "capability_registry_empty",
        )
    return CapabilityCondition(wanted, CapabilityStanding.ABSENT, "not_registered")


#: Reason codes rendered as the plain fact underneath them. The model reads
#: these and says it however it wants; nothing here is a sentence she must use.
_REASON_FACTS: dict[str, str] = {
    "capability_registry_unreadable": "her own capability registry could not be read this turn",
    "capability_registry_empty": "no capabilities are loaded yet",
    "not_registered": "nothing in this runtime provides it",
    "disabled_by_policy": "it is switched off by policy",
    "inactive_by_policy": "it is switched off by policy",
    "dependency_not_ready": "something it depends on has not finished loading",
    "network_unavailable": "there is no network right now",
    "offline": "there is no network right now",
    "memory_pressure": "memory is too tight to load it right now",
    "quarantined": "it was quarantined after failing",
    "ERROR": "it errored the last time it ran",
}


def _fact_for(condition: CapabilityCondition) -> str:
    raw = str(condition.reason or "").strip()
    for key, fact in _REASON_FACTS.items():
        if key.casefold() in raw.casefold():
            return fact
    return raw.replace("_", " ") or "it is not available"


def capability_condition_evidence(
    user_message: Any,
    *,
    capability_engine: Any = None,
    already_used: Iterable[str] = (),
) -> str:
    """A block of live capability facts, or "" when the turn needs none.

    Facts only. The instruction to speak in her own words lives with the other
    surface contracts; if this function ever returns a ready-made apology, the
    canned reply has simply moved house.
    """
    wanted = needed_capabilities(user_message)
    if not wanted:
        return ""

    # A capability that already produced evidence THIS TURN is working, full
    # stop. The registry can say whatever it likes; the turn has a receipt.
    # Without this, a search that just succeeded could still be announced as
    # "not available this moment" — the same contradiction as reporting a
    # scan blocked while its results sit in the prompt.
    proven = {str(name or "").casefold() for name in already_used if str(name or "").strip()}

    lines: list[str] = []
    for name in wanted:
        if name.casefold() in proven:
            continue
        if name == "initiative":
            initiative_line = _initiative_evidence()
            if initiative_line:
                lines.append(initiative_line)
            continue
        condition = condition_for(name, capability_engine=capability_engine)
        if condition.standing is CapabilityStanding.READY:
            lines.append(f"- {name}: available right now")
        elif condition.standing is CapabilityStanding.BLOCKED_BY_PRECONDITION:
            lines.append(f"- {name}: held, but it cannot work right now — {condition.reason}; intact, and working "
                         "again when what it needs comes back.")
        elif condition.standing is CapabilityStanding.ABSENT:
            lines.append(f"- {name}: not held — {_fact_for(condition)}; not a temporary outage.")
        else:
            lines.append(f"- {name}: held, not available this moment — {_fact_for(condition)}; it may work again "
                         "shortly.")
    if not lines:
        return ""

    # Readings only (F06): what she holds and what works now. How to speak of it is hers; her runtime's census on
    # 11 November 2026 counted the paragraph that told her, eight times in a day on her chat's path.
    return "[LIVE CAPABILITY CONDITION]\n" + "\n".join(lines) + "\n[END LIVE CAPABILITY CONDITION]"
