"""Her operational self context, each part of it where the turn bears on it.

The block carries what she is, her capacities, the capabilities she has now, and her live internals (mood, runtime
state, memory in use). Until 11 November 2026 all of it was put in front of every message, with two sections of
"binding" rules on how she acts and how she speaks of herself; those were instructions in her turns, and Bryan said
the same day to take them out. Asked "Hey Aura, can you hear me okay?" in voice mode, she answered with her memory level and
thermal state; asked "What's two plus two?", she read the whole block before saying "Four." Bryan's word: only when it
bears. Each part goes in when the turn bears on it by meaning (core/cognition/evidence_relevance.py, the measure her
history reach uses), and the whole block goes in when the turn cannot be judged: no message, or no encoder to judge it
with. A turn that needed her capabilities is never left without them.

Lifted out of core/conversation/chat_preflight.py, which imports it back; what it uses from that module it imports at
call time.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any


def what_of_herself_bears(objective: str, parts: dict[str, str]) -> set[str] | None:
    """The names of the parts the turn bears on, by meaning; None when it cannot be judged."""
    request = " ".join(str(objective or "").split())
    if not request or not parts:
        return None
    from core.cognition.evidence_relevance import assess_evidence_alignments
    from core.language.what_she_is_asked_to_do import the_sentences_that_ask_her

    names = list(parts)
    passages = [parts[name] for name in names]
    clauses = the_sentences_that_ask_her(request) or ()
    relevant = set()
    # The complete request can supply a referent that a clause lacks.
    # Each distinct request also gets its own reading, so a long question
    # about something else cannot average away a request about memory.
    for question in dict.fromkeys((request, *clauses)):
        verdicts = assess_evidence_alignments(question, passages)
        if not verdicts or not all(verdict.measured for verdict in verdicts):
            return None
        relevant.update(name for name, verdict in zip(names, verdicts, strict=True) if verdict.relevant)
    return relevant


def _joined(heading: str, items: Iterable[str]) -> str:
    return " ".join([heading, *items])


#: What her state is of, which a turn bears on or not. It was judged by the state itself, whose figures are others each turn: read
#: anew each time, 0.8 to 1.1 s of every typed turn (LIVE 25 November 2026), to say whether a turn is about how she is.
_HER_STATE = ("How I am right now: my live internals, my mood, my runtime state, my sense of agency and of presence, my continuity, "
              "how much memory I am using, my health and how I am running.")

_RETENTION_FACT = ("Aura has persistent memory for interactions, facts, and goals across conversations and restarts. "
                   "A particular recollection depends on a retrieval in the permitted scope.")
_MEMORY_SCOPE = ("What I retain across conversations and restarts, what is connected to my memory, "
                 "and the difference between having memory and retrieving a specific event.")
_CAPABILITY_RECORD = ("What I can do across tasks, which abilities are available, how independently "
                      "I can solve problems, and how well my abilities have worked in practice.")

_AFFECT_MECHANISM = (
    "Aura reads her affect state and can retain which appraisal inputs changed it during a turn.",
    "Affect associated with a subject can influence how much attention it receives when it comes up again.",
    "Those records establish functional changes. They leave the nature of subjective experience open.",
)

_LONGITUDINAL_READINGS = {
    "forecasts": "How reliably I can judge myself from outcomes observed later, my self-prediction errors, and independent evidence about my reports.",
    "development": "My developmental history across sessions, what accumulated experience survives a restart, and how my current state relates to that history.",
    "perspective": "Independent measurements of whether my reported perspective holds over time, how long I have held it, and whether my answers contradict each other.",
}


def longitudinal_self_report(question: str) -> str:
    """Answer a bounded request for measured longitudinal evidence directly from its owners."""
    from core.cognition.evidence_relevance import EVIDENCE_MATCHED_FLOOR, assess_evidence_alignments
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )
    from core.self.what_she_holds_over_time import said_of_how_she_has_held

    if the_acts_asked_of_her(question) != []:
        return ""
    asked = the_questions_put_to_her(question)
    if not asked or len(asked) > 3:
        return ""
    matched = set()
    for part in asked:
        verdicts = assess_evidence_alignments(part, list(_LONGITUDINAL_READINGS.values()))
        relevant = {key for key, verdict in zip(_LONGITUDINAL_READINGS, verdicts, strict=True)
                    if verdict.measured and verdict.relevant and verdict.score is not None
                    and verdict.score >= EVIDENCE_MATCHED_FLOOR}
        if not relevant:
            return ""
        matched.update(relevant)
    sections = []
    if "perspective" in matched:
        held = said_of_how_she_has_held("Has my perspective and what I say about myself held across conversations?")
        sections.append("**My recorded perspective**\n" + "\n".join(held or [
            "I could not measure how my past answers on this subject agree with one another.",
        ]))
    if "development" in matched:
        sections.append("**Developmental history**\n" + "\n".join([_RETENTION_FACT, *_development_evidence()]))
    if "forecasts" in matched:
        sections.append("**Self-forecast checks**\n" + "\n".join(_forecast_evidence()))
    return "\n\n".join(sections)


def _forecast_evidence() -> list[str]:
    from core.runtime.service_access import resolve_self_prediction

    predictor = resolve_self_prediction()
    record = predictor.forecast_record() if predictor is not None else None
    if record is None:
        return ["No paired self-forecast outcomes have been measured in this runtime."]
    channels = record["channels"]
    return [
        f"Forecaster versus persistence over {record['paired_ticks']} paired ticks. "
        "Both were scored against the subsequent runtime observation.",
        *(f"{name}: recent forecast error {row['forecast_error']:.4g}, "
          f"no-change error {row['persistence_error']:.4g}"
          for name, row in channels.items()),
        "These are operational measurements independent of the language model's reply.",
    ]


def _development_evidence() -> list[str]:
    from core.ontogeny.lifetime import last_reading
    from core.runtime.service_access import optional_service

    reading = last_reading()
    lines = ["No developmental reading is available in this runtime yet."] if reading is None else [
        f"Developmental reservoir: {reading.steps:,} state updates carried in era {reading.era}.",
        f"Latest observation's novelty relative to the kept state: {reading.novelty:.3g}.",
        "The update count measures accumulated state updates, with an era boundary when the reservoir was reset.",
    ]
    executive = optional_service("executive_core")
    if executive is not None:
        deferred, observed = executive.reentry_decision_evidence()
        if observed:
            lines.append(
                f"Executive decision receipts: {deferred} of {observed} recent decisions in this session "
                "were deferrals that required obligations restored from an earlier session."
            )
    return lines


def _retention_evidence() -> list[str]:
    from core.runtime.service_access import resolve_memory_facade

    engine = resolve_memory_facade()
    status = getattr(engine, "get_status", None)
    lines = []
    observed = status() if callable(status) else None
    if isinstance(observed, Mapping):
        stores = [name for name, value in observed.items() if value is True]
        if stores:
            lines.append("Memory stores wired in this runtime: " + ", ".join(sorted(stores)) + ".")
        if isinstance(committed := observed.get("last_commit"), str) and committed:
            lines.append(f"The memory facade last recorded a commit at {committed}.")
    return lines


def _capability_record() -> list[str]:
    from core.cognition.what_she_can_do import SKILL, feeds, what_she_can_do

    cards = what_she_can_do()
    catalogue = tuple(cards.values())
    if not catalogue:
        return []
    registered = Counter(item.sort for item in catalogue)
    available = sum(item.usable is True for item in catalogue if item.sort == SKILL)
    checks = [item.how_it_does() for item in catalogue]
    attempts = sum(check.of for check in checks)
    output = [
        "Registered capabilities: " + ", ".join(f"{count} ({kind})" for kind, count in sorted(registered.items())) + ".",
        f"{available} registered skills currently meet their reported requirements.",
    ]
    if attempts:
        output.append(f"Owned invocation history includes {sum(check.good for check in checks)} measured successes "
                      f"in {attempts} assessed uses of listed capabilities.")
    connections = feeds(cards)
    if connections:
        output.append(f"The declarations contain {sum(map(len, connections.values()))} typed connections "
                      "between the output of one ability and a required input of another. "
                      "The planner still checks the actual input and type before use.")
        for source, destinations in tuple(connections.items())[:3]:
            targets = ", ".join(cards[target].name for target in destinations[:3])
            output.append(f"Declared connection from {cards[source].name} to {targets}.")
    return output


async def inject_operational_self_context(objective: str = "") -> str:
    """Inject the identity contract: live, truthful self context for the voice.

    This block is how the substrate and the voice stay one entity. It carries
    (1) substrate facts, (2) the verified capability inventory plus the live
    skill registry, (3) live internals — all evidence-bounded: runtime
    telemetry, not proof of private qualia, literal personhood, or proven
    consciousness. Each goes in where the turn bears on it (see the module's
    docstring). It says what is so; it does not tell her what to do.

    Returns formatted operational-self context block if available, empty string otherwise.
    """
    from core.conversation.chat_preflight import (
        _ARCHITECTURAL_CAPACITIES,
        _CHAT_PREFLIGHT_RECOVERABLE_ERRORS,
        _SUBSTRATE_FACTS,
        MAX_OPERATIONAL_SELF_CONTEXT_CHARS,
        _emit_chat_fault,
        _live_capability_affordance_block,
        _live_internals_summary,
        _reference_corpus_summary,
        _safe_truncated_text,
    )

    try:
        from core.consciousness.unified_self import get_unified_self

        # Read by her encoder, off the loop: nothing else of the turn goes on while the loop is held.
        bears = await asyncio.to_thread(what_of_herself_bears, objective, {
            "state": _HER_STATE,
            **_LONGITUDINAL_READINGS,
            "what_i_am": _joined("What I am:", _SUBSTRATE_FACTS),
            "capacities": _CAPABILITY_RECORD,
            "retention": _MEMORY_SCOPE,
            "what_i_can_do_now": "What I can do right now: the capabilities and tools I have available this turn, "
                                 "and acting with them on what is asked.",
        })

        def wanted(part: str) -> bool:
            return bears is None or part in bears

        async def collect(read: Callable[[], list[str]], stage: str) -> list[str]:
            try:
                return await asyncio.to_thread(read)
            except _CHAT_PREFLIGHT_RECOVERABLE_ERRORS as exc:
                _emit_chat_fault(exc, action="kept the other available self evidence",
                                 severity="degraded", stage=stage)
                return []

        reference = await collect(lambda: _reference_corpus_summary(objective), "operational_self_context.reference")
        if bears is not None and not bears and not reference:
            return ""
        lines = ["[Operational Self Context]"]
        if wanted("what_i_am") or wanted("capacities"):
            lines += ["", "What I am:", *(f"  • {fact}" for fact in _SUBSTRATE_FACTS)]
        if wanted("what_i_am") or wanted("state"):
            lines += ["", "How affect works:", *(f"  • {fact}" for fact in _AFFECT_MECHANISM)]
        if wanted("what_i_am") or wanted("capacities") or wanted("development") or wanted("retention"):
            retention = await collect(_retention_evidence, "operational_self_context.retention")
            lines += ["", "Memory and retrieval:", *(f"  • {item}" for item in (_RETENTION_FACT, *retention))]
        self_state = None
        if wanted("state") or wanted("what_i_am"):
            try:
                self_state = (await get_unified_self()).get_state()
            except _CHAT_PREFLIGHT_RECOVERABLE_ERRORS as exc:
                _emit_chat_fault(exc, action="kept the other available self evidence",
                                 severity="degraded", stage="operational_self_context.unified_state")
        if wanted("state") and self_state is not None:
            lines += [f"Name: {self_state.name}", f"Runtime state: {self_state.current_state.value}",
                      f"Mood: {self_state.current_mood}", f"Functional agency signal: {self_state.sense_of_agency:.0%}",
                      f"Functional presence signal: {self_state.sense_of_presence:.0%}",
                      f"Continuity: {self_state.continuity:.0%}",
                      "Evidence boundary: this is live runtime telemetry, "
                      "not proof of private qualia, literal personhood, or proven consciousness."]
        if wanted("forecasts"):
            forecasts = await collect(_forecast_evidence, "operational_self_context.forecasts")
            lines += ["", "Measured self-forecast outcomes:", *(f"  • {item}" for item in forecasts)]
        if wanted("development"):
            development = await collect(_development_evidence, "operational_self_context.development")
            lines += ["", "Developmental history:", *(f"  • {item}" for item in development)]
        if wanted("perspective"):
            from core.self.what_she_holds_over_time import said_of_how_she_has_held

            held = await collect(lambda: said_of_how_she_has_held(objective), "operational_self_context.perspective")
            if held or bears is not None:
                lines += ["", "How what I say of myself has held:",
                          *(f"  • {item}" for item in held or ["Nothing of what I have said of this is kept yet."])]
        if wanted("capacities"):
            catalogue = await collect(_capability_record, "operational_self_context.catalogue")
            lines += ["", "Architectural capacities (current availability is listed separately):",
                      *(f"  • {capability}" for capability in _ARCHITECTURAL_CAPACITIES),
                      *(f"  • {item}" for item in catalogue)]
        if wanted("what_i_can_do_now"):
            affordance_block = await asyncio.to_thread(_live_capability_affordance_block, objective)
            lines += ["", "Current actionable affordances:"]
            if affordance_block:
                lines.extend(f"  {line}" for line in affordance_block.splitlines())
            else:
                lines.append("  The live capability catalog is unavailable for this turn.")

        if reference:
            lines.append("")
            lines.append("Passages returned from my offline reference corpus on this turn:")
            lines.extend(f"  • {item}" for item in reference)

        if wanted("state"):
            internals = await collect(_live_internals_summary, "operational_self_context.internals")
            if internals:
                lines += ["", "Current internals (live):", *(f"  • {item}" for item in internals)]

        if wanted("what_i_am") and self_state is not None and self_state.identity_commitments:
            lines += ["", "My commitments in this conversation:",
                      *(f"  • {commitment}" for commitment in self_state.identity_commitments[:3])]

        lines.append("[End operational self context]")

        return _safe_truncated_text(
            "\n".join(lines) + "\n\n",
            max_chars=MAX_OPERATIONAL_SELF_CONTEXT_CHARS,
        )

    except _CHAT_PREFLIGHT_RECOVERABLE_ERRORS as exc:
        _emit_chat_fault(
            exc,
            action="continued without operational self context",
            severity="degraded",
            stage="operational_self_context.inject",
        )
        return ""


__all__: list[Any] = ["inject_operational_self_context", "what_of_herself_bears"]
