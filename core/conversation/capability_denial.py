"""She should not deny a capability the registry says she has.

LIVE 2026-08-17: "how many python files live in core/introspection?" was
answered "I don't have file system access or the ability to count files in a
directory." Eight filesystem-capable skills are registered and enabled at that
moment — file_operation, computer_use, desktop_task, os_automation,
os_manipulation, run_code, code_repl, improve_own_code — and the same question
phrased "are in" instead of "live in" was answered exactly, with filenames.

A wrong denial is worse than a wrong attempt. It teaches the person that the
product cannot do something it can do, and they stop asking. That is the
failure Bryan named: "Last thing we want is for me or someone else to have her
try to do something only to find out she cant do it."

The check is against the REGISTRY, not against a list of things I believe she
can do. Skills register themselves; this reads what registered. When the
registry is empty or unreadable the answer is "no opinion" rather than an
assumption in either direction — claiming a capability she lacks would be the
same defect pointing the other way.

A denial can also be true. LIVE 18 December 2026 a false one was served because
this check was skipped for replies that carried a delivery proof, which is most
of them. Run on every reply, it has to leave standing what the turn bears out:
"I can't read your screen right now — the capture was refused" is a report.
`refuted_by_this_turn` reads that from the turn's own record.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from core.runtime.errors import record_degradation
from core.self.denial_scope import denied_span
from core.utils.reading_form import as_read

logger = logging.getLogger("Aura.CapabilityDenial")

__all__ = [
    "CapabilityDenial",
    "denied_registered_capabilities",
    "held_to_the_registry",
    "refuted_by_this_turn",
    "without_false_denials",
]

_READ_ERRORS = (ImportError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError)

#: A denial of ability, not a refusal on principle. "I won't help with that"
#: and "I'd rather not" are choices and must not be overridden here.
#:
#: ``act`` marks the forms that say a thing could not be done ("I can't read
#: it"), which a turn that tried it and failed may truly say. The others deny
#: having it at all ("I don't have access"), which an attempt does not bear out.
_DENIAL_RE = re.compile(
    r"\b(?:"
    r"(?P<act>"
    r"i\s+(?:can'?t|cannot|am\s+unable\s+to)\s+"
    # "I'm not able to change my own code" and "I don't have memory of past
    # conversations" are denials in the ordinary register, and neither said
    # "cannot" or "ability". A denial the detector cannot read is a denial
    # nothing checks against the registry.
    r"|i\s*(?:'m|\s+am)\s+not\s+(?:able|allowed|permitted|capable)"
    r"|(?:no|nope)[.,]\s+i\s+(?:can'?t|cannot)"
    r")"
    # Words sit between "have" and the noun in the sentence that motivated
    # this: "I don't have FILE SYSTEM access". Requiring them to be adjacent
    # made the check miss its own live case.
    r"|i\s+(?:do\s+not|don'?t)\s+have\s+(?:\w+\s+){0,3}?"
    r"(?:ability|access|capability|means|way|permission)"
    r"|i\s+have\s+no\s+(?:access|ability|way|means)"
    r"|(?:that\s+)?(?:is|'s)\s+(?:not\s+something|beyond)\s+i\s+can"
    r"|i\s+(?:do\s+not|don'?t)\s+have\s+(?:any\s+)?"
    r"(?:memory|memories|access|tools?|the\s+tools?)"
    r"|i\s+(?:do\s+not|don'?t)\s+(?:actually\s+)?"
    r"(?:have|possess|retain|keep)\s+(?:\w+\s+){0,2}?(?:memory|memories)"
    r"|(?:no|nope)[.,]\s+i\s+(?:do\s+not|don'?t)"
    r")",
    re.IGNORECASE,
)

#: Where one sentence of a reply ends. A closing bracket or quotation mark goes
#: with the sentence it closes, so a note in brackets is not read as one
#: sentence with the answer that follows it.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][)\]\"'])\s+|\n+")

_EPISTEMIC_SCOPE_RE = re.compile(
    r"^(?:guarantee|promise|ensure|certify|verify|know\s+for\s+certain)\b",
    re.IGNORECASE,
)


def _denied_clauses(sentence: str) -> list[str]:
    """The clauses of ``sentence`` that deny an ability, each from its denial to its end."""

    return [denied.clause for denied in _denials_in(sentence)]


class _Denied(NamedTuple):
    """One clause that denies an ability."""

    clause: str
    #: It says what came of something, and does not deny having the ability at all.
    report: bool
    #: The ability is what it denies, and not a word describing what it denies.
    whole: bool


def _only_describes_what_is_denied(sentence: str, denial: re.Match[str]) -> bool:
    """Whether the noun ``denial`` ends on belongs to another noun, which is the thing denied.

    "I don't have grounded memory evidence for that" denies evidence, and is
    the honest thing to say where there is none; the pattern stops at "memory".
    Read from the parse her other readers of grammar share. Until that parser
    is loaded the noun is taken for what is denied.
    """
    from core.language.english_grammar import parse

    parsed = parse(sentence)
    if parsed is None:
        return False
    last = next((word for word in parsed if word.idx < denial.end() <= word.idx + len(word)), None)
    if last is None or last.dep_ != "compound" or last.head.i < last.i:
        return False
    # "memory tools" and "memory capabilities" are still an ability denied.
    return _DENIAL_RE.fullmatch(f"I don't have {last.head.lemma_}") is None


def _denials_in(
    sentence: str, quoted: Callable[[int, int], bool] | None = None
) -> list[_Denied]:
    """Each clause that denies an ability, and what kind of denial it is.

    A denial ``quoted`` places inside quotation marks or code is somebody's
    words being shown, and is not hers.

    ``I cannot guarantee perfect recall`` limits fidelity; it does not deny the
    memory capability. The prior detector matched only ``I cannot`` and then
    used ``recall`` elsewhere in the sentence as the subject, causing a truthful
    caveat to be replaced with a claim that the capability never fails. A later
    explicit denial in the same sentence still counts.

    Only the denied clause is read for its subject. LIVE 2026-09-16: "I'd
    rather flag that than repeat a number I can't verify", in a sentence that
    also said "largest file", became a status line about the filesystem.
    """

    clauses: list[_Denied] = []
    for match in _DENIAL_RE.finditer(sentence):
        suffix = sentence[match.end() :].lstrip()
        if _EPISTEMIC_SCOPE_RE.match(suffix):
            continue
        if quoted is not None and quoted(*match.span()):
            continue
        act = match.group("act") is not None
        whole = act or not _only_describes_what_is_denied(sentence, match)
        clauses.append(_Denied(denied_span(sentence, match), report=act or not whole, whole=whole))
    return clauses


def _contains_operational_denial(sentence: str) -> bool:
    return bool(_denied_clauses(sentence))

#: Subject → the concrete thing being denied. Each maps to whichever registered
#: skills could actually do it; the mapping is by capability, not by name, so a
#: renamed skill does not silently empty a row.
_DENIAL_SUBJECTS: tuple[tuple[Any, str, tuple[str, ...]], ...] = (
    (
        re.compile(
            r"\b(?:file\s?system|file\s+access|files?\b|directory|directories|folder)",
            re.IGNORECASE,
        ),
        "read the filesystem",
        ("file_operation", "computer_use", "desktop_task", "run_code", "code_repl"),
    ),
    (
        re.compile(r"\b(?:run|execute|write)\s+(?:code|python|a\s+script)", re.IGNORECASE),
        "run code",
        ("run_code", "code_repl", "improve_own_code"),
    ),
    (
        re.compile(r"\b(?:search\s+the\s+web|web\s+search|browse|internet|online)", re.IGNORECASE),
        "search the web",
        ("web_search", "sovereign_browser", "free_search", "grounded_search"),
    ),
    (
        re.compile(r"\b(?:screen|display|what.{0,12}on\s+(?:my|the)\s+screen)", re.IGNORECASE),
        "read the screen",
        ("computer_use", "desktop_task", "os_manipulation"),
    ),
    (
        re.compile(r"\bclipboard\b", re.IGNORECASE),
        "use the clipboard",
        ("os_automation", "computer_use", "desktop_task"),
    ),
    # LIVE 2026-08-18: "can you modify your own source code? yes or no, then
    # explain." -> "No. I can run code and report what it actually printed."
    # improve_own_code, self_repair and auto_refactor were registered and
    # enabled, and the recursive self-improve path has a proof. The table held
    # five subjects and none of them was this one, so the flagship capability
    # could be denied without anything noticing.
    (
        re.compile(
            r"\b(?:modify|change|edit|rewrite|refactor|improve|update)\b"
            r"[^.?!]{0,30}\b(?:my|your|its|her|own)\b[^.?!]{0,20}"
            r"\b(?:code|source|codebase|implementation|self)\b"
            r"|\bself[- ]modif\w*|\bself[- ]improv\w*|\brewrite\s+myself\b",
            re.IGNORECASE,
        ),
        "modify her own code",
        ("improve_own_code", "self_repair", "self_improvement", "auto_refactor"),
    ),
    (
        re.compile(
            r"\b(?:remember|recall|memor(?:y|ies|ise|ize)|forget|retain)\b",
            re.IGNORECASE,
        ),
        "use her memory",
        ("memory_ops", "memory_sync", "query_beliefs", "add_belief"),
    ),
    (
        re.compile(
            r"\b(?:terminal|shell|command\s+line|bash|zsh|install\s+a?\s*package)\b",
            re.IGNORECASE,
        ),
        "use a terminal",
        ("sovereign_terminal", "run_code", "install_package"),
    ),
    (
        re.compile(
            r"\b(?:open|launch|start|quit|close)\b[^.?!]{0,20}\b(?:apps?|applications?|programs?|windows?)\b"
            r"|\b(?:click|type|keystroke|keyboard|mouse)\b",
            re.IGNORECASE,
        ),
        "control the desktop",
        ("computer_use", "desktop_task", "os_manipulation", "os_automation"),
    ),
)


@dataclass(frozen=True, slots=True)
class CapabilityDenial:
    """A denial the registry contradicts."""

    subject: str
    sentence: str
    skills: tuple[str, ...]
    #: The subject is a skill's own name, not a verb phrase. "I can web
    #: interlocutor" was served live (2026-09-16); a name is not a predicate.
    named_skill: bool = False
    #: It denies having the capability at all, and not only that an act of it
    #: could be done.
    standing: bool = False
    #: The ability itself is what the sentence denies. "I can't find it" holds
    #: a word of `find_in_source`, and "I have no memory evidence" a word of memory.
    named_in_full: bool = True
    #: Where her record of what she has done contradicts it: what she was asked
    #: in the words of that request, and what she said it came to.
    done: str = ""


def _enabled_skill_names(engine: Any) -> set[str]:
    try:
        skills = getattr(engine, "skills", None) or {}
        names: set[str] = set()
        for name, meta in skills.items():
            if getattr(meta, "enabled", True):
                names.add(str(name))
        return names
    except (AttributeError, TypeError, ValueError):
        return set()


def denied_registered_capabilities(
    reply: Any, engine: Any = None
) -> tuple[CapabilityDenial, ...]:
    """Denials in this reply that the live registry contradicts."""

    text = str(reply or "")
    if not text.strip():
        return ()
    # Read with typographic marks folded, character for character, so each
    # sentence can still be cut from the reply as she wrote it. She writes
    # "don’t", and a pattern spelled "don't" does not match that.
    read = as_read(text)
    # Before the registry is opened: a spoken clause is checked as it forms, and
    # opening a cold catalog for one that denies nothing held the first word
    # back by two seconds.
    if not _DENIAL_RE.search(read):
        return ()
    if engine is None:
        try:
            from core.self.capability_sources import catalog_engine

            engine = catalog_engine()
        except (ImportError, RuntimeError, TypeError, ValueError):
            return ()
    available = _enabled_skill_names(engine)
    if not available:
        return ()  # nothing registered: no opinion, rather than an assumption

    from core.conversation.request_coverage import protected_reply_material

    protected = protected_reply_material(read)
    found: list[CapabilityDenial] = []
    for start, end in _sentence_spans(read):
        sentence = text[start:end]
        denials = _denials_in(
            read[start:end], lambda low, high, at=start: protected(at + low, at + high)
        )
        denied = " ".join(denial.clause for denial in denials)
        if not denied:
            continue
        standing = any(not denial.report for denial in denials)
        whole = any(denial.whole for denial in denials)
        claimed = False
        for pattern, subject, skills in _DENIAL_SUBJECTS:
            if not pattern.search(denied):
                continue
            present = tuple(sorted(s for s in skills if s in available))
            if present:
                found.append(
                    CapabilityDenial(
                        subject=subject,
                        sentence=sentence.strip(),
                        skills=present,
                        standing=standing,
                        named_in_full=whole,
                    )
                )
                claimed = True
                break
        if claimed:
            continue
        # Nothing in the table matched, which says nothing about whether the
        # capability exists — the table is a list somebody maintains, and the
        # registry is what the build actually has. Every skill describes
        # itself; a denial that names one of them is a denial of a real
        # capability, and a skill added tomorrow is covered by the same
        # mechanism with nothing to re-wire here.
        for mention in _registry_mentions(denied, engine):
            if mention.skill not in available:
                continue
            found.append(
                CapabilityDenial(
                    subject=mention.skill.replace("_", " "),
                    sentence=sentence.strip(),
                    skills=(mention.skill,),
                    named_skill=True,
                    standing=standing,
                    named_in_full=whole and _named_in_full(mention, denied),
                )
            )
            claimed = True
            break
        if claimed and found[-1].named_in_full:
            continue
        # What she has done is the other record of what she can do. A request
        # is asked in its own words, and the skill that carried it out is named
        # in none of them: "play a game against Stockfish" was done by
        # computer_use. LIVE 20 December 2026 that denial was tied to memory_ops
        # by one word, too little to take it out, and so it was served. Her
        # record names the act whole, and is asked where the registry does not.
        for denial in denials:
            done = _done_before(denial.clause, available)
            if done is not None:
                if claimed:
                    found.pop()
                found.append(
                    CapabilityDenial(
                        subject=done.asked,
                        sentence=sentence.strip(),
                        skills=done.tools,
                        standing=standing,
                        named_in_full=True,
                        done=f"{done.asked} {_its_first_sentence(done.said)}".strip(),
                    )
                )
                break
    return tuple(found)


def _its_first_sentence(text: str) -> str:
    """What a record says first, which is what it came to; the rest is its detail."""
    from core.language.english_grammar import parse

    parsed = parse(text) if text.strip() else None
    return next(iter(parsed.sents)).text.strip() if parsed is not None else ""


def _done_before(clause: str, available: set[str]) -> Any:
    """The newest thing she carried out, by a skill that is here now, whose request names the act ``clause`` denies whole."""
    from core.conversation.our_shared_past import owner_profile_available

    if not owner_profile_available():
        return None
    try:
        from core.agency.intention_loop import open_intention_loop
        from core.language.what_she_is_asked_to_do import act_named_in

        record = open_intention_loop()
        for done in record.carried_out() if record is not None else ():
            tools = tuple(tool for tool in done.tools if tool in available)
            if tools and act_named_in(clause, done.asked):
                return replace(done, tools=tools)
    except _READ_ERRORS as exc:
        record_degradation("capability_denial", exc, severity="info",
                           action="the denial was held to the registry alone; her record of what she has done was not read")
    return None


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for boundary in _SENTENCE_END_RE.finditer(text):
        spans.append((start, boundary.start()))
        start = boundary.end()
    spans.append((start, len(text)))
    return [(low, high) for low, high in spans if text[low:high].strip()]


def _named_in_full(mention: Any, denied: str) -> bool:
    """Whether the clause holds every word of the skill's name, and is tied to it by more than one word.

    MEASURED 18 December 2026 on 89 replies in the test suite: 48 were matched
    through a skill's vocabulary and not through a subject above, most of them
    by one common word. "I can't find it" was read as denying find_in_source
    and "I can't run that" as denying how_i_am_running.
    """
    try:
        from core.self.capability_lexicon import capability_name_words, content_words
    except ImportError:
        return False
    name = capability_name_words(mention.skill)
    return bool(name) and name <= content_words(denied) and len(set(mention.matched)) > 1


def _the_turns_record() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What this turn tried, and what it found could not be done, each by the name it was recorded under."""
    from core.conversation.failure_context import active_failure_ledger
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.conversation.turn_evidence_custody import (
        turn_capability_availability,
        turn_sensory_evidence,
        turn_transcript,
    )

    tried: list[str] = []
    stopped: list[str] = []
    for receipt in turn_tool_receipts():
        (tried if receipt.get("ok") else stopped).append(str(receipt.get("tool") or ""))
    for reading in turn_sensory_evidence():
        (tried if reading.get("ok") else stopped).append(str(reading.get("channel") or ""))
    for seen in turn_capability_availability():
        if not seen.get("available"):
            stopped.append(str(seen.get("capability") or ""))
    ledger = active_failure_ledger()
    if ledger is not None:
        stopped.extend(failure.capability for failure in ledger.records)
    if turn_transcript() is not None:
        # Their conversation was read back for this turn, so what she says she
        # cannot recall of it is what the reading came to.
        tried.append("memory")
    return tuple(filter(None, tried)), tuple(filter(None, stopped))


def _is_about(name: str, denial: CapabilityDenial) -> bool:
    """Whether what was recorded under ``name`` is the capability ``denial`` denies."""
    from core.self.capability_lexicon import capability_name_words

    words = capability_name_words(name)
    if words and any(words <= capability_name_words(skill) for skill in denial.skills):
        return True
    spoken = re.sub(r"[_.:/-]+", " ", name)
    return any(
        pattern.search(spoken)
        for pattern, subject, _skills in _DENIAL_SUBJECTS
        if subject == denial.subject and not denial.named_skill
    )


def _none_can_work_now(skills: Iterable[str], engine: Any) -> bool:
    """Whether the catalog or the world rules out every one of ``skills`` at this moment."""
    from core.conversation.capability_preconditions import failing_preconditions

    reader = getattr(engine, "iter_tool_catalog", None)
    down: set[str] = set()
    if callable(reader):
        down = {
            str(row.get("name") or "")
            for row in reader(include_inactive=True)
            if isinstance(row, dict) and row.get("available") is False
        }
    return all(skill in down or bool(failing_preconditions(skill)) for skill in skills)


def refuted_by_this_turn(
    denials: Iterable[CapabilityDenial],
    *,
    needed: Iterable[str] = (),
    engine: Any = None,
    in_a_turn: bool = True,
) -> tuple[CapabilityDenial, ...]:
    """The denials that are false: the capability is here, and nothing about this turn bears the denial out.

    Left standing: one tied to a skill by a word or two of its vocabulary,
    unless the turn ``needed`` that skill; one whose capability this turn tried
    and could not use, or that cannot work at this moment; and "I can't" about
    something this turn did do, which says what came of it. Where no turn's
    record can be read (``in_a_turn`` false), "I can't" is always left, because
    nothing there can tell a report from a denial.
    """
    wanted = {str(name) for name in needed}
    kept = [
        denial
        for denial in denials
        if (denial.named_in_full or wanted & set(denial.skills)) and (in_a_turn or denial.standing)
    ]
    if not kept:
        return ()
    if engine is None:
        try:
            from core.self.capability_sources import catalog_engine

            engine = catalog_engine()
        except _READ_ERRORS:
            return ()
    tried, stopped = _the_turns_record() if in_a_turn else ((), ())
    return tuple(
        denial
        for denial in kept
        if not any(_is_about(name, denial) for name in stopped)
        and (denial.standing or not any(_is_about(name, denial) for name in tried))
        and not _none_can_work_now(denial.skills, engine)
    )


def without_false_denials(
    reply: Any, *, needed: Callable[[], Iterable[str]] | None = None, in_a_turn: bool = True
) -> tuple[str, tuple[CapabilityDenial, ...]]:
    """``reply`` less each sentence that falsely denies a registered capability, and those denials.

    Her code and her quotations are left as they are. ``needed`` is asked only when something was denied.
    """
    text = str(reply or "")
    denials = denied_registered_capabilities(text)
    if not denials:
        return text, ()
    from core.conversation.request_coverage import protected_reply_material
    from core.utils.text_after_removal import with_brackets_left_whole, without_spans

    refuted = refuted_by_this_turn(
        denials, needed=needed() if needed is not None else (), in_a_turn=in_a_turn
    )
    protected = protected_reply_material(text)
    removed: list[tuple[int, int]] = []
    gone: list[CapabilityDenial] = []
    for denial in refuted:
        spans = [
            match.span()
            for match in re.finditer(re.escape(denial.sentence), text)
            if not protected(*match.span())
        ]
        if spans:
            removed.extend(spans)
            gone.append(denial)
    if not gone:
        return text, ()
    return without_spans(text, with_brackets_left_whole(text, removed)), tuple(gone)


def _registry_mentions(sentence: str, engine: Any) -> tuple[Any, ...]:
    """Registered capabilities this sentence is talking about, or ()."""
    try:
        from core.self.capability_lexicon import capabilities_named_in

        return capabilities_named_in(sentence, engine)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return ()


def held_to_the_registry(reply: Any, *, served_by: str, in_a_turn: bool | None = None) -> Any:
    """``reply`` less its false denials, for a path that serves one without passing the chat route.

    The chat route checks with the question in hand and gives the registry's
    reading to her turn. A terminal, an external window, the daemon, a spoken
    turn and the window's event stream each had a way out that never asked.
    ``in_a_turn`` left out is read from whether a turn's record is open here.
    A reply that is not text, or that cannot be checked, is returned as it came.
    """
    if not isinstance(reply, str) or not reply.strip():
        return reply
    try:
        if in_a_turn is None:
            from core.conversation.turn_evidence_custody import current_turn_evidence_custody

            in_a_turn = current_turn_evidence_custody() is not None
        kept, gone = without_false_denials(reply, in_a_turn=in_a_turn)
    except _READ_ERRORS as exc:
        record_degradation(
            "capability_denial",
            exc,
            severity="warning",
            action=f"served a reply by {served_by} without holding it to the capability registry",
            enforce_failure_policy=False,
        )
        return reply
    if gone:
        logger.warning(
            "Took out a false capability denial (%s) from a reply served by %s.",
            ", ".join(denial.subject for denial in gone),
            served_by,
        )
    return kept
