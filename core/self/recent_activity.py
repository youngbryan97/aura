"""What she has actually been doing, from the record she keeps of it.

LIVE, 2026-08-20. "what's actually been the most interesting thing you've
worked on lately, and why that one rather than something else?" was answered
with an architectural interest — her own modelling of consciousness — which is
a true thing about her and not an answer to the question. She had a record of
four thousand intentions on disk, two thousand of them completed, each with a
drive, an outcome and a timestamp, and nothing read it back to her.

``queued_work`` already answers the forward half of this and refuses the
backward half outright: its matcher returns False on a past-tense question. So
"anything planned?" was grounded and "what have you been doing?" reached
nothing at all.

The window comes from the record rather than from a constant. Asked what she
has been doing lately, the honest span is the one the returned work actually
covers, and it is stated.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from core.runtime.errors import record_degradation
from core.runtime.recorded_action import recorded_action

__all__ = [
    "ActivityWindow",
    "describe_recent_activity",
    "looks_like_a_question_about_recent_activity",
    "narrate_recent_activity",
    "read_recent_activity",
]

_RECOVERABLE = (OSError, sqlite3.Error, TypeError, ValueError)

#: How many completed items to characterise. Enough to show a shape; the span
#: they cover is reported rather than assumed.
_SAMPLE = 60

#: Drives that are hers rather than something the person asked for.
_HER_OWN_DRIVES = (
    "research_cycle",
    "curiosity",
    "autonomous_initiative_loop",
    "background_reflection",
    "dream",
    "maintenance",
    "self_development",
)

def _measured_tools(actions_json: str | None) -> list[str]:
    """Use the actions stored by the executor. The planned tool name is not a receipt."""
    try:
        actions = json.loads(actions_json or "[]")
    except (TypeError, ValueError, RecursionError):
        return []
    if not isinstance(actions, list):
        return []
    return [
        step["tool_name"] for step in actions
        if isinstance(step, dict) and isinstance(step.get("tool_name"), str)
        and re.fullmatch(r"[\w.-]{1,96}", step["tool_name"])
        and recorded_action(step.get("result"), step.get("success")).succeeded is True
    ]


def _readable(value: object) -> str:
    """Text worth showing a person, or "".

    A serialised result is a record of a call, not a description of work. It
    starts with a brace or a bracket, and saying it back reads as a leak.
    """
    text = " ".join(str(value or "").strip().split())
    if len(text) <= 12:
        return ""
    if text[:1] in "{[" or text.startswith(("b'", 'b"')):
        return ""
    # An address is not a sentence. "https://api.open-meteo.com/v1/forecast?…"
    # names where she looked and says nothing about what she was doing there,
    # and read back as a bullet it is the same leak as the payload above.
    from core.intent.opaque_spans import without_opaque_spans

    if not without_opaque_spans(text).strip(" .,:;-"):
        return ""
    return _whole_sentences(text, 160)


def _whole_sentences(text: str, most: int) -> str:
    """As many whole sentences of ``text`` as fit in ``most`` characters, or "" when the first does not.

    It was cut at 160 characters wherever that fell, and the reply added its own full stop: LIVE, 10 November 2026,
    "... hopefully get you to ." Half a sentence said back reads as a sentence she meant.
    """
    if len(text) <= most:
        return text
    kept = ""
    for match in re.finditer(r"[^.!?]+[.!?]+(?=\s|$)", text):
        candidate = text[: match.end()].strip()
        if len(candidate) > most:
            break
        kept = candidate
    return kept


@dataclass(frozen=True, slots=True)
class ActivityWindow:
    """Completed work, and the span of time it covers."""

    completed: int = 0
    failed: int = 0
    span_seconds: float = 0.0
    tools: tuple[tuple[str, int], ...] = ()
    subjects: tuple[str, ...] = ()
    drives: tuple[tuple[str, int], ...] = field(default=())
    for_them: int = 0
    her_own: int = 0
    #: How many were finished before she last woke, and how long ago she woke.
    before_waking: int = 0
    woke_seconds_ago: float = 0.0
    # "completed" is the intention lifecycle count. A separate count records
    # how many of those rows contain at least one measured successful step.
    with_successful_step: int | None = None

    def is_empty(self) -> bool:
        return self.completed == 0 and self.failed == 0


def _database() -> Path | None:
    try:
        from core.config import config

        path = Path(config.paths.data_dir) / "memory" / "intention_loop.db"
    # not a failure: a path that is not there, or not readable, is the answer.
    except _RECOVERABLE:
        return None
    return path if path.is_file() else None


def _woke_at() -> float:
    """When this process started, which is when she last woke; 0.0 when it cannot be read.

    LIVE 13 November 2026: three minutes after a restart she said she had read her email and Reddit "since waking".
    Her record held both, from her run before, and said only "in the last 90 minutes".
    """
    try:
        import os

        from core.runtime.resource_psutil import Process

        return float(Process(os.getpid()).create_time())
    # not a failure: without it the record names no waking, as it did before.
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        return 0.0


def _humanise(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 5400:
        return f"{max(1, int(round(seconds / 60)))} minutes"
    if seconds < 172_800:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds / 86_400:.1f} days"


def read_recent_activity(
    limit: int = _SAMPLE, *, since_seconds: float | None = None
) -> ActivityWindow:
    """The most recent completed work, and what it was.

    Read-only, so a chat turn can never write to the record it is describing.

    `since_seconds` bounds it to what a person actually asked about. LIVE,
    2026-08-27: "of everything I've thrown at you in the last hour or so, what
    did you actually do well?" came back with several days of work, because the
    record was read by COUNT and the window in the sentence was never read.
    """
    path = _database()
    if path is None:
        return ActivityWindow()
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
    except _RECOVERABLE as exc:
        record_degradation(
            "self.recent_activity",
            exc,
            severity="debug",
            action="left the activity question to the model",
            enforce_failure_policy=False,
        )
        return ActivityWindow()
    try:
        floor = 0.0
        if since_seconds and since_seconds > 0:
            floor = max(0.0, time.time() - float(since_seconds))
        columns = {item[1] for item in connection.execute("PRAGMA table_info(intentions)")}
        actions = "CASE WHEN length(actions_json) <= 262144 THEN actions_json END" if "actions_json" in columns else "NULL"
        rows = connection.execute(
            f"SELECT drive, status, completed_at, actual_outcome, {actions} "
            "FROM intentions WHERE completed_at > ? AND completed_at <= ? AND status IN ('completed', 'failed') "
            "ORDER BY completed_at DESC LIMIT ?",
            (floor, time.time(), max(1, int(limit))),
        ).fetchall()
    except _RECOVERABLE as exc:
        record_degradation(
            "self.recent_activity",
            exc,
            severity="debug",
            action="left the activity question to the model",
            enforce_failure_policy=False,
        )
        return ActivityWindow()
    finally:
        connection.close()

    if not rows:
        return ActivityWindow()

    with_successful_step = 0
    completed = failed = for_them = her_own = before_waking = 0
    woke = _woke_at()
    tools: Counter[str] = Counter()
    drives: Counter[str] = Counter()
    subjects: list[str] = []
    newest = time.time()
    oldest = newest

    for drive, status, done_at, outcome, actions_json in rows:
        stamp = float(done_at or 0.0)
        oldest = min(oldest, stamp)
        state = str(status or "").strip().lower()
        if state == "completed":
            completed += 1
        elif state == "failed":
            failed += 1
        else:
            continue
        before_waking += int(stamp < woke)
        # A failed intention's outcome is the error it hit, not work she did.
        # Naming those made "the ones worth naming" read as a fault list:
        # "Reddit inbox unavailable; login required, blocked, or provider
        # validation failed."
        naming = state == "completed"
        drive_name = str(drive or "").strip().lower()
        drives[drive_name or "unattributed"] += 1
        # A turn a person started is written down in their words. LIVE, 10 November 2026: an intention under
        # "response_generation_user" held Bryan's message, its outcome a serialised result, and his message came back
        # as one of "the ones worth naming" among the things she finished.
        from_a_person = drive_name == "user" or drive_name.endswith("_user")
        if drive_name in _HER_OWN_DRIVES:
            her_own += 1
        elif from_a_person:
            for_them += 1
        if not naming:
            continue
        measured = _measured_tools(actions_json)
        if measured:
            with_successful_step += 1
            tools.update(measured)
        # Never promote the words of the intention to an observed effect.
        # Preserve older reported observations only as such.
        subject = _readable(outcome) if measured or actions_json is None else ""
        if subject and subject not in subjects:
            subjects.append(subject)

    return ActivityWindow(
        completed=completed,
        with_successful_step=with_successful_step,
        failed=failed,
        span_seconds=max(0.0, newest - oldest),
        tools=tuple(tools.most_common(6)),
        subjects=tuple(subjects[:6]),
        drives=tuple(drives.most_common(6)),
        for_them=for_them,
        her_own=her_own,
        before_waking=before_waking,
        woke_seconds_ago=max(0.0, time.time() - woke) if woke else 0.0,
    )


def describe_recent_activity(window: ActivityWindow | None = None) -> str:
    """The record as sentences, or "" when there is nothing recorded."""
    reading = window if window is not None else read_recent_activity()
    if reading is None or reading.is_empty():
        return ""

    lines: list[str] = []
    span = _humanise(reading.span_seconds) if reading.span_seconds > 0 else ""
    head = f"{reading.completed} pieces of work finished"
    if reading.with_successful_step is not None:
        head = (f"{reading.completed} intentions marked complete, "
                f"{reading.with_successful_step} with at least one successful tool return")
    if span:
        head += f" in the last {span}"
    if reading.failed:
        head += f", and {reading.failed} that failed"
    if reading.before_waking:
        share = "all of it" if reading.before_waking >= reading.completed + reading.failed else f"{reading.before_waking} of it"
        head += f"; {share} before I last woke, {_humanise(reading.woke_seconds_ago)} ago"
    lines.append(head + ".")

    attributed = reading.for_them + reading.her_own
    if attributed:
        lines.append(
            f"Of {reading.completed + reading.failed} recorded, "
            f"{reading.for_them} came from something they asked for and "
            f"{reading.her_own} were mine."
        )
    if reading.tools:
        used = ", ".join(f"{name} ({count})" for name, count in reading.tools)
        lines.append(f"What I actually ran: {used}.")
    if reading.subjects:
        lines.append("Reported observations from the record")
        lines.extend(f"- {subject}" for subject in reading.subjects)
    return "\n".join(lines)


#: Asking what she has been doing, in the tenses people use for it.
_ASKS_RECENT_ACTIVITY = re.compile(
    r"\b(?:"
    r"what\s+(?:have|hav)\s+you\s+been\s+(?:doing|working|up\s+to)"
    r"|what\s+(?:did|d\s*id)\s+you\s+(?:do|work\s+on|get\s+(?:up\s+to|done))"
    r"|what\s+you\s+been\s+(?:doing|up\s+to)"
    r"|(?:you\s+)?(?:worked|been\s+working)\s+on\s+(?:lately|recently|today|this\s+week)"
    r"|been\s+busy"
    r"|(?:what|anything)\s+(?:have\s+you|you\s+have)\s+(?:done|finished|worked\s+on)"
    r"|how\s+(?:has|was)\s+your\s+(?:day|night|week)"
    r"|keeping\s+yourself\s+busy"
    r")",
    re.IGNORECASE,
)

#: A question about her, not about the person or a third party.
# "you" in a sentence has a word on one side of it; the pronoun alone decided
# this eight times (formed constraint: a token is not a decision).
_ABOUT_HER = re.compile(
    r"(?:(?<=\w\s)\byou(?:r|rself|'ve|ve)?\b|\byou(?:r|rself|'ve|ve)?\b(?=\s+\w))",
    re.IGNORECASE,
)

#: Asked with the subject left out. "been busy?" carries no "you" and is
#: addressed to nobody else, so requiring the pronoun lost the shortest and
#: most natural way of asking.
_ELLIPTICAL = re.compile(
    r"^\s*(?:so\s+|and\s+|well\s+)?(?:been\s+busy|keeping\s+busy|busy\s+night|"
    r"busy\s+day|much\s+done)\s*[?.!]?\s*$",
    re.IGNORECASE,
)


def looks_like_a_question_about_recent_activity(prompt: object) -> bool:
    """True when the turn asks what she has been doing.

    Deliberately narrow. "what have you been doing" is the question; "what do
    you do" is about capability and belongs to a different reading.
    """
    text = str(prompt or "")
    if not text.strip():
        return False
    if _ELLIPTICAL.match(text):
        return True
    if not _ABOUT_HER.search(text):
        return False
    return bool(_ASKS_RECENT_ACTIVITY.search(text))


def narrate_recent_activity(window: ActivityWindow | None = None) -> str:
    """The same record, said rather than displayed.

    Two renderings because there are two readers. The block form goes into a
    prompt, where headings and bullets are how evidence is separated from
    everything else around it. Served straight to a person who asked what she
    had been up to tonight, that same block reads as a status page — the
    right facts in the wrong voice, which is its own kind of wrong answer.
    """
    reading = window if window is not None else read_recent_activity()
    if reading is None or reading.is_empty():
        return ""

    span = _humanise(reading.span_seconds) if reading.span_seconds > 0 else ""
    opening = f"In the last {span} I finished {reading.completed}" if span else (
        f"I have finished {reading.completed}"
    )
    opening += " things" if reading.completed != 1 else " thing"
    if reading.with_successful_step is not None:
        opening = (f"My record marks {reading.completed} intentions complete"
                   + (f" in the last {span}" if span else "")
                   + f". I can trace a successful tool return for {reading.with_successful_step} of those")
    if reading.failed:
        opening += f", and {reading.failed} of them did not work" if reading.with_successful_step is None else (
            f". Another {reading.failed} intentions failed"
        )
    sentences = [opening + "."]

    if reading.tools:
        named = [name.replace("_", " ") for name, _count in reading.tools[:3]]
        if reading.with_successful_step is not None:
            sentences.append("The successful calls included " + ", ".join(named) + ".")
        elif len(named) == 1:
            sentences.append(f"Most of that was {named[0]}.")
        else:
            sentences.append(
                "Most of that was " + ", ".join(named[:-1]) + f" and {named[-1]}."
            )

    if reading.her_own and reading.for_them:
        sentences.append(
            f"{reading.her_own} of them I started myself; {reading.for_them} came from you."
        )

    if reading.subjects:
        sentences.append("The ones worth naming: " + "; ".join(reading.subjects[:3]) + ".")
    return " ".join(sentences)
