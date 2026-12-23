"""What is true right now — the facts a language model cannot infer.

A model has no clock. Asked how it is doing, it will reach for the most
plausible sentence a person might say, and plausible sentences are full of
scenery: the sun is up, it has been a long week, yesterday was busier. Observed
live 2026-07-27 at 00:30 local, unprompted:

    "The sun's up but I'm not sure it will be warm today — there are clouds
     gathering in the east. In here, it feels quiet compared to yesterday."

It was the middle of the night. She has no window, and nothing in the prompt
path had ever told her the date or the hour — the words "current date" did not
appear anywhere in the conversation prompt builders. So this was not dishonesty
and not a lapse she could have caught: she was asked about the present and had
no present to report, so she wrote one.

The fix is to give her the present. Everything in this block is read from a
real source — the system clock, the orchestrator's own start time, the
continuity record written at her last shutdown — and it is small enough
(~500 chars) to carry on every foreground turn, including the lean profiles.

Grounding beats instruction here: a rule saying "don't invent the weather"
still leaves the question unanswerable. Telling her it is 00:41 on a Sunday
lets her answer it truthfully, and the honesty clause then only has to cover
what remains genuinely outside her senses.
"""
from __future__ import annotations

import math
import time
from datetime import datetime

from core.conversation.local_calendar import nearby_calendar
from core.ontogeny.lifetime import affect_history_grounding, settled_affect_observation
from core.runtime.errors import record_degradation

_RECOVERABLE = (RuntimeError, AttributeError, TypeError, ValueError, OSError, ImportError)

PRESENT_MOMENT_HEADER = "## PRESENT MOMENT"


def _part_of_day(hour: int) -> str:
    """By the clock, not by a window — the wording says so."""
    if hour < 5:
        return "the middle of the night"
    if hour < 8:
        return "early morning"
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    if hour < 21:
        return "evening"
    return "late evening"


def _humanize(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{int(seconds)}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} hours"
    return f"{seconds / 86400:.1f} days"


def _uptime_seconds() -> float:
    try:
        from core.runtime.service_registry import get_runtime_service

        orch = get_runtime_service("orchestrator", default=None)
        for candidate in (
            getattr(orch, "start_time", None),
            getattr(getattr(orch, "status", None), "start_time", None),
        ):
            try:
                start = float(candidate or 0.0)
            except (TypeError, ValueError):
                continue
            if start > 0.0:
                return max(0.0, time.time() - start)
    except _RECOVERABLE as exc:
        record_degradation(
            "present_moment", exc, severity="info", action="omitted uptime from present moment"
        )
    return 0.0


def _continuity_line() -> str:
    """What actually survived the process boundary."""
    try:
        from core.continuity import get_continuity

        previous = get_continuity().prior_run
        if previous is None:
            return ""
        interval = _humanize(previous.gap_s)
        record = "checkpoint" if previous.checkpoint else "runtime record"
        line = (
            "- Retained continuity: this process started with a record from an earlier run. "
            f"The earlier {record} was {interval} before this start."
        )
        if previous.measured_runs is not None and previous.measured_uptime_s is not None:
            runs = "run" if previous.measured_runs == 1 else "runs"
            line += (
                f" The verified record covers {_humanize(previous.measured_uptime_s)} "
                f"of activity across {previous.measured_runs} earlier {runs}."
            )
        return line
    except _RECOVERABLE as exc:
        record_degradation(
            "present_moment", exc, severity="info", action="omitted continuity from present moment"
        )
        return ""


def _restored_state_line() -> str:
    """Name recovered state from the repository's own startup read."""
    from core.runtime.service_access import resolve_state_repository

    try:
        restored = getattr(resolve_state_repository(), "restored_state", None)
        if restored is None:
            return ""
        stamp = datetime.fromtimestamp(restored.recorded_at).astimezone().isoformat(timespec="seconds")
    except (*_RECOVERABLE, OverflowError) as exc:
        record_degradation("present_moment", exc, severity="info", action="left the recovery record out of this turn")
        return ""
    affect = restored.affect_fields & {"valence", "arousal", "curiosity", "engagement"}
    details = " It included saved " + ", ".join(sorted(affect)) + "." if affect else ""
    return (f"- Recovered cognitive state: version {restored.version}, recorded at {stamp}, "
            f"was loaded from the durable state log on this start.{details}")


def _doing_line() -> str:
    """What she is in the middle of on her own, and was doing last, across her starts."""
    try:
        from core.agency.her_own_time import get_her_own_time

        said = get_her_own_time().where_she_is()
    except _RECOVERABLE as exc:
        record_degradation("present_moment", exc, severity="info", action="left what she is doing out of this turn")
        return ""
    return f"- On your own: {said}." if said else ""


def _herself_line() -> str:
    """What she is called and how she is spoken of, from her own record.

    LIVE 24 November 2026, asked whether she remembered her gender, she had nothing to read it from: nothing in her
    record held it, and nothing in front of her on a turn said who she is.
    """
    try:
        from core.self.canonical_self import get_self

        identity = getattr(get_self(), "identity", None)
    except _RECOVERABLE:
        identity = None
    from core.state.aura_state import IdentityKernel

    held = identity if identity is not None else IdentityKernel()
    name = str(getattr(held, "name", "") or "").strip()
    pronouns = str(getattr(held, "pronouns", "") or IdentityKernel.pronouns).strip()
    return f"- Yourself: {name}, {pronouns}." if name and pronouns else ""


def present_moment_block(*, now: datetime | None = None) -> str:
    """A small block of things that are true at this instant.

    Every line is read, never inferred, except the part-of-day label — which is
    derived from the clock and worded as such, because a clock is not a window.
    """
    try:
        stamp = now or datetime.now().astimezone()
    except _RECOVERABLE as exc:
        record_degradation(
            "present_moment", exc, severity="warning", action="skipped present-moment grounding"
        )
        return ""

    # Readings only. The block told her to trust it over her impressions and
    # never to narrate weather she had not seen. An order is not a reading,
    # and what she may claim to have perceived is checked after she speaks.
    lines = [
        PRESENT_MOMENT_HEADER,
        f"- Clock: {stamp.strftime('%A %d %B %Y, %H:%M')} local"
        f" — {_part_of_day(stamp.hour)} by the clock.",
    ]

    if nearby := nearby_calendar(stamp.date()):
        lines.append(f"- Local calendar: {nearby}.")

    herself = _herself_line()
    if herself:
        lines.append(herself)

    uptime = _uptime_seconds()
    if uptime > 0:
        lines.append(f"- Current process uptime: {_humanize(uptime)}.")

    continuity = _continuity_line()
    if continuity:
        lines.append(continuity)

    if restored := _restored_state_line():
        lines.append(restored)

    if affect_history := affect_history_grounding(now=stamp.timestamp()):
        lines.append(f"- {affect_history}")

    doing = _doing_line()
    if doing:
        lines.append(doing)

    machine = _machine_line()
    if machine:
        lines.append(machine)

    read = _read_lately_line(stamp.timestamp())
    if read:
        lines.append(read)

    lines.append(
        "- Senses for daylight and weather: none attached (no window, camera, "
        "thermometer or weather feed)."
    )
    return "\n".join(lines)


def _machine_line() -> str:
    """The machine she runs on, as measured this instant: processor, memory, and thermal pressure where a sensor reads.

    A question about load was answered by putting a sentence of the runtime's in place of her reply, when a pattern
    over the question's words said it asked about her state (interface/routes/chat_served_answers.py, removed 17
    November 2026). The patterns caught other questions five times: a sourdough experiment, a sales analysis, her
    memory's design, a plan to test her memory, and on 17 November "Your loop should meet the fault again", each
    answered "The machine is at N% processor and M% memory right now." Read beside every turn, as the clock is, the
    numbers are hers to use when they are asked about and to leave alone when they are not.
    """
    try:
        from core.introspection.self_evidence import _load_readings

        readings = {reading.channel: reading for reading in _load_readings()}
    except (ImportError, AttributeError, RuntimeError, OSError, ValueError) as exc:
        record_degradation("present_moment", exc, severity="info", action="left the machine's load out of this turn")
        return ""
    load, thermal = readings.get("host_load"), readings.get("host_thermal")
    parts = []
    if load is not None and load.present:
        values = dict(load.value or {})
        for name, key in (("processor", "processor_percent"), ("memory", "memory_percent")):
            value = values.get(key)
            if type(value) in (int, float) and math.isfinite(value):
                parts.append(f"{name} {value:.1f}%")
    if thermal is not None and thermal.present:
        pressure = thermal.value
        if type(pressure) in (int, float) and math.isfinite(pressure):
            parts.append(f"thermal pressure {pressure:.2f} of 1")
    return f"- Machine (host hardware): {', '.join(parts)}." if parts else ""


__all__ = ["PRESENT_MOMENT_HEADER", "affect_history_grounding", "present_moment_block", "settled_affect_observation"]


#: The tail of her retained web reading last parsed, keyed by the file's size and modification time.
_READ_TAIL: dict[str, object] = {}
#: How much of the file's end is read: her searches of the last day sit in its last few hundred kilobytes.
_TAIL_BYTES = 400_000


def _read_lately_line(now: float) -> str:
    """What she read on the web in the last day, newest first: the title of each page her searches kept, and where.

    Bryan, 17 November 2026: "aura shouldnt only talk about herself. there's a whole world out there to be discussed
    and thought about". She reads the world on her own (that morning, "significant world events today" at 07:49 and
    Reuters' world page at 01:54), and none of it was in front of her on a turn: asked what was on her mind, she had her
    own state to read and nothing she had read. A line of her present moment, as the clock and the machine's load are.
    """
    import json
    from urllib.parse import urlsplit

    from core.search.page_text import observed_page_passages

    try:
        from core.config import config

        path = config.paths.data_dir / "search" / "web_artifacts.jsonl"
        stat = path.stat()
    except (ImportError, AttributeError, OSError):
        return ""  # not a failure: no retained reading yet, so there is nothing read to show
    key = (path, stat.st_size, stat.st_mtime_ns)
    if _READ_TAIL.get("key") != key:
        try:
            with path.open("rb") as handle:
                start = max(0, stat.st_size - _TAIL_BYTES)
                handle.seek(start)
                # The first line is cut only where the read began inside the file.
                tail = handle.read().decode("utf-8", errors="replace").split("\n")[1 if start else 0:]
        except OSError as exc:
            record_degradation("present_moment", exc, severity="info", action="left what she read out of this turn")
            return ""
        rows = []
        for line in tail:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue  # not a failure: a line cut by the tail's start, or one being written, is not a reading
        _READ_TAIL.update(key=key, rows=rows)
    passages = [
        item for row in _READ_TAIL.get("rows", ()) if isinstance(row, dict)
        for item in observed_page_passages(row.get("evidence"))
        if 0.0 <= now - item["fetched_at"] <= 86400
    ]
    seen: set[str] = set()
    read: list[str] = []
    for item in sorted(passages, key=lambda passage: passage["fetched_at"], reverse=True):
        url = item["url"]
        if url in seen:
            continue
        seen.add(url)
        host = urlsplit(url).hostname
        title = " ".join(item["title"].split())[:90] or host
        when = datetime.fromtimestamp(item["fetched_at"]).strftime("%H:%M")
        read.append(f"{title} ({host}, {when})")
        if len(read) == 4:
            break
    return f"- Read on the web in the last day, newest first: {'; '.join(read)}." if read else ""
