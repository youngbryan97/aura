"""What five of her inner panels show, taken from the records behind them rather than from text written for her model.

The panels showed strings made for her model's context: bracketed tags, pipes, ``sig=0.6`` and ``||q||=0.62``. A
person who had never read her code could not tell what any of it meant. Each reading here comes from the structured
record behind such a string, so the page can say what a number is and leave out what only the code needs. Nothing
here decides anything for her; it reads what her systems already hold.

Every function takes plain data (a status dict, an object's attributes) and returns plain data, so each can be checked
without a running mind.
"""
from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from math import isfinite
from typing import Any

from core.state.aura_state import exchanges_in_summary
from core.state.readings_of_her import read_reading

__all__ = ["carrying_forward", "inner_moment", "learning", "present_moment", "who_she_is"]


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _items(value: Any) -> list[Any]:
    return list(value) if isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping)) else []


def carrying_forward(snapshot: Mapping[str, Any] | None, commitments: Mapping[str, Any] | None) -> dict[str, Any]:
    """What she is in the middle of: her aim, how she is working, promises still open, and the talk she still holds."""
    snapshot = snapshot or {}
    commitments = commitments or {}
    promises = [
        _text(item.get("description"))
        for item in _items(commitments.get("active"))
        if isinstance(item, Mapping) and _text(item.get("description"))
    ]
    exchanges = exchanges_in_summary(str(snapshot.get("rolling_summary") or ""))
    open_count = _number(commitments.get("active_count"))
    return {
        "aim": _text(snapshot.get("current_objective")),
        "way": _text(snapshot.get("policy_mode")),
        "promises": promises,
        "promises_open": int(open_count) if open_count is not None else len(promises),
        "holding_together": _number(snapshot.get("coherence_score")),
        "contradictions": int(_number(snapshot.get("contradiction_count")) or 0),
        "conversation": exchanges,
    }


def inner_moment(status: Mapping[str, Any] | None) -> dict[str, Any]:
    """What she is attending to and how it feels, from the phenomenological experiencer's own status."""
    status = status or {}
    schema = status.get("current_schema") if isinstance(status.get("current_schema"), Mapping) else {}
    psm = status.get("psm") if isinstance(status.get("psm"), Mapping) else {}
    episode = status.get("episode") if isinstance(status.get("episode"), Mapping) else {}
    feels = [
        {"kind": _text(q.get("domain")), "like": _text(q.get("quality")), "strength": _number(q.get("intensity"))}
        for q in _items(status.get("current_qualia"))
        if isinstance(q, Mapping) and _text(q.get("quality"))
    ]
    return {
        "attending_to": _text(schema.get("focal_object")),
        "attention": _number(schema.get("attention_intensity")),
        "kind": _text(schema.get("domain")),
        "feels": feels[:3],
        "mood": _text(status.get("dominant_emotion")),
        "noticing": _text(psm.get("witness_observation")),
        "for_seconds": _number(episode.get("episode_duration_s")),
        "steadiness": _number(episode.get("attention_stability")),
        "running": bool(status.get("running")),
    }


def _what_happened(content: str) -> tuple[str, dict[str, str]]:
    read = read_reading(content)
    return read if read is not None else ("event", {})


def present_moment(present: Mapping[str, Any] | None) -> dict[str, Any]:
    """The last few minutes as kinds of event: how many of each, the latest, and how long ago; then what came earlier.

    Events that are the same kind of reading of her (her inner intensity, a drive running low) are counted together
    with their latest value, since a reading repeated every two seconds is one thing going on, not dozens.
    """
    present = present or {}
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    events = [e for e in _items(present.get("present")) if isinstance(e, Mapping) and _text(e.get("content"))]
    for event in sorted(events, key=lambda e: -(_number(e.get("seconds_ago")) or 0.0)):
        content = _text(event.get("content"))
        kind, parts = _what_happened(content)
        key = (_text(event.get("source")), kind, content if kind == "event" else "")
        group = groups.setdefault(key, {"source": key[0], "kind": kind, "count": 0, "values": []})
        group["count"] += 1
        group["content"] = content
        group["parts"] = parts
        group["seconds_ago"] = _number(event.get("seconds_ago"))
        group["significance"] = _number(event.get("significance"))
        group["valence"] = _number(event.get("valence"))
        if parts:
            group["values"].append(parts)
    happening = sorted(groups.values(), key=lambda g: (g["seconds_ago"] is None, g["seconds_ago"] or 0.0))
    valences = [v for v in (_number(e.get("valence")) for e in events) if v is not None]
    earlier = []
    for event in _items(present.get("earlier")):
        if isinstance(event, Mapping) and _text(event.get("content")):
            kind, parts = _what_happened(_text(event.get("content")))
            earlier.append(
                {
                    "content": _text(event.get("content")),
                    "kind": kind,
                    "parts": parts,
                    "source": _text(event.get("source")),
                    "seconds_ago": _number(event.get("seconds_ago")),
                }
            )
    earlier.sort(key=lambda e: (e["seconds_ago"] is None, e["seconds_ago"] or 0.0))
    return {
        "awake_seconds": _number(present.get("awake_seconds")),
        "window_seconds": _number(present.get("window_seconds")),
        "event_count": len(events),
        "tone": _text(present.get("tone")),
        "mean_valence": sum(valences) / len(valences) if valences else None,
        "happening": happening,
        "earlier": earlier,
    }


def who_she_is(me: Any, consolidated: Any) -> dict[str, Any]:
    """Who she takes herself to be: her name, what she believes of herself and how firmly, what she values, the
    strengths and limits she names, and when her record of her own experience was last gathered.

    ``me`` is her canonical self (``core.self.canonical_self.CanonicalSelf``) and ``consolidated`` the experience
    consolidator's narrative; either may be missing, and what is missing is left empty rather than filled.
    """
    identity = getattr(me, "identity", None)
    beliefs = sorted(
        (
            {"belief": _text(getattr(b, "content", "")), "confidence": _number(getattr(b, "confidence", None))}
            for b in _items(getattr(me, "beliefs", None))
            if _text(getattr(b, "domain", "")) == "self" and _text(getattr(b, "content", ""))
        ),
        key=lambda b: -(b["confidence"] or 0.0),
    )
    values_held = getattr(me, "values", None)
    values = sorted(
        (
            {"value": _text(str(name).replace("_", " ")), "weight": weight}
            for name, raw in (values_held.items() if isinstance(values_held, Mapping) else ())
            if (weight := _number(raw)) is not None
        ),
        key=lambda v: -v["weight"],
    )
    last = _number(getattr(consolidated, "last_consolidated", None))
    seen = _number(getattr(me, "timestamp", None)) if me is not None else None
    return {
        "name": _text(getattr(identity, "name", "")),
        "seen_seconds_ago": round(max(0.0, time.time() - seen), 1) if seen else None,
        "beliefs": beliefs,
        "values": values,
        "strengths": [_text(s) for s in _items(getattr(me, "strengths", None)) if _text(s)],
        "limitations": [_text(s) for s in _items(getattr(me, "limitations", None)) if _text(s)],
        "gathered_times": int(_number(getattr(consolidated, "version", None)) or 0),
        "gathered_seconds_ago": round(time.time() - last, 1) if last else None,
        "surprise": _number(getattr(consolidated, "mean_prediction_error", None)),
        "feeling_change": _number(getattr(consolidated, "mean_hedonic_change", None)),
        "moments_gathered": sum(
            int(n) for n in (getattr(consolidated, "measurement_counts", None) or {}).values() if _number(n) is not None
        ),
    }


def learning(bridge: Mapping[str, Any] | None) -> dict[str, Any]:
    """How the exchanges she keeps become training, from the experience-to-training bridge and its loop monitor."""
    bridge = bridge or {}
    loop = bridge.get("loop") if isinstance(bridge.get("loop"), Mapping) else {}
    manifest = loop.get("integration_manifest") if isinstance(loop.get("integration_manifest"), Mapping) else {}
    turned_away = manifest.get("rejected_by_reason") if isinstance(manifest.get("rejected_by_reason"), Mapping) else {}
    active = _text(loop.get("active_model"))
    return {
        "state": _text(loop.get("state")),
        "captured": int(_number(loop.get("dataset_lines")) or 0),
        "kept": int(_number(loop.get("eligible_captures")) or 0),
        "looked_at": int(_number(manifest.get("source_lines")) or 0),
        "in_training_set": int(_number(manifest.get("accepted")) or _number(loop.get("accepted_lines")) or 0),
        "repeats": int(_number(manifest.get("deduplicated")) or 0),
        "turned_away": {_text(str(k).replace("_", " ")): int(v) for k, v in turned_away.items() if _number(v)},
        "last_trained_at": _number(loop.get("last_training_at")) or None,
        "model": active.rsplit("/", 1)[-1] if active else "",
        "this_session": int(_number(bridge.get("capture_count")) or 0),
        "waiting_to_write": int(_number(bridge.get("buffer_size")) or 0),
    }
