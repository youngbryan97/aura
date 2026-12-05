"""What each control of an application led to when she pressed it, kept from her own presses: and a way through the
application where what was asked has no control of its own on the screen, or the one it has does not lead on.

A person who has used an application knows what its controls do: that one ends the game under way and brings back the
one that starts a new one, that closing a panel gives back what was under it. That is learned by pressing and seeing.
After each press she makes, the labels the screen came to show and the labels it stopped showing are kept for that
control in that application.

Where the control that means what was asked is missing, or was pressed without what was asked coming of it, a control on
the screen now that has brought, as she has seen it, a label meaning what was asked more than anything on the screen
does, is a way through.

Where she has never seen such a thing, what she has seen still says something. A press that took away the label meaning
what was asked and brought others began something (pressing what starts a game took itself away and brought what ends
one), and what came with it belongs to what is now under way. To begin again what was asked, what began has to be ended
or set aside, and a control that came with it is how it is ended. Those are tried, each once, and what each led to is
kept, so the next time she knows.

Nothing here asks her model which control to press. What a label means is read by her encoder; the choice is made from
what she has seen. Nothing here knows an application, a game or a word on a button.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.WhatAControlLedTo")

__all__ = ["KEPT", "a_way_through", "labels_to_weigh", "noted"]

#: The record she keeps of what her presses led to, per application, per control.
KEPT = "what-each-control-led-to"
#: Controls kept for one application, those pressed latest: room for every control of an application's surfaces.
CONTROLS_KEPT_AT_MOST = 400
#: Labels kept for what one control brought or took, the most often seen: a surface's worth.
LABELS_KEPT_AT_MOST = 60


def _plain(text: str) -> str:
    return " ".join(str(text or "").split())


def _kept_counts(counts: Mapping[str, int]) -> dict[str, int]:
    top = sorted(counts.items(), key=lambda kv: (-int(kv[1]), kv[0]))[:LABELS_KEPT_AT_MOST]
    return {label: int(n) for label, n in top}


def noted(application: str, before: Iterable[str], pressed: str, after: Iterable[str]) -> None:
    """What pressing ``pressed`` in ``application`` led to: the labels the screen showed after it and not before, and
    those it showed before and not after. Kept with what earlier presses of it led to; a press that changed nothing is
    counted too, since that is what it led to."""
    from core.runtime.what_she_learned import change

    app, control = _plain(application), _plain(pressed)
    if not app or not control:
        return
    seen_before = {_plain(t) for t in before if _plain(t)}
    seen_after = {_plain(t) for t in after if _plain(t)}
    appeared, went = seen_after - seen_before, seen_before - seen_after

    def counted(kept: dict[str, Any]) -> dict[str, Any]:
        controls = dict(kept.get(app) or {})
        held = dict(controls.pop(control, None) or {})
        held["pressed"] = int(held.get("pressed", 0)) + 1
        held["changed"] = int(held.get("changed", 0)) + int(bool(appeared or went))
        for name, labels in (("appeared", appeared), ("went", went)):
            counts = dict(held.get(name) or {})
            for label in labels:
                counts[label] = int(counts.get(label, 0)) + 1
            held[name] = _kept_counts(counts)
        controls[control] = held
        # The latest pressed last: the oldest go first when there are more than are kept.
        kept[app] = dict(list(controls.items())[-CONTROLS_KEPT_AT_MOST:])
        return kept

    change(KEPT, counted)


def _record(application: str) -> dict[str, Any]:
    from core.runtime.what_she_learned import recall

    return dict((recall(KEPT) or {}).get(_plain(application)) or {})


def transitions_known_here(application: str, present: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Controls that repeatedly left this kind of surface, and the stable new labels they brought."""
    here = {_plain(label) for label in present}
    found = {}
    for label, held in _record(application).items():
        went = held.get("went") or {}
        support = int(went.get(label, 0))
        if label not in here or support < 2 or 2 * support < int(held.get("pressed", 0)):
            continue
        # The control itself and other departing labels identify where the transition began.
        departing = {words for words, n in went.items() if 2 * int(n) >= support}
        if len(here & departing) < 3:
            continue
        arrived = tuple(words for words, n in (held.get("appeared") or {}).items()
                        if words not in here and 2 * int(n) >= support and len(words) > 2)
        if arrived:
            found[label] = arrived
    return found


def reached_a_known_destination(application: str, present: Iterable[str]) -> bool:
    """A prior transition removed its control and repeatedly brought the labels visible now."""
    here = {_plain(label) for label in present}
    for label, held in _record(application).items():
        support = int((held.get("went") or {}).get(label, 0))
        if label in here or support < 2 or 2 * support < int(held.get("pressed", 0)):
            continue
        arrived = {words for words, n in (held.get("appeared") or {}).items() if len(words) > 2 and 2 * int(n) >= support}
        if len(here & arrived) >= 3 and len(here & arrived) * 2 >= len(arrived):
            return True
    return False


def labels_to_weigh(application: str, present: Iterable[str]) -> list[str]:
    """The labels whose meaning a way through is weighed by: those on the screen now, what each of them has brought,
    and every label a press of hers in this application has brought or taken away."""
    record = _record(application)
    labels = dict.fromkeys(_plain(t) for t in present if _plain(t))
    for held in record.values():
        for name in ("appeared", "went"):
            labels.update(dict.fromkeys(held.get(name) or {}))
    labels.update(dict.fromkeys(record))
    return [label for label in labels if label]


def a_way_through(application: str, present: Iterable[str], means: Mapping[str, float],
                  spent: Iterable[str] = ()) -> tuple[str, str] | None:
    """A control on the screen now to press toward what was asked, and why; None where nothing she has seen says one.

    ``means`` is how nearly each label means what was asked, by her encoder; ``spent`` the labels already pressed in this
    pursuit without what was asked coming of it. First, a control that has brought a label meaning what was asked more
    than anything on the screen still to be tried; failing that, a control that came when the label meaning it most went
    away: what came with a beginning is how it is ended."""
    record = _record(application)
    if not record:
        return None
    here = [label for label in dict.fromkeys(_plain(t) for t in present) if label]
    used = {_plain(t) for t in spent}
    open_here = [label for label in here if label not in used]
    best_here = max((means.get(label, float("-inf")) for label in open_here), default=float("-inf"))

    # What she has seen a control here bring.
    forward: list[tuple[float, int, str, str]] = []
    for label in open_here:
        brought = (record.get(label) or {}).get("appeared") or {}
        for gain, times in brought.items():
            if gain in here or gain not in means:
                continue
            if means[gain] > best_here:
                forward.append((means[gain], int(times), label, gain))
    if forward:
        _value, _times, label, gain = max(forward)
        logger.info("a way through %r: %r, which has brought %r before", application, label[:60], gain[:60])
        return label, f"pressing it has brought \"{gain}\" before"

    # What came with the beginning of what is under way. The label meaning what was asked most, of all she has seen
    # here, that the screen no longer shows: and the presses that took it away.
    seen = [label for label in means if label not in here]
    if not seen:
        return None
    wanted = max(seen, key=lambda label: means[label])
    if means[wanted] <= best_here:
        return None
    came_with: dict[str, int] = {}
    for held in record.values():
        if wanted not in (held.get("went") or {}):
            continue
        for label, times in (held.get("appeared") or {}).items():
            if label not in open_here:
                continue
            # Pressed before, and what it brought was never the label wanted: it does not end what began.
            known = record.get(label) or {}
            if int(known.get("pressed", 0)) and wanted not in (known.get("appeared") or {}):
                continue
            came_with[label] = came_with.get(label, 0) + int(times)
    if not came_with:
        return None
    label = max(came_with, key=lambda one: (came_with[one], means.get(one, 0.0)))
    logger.info("a way through %r: %r came when %r went away, so it may end what began and bring it back",
                application, label[:60], wanted[:60])
    return label, f"it came when \"{wanted}\" went away, so it may end what began"
