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

import hashlib
import json
import logging
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.WhatAControlLedTo")

__all__ = ["KEPT", "a_way_through", "labels_to_weigh", "noted", "what_has_come"]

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
    seen_before = set(_surface(before))
    seen_after = set(_surface(after))
    observed_transition(app, seen_before, control, seen_after)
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

    change(_aggregate_scope(), counted)


def _record(application: str) -> dict[str, Any]:
    from core.runtime.what_she_learned import recall

    return dict((recall(_aggregate_scope()) or {}).get(_plain(application)) or {})



# Keep observations of the same control separate when it appears on different
# surfaces. Old aggregate histories cannot reconstruct their before/after pairs.
_TRANSITIONS = "what-each-surface-led-to-v1"
_TRANSITIONS_KEPT = 128
_TRANSITION_RECORD_CHARS = 48_000
_MAX_LABELS_IN_SURFACE = 256
_MAX_SURFACE_BYTES = 8192


def _surface(words: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({_plain(word) for word in words if _plain(word)}))


def _surface_key(words: tuple[str, ...]) -> str:
    encoded = json.dumps(words, ensure_ascii=False).encode()
    if not words or len(words) > _MAX_LABELS_IN_SURFACE or len(encoded) > _MAX_SURFACE_BYTES:
        return ""
    return hashlib.sha256(encoded).hexdigest()


def _scope(application: str) -> str:
    from core.runtime.principal_context import current_relational_principal

    identity = json.dumps([current_relational_principal(), _plain(application)], ensure_ascii=False)
    return f"{_TRANSITIONS}-{hashlib.sha256(identity.encode()).hexdigest()}"


def _aggregate_scope() -> str:
    from core.runtime.principal_context import current_relational_principal, relational_principal_scope_is_bound

    if not relational_principal_scope_is_bound():
        return KEPT
    digest = hashlib.sha256(current_relational_principal().encode()).hexdigest()
    return f"{KEPT}-{digest}"


def observed_transition(application: str, before: Iterable[str], pressed: str, after: Iterable[str]) -> None:
    """Record an observed result, including a completed press that stayed in place."""
    from core.runtime.what_she_learned import change

    start, end = _surface(before), _surface(after)
    origin, destination = _surface_key(start), _surface_key(end)
    control = _plain(pressed)
    if not origin or not destination or control not in start or not _plain(application):
        return
    scope = _scope(application)

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        # Recent press observations stay bounded in count and encoded size.
        key = f"{origin}:{control}"
        previous = record.pop(key, None)
        # A control with conflicting results isn't a deterministic edge from
        # this observation. Keep the conflict until the observation expires.
        record[key] = list(end) if previous is None or previous == list(end) else []
        retained: dict[str, Any] = {}
        size = 0
        for name, result in reversed(list(record.items())[-_TRANSITIONS_KEPT:]):
            size += len(json.dumps(name)) + len(json.dumps(result)) + 4
            if size > _TRANSITION_RECORD_CHARS:
                break
            retained[name] = result
        return dict(reversed(retained.items()))

    change(scope, keep)


def routes_from(application: str, present: Iterable[str], excluded: Iterable[str]) -> dict[str, tuple[int, frozenset[str]]]:
    """Shortest observed paths to labels absent from the current surface.

    Return the number of presses and every first control attaining that
    distance. Route ties remain open. Further steps have to be observed again
    after the first press, since the live window may diverge from history.
    """
    from core.runtime.what_she_learned import recall

    here = _surface(present)
    start = _surface_key(here)
    if not start:
        return {}
    history: dict[str, dict[str, list[str]]] = {}
    for key, words in (recall(_scope(application)) or {}).items():
        origin, sep, control = key.partition(":")
        if sep and isinstance(words, list) and all(isinstance(word, str) for word in words):
            history.setdefault(origin, {})[control] = words
    first_choices = set(here).difference(excluded)
    seen = {start}
    frontier = deque([(start, 0, frozenset())])
    paths: dict[str, tuple[int, frozenset[str]]] = {}
    while frontier:
        # Combine all equal-length routes before expanding the next layer.
        next_layer: dict[str, set[str]] = {}
        distance = frontier[0][1] + 1
        while frontier:
            source, _, first = frontier.popleft()
            for control, words in (history.get(source) or {}).items():
                if source == start and control not in first_choices:
                    continue
                if not words:
                    continue
                destination = _surface_key(tuple(words))
                if not destination or destination in seen:
                    continue
                choices = first or frozenset((control,))
                next_layer.setdefault(destination, set()).update(choices)
                for label in set(words).difference(here):
                    known = paths.get(label)
                    if known is None or distance == known[0]:
                        paths[label] = distance, choices | (known[1] if known else frozenset())
        seen.update(next_layer)
        frontier.extend((key, distance, frozenset(first)) for key, first in next_layer.items())
    return paths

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


def reached_a_known_destination(application: str, present: Iterable[str], via: str) -> bool:
    """A prior transition removed its control and repeatedly brought the labels visible now."""
    here = {_plain(label) for label in present}
    held = _record(application).get(via) or {}
    support = int((held.get("went") or {}).get(via, 0))
    if via in here or support < 2 or 2 * support < int(held.get("pressed", 0)):
        return False
    arrived = {words for words, n in (held.get("appeared") or {}).items() if len(words) > 2 and 2 * int(n) >= support}
    matches = len(here & arrived)
    return matches >= 3 and matches * 2 >= len(arrived)


def what_has_come(application: str, present: Iterable[str]) -> dict[str, bool]:
    """Each control she has pressed in ``application``, and whether what pressing it brings is on the screen already:
    every label that came each time a press of it changed anything. One that has brought nothing each time, as what
    turns a page or goes on and off, says nothing of whether it was pressed."""
    here = set(_surface(present))
    found = {}
    for control, held in _record(application).items():
        changed = int(held.get("changed", 0))
        brings = {label for label, times in (held.get("appeared") or {}).items() if changed and int(times) >= changed}
        found[control] = bool(brings) and brings <= here
    return found


def labels_to_weigh(application: str, present: Iterable[str]) -> list[str]:
    """The labels whose meaning a way through is weighed by: those on the screen now, what each of them has brought,
    and every label a press of hers in this application has brought or taken away."""
    record = _record(application)
    labels = dict.fromkeys(_surface(present))
    labels.update(dict.fromkeys(routes_from(application, labels, ())))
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
    here = [label for label in dict.fromkeys(_plain(t) for t in present) if label]
    used = {_plain(t) for t in spent}
    open_here = [label for label in here if label not in used]
    best_here = max((means.get(label, float("-inf")) for label in open_here), default=float("-inf"))

    # Search from the observation in hand. An identical label on a different
    # surface carries no authority to replay its action here.
    paths = routes_from(application, here, used)
    eligible = [label for label in paths if label in means and means[label] > best_here]
    if eligible:
        best = max((means[label], -paths[label][0]) for label in eligible)
        destinations = [label for label in eligible if (means[label], -paths[label][0]) == best]
        choices = set().union(*(paths[label][1] for label in destinations))
        if len(choices) == 1:
            destination = min(destinations)
            return choices.pop(), f"an observed route has brought \"{destination}\" before"
        return None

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
        appeared = held.get("appeared") or {}
        if not appeared.keys() <= set(here):
            continue
        for label, times in appeared.items():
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
