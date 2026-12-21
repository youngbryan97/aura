"""The way back to the surface a press of hers left, where nothing on the one it brought leads on to what was asked.

A person who pressed the wrong card goes back to where the cards were, and tries another. Where the window shows no
control for it, the application's menus may: a surface is often shown under the name of what opens it ("New Tab",
"Inbox", "Home"), and a name the surface she left was shown under is a name a control to bring it back may carry.

What a press took away is kept in her record of what each control led to
(core/skills/screen_pursuit_what_a_control_led_to.py). The press that brought the surface in front of her is the one
she made in this pursuit, or else the one her record says brings what the screen shows now. An item in the
application's menus named as one of the labels that press took away is a way back: those still on the screen are not
names of the surface left alone. Each is tried once in a pursuit, and what it led to is kept with the rest, so the next
time she knows.

LIVE 5 December 2026 at En Croissant's start page she pressed "Train" for "start a fresh game of chess" and was left in
puzzle training, whose board took no move. For five minutes she pressed what had come with it: "Streak", "Clear
Session", "0.0s", "Get a Hint". The start page had been shown under "New Tab", and the File menu holds "New Tab".

Nothing here knows an application or a word on a button. An item whose name ends in an ellipsis asks for more before it
does anything, by the platform's own convention, so it is not a way back.

An item she has pressed before is known by what it brought, whatever it is called: one that has brought most of what
the press took away is pressed first, then one that has brought what means what was asked more than anything on the
screen does, which needs no record of how she came to be where she is. LIVE 21 December 2026, asked to play from an old analysis tab, her record held
"File > New Tab" bringing "Play Chess" both times she had pressed it. "Open" was not kept as having taken "New Tab"
away, so no item had the name she looked for: she read a page on the web, pressed "Database" and "Games", and gave up.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.TheWayBack")

__all__ = ["brought_it_back", "took_the_way_back", "what_brought_this"]

#: How long a press is given to change the screen.
SHOWS_IN_S = 1.0


def _plain(text: Any) -> str:
    return " ".join(str(text or "").split())


def what_brought_this(target_app: str, present: Iterable[str], via: str = "") -> tuple[str, list[str]] | None:
    """The press that brought what the screen shows, and the labels it took away: ``via`` where a press of hers in
    this pursuit brought it, or else the control whose press her record says brings most of what is shown now and took
    away what is not shown. None where neither is known."""
    from .screen_pursuit_what_a_control_led_to import _record

    record = _record(target_app)
    here = {_plain(label) for label in present if _plain(label)}

    def left_by(control: str) -> list[str]:
        went = (record.get(control) or {}).get("went") or {}
        return [label for label in went if label not in here and label != control]

    if via and left_by(_plain(via)):
        return _plain(via), left_by(_plain(via))
    best: tuple[float, str] | None = None
    for control, held in record.items():
        brought = {label for label in (held.get("appeared") or {}) if len(label) > 2}
        went = set(held.get("went") or {})
        if not brought or not went:
            continue
        # What it brings is on the screen, and what it took away is gone from it.
        shown = len(brought & here) / len(brought)
        gone = len(went - here) / len(went)
        if shown > 0.5 and gone > 0.5 and (best is None or shown + gone > best[0]):
            best = (shown + gone, control)
    if best is None:
        return None
    return best[1], left_by(best[1])


def _what_each_brings(target_app: str, items: Iterable[tuple[str, str]]) -> dict[tuple[str, str], set[str]]:
    """The labels each item of the application's menus has brought more often than not when pressing it changed
    anything, for the items she has pressed."""
    from .screen_pursuit_what_a_control_led_to import _record

    record, brings = _record(target_app), {}
    for menu, item in items:
        held = record.get(_plain(f"{menu} > {item}")) or {}
        changed = int(held.get("changed", 0))
        if came := {label for label, times in (held.get("appeared") or {}).items() if 2 * int(times) > changed}:
            brings[menu, item] = came
    return brings


def brought_it_back(brings: Mapping[tuple[str, str], set[str]], left: Iterable[str]) -> list[tuple[str, str]]:
    """The items that bring most of the labels in ``left``, the one that brings the most of them first."""
    wanted = set(left)
    shares = {way: len(came & wanted) / len(wanted) for way, came in brings.items()} if wanted else {}
    return sorted((way for way, share in shares.items() if share > 0.5), key=lambda way: -shares[way])


def _bring_what_was_asked(act: str, brings: Mapping[tuple[str, str], set[str]],
                          here: Iterable[str]) -> list[tuple[str, str]]:
    """The items that bring a label meaning ``act`` more than anything on the screen does, the nearest first."""
    import numpy as np

    from core.language.learned_matcher import embed_sentences

    present = {label for label in map(_plain, here) if any(ch.isalpha() for ch in label)}
    new = {way: [label for label in came - present if any(ch.isalpha() for ch in label)] for way, came in brings.items()}
    labels = sorted(present.union(*new.values()))
    if not act or not present or labels == sorted(present):
        return []
    vectors = np.asarray(embed_sentences([act, *labels]), dtype=np.float64)
    if len(vectors) != len(labels) + 1:
        return []
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    means = dict(zip(labels, (vectors[1:] @ vectors[0]).tolist(), strict=True))
    nearest = {way: max(means[label] for label in came) for way, came in new.items() if came}
    best_here = max(means[label] for label in present)
    return sorted((way for way, near in nearest.items() if near > best_here), key=lambda way: -nearest[way])


async def _menu_items(target_app: str) -> list[tuple[str, str]]:
    from core.capabilities.host_automation import get_host_automation

    try:
        receipt = await get_host_automation().menu_items(target_app)
    # not a failure: an application whose menus cannot be read offers no way back by them.
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError) as why:
        logger.info("the menus of %r were not read: %s", target_app, why)
        return []
    if not getattr(receipt, "success", False):
        return []
    return [(str(menu), str(item)) for menu, item in (receipt.result or [])]


async def took_the_way_back(target_app: str, keep: dict[str, Any], reading: dict[str, Any], read_screen: Any,
                            from_a_window: bool, act: str = "") -> bool:
    """Press an item in the application's menus that she has seen bring back the surface a press of hers left, else
    one she has seen bring what means ``act`` more than anything here, else one named as the surface left was; whether
    the screen changed for it. ``keep["ways_back_tried"]`` holds those tried in this pursuit."""
    from .screen_pursuit_a_way_on import _a_reading, _regions, _the_words_differ
    from .screen_pursuit_what_a_control_led_to import noted

    regions = _regions(reading)
    present = [region["text"] for region in regions]
    found = await asyncio.to_thread(what_brought_this, target_app, present, str(keep.get("last_control_transition") or ""))
    via, left = found or ("", [])
    names = {label.casefold(): label for label in left if any(ch.isalpha() for ch in label)}
    items = await _menu_items(target_app)
    brings = await asyncio.to_thread(_what_each_brings, target_app, items)
    if not names and not brings:
        return False
    known = [*brought_it_back(brings, left), *await asyncio.to_thread(_bring_what_was_asked, act, brings, present)]
    tried: list[str] = keep.setdefault("ways_back_tried", [])

    async def came_back(pressed_as: str) -> bool:
        await asyncio.sleep(SHOWS_IN_S)
        after = await _a_reading(read_screen, target_app, from_a_window=from_a_window)
        if not after or after.get("ok") is False:
            return False
        noted(target_app, present, pressed_as, [region["text"] for region in _regions(after)])
        changed = _the_words_differ(regions, _regions(after))
        if changed:
            keep["last_control_transition"] = pressed_as
            back = {_plain(region["text"]) for region in _regions(after)} & set(left)
            logger.info("the way back from what %r brought in %r: %r, and %d of the %d labels it took away are back",
                        via[:60] or "something not kept", target_app, pressed_as[:60], len(back), len(left))
        return changed

    # A label the screen still shows is not a name of the surface left alone, so a way back is looked for where the
    # window does not show it: in the application's menus.
    for menu, item in dict.fromkeys([*known, *items]):
        as_pressed = f"{menu} > {item}"
        if as_pressed in tried or item.rstrip().endswith(("...", "…")):
            continue
        if (menu, item) not in known and _plain(item).casefold() not in names:
            continue
        tried.append(as_pressed)
        from core.capabilities.host_automation import get_host_automation

        receipt = await get_host_automation().menu_select(target_app, [menu, item])
        if getattr(receipt, "success", False):
            return await came_back(as_pressed)
    logger.info("no way back from what %r brought in %r: nothing in its menus has brought back what it took "
                "away or what was asked, or is named as it", via[:60] or "something not kept", target_app)
    return False
