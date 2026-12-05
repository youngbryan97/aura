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
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.TheWayBack")

__all__ = ["took_the_way_back", "what_brought_this"]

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
                            from_a_window: bool) -> bool:
    """Press an item in the application's menus named as the surface a press of hers left was named; whether the
    screen changed for it. ``keep["ways_back_tried"]`` holds those tried in this pursuit."""
    from .screen_pursuit_a_way_on import _a_reading, _regions, _the_words_differ
    from .screen_pursuit_what_a_control_led_to import noted

    regions = _regions(reading)
    present = [region["text"] for region in regions]
    found = await asyncio.to_thread(what_brought_this, target_app, present, str(keep.get("last_control_transition") or ""))
    if found is None:
        return False
    via, left = found
    names = {label.casefold(): label for label in left if any(ch.isalpha() for ch in label)}
    if not names:
        return False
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
                        via[:60], target_app, pressed_as[:60], len(back), len(left))
        return changed

    # A label the screen still shows is not a name of the surface left alone, so a way back is looked for where the
    # window does not show it: in the application's menus.
    for menu, item in await _menu_items(target_app):
        name = _plain(item).casefold()
        as_pressed = f"{menu} > {item}"
        if name not in names or as_pressed in tried or item.rstrip().endswith(("...", "…")):
            continue
        tried.append(as_pressed)
        from core.capabilities.host_automation import get_host_automation

        receipt = await get_host_automation().menu_select(target_app, [menu, item])
        if getattr(receipt, "success", False):
            return await came_back(as_pressed)
    logger.info("no way back from what %r brought in %r: nothing here or in its menus is named as what it took away",
                via[:60], target_app)
    return False
