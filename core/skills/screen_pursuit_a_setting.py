"""A setting the goal names, set to the number it gives, on a window of labelled controls.

A goal may say how something is to be set as well as what to do: "play a game with the other player's strength set to
8". Where the window shows numbers beside labels, which label is the setting the goal names is asked of her whole mind:
what she remembers set it there before, and the label nearest in meaning, as a person reading the form would take it.
Her model is not asked: which control to press is not its to say. A number alone beside its label may be a field: it is pressed, and only where the press put the typing in a
text field, as a person sees a caret come, is everything in it chosen, the goal's number typed over it, and the window
read again to see the number there. A label whose number is not a field is not taken for the setting again. Several
numbers beside one label are choices: the one that
is the goal's number is pressed. Where the setting is not in view, the form is scrolled a step and read again, as a
person looks further down a form. A setting set is not set again in the same pursuit.

What a game of her own practice changes is put back for the next game she is asked to play there: an application keeps
a setting from one game to the next, and the person's games go on at what they set. The value a field held before her
practice first changed it is kept, and the next goal in that application that does not set it itself sets it back.

Nothing here knows an application or what its settings are: a setting is a label and a number.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any

from core.runtime.wall_clock import monotonic_time

logger = logging.getLogger("Aura.ScreenPursuit.ASetting")

__all__ = ["FOR_HER_PRACTICE", "her_practice_begins_from_the_opening", "numbers_beside_labels",
           "only_filled_in_since", "set_what_the_goal_sets", "settings_shown", "settings_the_goal_sets",
           "with_what_she_puts_back", "without_its_settings"]

#: Set while a game of her own practice is pursued: what it changes is to be put back for the person's next game.
FOR_HER_PRACTICE: contextvars.ContextVar[bool] = contextvars.ContextVar("for_her_practice", default=False)
#: Where what she is to put back is kept: per application, each setting with the value it held before.
PUT_BACK = "settings-her-practice-changed"
#: The kind of decision which control sets a setting is, as her whole mind is asked it
#: (core/cognition/a_decision_asked_of_her_mind.py).
WHICH_CONTROL = "which control sets a setting"
_HEARD: contextvars.ContextVar[Any] = contextvars.ContextVar("which_control_heard", default=None)

SETTING = re.compile(r",?\s*\bwith (?P<name>[^,.;]+?) set to (?P<value>\d+(?:\.\d+)?)", re.I)
#: How far apart, as a share of the window's height, a label and its number may stand on one row; and how far above a
#: number, and across from it, its label may stand where none is on its row.
ONE_ROW = 0.02
ABOVE_WITHIN = 0.06
ACROSS_WITHIN = 0.15
#: Steps a form is scrolled to find a setting not in view, at most; and how far a step goes, in lines. Short steps, so
#: a row passes wholly into view: LIVE-like 27 November 2026 a row cut in half by the top of a form read "Depul" "44"
#: for "Depth" "24", and wholly in view, right.
SETTING_ATTEMPTS = 2
SCROLLS_AT_MOST = 8
SCROLL_LINES = 2
#: The longest a window is given to show what a press or a typing did.
SHOWS_IN_S = 0.6
#: What the control holding the typing is, where it takes typed text.
TAKES_TYPING = frozenset({"AXTextField", "AXTextArea", "AXComboBox"})
_THE_FOCUSED_ROLE = """
tell application "System Events"
    set frontProc to first application process whose frontmost is true
    try
        set focusedElement to value of attribute "AXFocusedUIElement" of frontProc
        set roleName to value of attribute "AXRole" of focusedElement as string
    on error
        return "nothing has the typing"
    end try
    set valueText to ""
    try
        set valueText to value of attribute "AXValue" of focusedElement as string
    end try
    return roleName & tab & valueText
end tell
""".strip()


async def _what_has_the_typing(host: Any) -> tuple[str, str] | None:
    """The role of the control that has the typing and what it holds; None where that cannot be read."""
    try:
        receipt = await host.inspect_applescript(_THE_FOCUSED_ROLE, timeout_s=3.0,
                                                 source="screen_pursuit.a_setting.focused_role")
    except (AttributeError, OSError, RuntimeError, TimeoutError) as exc:
        logger.info("which control has the typing could not be read: %s", exc)
        return None
    if not getattr(receipt, "success", False):
        logger.info("which control has the typing could not be read: %s", getattr(receipt, "error", ""))
        return None
    role, _, held = str(getattr(receipt, "result", "") or "").strip("\n").partition("\t")
    return role.strip(), held.strip()


async def _the_typing_goes_to_a_field(host: Any) -> bool | None:
    """Whether the control that has the typing takes typed text; None where that cannot be read."""
    has = await _what_has_the_typing(host)
    return None if has is None else has[0] in TAKES_TYPING


def _the_field_at(target_app: str, window_number: Any, bounds: list[int], at: Any) -> Any:
    """The control that takes typed text which the window's tree has at ``at``, where the window is the one that was
    read and is in front, so that what is typed goes to it; None otherwise."""
    if not window_number or not at:
        return None
    from core.capabilities import window_server
    from core.perception.what_a_window_offers import element_at

    from .their_player import _read as attribute

    window = window_server.window_of(target_app, on_screen_only=True)
    if window is None or window.number != window_number or tuple(bounds) != tuple(window.bounds):
        return None
    if window_server.front_owner() != window.owner:
        return None
    element = element_at(window, tuple(at))
    return element if element is not None and str(attribute(element, "AXRole") or "") in TAKES_TYPING else None


def _typing_is_in(target_app: str, window_number: Any, bounds: list[int], field: dict[str, Any]) -> bool:
    """Whether the field that was read has the typing, as the field itself says, once it has been asked to take it
    where it had not. It is that field only while it holds the number read in it."""
    try:
        from ApplicationServices import AXUIElementSetAttributeValue

        from .their_player import _read as attribute

        element = _the_field_at(target_app, window_number, bounds, field.get("at"))
        if element is None or not _the_same_number(str(attribute(element, "AXValue") or ""), str(field["text"])):
            return False
        if attribute(element, "AXFocused"):
            return True
        if AXUIElementSetAttributeValue(element, "AXFocused", True) != 0:
            return False
        until = monotonic_time() + SHOWS_IN_S
        while not attribute(element, "AXFocused"):
            if monotonic_time() >= until:
                return False
            time.sleep(0.02)
        logger.info("the press left the typing elsewhere, and the field in %r took it when asked", target_app)
        return True
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("the field in %r could not be asked for the typing: %s", target_app, type(exc).__name__)
        return False


def _the_field_holds(target_app: str, window_number: Any, bounds: list[int], field: dict[str, Any]) -> str | None:
    """What the field holds now, as the field itself says; None where it cannot be asked."""
    try:
        from .their_player import _read as attribute

        element = _the_field_at(target_app, window_number, bounds, field.get("at"))
        return None if element is None else str(attribute(element, "AXValue") or "")
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("what the field in %r holds could not be read: %s", target_app, type(exc).__name__)
        return None


def _all_of_it_is_chosen(target_app: str, window_number: Any, bounds: list[int], field: dict[str, Any]) -> bool | None:
    """Whether all that the field holds is chosen, so that typing takes its place, as the field itself says, once it
    has been asked to choose it where it had not; None where it cannot be asked."""
    try:
        from ApplicationServices import (
            AXUIElementSetAttributeValue,
            AXValueCreate,
            kAXValueCFRangeType,
        )

        from .their_player import _read as attribute

        element = _the_field_at(target_app, window_number, bounds, field.get("at"))
        chosen = None if element is None else attribute(element, "AXSelectedText")
        if chosen is None:
            return None
        held = str(attribute(element, "AXValue") or "")
        if str(chosen) == held:
            return True
        AXUIElementSetAttributeValue(element, "AXSelectedTextRange", AXValueCreate(kAXValueCFRangeType, (0, len(held))))
        until = monotonic_time() + SHOWS_IN_S
        while str(attribute(element, "AXSelectedText") or "") != held:
            if monotonic_time() >= until:
                return False
            time.sleep(0.02)
        return True
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("what is chosen in the field in %r could not be read: %s", target_app, type(exc).__name__)
        return None


def _the_same_number(text: str, value: str) -> bool:
    try:
        before, after = Decimal(text), Decimal(value)
        return before.is_finite() and after.is_finite() and before == after
    except (InvalidOperation, TypeError, ValueError):
        return False


def with_what_she_puts_back(goal: str, target_app: str) -> str:
    """The goal, with each setting her practice changed in ``target_app`` set back to what it held, where the goal
    does not set it itself."""
    from core.runtime.what_she_learned import recall

    pending = dict((recall(PUT_BACK) or {}).get(target_app) or {}) if target_app else {}
    named = {name for name, _value in settings_the_goal_sets(goal)}
    extra = "".join(f", with {name} set to {value}" for name, value in pending.items() if name not in named)
    if not extra:
        return goal
    return goal.rstrip().rstrip(".") + extra + "."


def _noted(target_app: str, name: str, before: str | None, value: str) -> None:
    """A setting set and read back: put back if it was waiting to be, or, in a game of her practice, its value before
    kept to be put back where nothing is kept for it yet."""
    from core.runtime.what_she_learned import change

    for_her_practice = FOR_HER_PRACTICE.get()

    def noted(held: dict[str, Any]) -> dict[str, Any] | None:
        pending = dict(held.get(target_app) or {})
        if name in pending and _the_same_number(pending[name], value):
            del pending[name]
        elif for_her_practice and name not in pending and before is not None and not _the_same_number(before, value):
            pending[name] = before
        else:
            return None
        held[target_app] = pending
        return held or {"nothing": {}}

    # Read and written as one, off her event loop: this is noted as she fills in a form.
    change(PUT_BACK, noted)


def _shown_setting(numbers: list[dict[str, Any]], *, choice: bool) -> str | None:
    selected = [number for number in numbers if number.get("selected")] if choice else numbers
    return str(selected[0]["text"]) if len(selected) == 1 else None


def note_a_way_on_pressed(keep: dict[str, Any], reading: dict[str, Any], target_app: str = "") -> None:
    """Read the settings that the submitted form actually held."""
    beside = numbers_beside_labels(reading)
    for waiting in keep.get("settings_waiting", []):
        waiting.pop("submitted_matches", None)
        if not (target_app and waiting.get("app") == target_app and waiting.get("window")
                and waiting["window"] == reading.get("window_number")):
            continue
        numbers = beside.get(waiting["label"], [])
        if waiting.get("control"):
            numbers = [number for number in numbers if number.get("at") == waiting["control"]]
        if (value := _shown_setting(numbers, choice=waiting["choice"])) is not None:
            waiting["submitted_matches"] = _the_same_number(value, waiting["value"])
    if target_app:
        keep.setdefault("settings_shown", {}).update(settings_shown(target_app, reading))


def settings_shown(target_app: str, reading: dict[str, Any]) -> dict[str, str]:
    """Each setting whose control in ``target_app`` her memory knows, with the number this screen shows beside it.

    The control that sets a setting is the one that has come out well setting it here more often than not
    (core/cognition/a_decision_asked_of_her_mind.py). What a game somebody asked for was played at is read so, from
    the form it began from, as a person reads a form before sending it: LIVE 29 November 2026 she won a game whose
    strength nothing she did had set, and nothing kept what it was played at.
    """
    from core.cognition.a_decision_asked_of_her_mind import KEPT
    from core.runtime.what_she_learned import recall

    situations = ((recall(KEPT) or {}).get(WHICH_CONTROL) or {}).get("situations") or {}
    beside = numbers_beside_labels(reading)
    shown: dict[str, str] = {}
    for key, controls in situations.items():
        app, _, name = str(key).partition("|")
        if app != target_app or not isinstance(controls, dict):
            continue
        held = [(int(right), label) for label, (right, tried) in controls.items() if 2 * int(right) > int(tried)]
        if not held:
            continue
        label = max(held)[1]
        numbers = beside.get(label) or []
        if len(numbers) == 1:
            shown[name] = numbers[0]["text"]
    return shown


def what_was_asked_began(keep: dict[str, Any]) -> None:
    """Settle settings only when the submitted form supplied a value from the same control."""
    from core.cognition.a_decision_asked_of_her_mind import came_of_it

    from .screen_pursuit_a_way_on import ways_on_came_to

    for waiting in keep.pop("settings_waiting", []):
        if (matches := waiting.get("submitted_matches")) is not None:
            came_of_it(waiting["heard"], waiting["label"], matches)
    ways_on_came_to(keep, led_on=True)


def settings_the_goal_sets(goal: str) -> list[tuple[str, str]]:
    """Each setting the goal names with the number it is to be set to."""
    return [(m.group("name").strip(), m.group("value")) for m in SETTING.finditer(goal or "")]


def without_its_settings(goal: str) -> str:
    """The goal with what it sets taken out: what it asks to be done."""
    return SETTING.sub("", goal or "").strip()


def _a_number(text: str) -> bool:
    return re.fullmatch(r"\d+(?:\.\d+)?", text.strip()) is not None


def _read(reading: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    for region in reading.get("layout") or []:
        if not isinstance(region, dict):
            continue
        text = " ".join(str(region.get("text") or "").split())
        if not text:
            continue
        try:
            x = float(region.get("center_x", region.get("x", 0.0)))
            y = float(region.get("center_y", region.get("y", 0.0)))
        except (TypeError, ValueError):
            continue
        found.append({"text": text, "x": x, "y": y})
    return found


def _numbers_the_tree_gives(reading: dict[str, Any], *, out_of_view: bool = False,
                            ) -> tuple[dict[str, list[dict[str, Any]]], list[list[float]]]:
    """Each setting in view that the window's application says holds a number (core/perception/what_a_window_offers.py),
    by what it is called, with the number it holds (a field, a slider) or the numbers it may be set to (a choice); and
    where each such control is, so that the pixels' reading of the same place is not read as well. With
    ``out_of_view``, those the window holds out of view instead: further down a form, scrolled away."""
    from core.perception.what_a_window_offers import CHOOSE, SLIDE, TYPE

    found: dict[str, list[dict[str, Any]]] = {}
    boxes: list[list[float]] = []
    seen: set[str] = set()
    for one in reading.get("offered") or []:
        if not isinstance(one, dict) or one.get("enabled") is False:
            continue
        box = one.get("box")
        name = " ".join(str(one.get("name") or "").split())
        if not name or box is None or len(box) != 4:
            continue
        at = list(one.get("at") or ())
        if one.get("kind") in (TYPE, SLIDE) and _a_number(str(one.get("value") or "")):
            numbers = [{"text": str(one["value"]), "x": (box[0] + box[2]) / 2, "y": (box[1] + box[3]) / 2, "at": at}]
        elif (one.get("kind") == CHOOSE and one.get("options")
              and all(_a_number(str(option)) for option in one["options"])):
            selected = str(one.get("value") or "")
            numbers = [{"text": str(option), "x": (where[0] + where[2]) / 2, "y": (where[1] + where[3]) / 2,
                        "at": at, "selected": _the_same_number(str(option), selected)}
                       for option, where in zip(one["options"], one.get("option_boxes") or (), strict=False)]
        else:
            continue
        if not out_of_view and one.get("shown") is not False:
            boxes.append([float(v) for v in box])
        if name in seen:
            found[name] = []
        elif (one.get("shown") is False) == out_of_view:
            found[name] = numbers
        seen.add(name)
    return found, boxes


def numbers_beside_labels(reading: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Each label with the numbers shown beside it: on its row to its right, or under it where nothing on the number's
    row is a label. Where the window's application says what a control holding a number is called and what it holds,
    that is what is read there: LIVE 27 November 2026 a row cut in half by the top of a form read "Depul" "44" for
    "Depth" "24" from the pixels, where the application names the field and the number it holds."""
    exact, given = _numbers_the_tree_gives(reading)
    regions = [r for r in _read(reading)
               if not any(box[0] <= r["x"] <= box[2] and box[1] <= r["y"] <= box[3] for box in given)]
    labels = [r for r in regions if any(ch.isalpha() for ch in r["text"])]
    found: dict[str, list[dict[str, Any]]] = {}
    for number in (r for r in regions if _a_number(r["text"])):
        row = [lab for lab in labels if abs(lab["y"] - number["y"]) <= ONE_ROW and lab["x"] < number["x"]]
        if row:
            label = max(row, key=lambda lab: lab["x"])
        else:
            above = [lab for lab in labels if 0 < number["y"] - lab["y"] <= ABOVE_WITHIN
                     and abs(lab["x"] - number["x"]) <= ACROSS_WITHIN]
            if not above:
                continue
            label = max(above, key=lambda lab: lab["y"])
        found.setdefault(label["text"], []).append(number)
    for label, numbers in exact.items():
        if numbers:
            found[label] = numbers
        else:
            found.pop(label, None)
    return found


async def _the_label_for(target_app: str, name: str, labels: list[str]) -> int | None:
    """Choose a control from its observed label and outcomes for this application and setting."""
    from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind

    asked = Asked(kind=WHICH_CONTROL, options=tuple(labels), key=f"{target_app}|{name}",
                  situation={"application": target_app, "setting": name},
                  given_up_after=SETTING_ATTEMPTS, within_s=SHOWS_IN_S * 20, same_situation_only=True)
    heard = await ask_her_mind(asked)
    _HEARD.set(heard)
    return labels.index(heard.chosen) if heard.chosen in labels else None


def _register_her_faculties() -> None:
    from core.cognition.a_decision_asked_of_her_mind import Answer, answers

    @answers("the setting's observed label", kinds=(WHICH_CONTROL,))
    def _by_label(asked: Any) -> Any:
        name = " ".join(str(asked.situation.get("setting") or "").casefold().split())
        matches = [label for label in asked.options if " ".join(label.casefold().split()) == name]
        if not name or len(matches) != 1:
            return None
        label, = matches
        return Answer("the setting's observed label", {label: 1.0}, because="the control names the requested setting")


_register_her_faculties()


async def set_what_the_goal_sets(target_app: str, goal: str, keep: dict[str, Any], reading: dict[str, Any],
                                 read_screen: Any, from_a_window: bool) -> bool:
    """The first setting the goal names that is not yet set, set on this window; whether the window changed for it."""
    from core.capabilities.host_automation import get_host_automation

    from .screen_pursuit import _tell
    from .screen_pursuit_a_way_on import _a_reading
    from .screen_pursuit_surface import click_normalized

    # Every act here is bound to the window that was read: with no application named, nothing is pressed or typed,
    # for an act bound to nothing lands in whatever is in front.
    window_app = str(target_app or "")
    if not window_app:
        return False
    done: dict[str, str] = keep.setdefault("settings_set", {})
    left = [(name, value) for name, value in settings_the_goal_sets(goal) if name not in done]
    if not left:
        return False
    name, value = left[0]
    tried: dict[str, int] = keep.setdefault("settings_tried", {})
    if tried.get(name, 0) >= SETTING_ATTEMPTS:
        return False
    host = get_host_automation()
    bounds = list(reading.get("bounds") or [])
    # A screen is looked down once for a setting: a page with none on it is scrolled through once, and back.
    screen = " | ".join(sorted(r["text"] for r in _read(reading))[:30])
    looked: list[str] = keep.setdefault("settings_looked_down", [])
    may_scroll = screen not in looked
    looked.append(screen)
    steps, under = 0, None
    not_fields: list[str] = keep.setdefault("settings_not_fields", [])
    # Which label sets it is asked of her whole mind, her memory of which control set it here before among it: meaning
    # alone does not tell the strength the next game is to be played at from a rating shown of the last. LIVE 29
    # November 2026 a finished game's window showed "Aura / Unknown ELO", and she set her own rating in the last
    # game's record to 24 for the other player's strength, where on 27 November she had set it by "Depth".
    heard_token = _HEARD.set(None)
    for scrolled in range(SCROLLS_AT_MOST + 1):
        beside = numbers_beside_labels(reading)
        # What the window holds further down is read with what it shows, where its application says it: a person
        # scrolls a form to look for a setting, and the tree has the whole form.
        further, _given = _numbers_the_tree_gives(reading, out_of_view=True)
        labels = [label for label in [*beside, *(one for one in further if further[one] and one not in beside)]
                  if label not in not_fields]
        chosen = await _the_label_for(window_app, name, labels) if labels else None
        if chosen is not None and labels[chosen] not in beside:
            # Out of view: brought into view by its application, and read again where it now is.
            from .screen_pursuit_a_way_on import brought_into_view

            label = labels[chosen]
            window_number = reading.get("window_number")
            if window_number and await asyncio.to_thread(brought_into_view, window_number, window_app, bounds,
                                                         further[label][0]["at"]):
                await asyncio.sleep(SHOWS_IN_S)
                reading = await _a_reading(read_screen, target_app, from_a_window=from_a_window) or {}
                beside = numbers_beside_labels(reading)
            if label not in beside:
                logger.info("the setting %r is held out of view in %r, and was not brought into view", label,
                            target_app)
                return False
        if chosen is not None:
            label = labels[chosen]
            numbers = beside[label]
            break
        if scrolled == SCROLLS_AT_MOST or len(bounds) < 4 or not may_scroll:
            if steps:
                await host.scroll(dy=SCROLL_LINES * steps, at=under)
            logger.info("the setting %r is not to be found in %r", name, target_app)
            return False
        # Further down the form, where its words are: the pointer over them, then a step down.
        regions = _read(reading)
        if not regions:
            return False
        middle_x = sorted(r["x"] for r in regions)[len(regions) // 2]
        middle_y = sorted(r["y"] for r in regions)[len(regions) // 2]
        under = (int(bounds[0] + middle_x * bounds[2]), int(bounds[1] + middle_y * bounds[3]))
        await host.scroll(dy=-SCROLL_LINES, at=under)
        steps += 1
        await asyncio.sleep(SHOWS_IN_S)
        reading = await _a_reading(read_screen, target_app, from_a_window=from_a_window) or {}
    tried[name] = tried.get(name, 0) + 1
    keep["filled_in_after"] = _ways_on_answered(keep)
    held_there = False
    window_number = reading.get("window_number")
    is_choice = len(numbers) > 1 or "selected" in numbers[0]
    before = numbers[0]["text"] if not is_choice else next((n["text"] for n in numbers if n.get("selected")), None)
    if is_choice:
        # Choices beside one label: the one that is the goal's number is pressed.
        same = [n for n in numbers if _the_same_number(n["text"], value)]
        if len(same) != 1:
            logger.info("%r offers %s, not %s", label, [n["text"] for n in numbers], value)
            return False
        option, = same
        if not option.get("selected") and not await click_normalized(option["x"], option["y"], expect_app=window_app, bounds=bounds):
            return False
    elif not _the_same_number(numbers[0]["text"], value):
        field = numbers[0]
        if not await click_normalized(field["x"], field["y"], expect_app=window_app, bounds=bounds):
            return False
        # A number shown is not always a number to type over: LIVE 27 November 2026 a finished game's window read
        # "Aura / Unknown ELO" with a number near it, and she pressed it, chose all and typed "1" into the game.
        await asyncio.sleep(SHOWS_IN_S / 3)
        # What has the typing is asked of the front application, and of the field itself where that names no field: an
        # application that draws its window as a web page may name the page, or nothing, whichever field has it. LIVE 7
        # to 13 December 2026 all twenty-odd presses of the "24" beside "Depth" were given up here, and every game of
        # her practice against the other player was played at its full strength.
        field_focused = not (window_number and field.get("at")) and await _the_typing_goes_to_a_field(host) is True
        if not field_focused:
            field_focused = await asyncio.to_thread(_typing_is_in, window_app, window_number, bounds, field)
        if not field_focused:
            not_fields.append(label)
            tried[name] = tried.get(name, 1) - 1
            has = await _what_has_the_typing(host)
            logger.info("pressing the %s beside %r gave no field to type in: %s has the typing", field["text"], label,
                        has[0] if has else "what cannot be read")
            _came_of_it(label, False)
            return False
        await host.hotkey("command", "a", expect_app=window_app)
        # "Choose all" is an item of an application's menu, and one without it types after what is there: 13 December
        # 2026 a window of a web page took "4" over "24" as "244".
        if await asyncio.to_thread(_all_of_it_is_chosen, window_app, window_number, bounds, field) is False:
            logger.info("the %s beside %r was not all chosen, and was not typed over", field["text"], label)
            return False
        await host.type_text(value, use_clipboard=False, expect_app=window_app)
        # What the field holds is read from the field, as a person reads what they typed in it before going on: LIVE
        # 27 November 2026 a lone "1" typed in a field was not read back from the window's picture at 20:37, and was
        # at 21:53.
        if window_number:
            holds = await asyncio.to_thread(_the_field_holds, window_app, window_number, bounds, field)
            held_there = holds is not None and _the_same_number(holds, value)
        else:
            has = await _what_has_the_typing(host)
            held_there = has is not None and has[0] in TAKES_TYPING and _the_same_number(has[1], value)
        await host.hotkey("tab", expect_app=window_app)
    await asyncio.sleep(SHOWS_IN_S)
    after = await _a_reading(read_screen, target_app, from_a_window=from_a_window) or {}
    same_window = not window_number or after.get("window_number") == window_number
    shown = numbers_beside_labels(after).get(label, []) if same_window else []
    if is_choice:
        selected = [n for n in shown if n.get("selected")]
        control = numbers[0].get("at")
        observed = (len(selected) == 1 and bool(control) and selected[0].get("at") == control
                    and bool(window_number)
                    and _the_same_number(selected[0]["text"], value))
    else:
        observed = len(shown) == 1 and _the_same_number(shown[0]["text"], value)
    if same_window and (held_there or observed):
        done[name] = value
        _noted(target_app, name, before, value)
        # Read back is not yet the control that sets it: that is told when what the goal asks begins, by whether this
        # control stood on the screen it began from.
        heard = _HEARD.get()
        if heard is not None:
            keep.setdefault("settings_waiting", []).append({
                "heard": heard, "label": label, "value": value, "app": target_app, "window": window_number,
                "choice": is_choice, "control": numbers[0].get("at"),
            })
        _HEARD.reset(heard_token)
        _tell(f"I set \"{label}\" to {value}, for {name}.")
        logger.info("set %r to %s in %r, for %s", label, value, target_app, name)
        return True
    logger.info("set %r to %s in %r, and the window shows %s", label, value, target_app, [n["text"] for n in shown])
    # Typed and not seen there: the window is looked at again before what the goal asks is pressed, as a person
    # looks again at a form before sending it. LIVE 27 November 2026 at 20:37 "Start game" was pressed next.
    if tried[name] >= SETTING_ATTEMPTS:
        _came_of_it(label, False)
    return tried[name] < 2


def _ways_on_answered(keep: dict[str, Any]) -> int:
    return len(keep.get("ways_on_answered") or ())


def only_filled_in_since(keep: dict[str, Any]) -> bool:
    """Whether what changed the screen last was a setting of hers: no way on has answered since she filled one in, and
    one was still to be found when she last looked."""
    return keep.get("filled_in_after") == _ways_on_answered(keep) and not keep.get("way_on_found_nothing")


def _came_of_it(label: str, good: bool) -> None:
    from core.cognition.a_decision_asked_of_her_mind import came_of_it

    heard = _HEARD.get()
    if heard is not None:
        came_of_it(heard, label, good)


async def her_practice_begins_from_the_opening(target_app: str) -> bool:
    """A pursuit of her own practice begins from its application as it opens: the application is closed here, and her
    first look starts it again. Whatever was left in it (a game left when someone came to the machine, or when her
    time ran out, a finished game, a menu) is not what she came for, and nobody is using it, since she practises only
    when nobody is at the machine. LIVE 29 November 2026 a game left half played was still open at the next practice
    game, whose 14 minutes went on finding no move on it and no way on to another. Whether it was closed."""
    if not target_app or not FOR_HER_PRACTICE.get():
        return False
    try:
        from core.capabilities.host_automation import get_host_automation

        receipt = await get_host_automation().close_app(target_app)
    # not a failure: an application that cannot be closed is met as it stands, as before.
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError) as why:
        logger.info("%r was not closed before her practice began: %s", target_app, why)
        return False
    closed = bool(getattr(receipt, "success", False) or getattr(receipt, "ok", False))
    if closed:
        logger.info("closed %r, so her practice begins from it as it opens", target_app)
    return closed
