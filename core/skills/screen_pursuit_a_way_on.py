"""A way on through an application, taken by what its labels mean: the card or button nearest what she was asked to do.

Asked to play a game in an application, a person who opens it and finds a page of cards ("Play Chess: play against an
engine or a friend", "Analysis Board", "Puzzles") does not press the arrow keys at it; they read the cards and press the
one that means what they came to do. LIVE 20 November 2026 she opened En Croissant on its start page, took the grid of
five cards for a board, pressed arrows at it for a minute, and gave up: "Nothing I do is changing anything here".

So where the window holds words and nothing she has done there has changed it yet, the words are gathered into the
controls they belong to (a card's heading, its line under it, its button: words stacked close in one column), each
control is read by her encoder against the first act she was asked that is still to do (acts are said in the order they
are done, and "open it" is done once she is in it), and the nearest control is pressed where it is further ahead of the
next than the next is of the one after. Within it the words nearest the act are pressed first; where the screen does not change, the next. A control
that names the application she is in is where she already is, and is left. A control is taken once. Nothing here knows
an application or a word on a button.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np

logger = logging.getLogger("Aura.ScreenPursuit.AWayOn")

__all__ = ["took_a_way_on"]

#: How often the window is read for a way on, in seconds, while nothing she did there has changed it.
LOOKED_EVERY_S = 3.0
#: How long a press is given to change the screen.
SHOWS_IN_S = 1.0
#: Time available to weigh what the control means and what it did before.
DECIDE_WITHIN_S = 20.0
#: Presses a way on is given before it is taken not to answer: a second, for a press that did not land.
PRESSES_OF_A_WAY_ON = 2
#: Words this close, as shares of the window, belong to one control: across, the width of a column of text; down, a
#: line and a half of a card.
SAME_COLUMN = 0.06
SAME_CARD = 0.09
#: The most runs of words a thing drawn to be pressed says what it does in: a card's heading, its line and its button.
#: A box of more is something to read (a list of moves, a page of notes).
SAYS_AT_MOST = 3


def _middle(box: Any) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2)


def _from_the_tree(reading: dict[str, Any], *, out_of_view: bool = False) -> list[dict[str, Any]]:
    """The things to press the window's application says it has and shows (core/perception/what_a_window_offers.py),
    each as the runs of words that say what it does: a button with the words read before it (a card's heading and its
    line, then the button), and each option of a choice (a radio button, a row of a sidebar) with the choice's label
    and the heading the row is under. Each run carries the control it
    belongs to, and the one that is pressed carries where the control is in the tree, so that it is pressed as the
    application knows it and not by where its words are drawn. Fields, boxes and sliders are set as settings
    (core/skills/screen_pursuit_a_setting.py), not pressed as ways on. With ``out_of_view``, those it holds out of
    view instead: further down a page, scrolled away."""
    from core.perception.what_a_window_offers import CHOOSE, PRESS

    found: list[dict[str, Any]] = []
    for at, one in enumerate(reading.get("offered") or []):
        if not isinstance(one, Mapping) or (one.get("shown") is False) != out_of_view or one.get("enabled") is False:
            continue
        before = list(zip(one.get("before") or (), one.get("before_boxes") or (), strict=False))
        headings: list[tuple[str, ...]] = []
        chosen_already = ""
        drawn = "" if out_of_view or one.get("kind") != PRESS or one.get("name") else _drawn_on(one.get("box"), reading)
        if one.get("kind") == PRESS and (one.get("name") or drawn):
            pressed = [(str(one.get("name") or drawn), one.get("box"), tuple(one.get("at") or ()), one.get("role"))]
        elif one.get("kind") == CHOOSE and one.get("options"):
            chosen_already = str(one.get("value") or "")
            pressed = [(str(option), box, tuple(place), "")
                       for option, box, place in zip(one["options"], one.get("option_boxes") or (),
                                                     one.get("option_at") or (), strict=False)]
            headings = [tuple(heading) for heading in one.get("option_before") or ()]
            # What the choice is called says what each of its options is a choice of, where its words do not: said at
            # the top of each option, as a label is read before what it labels.
            if one.get("name") and one["name"] not in (text for text, _where in before):
                before.append((str(one["name"]), None))
        else:
            continue
        for index, (name, box, place, role) in enumerate(pressed):
            if box is None or len(box) != 4:
                continue
            control = f"{at}.{index}"
            under = [(text, None) for text in (headings[index] if index < len(headings) else ())]
            for text, where in [*before, *under]:
                if where is None:
                    # Said of this option: at its top, before its own words.
                    where = (box[0], box[1], box[2], box[1])
                if len(where) == 4 and str(text).strip():
                    x, y = _middle(where)
                    found.append({"text": " ".join(str(text).split()), "x": x, "y": y, "control": control,
                                  "within": [float(v) for v in where]})
            x, y = _middle(box)
            found.append({"text": " ".join(name.split()), "x": x, "y": y, "control": control, "native_button": True,
                          "within": [float(v) for v in box], "at": list(place), "role": role,
                          # What the tree calls it, by which it is known again when pressed: none, for one called by
                          # what is drawn on it.
                          "name": "" if drawn else name,
                          # Whether it is the option its choice holds now: pressing it again changes nothing.
                          "chosen": bool(chosen_already) and name == chosen_already})
    return found


def _drawn_on(box: Any, reading: dict[str, Any]) -> str:
    """What is written on a button its application gives no name: the words her eyes read inside it, top to bottom and
    left to right, a sign as much as a word. A button is called by what is written on it. LIVE 6 December 2026 En
    Croissant's new-tab button had no name in its tree and a "+" drawn on it, and with no name it was no way on: the
    guide to it said to press the "+" button."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ""
    inside = []
    for region in reading.get("layout") or []:
        if not isinstance(region, Mapping):
            continue
        text = " ".join(str(region.get("text") or "").split())
        try:
            x = float(region.get("center_x", region.get("x", -1.0)))
            y = float(region.get("center_y", region.get("y", -1.0)))
        except (TypeError, ValueError):
            continue
        if text and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            inside.append((y, x, text))
    return " ".join(text for _y, _x, text in sorted(inside))


def _said_by_the_tree(region: dict[str, Any], tree: list[dict[str, Any]]) -> bool:
    """Whether words read from the pixels are drawn where the tree already says what is: inside a button or an option
    it gives, or on words it gives."""
    return any(_holds(one["within"], region) for one in tree)


def _regions(reading: dict[str, Any]) -> list[dict[str, Any]]:
    tree = _from_the_tree(reading)
    found = []
    for region in reading.get("layout") or []:
        if not isinstance(region, dict):
            continue
        text = " ".join(str(region.get("text") or "").split())
        if not text or (not any(ch.isalpha() for ch in text) and not region.get("native_button")):
            continue
        try:
            x = float(region.get("center_x", region.get("x", 0.0)))
            y = float(region.get("center_y", region.get("y", 0.0)))
        except (TypeError, ValueError):
            continue
        one = {"text": text, "x": x, "y": y}
        if region.get("native_button"):
            one["native_button"] = True
        if isinstance(region.get("within"), (list, tuple)) and len(region["within"]) == 4:
            one["within"] = [float(v) for v in region["within"]]
        # What the tree gives is what is there; the pixels' reading of the same place is a guess at it.
        if tree and _said_by_the_tree(one, tree):
            continue
        found.append(one)
    return [*tree, *found]


def _a_box_of_its_own(control: list[dict[str, Any]], controls: list[list[dict[str, Any]]]) -> bool:
    """Whether a control's words are drawn in a box that holds no other control's words, and say no more than a card
    does: a button, or a card, as against words set on a page among others. The box is the smallest drawn around any of its words (read with them,
    core/perception/what_the_pixels_show.py)."""
    boxes = [r["within"] for r in control if "within" in r]
    if not boxes or len(control) > SAYS_AT_MOST:
        return False
    box = min(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return not any(_holds(box, r) for other in controls if other is not control for r in other)


def _holds(box: list[float] | None, region: dict[str, Any]) -> bool:
    return box is not None and box[0] <= region["x"] <= box[2] and box[1] <= region["y"] <= box[3]


def _drawn_together(one: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether two runs of words may be one control by what is drawn around them: where the box drawn around either
    holds the other (a card's heading and its button), or nothing is seen drawn around them. A button's words and the
    words under it in another box are two things."""
    mine, theirs = one.get("within"), other.get("within")
    if mine is None or theirs is None:
        return True
    return _holds(mine, other) or _holds(theirs, one)


def _controls(regions: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Words stacked close in one column, top to bottom, and drawn in one box, as one control. Words the application
    says belong to one control are that control, and are not joined to any other by where they are drawn."""
    joined = list(range(len(regions)))

    def root(i: int) -> int:
        while joined[i] != i:
            joined[i] = joined[joined[i]]
            i = joined[i]
        return i

    for i, one in enumerate(regions):
        for j in range(i + 1, len(regions)):
            other = regions[j]
            if "control" in one or "control" in other:
                if one.get("control") is not None and one.get("control") == other.get("control"):
                    joined[root(i)] = root(j)
                continue
            if (abs(one["x"] - other["x"]) <= SAME_COLUMN and abs(one["y"] - other["y"]) <= SAME_CARD
                    and _drawn_together(one, other)):
                joined[root(i)] = root(j)
    groups: dict[int, list[dict[str, Any]]] = {}
    for i, region in enumerate(regions):
        groups.setdefault(root(i), []).append(region)
    return [sorted(group, key=lambda r: r["y"]) for group in groups.values()]


def _stands_out(scores: list[float]) -> int | None:
    """The one that stands out: further ahead of the next than the next is of the one after it."""
    if len(scores) < 2:
        return 0 if scores else None
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    lead = scores[order[0]] - scores[order[1]]
    behind = scores[order[1]] - scores[order[2]] if len(order) > 2 else 0.0
    return order[0] if lead > behind else None


#: How far a control's words are to say what was asked, of the +1 that says it outright, to be taken as saying it:
#: nearer to that than to the 0 of words that bear on it neither way.
SAYS_IT = 0.5


def _the_one_that_says_it(scores: list[float], read: bool) -> int | None:
    """The control to take by its words. Where they were ``read`` for what they do, it is one whose words say what was
    asked: the one that stands out, or the one that says it furthest where several do and none stands out, which
    _which_leads_on then weighs with where each has led. Where only nearness is known, the one that stands out.

    LIVE 13 December 2026, at a form that sets up a game, "Start game" said it (0.97) and so did one of two tabs left
    open, "New Game" (0.94), the other misread (0.53). None stood out, so she was stuck on it, looked up how a game is
    begun, and pressed "+" for a page's "Use online analysis" (0.03)."""
    chosen = _stands_out(scores)
    if not read:
        return chosen
    if chosen is None and scores:
        chosen = max(range(len(scores)), key=scores.__getitem__)
    return chosen if chosen is not None and scores[chosen] > SAYS_IT else None


def _names(text: str, app: str) -> bool:
    """Whether words name the application she is in: where she is already is no way further into it."""
    import re

    letters = re.sub(r"[^a-z0-9]+", "", str(app or "").lower())
    return bool(letters) and letters in re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _acts_still_to_do(goal: str, app: str) -> list[str]:
    """Each act she was asked, apart, less those done by her being in ``app``: "open it and play a game against X" is
    two, and the first is done once she is in. One that names where she is and asks more there ("start a fresh game of
    chess in En Croissant") is not done by being in it."""
    from core.language.what_she_is_asked_to_do import the_parts_that_ask_her

    return [act for act in (the_parts_that_ask_her(goal) or [goal]) if not _done_by_being_in(act, app)] or [goal]


def _done_by_being_in(act: str, app: str) -> bool:
    """Whether an act asked is done by her being in ``app``: it names it, and asks nothing more there."""
    from core.language.what_she_is_asked_to_do import asks_only_to_be_in

    return bool(_names(act, app)) and asks_only_to_be_in(act, app) is not False


def _the_words_differ(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> bool:
    one = {r["text"] for r in before}
    other = {r["text"] for r in after}
    if not one and not other:
        return False
    return len(one ^ other) > 0.3 * max(len(one), len(other))


#: The longest a reading is waited on before it is taken to show nothing.
READ_AT_MOST_S = 5.0


async def _a_reading(read_screen: Any, target_app: str, *, from_a_window: bool = True) -> dict[str, Any] | None:
    """A careful reading of the window: its own pixels at full size, read for words; where those cannot be had, the
    pursuit's reading. None where none comes back in time: a look that does not come back is not a look. LIVE 20
    November 2026 the pursuit's quick reading of En Croissant's start page gave "Plav Chess", "Analwcie Dnard Open" and
    "Train uane abaee alilll", and nothing on it meant anything; the window's own pixels read "Play Chess", "Play
    against an engine or a friend", "Play" in a quarter of a second."""
    import asyncio

    try:
        careful = (await asyncio.wait_for(_its_own_pixels_read(target_app), timeout=READ_AT_MOST_S)
                   if from_a_window else None)
        if careful:
            return careful
        return await asyncio.wait_for(read_screen(target_app), timeout=READ_AT_MOST_S)
    except (TimeoutError, OSError, RuntimeError) as why:
        logger.info("the window was not read for a way on (%s)", type(why).__name__)
        return None


#: The time the window's tree is given. It is read while the pixels are, and both are done within one look with what
#: follows them (the boxes drawn around the words, the buttons under them): half the look for the tree leaves the
#: other half for those.
TREE_READ_S = READ_AT_MOST_S / 2


async def _its_own_pixels_read(target_app: str) -> dict[str, Any] | None:
    import asyncio
    from dataclasses import asdict

    from core.capabilities import window_server
    from core.perception.what_a_window_offers import offered_in
    from core.perception.what_the_pixels_show import _the_pixels_of, recognize_text

    window = await asyncio.to_thread(window_server.window_of, target_app)
    if window is None:
        return None
    # What the window's application says it offers, read while its pixels are: each control as the application knows
    # it, exactly, where the pixels give words to be grouped into controls by where they stand.
    tree = asyncio.ensure_future(asyncio.to_thread(offered_in, window, within_s=TREE_READ_S))
    picture = await _the_pixels_of(window)
    if picture is None:
        tree.cancel()
        return None
    pixels = np.asarray(picture)
    words = await asyncio.to_thread(recognize_text, np.ascontiguousarray(pixels[:, :, 2::-1]))
    tall, wide = pixels.shape[:2]
    layout = []
    for region in words or []:
        x = float(region.get("center_x", region.get("x", 0.0)) or 0.0)
        y = float(region.get("center_y", region.get("y", 0.0)) or 0.0)
        # Fractions of the picture, top-left, as every reading gives them.
        layout.append({"text": region.get("text", ""), "center_x": x / wide if x > 1.5 else x,
                       "center_y": y / tall if y > 1.5 else y})
    # The boxes drawn around the words, as the pursuit's own reading gives them: what tells one card from the heading of
    # the panel under it. LIVE 5 December 2026 this reading had none, "Recent Files" under the "Play Chess" card was
    # read as part of the card, and the card was no longer weighed as a thing to press. She pressed "Train".
    await asyncio.to_thread(_boxed, pixels, layout)
    await asyncio.to_thread(_name_native_buttons, window, layout)
    offered = await tree
    if not layout:
        return None
    reading = {"ok": True, "layout": layout, "bounds": list(window.bounds), "window_number": window.number}
    if offered:
        reading["offered"] = [asdict(one) for one in offered]
    return reading


def _boxed(pixels: Any, layout: list[dict[str, Any]]) -> None:
    """Each run of words given the smallest box drawn around it (core/perception/what_the_pixels_show.py)."""
    from core.perception.what_the_pixels_show import _boxed_in, panels_in

    _boxed_in(layout, panels_in(np.ascontiguousarray(pixels[:, :, :3])))


def _native_button_at(window: Any, x: float, y: float) -> Any:
    """The enabled button that owns a point in these window coordinates."""
    if not (0 <= x < 1 and 0 <= y < 1):
        return None
    from ApplicationServices import AXUIElementCopyElementAtPosition, AXUIElementCreateApplication

    from .their_player import _read

    root = AXUIElementCreateApplication(window.pid)
    left, top, width, height = window.bounds
    error, element = AXUIElementCopyElementAtPosition(root, left + x * width, top + y * height, None)
    if error or element is None:
        return None
    if _read(element, "AXRole") == "AXStaticText":
        element = _read(element, "AXParent")
    if element is not None and _read(element, "AXRole") == "AXButton" and _read(element, "AXEnabled"):
        return element
    return None


def _name_native_buttons(window: Any, layout: list[dict[str, Any]]) -> None:
    """Read the role and accessible name at visible labels in the same window."""
    from .their_player import _read

    candidates = [
        region for region in layout
        if str(region.get("text") or "").strip()
    ]
    try:
        for region in candidates[:40]:
            button = _native_button_at(window, region["center_x"], region["center_y"])
            if button is None:
                continue
            names = [" ".join(str(value).split()) for key in ("AXTitle", "AXDescription", "AXHelp")
                     if (value := _read(button, key))]
            seen = " ".join(region["text"].split())
            symbolic = all(unicodedata.category(char)[0] in {"P", "S"} for char in seen)
            if names and symbolic:
                region["text"] = names[0]
            if any(name.casefold() == region["text"].casefold() for name in names):
                region["native_button"] = True
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("native controls could not be read: %s", type(exc).__name__)


def _press_native_button(window_number: int, target_app: str, bounds: list[int], region: dict[str, Any]) -> bool:
    """Activate the native button under a visible label from the same window."""
    from core.capabilities import window_server

    try:
        from .their_player import _read, press

        window = window_server.window_of(target_app, on_screen_only=True)
        if window is None or window.number != window_number or tuple(bounds) != window.bounds:
            return False
        element = _native_button_at(window, region["x"], region["y"])
        if element is None:
            return False
        label = " ".join(region["text"].split()).casefold()
        if not any(
            " ".join(str(_read(element, name) or "").split()).casefold() == label
            for name in ("AXTitle", "AXDescription", "AXHelp")
        ):
            return False
        if window_server.front_owner() != window.owner:
            return False
        return press(element)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("native button press unavailable: %s", type(exc).__name__)
        return False


def _press_where_the_tree_has_it(window_number: int, target_app: str, bounds: list[int], region: dict[str, Any]) -> bool:
    """Press the control the window's tree has where it had it when it was read, where it is still that control: of
    the same role and called the same."""
    from core.capabilities import window_server
    from core.capabilities.her_hand_on_the_desktop import shown
    from core.perception.what_a_window_offers import element_at, middle_of, name_of

    try:
        from .their_player import _read, press

        window = window_server.window_of(target_app, on_screen_only=True)
        if window is None or window.number != window_number or tuple(bounds) != window.bounds:
            return False
        element = element_at(window, tuple(region["at"]))
        if element is None:
            return False
        role = " ".join(str(_read(element, "AXRole") or "").split())
        if (region.get("role") and role != region["role"]) or name_of(element, _read) != region.get("name"):
            return False
        if window_server.front_owner() != window.owner:
            return False
        # Shown on the desktop as her hand where the control is, as a press with the pointer is: the tree's press
        # does not move the pointer, and was shown nowhere.
        how, middle = _how_it_is_acted_on(element) or "press", middle_of(element)
        shown(how, "started", at=middle, name=str(region.get("name") or region.get("text") or ""), using=target_app)
        done = _pressed_or_chosen(element, press)
        shown(how, "completed" if done else "failed", at=middle, using=target_app)
        return done
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("the control could not be pressed where the tree has it: %s", type(exc).__name__)
        return False


def brought_into_view(window_number: int, target_app: str, bounds: list[int], at: Any) -> bool:
    """Ask the application to scroll the control its window's tree has at ``at`` into view, as a person scrolls to a
    setting further down a form; whether it took the asking."""
    from core.capabilities import window_server
    from core.perception.what_a_window_offers import scroll_into_view

    try:
        window = window_server.window_of(target_app, on_screen_only=True)
        if window is None or window.number != window_number or tuple(bounds) != window.bounds:
            return False
        return scroll_into_view(window, tuple(at))
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("the control could not be brought into view: %s", type(exc).__name__)
        return False


def _how_it_is_acted_on(element: Any) -> str:
    """How the application says a control is acted on: "press" where it can be pressed (a button, a radio button),
    "choose" where it can be chosen (a row of a list, which is selected and not pressed), and "" where neither."""
    from ApplicationServices import AXUIElementCopyActionNames, AXUIElementIsAttributeSettable

    error, actions = AXUIElementCopyActionNames(element, None)
    if not error and "AXPress" in (actions or ()):
        return "press"
    error, settable = AXUIElementIsAttributeSettable(element, "AXSelected", None)
    return "choose" if not error and settable else ""


def _pressed_or_chosen(element: Any, press: Any) -> bool:
    """A control acted on as the application says it is acted on (_how_it_is_acted_on)."""
    from ApplicationServices import AXUIElementSetAttributeValue

    how = _how_it_is_acted_on(element)
    if how == "press":
        return bool(press(element))
    return how == "choose" and AXUIElementSetAttributeValue(element, "AXSelected", True) == 0


async def _touch_control(region: dict[str, Any], reading: dict[str, Any], target_app: str, *, retry: bool) -> bool:
    import asyncio

    from core.runtime.proof_policy import proof_run_active

    from .screen_pursuit_surface import click_normalized

    bounds = list(reading.get("bounds") or [])
    window = reading.get("window_number")
    # A control the tree gives is pressed through the tree first, and where that press was taken and nothing came of
    # it, with the pointer the next time, as a person presses it: LIVE 6 December 2026 En Croissant took the press of
    # its "New Game" tab through the tree and did not change tabs. One read from the pixels is pressed with the pointer
    # first, and through the tree where that did not land.
    through_the_tree = (not retry) if region.get("at") else (retry or region.get("native_button"))
    if through_the_tree and window and not proof_run_active():
        press = _press_where_the_tree_has_it if region.get("at") else _press_native_button
        if await asyncio.to_thread(press, window, target_app, bounds, region):
            return True
    if await click_normalized(region["x"], region["y"], expect_app=target_app, bounds=bounds):
        return True
    # Her hand does not press where another application has come in front. Hers is brought back, and pressed in then.
    from .screen_pursuit_looking import _bring_the_thing_back_to_the_front

    return (await _bring_the_thing_back_to_the_front(target_app)
            and await click_normalized(region["x"], region["y"], expect_app=target_app, bounds=bounds))


def _never_made(keep: dict[str, Any], label: str) -> None:
    """A press refused before it was made is none. LIVE 19 December 2026 "Start game" was refused, and as it was counted
    she took the board behind it for a game she had begun, and never pressed it again. It is tried again as often as a
    press that was made and did nothing."""
    keep["ways_on_taken"].remove(label)
    keep.setdefault("ways_on_refused", []).append(label)
    logger.info("the press of %r was refused before it was made", label[:80])


async def _pressed(region: dict[str, Any], before: list[dict[str, Any]], target_app: str, reading: dict[str, Any],
                   keep: dict[str, Any], read_screen: Any, from_a_window: bool) -> bool:
    """Press one label and see whether the screen changed for it."""
    import asyncio

    from .screen_pursuit import _tell
    taken = keep.setdefault("ways_on_taken", [])
    retry = region["text"] in taken
    taken.append(region["text"])
    if not await _touch_control(region, reading, target_app, retry=retry):
        _never_made(keep, region["text"])
        return False
    await asyncio.sleep(SHOWS_IN_S)
    after = await _a_reading(read_screen, target_app, from_a_window=from_a_window)
    _what_it_led_to(target_app, before, region, after)
    if after and after.get("ok") is not False and _the_words_differ(before, _regions(after)):
        keep.setdefault("ways_on_answered", []).append(region["text"])
        keep["last_control_transition"] = region["text"]
        _tell(f"I pressed \"{region['text']}\": it's the next step here toward what you asked.")
        return True
    return False


def _what_it_led_to(target_app: str, before: list[dict[str, Any]], region: dict[str, Any],
                    after: dict[str, Any] | None) -> None:
    """What a press led to, kept for the next time: the labels the screen came to show and stopped showing."""
    if not after or after.get("ok") is False:
        return
    from .screen_pursuit_what_a_control_led_to import noted

    noted(target_app, [r["text"] for r in before], region["text"], [r["text"] for r in _regions(after)])


async def _a_way_through(target_app: str, act: str, regions: list[dict[str, Any]], keep: dict[str, Any],
                         held_against: set[str]) -> dict[str, Any] | None:
    """The label to press toward ``act`` by what she has seen the controls here lead to, or None."""
    import asyncio

    from core.language.learned_matcher import embed_sentences

    from .screen_pursuit_what_a_control_led_to import a_way_through, labels_to_weigh

    present = [region["text"] for region in regions]
    counts = Counter(present)
    unavailable = {
        label for label, count in counts.items()
        if count > 1 or not any(char.isalpha() for char in label) or _names(label, target_app)
    }
    labels = await asyncio.to_thread(labels_to_weigh, target_app, present)
    if not labels:
        return None
    vectors = await asyncio.to_thread(embed_sentences, [act, *labels])
    if len(vectors) != len(labels) + 1:
        return None
    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    means = {label: float(score) for label, score in zip(labels, matrix[1:] @ matrix[0], strict=True)}
    # Pressed in this pursuit without what was asked coming of it, or led nowhere when pressed for this before.
    spent = {text for done in [*keep.get("ways_on_taken", []), *keep.get("ways_on_answered", []), *_refused_as_often(keep)]
             for text in str(done).split(" / ")} | held_against | unavailable
    found = await asyncio.to_thread(a_way_through, target_app, present, means, spent)
    if found is None:
        return None
    label, why = found
    logger.info("a way through %r for %r: %r, %s", target_app, act[:60], label[:60], why)
    return next((r for r in regions if r["text"] == label), None)


def _a_surface_of_controls(layout: list[dict[str, Any]]) -> bool:
    """Whether what a window shows is mostly labels said in words: an application's own interface (a start page, a
    setup form, a dialog), not a world of tiles, numbers or things that move. Every run of text read counts, numbers
    as well: a board of numbered tiles with a "New Game" button under it is a world, not a form."""
    import re

    texts = [" ".join(str((region or {}).get("text") or "").split()) for region in layout or []]
    texts = [text for text in texts if text]
    if len(texts) < 3:
        return False
    in_words = sum(1 for text in texts if re.search(r"[^\W\d_]{2,}", text))
    return in_words >= 0.6 * len(texts)


async def took_a_way_on(target_app: str, goal: str, keep: dict[str, Any], *, nothing_answered: bool,
                        seen: dict[str, Any] | None = None) -> bool:
    """Press the control in ``target_app``'s window whose words mean most nearly ``goal``, where the window is a
    surface of controls, or nothing she has done there has changed the screen yet; whether the screen changed for it.

    Sets ``keep["surface_is_controls"]`` from each look, and ``keep["way_on_found_nothing"]`` where it read the window
    and found nothing to press."""
    from .screen_pursuit import read_screen
    from .screen_pursuit_on_a_page import on_her_page

    now = time.monotonic()
    if not target_app or not goal or on_her_page() is not None:
        return False
    # Not where the look just taken failed: a capture that wedged once is not asked again this cycle.
    if seen is not None and seen.get("ok") is False:
        return False
    # A window's own pixels only where the look just taken was of a window: a reading given any other way (a test's,
    # a page's) is the whole of what there is to read, and the desktop is not looked at behind it.
    from_a_window = seen is None or bool(seen.get("window_number"))
    # What kind of surface this is comes first, from the look just taken. One of labelled controls is pressed by what
    # its controls mean, whatever her keys did on another surface of the same application: LIVE 20 November 2026 her
    # record of En Croissant said her keys had done something there, and she pressed arrows at its start page.
    if seen is not None:
        keep["surface_is_controls"] = bool(from_a_window and _a_surface_of_controls(seen.get("layout") or []))
    if not (nothing_answered or keep.get("surface_is_controls")):
        # A screen with no controls to read is not one she is stuck at for want of being told.
        keep.pop("needs_to_be_told", None)
        return False
    if now - float(keep.get("way_on_looked_at", -1e9)) < LOOKED_EVERY_S:
        return False
    keep["way_on_looked_at"] = now
    keep["way_on_found_nothing"] = False
    keep.pop("needs_to_be_told", None)
    reading = await _a_reading(read_screen, target_app, from_a_window=from_a_window)
    if not reading or reading.get("ok") is False:
        return False
    keep["surface_is_controls"] = bool(from_a_window and _a_surface_of_controls(reading.get("layout") or []))
    if not (nothing_answered or keep["surface_is_controls"]):
        return False
    from .screen_pursuit_bearings import RESTART_LABELS, a_finished_board_is_showing

    if (
        re.search(r"\b(?:(?:new|fresh) (?:game|match|round)|play again|start over)\b", goal, re.IGNORECASE)
        and a_finished_board_is_showing(reading)
    ):
        keep["surface_is_controls"] = True
        keep["way_on_found_nothing"] = True
        regions = _regions(reading)
        ways_back = [region for region in regions if region["text"].casefold() in RESTART_LABELS]
        if len(ways_back) != 1 or ways_back[0]["text"] in keep.get("ways_on_taken", ()):
            return False
        pressed = await _pressed(ways_back[0], regions, target_app, reading, keep, read_screen, from_a_window)
        keep["way_on_found_nothing"] = not pressed
        return pressed
    # What the goal sets comes before what it asks done: a form is filled in before it is sent
    # (core/skills/screen_pursuit_a_setting.py).
    from .screen_pursuit_a_setting import set_what_the_goal_sets, without_its_settings
    from .screen_pursuit_what_a_control_led_to import reached_a_known_destination, transitions_known_here

    labels = [region["text"] for region in _regions(reading)]
    transitions = await asyncio.to_thread(transitions_known_here, target_app, labels)
    via = keep.get("last_control_transition")
    if (keep.get("board_kinds_unresolved") and not transitions and via
            and await asyncio.to_thread(reached_a_known_destination, target_app, labels, via)):
        logger.info("%r shows a known destination while the board is being read again", target_app)
        keep["surface_is_controls"] = False
        return False
    if from_a_window and transitions:
        keep["surface_is_controls"] = True

    if await set_what_the_goal_sets(target_app, goal, keep, reading, read_screen, from_a_window):
        keep.pop("way_on_looked_at", None)
        return True
    from .screen_pursuit_finding_out_how import how_much_she_has_found_out

    found_out_before = how_much_she_has_found_out(keep)
    pressed = await _a_way_on_pressed(target_app, without_its_settings(goal), keep, reading, read_screen, from_a_window,
                                      transitions=transitions)
    # A look in which she found out more of how it is done (a question put, steps read, a step found to be one she
    # cannot do) is no fruitless look: the run goes on to try it. A run ends after three fruitless looks in a row, and
    # each look puts one question, so she was stopped before she could ask about the steps of a page or read another.
    keep["way_on_found_nothing"] = not pressed and how_much_she_has_found_out(keep) == found_out_before
    if pressed:
        from .screen_pursuit_a_setting import note_a_way_on_pressed

        note_a_way_on_pressed(keep, reading, target_app)
        # What the press brought has not been read yet, so it is not waited on. LIVE 21 December 2026 "Play" was pressed
        # 1.2 s after the look that chose it, the form it brought was not read for being within the interval, and she
        # pressed "Start game" 11 s after it came up.
        keep.pop("way_on_looked_at", None)
    else:
        # Nothing she can see, has pressed or has found out leads on: what she needs to be told, where finding out how
        # has given all it can, is what the pursuit ends with (core/skills/screen_pursuit_finding_out_how.py).
        from .screen_pursuit_finding_out_how import what_she_needs_to_be_told

        keep["needs_to_be_told"] = what_she_needs_to_be_told(keep)
    return pressed


#: The kind of decision which control leads on is, as her whole mind is asked it
#: (core/cognition/a_decision_asked_of_her_mind.py).
WAY_ON = "which control leads on to what was asked"


def _register_what_reads_a_way_on() -> None:
    from core.cognition.a_decision_asked_of_her_mind import Answer, answers

    @answers("her sense of what the words mean", kinds=(WAY_ON,))
    def _by_meaning(asked: Any) -> Any:
        meant = asked.situation.get("meant")
        if meant not in asked.options:
            return None
        return Answer("her sense of what the words mean", _as_near_as_meant(meant, asked.situation.get("meaning")),
                      because="it means most nearly what was asked")


def _as_near_as_meant(meant: str, meaning: Any) -> dict[str, float]:
    """How much the words say for each control the choice was made among: the one chosen by them fully, one that means
    no more than the middle of what the screen says nothing, and the rest by where they stand between. Two controls
    that mean what was asked as nearly as each other are both spoken for: LIVE 5 December 2026 at En Croissant's start
    page "Puzzles" and "Play Chess" were both 0.85 from "start a fresh game of chess", and the words spoke for
    "Puzzles" alone, so her memory of what "Play Chess" had led to 26 times could not be heard against them."""
    if not isinstance(meaning, Mapping) or "middle" not in meaning or meant not in (meaning.get("of") or {}):
        return {meant: 1.0}
    scores, middle = dict(meaning["of"]), float(meaning["middle"])
    top = float(scores[meant])
    if top <= middle:
        return {meant: 1.0}
    return {text: max(-1.0, min(1.0, (float(score) - middle) / (top - middle))) for text, score in scores.items()}


_register_what_reads_a_way_on()


#: How the words of a control are read against what was asked: as what the request asks to do. The nearness of the
#: words alone, which this replaces, finds what is about the same thing. LIVE 5 December 2026 "Puzzles: Train your
#: chess skills" was as near "play a game of chess against Stockfish" as "Play Chess: Play against an engine or a
#: friend" (0.75 and 0.75), and she pressed "Train".
#: Chosen among three ways of putting it on 38 requests at the screens of eleven applications, none of them En
#: Croissant, and held on 40 more at twelve others written after it was chosen. Read as here, against the act still to
#: do, it put the right control first for 29 and 23 of them, against 23 and 20 by nearness (52 of 78 against 43; 40
#: against 35 where the first also stood out). Both were wrong for 14 of the 78, most of them a control named by a
#: convention its words do not state ("Spam" for junk, "Trash" for what was deleted, "Drafts" for an email begun,
#: "Sent" for one sent). Weighing nearness in with it did no better (55 of 78 against 54, read against the whole
#: request).
ASKS_TO = "This asks to {}."


def what_each_says_it_does(asked: str, controls: list[list[dict[str, Any]]]) -> list[float] | None:
    """For each control, how far ``asked`` asks for what its words say, -1 to +1, by the run of its words that says it
    most nearly (a card's heading, its line, its button); None where the reading cannot be had."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    runs = [(at, str(region["text"])) for at, control in enumerate(controls) for region in control]
    phrased = list(dict.fromkeys(ASKS_TO.format(text[:1].lower() + text[1:]) for _at, text in runs))
    bears = how_far_each_follows(asked, phrased) if phrased else None
    if bears is None or len(bears) != len(phrased):
        return None
    reading = dict(zip(phrased, bears, strict=True))
    best = [-1.0] * len(controls)
    for at, text in runs:
        best[at] = max(best[at], float(reading[ASKS_TO.format(text[:1].lower() + text[1:])]))
    return best


def _has_led_on_each_time(target_app: str, act: str, texts: list[str]) -> int | None:
    """The one control here that has led on to ``act`` every time it was pressed for it, and as often at least as a way
    on is given; None where none has, or more than one. What its words say was read when it was first pressed, and its
    presses have borne that out. LIVE 21 December 2026, asked to play Stockfish, she read all that En Croissant's start
    page says for 13 s before pressing "Play", which had led on for the same request seven times of seven."""
    from core.cognition.a_decision_asked_of_her_mind import Asked, what_each_came_to

    came = what_each_came_to(Asked(kind=WAY_ON, options=tuple(dict.fromkeys(texts)), key=f"{target_app}|{act}"))
    led = [text for text, (good, tried) in came.items() if good == tried >= PRESSES_OF_A_WAY_ON]
    return texts.index(led[0]) if len(led) == 1 else None


async def _known_way_on(target_app: str, act: str, controls: list[list[dict[str, Any]]], texts: list[str],
                        keep: dict[str, Any], taken: list[str]) -> tuple[int, Any] | None:
    """The control that has led on to ``act`` each time (``_has_led_on_each_time``), with her whole mind's word on it;
    None where there is none, where it has answered in this pursuit already, or where her mind says another. Nothing is
    read by its meaning for it: LIVE 21 December 2026 she knew the way on by her record, and still waited 9 s to have
    every label here read, while what she had asked her sources held the reader."""
    known = await asyncio.to_thread(_has_led_on_each_time, target_app, act, texts)
    if known is None or _answered(keep, taken, " / ".join(r["text"] for r in controls[known])):
        return None
    logger.info("%r in %r has led on to %r each time it was pressed for it", texts[known][:60], target_app, act[:60])
    heard = await _which_leads_on(target_app, act, texts, "", by_her_record=True)
    return (known, heard) if heard.chosen == texts[known] else None


async def _which_leads_on(target_app: str, act: str, texts: list[str], meant: str,
                          meaning: Mapping[str, Any] | None = None, *, step: str = "", step_names: str = "",
                          by_her_record: bool = False) -> Any:
    """Which control leads on to ``act``, as her whole mind reads it: what the words mean, her memory of where each
    control led when it was pressed for this in this application before, or for something like it, and the control the
    step she read of how it is done names (``step_names``). ``by_her_record`` where what each came to for this very act
    is enough, and requests like it are not looked for."""
    from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind

    situation = {"application": target_app, "meant": meant, "meaning": meaning or {}}
    if step_names:
        situation.update(step=step, step_names=step_names)
    # Given up after as many presses as one pursuit gives a way on, across pursuits as within one.
    return await ask_her_mind(Asked(kind=WAY_ON, options=tuple(dict.fromkeys(texts)), key=f"{target_app}|{act}",
                                    situation=situation, given_up_after=PRESSES_OF_A_WAY_ON,
                                    same_situation_only=by_her_record, within_s=DECIDE_WITHIN_S))


def ways_on_came_to(keep: dict[str, Any], *, led_on: bool | None) -> None:
    """What the ways on pressed in this pursuit came to: each led on where what was asked began or the pursuit was
    done (``led_on`` True); where it ended without it (False), the last pressed led nowhere and the rest are not known."""
    from core.cognition.a_decision_asked_of_her_mind import came_of_it

    pressed = keep.pop("ways_on_heard", [])
    if led_on:
        for heard, text in pressed:
            came_of_it(heard, text, True)
        # And what she read of how it is done, where she followed it there: kept, to be asked first the next time.
        from .screen_pursuit_finding_out_how import kept_as_worked

        kept_as_worked(keep)
    elif led_on is False:
        if pressed:
            heard, text = pressed[-1]
            came_of_it(heard, text, False)
        # And steps she followed here that did not get her there: where they came from is passed over next time.
        from .screen_pursuit_finding_out_how import kept_as_not_working

        kept_as_not_working(keep)


async def _a_way_on_further_down(target_app: str, act: str, scores: list[float], reading: dict[str, Any],
                                 keep: dict[str, Any]) -> bool:
    """Where nothing in view leads on, the controls the window's application holds out of view are read with those in
    view, as a person scrolls a page to look further down; one out of view that stands out over everything is brought
    into view by its application, to be pressed at the next look. Whether one was. LIVE 6 December 2026 En Croissant's
    start page held its "Puzzles" card cut off at the foot of the window, there in its tree all the same."""
    hidden = _controls(_from_the_tree(reading, out_of_view=True))
    window_number = reading.get("window_number")
    if not hidden or not window_number or not scores:
        return False
    said = await asyncio.to_thread(what_each_says_it_does, act, hidden)
    if said is None or len(said) != len(hidden):
        return False
    every = [*scores, *said]
    best = _stands_out(every)
    if best is None or best < len(scores) or every[best] <= float(np.median(every)):
        return False
    control = hidden[best - len(scores)]
    pressed = next((region for region in control if region.get("native_button") and region.get("at")), None)
    label = " / ".join(region["text"] for region in control)
    brought: list[str] = keep.setdefault("ways_on_brought_into_view", [])
    if pressed is None or label in brought:
        return False
    brought.append(label)
    if not await asyncio.to_thread(brought_into_view, window_number, target_app, list(reading.get("bounds") or []),
                                   pressed["at"]):
        return False
    logger.info("of what %r holds out of view, %r stands out for %r (%.2f); brought into view", target_app, label[:80],
                act[:60], every[best])
    return True


def _answered(keep: dict[str, Any], taken: list[str], label: str) -> bool:
    """Whether a control has answered already in this pursuit: pressed as often as a way on is given, or pressed and
    changed the screen without what was asked coming of it."""
    return (taken.count(label) >= PRESSES_OF_A_WAY_ON or label in keep.get("ways_on_answered", [])
            or label in _refused_as_often(keep))


def _refused_as_often(keep: dict[str, Any]) -> set[str]:
    """The controls whose press was refused as often as a way on is given."""
    return {label for label, times in Counter(keep.get("ways_on_refused", [])).items() if times >= PRESSES_OF_A_WAY_ON}


async def _found_out_and_tried(target_app: str, goal: str, doing: str, step: tuple[int, str, int | None] | None,
                               keep: dict[str, Any], reading: dict[str, Any], read_screen: Any, from_a_window: bool,
                               transitions: dict[str, tuple[str, ...]] | None) -> bool:
    """Where nothing she can see leads on: how the step she is at is done, where she holds steps, else how what she is
    doing is done, found out; and where that gave her steps, tried on this screen at once. Whether a press changed it.
    Once a look, so a step read and tried is not asked about again on the same screen."""
    from . import screen_pursuit_finding_out_how as how

    if keep.get("found_out_on") is reading:
        return False
    keep["found_out_on"] = reading
    # Where every step left of what she read is one she cannot do, she reads another place before anything else.
    learned = (await how.find_out_how_a_step_is_done(keep, doing, target_app, step[0]) if step is not None
               else await how.read_another(keep, doing, target_app) if how.found_out_how(keep, doing)
               else await how.find_out_how(keep, doing, target_app))
    if not learned:
        return False
    return await _a_way_on_pressed(target_app, goal, keep, reading, read_screen, from_a_window,
                                   transitions=transitions)


async def _a_way_on_pressed(target_app: str, goal: str, keep: dict[str, Any], reading: dict[str, Any],
                            read_screen: Any, from_a_window: bool, *,
                            transitions: dict[str, tuple[str, ...]] | None = None) -> bool:
    """The control on a reading whose words say most nearly that they do what ``goal`` asks, pressed; whether the screen
    changed for it. Where none stands out her whole mind is asked, and where it has nothing to go on nothing is pressed."""
    import asyncio

    from core.language.learned_matcher import embed_sentences

    regions = _regions(reading)
    if len(regions) < 3:
        return False
    taken: list[str] = keep.setdefault("ways_on_taken", [])
    # Every control is weighed, those already pressed too: where the one that means what was asked has not answered,
    # the next best is a different act, not a way on. LIVE 21 November 2026 "Play Chess" did not answer a press made
    # as the screen was unlocked, and with it set aside "Puzzles: Train your chess skills" stood out and was pressed.
    controls = [c for c in _controls(regions) if not _names(" ".join(r["text"] for r in c), target_app)]
    if len(controls) < 2:
        return False
    texts = [" ".join(r["text"] for r in control) for control in controls]
    acts = _acts_still_to_do(goal, target_app)
    # Where she read how what she is doing is done, the step she is at is what she does now, and a control it names
    # word for word is what it says to press (core/skills/screen_pursuit_finding_out_how.py).
    from . import screen_pursuit_finding_out_how as how

    doing = how.what_she_is_doing(keep, acts)
    from .screen_pursuit_what_a_control_led_to import what_has_come

    step = how.the_step_now(
        keep, doing, [[r["text"] for r in control] for control in controls],
        chosen={i for i, control in enumerate(controls) if any(r.get("chosen") for r in control)},
        has_come=what_has_come(target_app, (r["text"] for r in regions)) if how.found_out_how(keep, doing) else None)
    if step is not None and how.told_how(keep, doing):
        # Steps she was told are what the person asked, in their order: the one she is at is what she does now. A step
        # read on a page only adds the control it names, beside her reading of the controls for what she was asked, as
        # it was measured. Read for its own words, a step always rated the control it names highest, so her mind took
        # it whatever it had to do with the request. LIVE 7 December 2026, asked to play Stockfish, she pressed
        # "Database" for a guide's "Add Reference Database", then ">" for its "play a game against the computer", with
        # a "Player vs. Stockfish" tab on the screen.
        # A step she looked up in place of one she was told is how that one is done: it adds the control it names, and
        # what she does now is still what she was told.
        acts = [how.what_it_is_part_of(keep, doing, step[0]), *acts]
    known = await _known_way_on(target_app, acts[0], controls, texts, keep, taken)
    if known is not None:
        return await _press_a_way_on(target_app, keep, reading, read_screen, from_a_window, regions, controls[known[0]],
                                     texts[known[0]], acts[0], known[1],
                                     (doing, step[0]) if step is not None and step[2] == known[0] else None)
    transitions = transitions or {}
    spent = {text for done in [*taken, *keep.get("ways_on_answered", []), *_refused_as_often(keep)]
             for text in str(done).split(" / ")}
    eligible = {label: after for label, after in transitions.items() if label not in spent}
    remembered_words = list(dict.fromkeys(words for label, after in eligible.items() for words in (label, *after)))
    candidates = [*texts, *remembered_words]
    vectors = await asyncio.to_thread(embed_sentences, [*acts, *candidates])
    if len(vectors) != len(acts) + len(candidates):
        return False
    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    # The act to find a way on for is the first one still to do: a person says what to do in the order it is done,
    # and "open it" is done once she is in it. "Tell me each move" and "close it when you're done" come after.
    act = 0
    similarity = [float(v) for v in matrix[len(acts):] @ matrix[act]]
    near = similarity[:len(texts)]
    if eligible:
        meaning = dict(zip(remembered_words, similarity[len(texts):], strict=True))
        value, label = max((max(meaning[words] for words in (name, *after)), name)
                           for name, after in eligible.items())
        if value >= max(near) and value > float(np.median(near)):
            region = next(r for r in regions if r["text"] == label)
            logger.info("a way on in %r by its observed outcome: %r for %r", target_app, label, acts[act][:60])
            return await _pressed(region, regions, target_app, reading, keep, read_screen, from_a_window)
    # What each control says it does, read against what was asked; how near its words are where that cannot be read.
    said = await asyncio.to_thread(what_each_says_it_does, acts[act], controls)
    scores = said if said is not None else near
    chosen = _the_one_that_says_it(scores, said is not None)
    # The controls the choice is made among, and so those the words speak for when her whole mind is asked.
    among_these = list(range(len(texts)))
    # What is drawn to be pressed first. A person looking for the way on looks at the buttons and the cards, and reads
    # the words set among other words (a heading, a name, a date) as things to read. Among the controls in a box of
    # their own, the one that stands out is taken, where it means more than the middle of what the screen says. LIVE
    # 23 November 2026 at a finished game "BLACK Stockfish", a heading over the players' names, was nearer "play a game
    # against Stockfish" (0.77) than the "New Game" button (0.60); pressing it laid "Player not found" over the board.
    native = [i for i, control in enumerate(controls) if any(region.get("native_button") for region in control)]
    boxed = native or [i for i, control in enumerate(controls) if _a_box_of_its_own(control, controls)]
    if native or len(boxed) >= 2:
        among = _the_one_that_says_it([scores[i] for i in boxed], said is not None)
        if among is not None and scores[boxed[among]] > float(np.median(scores)):
            if boxed[among] != chosen and chosen is not None:
                logger.info("of the controls drawn to be pressed in %r, %r stands out (%.2f) over the words %r (%.2f)",
                            target_app, texts[boxed[among]][:60], scores[boxed[among]], texts[chosen][:60],
                            scores[chosen])
            chosen = boxed[among]
            among_these = list(boxed)
    named = step[2] if step is not None else None
    if named is not None:
        # The step she is at names a control. Where the words choose none, or one that has answered already, it is the
        # one to press; where they choose another, both are put to her whole mind, which weighs each by what its views
        # have come to before. With no record yet a view is heard at the most it could be worth (counts_for), so at
        # first the step is followed wherever the words do not speak against what it names.
        if named not in among_these:
            among_these.append(named)
        if chosen is None or _answered(keep, taken, " / ".join(r["text"] for r in controls[chosen])):
            chosen = named
        elif chosen != named:
            logger.info("the step she read, %r, names %r in %r, and the words say %r: her whole mind weighs them",
                        step[1][:80], texts[named][:60], target_app, texts[chosen][:60])
    # The control that means most nearly what was asked, pressed as often as a way on is given, without what was asked
    # coming of it, has been answered: it is not the way. Which other control does the next step is the question put
    # where nothing stands out. LIVE 25 November 2026 at a finished game "BLACK Stockfish" was pressed twice, the board
    # still took no move, and the run ended with "New Game" on the screen, never pressed.
    # A press is tried twice where the first may not have reached it; one that changed the screen did reach it, and
    # with what was asked still undone it has answered once and for all. LIVE 26 November 2026 at a finished game the
    # heading "BLACK Stockfish" was pressed a second time, each press followed by twenty seconds at a board that took no
    # move, before "New Game" was put to her.
    label = " / ".join(r["text"] for r in controls[chosen]) if chosen is not None else ""
    exhausted = chosen is not None and _answered(keep, taken, label)
    if exhausted:
        logger.info("the way on in %r, %r, has answered without what was asked coming of it; which other control does "
                    "the next step is put to her", target_app, texts[chosen][:80])
        # It led nowhere: her memory of where it leads keeps that past this pursuit, for each press it was given. A press
        # that changed nothing was kept nowhere. LIVE 21 December 2026 at a finished game she pressed the tab she was in
        # already, "Player vs. Stockfish", twice in every pursuit, ten seconds each time.
        from core.cognition.a_decision_asked_of_her_mind import came_of_it

        unanswered = keep.get("ways_on_without_an_answer", [])
        for heard, text in [one for one in unanswered if one[1] == texts[chosen]]:
            came_of_it(heard, text, False)
        keep["ways_on_without_an_answer"] = [one for one in unanswered if one[1] != texts[chosen]]
        heard_ways = keep.get("ways_on_heard", [])
        for at, (heard, text) in enumerate(list(heard_ways)):
            if text == texts[chosen]:
                came_of_it(heard, text, False)
                del heard_ways[at]
                break
        if step is not None and named == chosen:
            # What the step she read names was pressed and what she is doing did not come of it: she cannot do the step
            # this way, and asks how it is done.
            how.the_step_took(keep, doing, step[0], False)
    held_against: set[str] = set()
    heard = None
    if chosen is not None and not exhausted:
        # Beside what the words mean, her memory of where each control led when pressed for this here before. LIVE 23,
        # 25, 26 and 29 November 2026 at a finished game "BLACK Stockfish" was pressed for a new game, and each pursuit
        # learned only for itself that it led nowhere.
        meaning = {"middle": float(np.median(scores)), "of": {}}
        for i in among_these:
            meaning["of"][texts[i]] = max(scores[i], meaning["of"].get(texts[i], float("-inf")))
        heard = await _which_leads_on(target_app, acts[act], texts, texts[chosen], meaning,
                                      step=step[1] if named is not None else "",
                                      step_names=texts[named] if named is not None else "")
        other = texts.index(heard.chosen) if heard.chosen in texts and heard.chosen != texts[chosen] else None
        if other is not None:
            other_label = " / ".join(r["text"] for r in controls[other])
            if not _answered(keep, taken, other_label):
                # Her whole mind chose another control here: what the words mean, weighed with what pressing each has
                # come to for this and for what is like it. That one is pressed.
                logger.info("her whole mind chose %r over %r in %r for %r", texts[other][:80], texts[chosen][:80],
                            target_app, acts[act][:60])
                chosen = other
        if heard.chosen != texts[chosen]:
            held_against = {a for answer in heard.answers for a in answer.rules_out} | {
                o for answer in heard.answers for o, v in answer.favours.items() if v < 0}
            logger.info("her memory of where %r led in %r holds against it; which control does the next step is put "
                        "to her", texts[chosen][:80], target_app)
            exhausted = True
    if chosen is None or exhausted:
        # What the window holds out of view, read as well: a person who finds nothing in view that leads on scrolls
        # to look further down.
        if await _a_way_on_further_down(target_app, acts[act], scores, reading, keep):
            return True
        # Where a press of hers brought this surface and nothing on it leads on, back to the one it left, where the
        # other ways were (core/skills/screen_pursuit_the_way_back.py). LIVE 5 December 2026 "Train" brought puzzle
        # training for "start a fresh game", and she pressed what had come with it for five minutes.
        if from_a_window:
            from .screen_pursuit_the_way_back import took_the_way_back

            if await took_the_way_back(target_app, keep, reading, read_screen, from_a_window, acts[act]):
                return True
        # Nothing she can see shows her the way: she finds out how it is done, the step she is at where she read
        # steps, else what she is doing, and tries what she reads at once, before pressing anything only because of
        # what it came with before. Bryan, 6 December 2026: a person stuck looks up how it is done, tries it, and asks
        # again more closely where that did not work.
        if await _found_out_and_tried(target_app, goal, doing, step, keep, reading, read_screen, from_a_window,
                                      transitions):
            return True
        # What she has seen the controls here lead to, before anything else: a control that has brought one meaning
        # what was asked, or one that came when it went away (core/skills/screen_pursuit_what_a_control_led_to.py).
        # Bryan, 30 November 2026: at a game under way, pressing "Resign" would have let her start a new one.
        through = await _a_way_through(target_app, acts[act], regions, keep, held_against)
        if through is not None:
            return await _pressed(through, regions, target_app, reading, keep, read_screen, from_a_window)
        # Nothing stands out by what the words are about, and nothing she has pressed here has led toward it: no control
        # is pressed on anyone's say-so. Her model once named one where these left it open, and pressing what it named
        # was her model acting for her hands; what each control leads to is learned from her own presses, the next
        # time a press of hers shows it (Bryan, 30 November 2026: a model that chooses suppresses what she can do).
        logger.info("no way on stands out in %r for %r, and nothing she has pressed here has led toward it",
                    target_app, acts[act][:60])
        return False
    logger.info("a way on in %r by what it means: %r for %r (%.2f, next %.2f)", target_app, texts[chosen][:80],
                acts[act][:60], scores[chosen], sorted(scores)[-2])
    return await _press_a_way_on(target_app, keep, reading, read_screen, from_a_window, regions, controls[chosen],
                                 texts[chosen], acts[act], heard,
                                 (doing, step[0]) if step is not None and named == chosen else None)


async def _press_a_way_on(target_app: str, keep: dict[str, Any], reading: dict[str, Any], read_screen: Any,
                          from_a_window: bool, regions: list[dict[str, Any]], control: list[dict[str, Any]], text: str,
                          act: str, heard: Any, does_a_step: tuple[str, int] | None) -> bool:
    """The control chosen as the way on, pressed, and what came of it kept; whether the screen changed for it. ``heard``
    is the decision that chose it, and ``does_a_step`` the step she read that names it."""
    from core.language.learned_matcher import embed_sentences

    from . import screen_pursuit_finding_out_how as how
    from .screen_pursuit import _tell

    taken: list[str] = keep.setdefault("ways_on_taken", [])
    control_label = " / ".join(r["text"] for r in control)
    retry = control_label in taken
    taken.append(control_label)
    # Within it, the words nearest the act first: on a card its button or its heading, in a column of settings the
    # one that starts what was asked rather than one that changes how. A card with one button is pressed there.
    own = [] if sum(bool(region.get("native_button")) for region in control) == 1 else (
        await asyncio.to_thread(embed_sentences, [act, *(r["text"] for r in control)]))
    order = list(control)
    if len(own) == len(control) + 1:
        near = np.asarray(own, dtype=np.float64)
        near /= np.linalg.norm(near, axis=1, keepdims=True) + 1e-12
        closeness = near[1:] @ near[0]
        order = [control[i] for i in np.argsort(-closeness)]
    order.sort(key=lambda region: not region.get("native_button"))
    made = False
    for region in order:
        if not await _touch_control(region, reading, target_app, retry=retry):
            continue
        made = True
        await asyncio.sleep(SHOWS_IN_S)
        after = await _a_reading(read_screen, target_app, from_a_window=from_a_window)
        _what_it_led_to(target_app, regions, region, after)
        if not after or after.get("ok") is False:
            return False
        if _the_words_differ(regions, _regions(after)):
            keep.setdefault("ways_on_answered", []).append(control_label)
            keep["last_control_transition"] = region["text"]
            if heard is not None:
                keep.setdefault("ways_on_heard", []).append((heard, text))
            if does_a_step is not None:
                how.the_step_took(keep, *does_a_step, True)
            _tell(f"I pressed \"{region['text']}\": it's the nearest thing here to what you asked.")
            return True
    if not made:
        _never_made(keep, control_label)
    elif heard is not None:
        keep.setdefault("ways_on_without_an_answer", []).append((heard, text))
    return False
