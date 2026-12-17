"""What a window offers to be done in it, as the application itself says: each control, what kind of act it takes, what
it is called, the words read before it, what it holds now and what it could be set to.

Every application tells assistive technology what is in its windows, so that a person who cannot see the screen can use
it: each element's role (a button, a field to type in, a choice of several, a box to tick, a slider), its title, what
it holds, its help text, and the order of the elements, which is the order a person reading the window goes through it.
Read from there, a control is what the application says it is. Read from the window's pixels, it is a guess: LIVE 27
November 2026 a row cut in half by the top of a form read "Depul" "44" for "Depth" "24"; LIVE 5 December 2026 her
reading of En Croissant joined the heading of the panel under its cards to the card above it, and the card was no
longer weighed as a thing to press; the "+" that opens a new tab was read as nothing at all, so there was no way back
to its start page. Its accessibility tree names that "+" "New Tab", gives each card's heading and line and then its
button in that order, and gives the setup form's "Depth" with the field after it holding "4".

What each role affords is the platform's own definition of the role (the role constants of AppKit's NSAccessibility),
read here as the act it takes:

    press    a button, a link, a menu item: pressing it does what it says
    type     a field: what is typed into it is what it holds
    choose   one of several: a group of radio buttons, a pop-up, a combo box, the rows of a list, a table or an outline
             (a sidebar of folders, a list of files); which is chosen is what it holds
    toggle   a box that is ticked or not
    slide    a value along a range: a slider, a stepper

A field, a choice, a box or a slider that does not say what it is called is called by its label, the words on its line
before it, as a form is read left to right; where there are none, by what the choice before it on its line holds, as a
field after a choice of "Depth" holds a depth. A button is called by what is written on it, never by what stands beside
it. The words read before a control since the control before it, where they are drawn above it or on its line, are
kept with it as well: a card's heading and its line, above its button. Words drawn inside the control read just before
them are that control's own (a box's label, written beside the box and read after it), and are not the next one's;
words drawn on the line of the control read before them, after it, are of that row (a header of two names with a button
to swap them between), and are not the next control's either.

Whether a control can be seen is asked of the application as well: what it draws at the middle of the control is the
control, or something inside it, where it is in view; where the control has been scrolled out of its panel or lies under
another, it is something else. En Croissant's setup form lists the other player's settings under its "Start game"
button, scrolled out of view, and they are there in the tree all the same. Where the application answers with what holds
the control instead (System Settings draws each pane in a process of its own, and is asked only as far as the pane),
it has not said, and the control is in view where its middle is inside every scrolled area it is in and the window.

What cannot be told from the tree is left unsaid: a heading set apart from the controls it heads by other controls (two
headings in a row over two columns that the window has stacked) is read as the words before the first control after
it, and nothing here says which column is whose.

Nothing here knows an application or a word on a control. The tree is read through two given readings (an attribute of
an element, and where an element is), so that it can be read from anything that has one.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("Aura.Perception.WhatAWindowOffers")

__all__ = ["CHOOSE", "PRESS", "ROWS_OF", "SLIDE", "TOGGLE", "TYPE", "Offered", "element_at", "middle_of", "name_of",
           "offered_by", "offered_in", "scroll_into_view", "settings_offered"]

PRESS, TYPE, CHOOSE, TOGGLE, SLIDE = "press", "type", "choose", "toggle", "slide"

#: The act each role takes, as the platform defines the role. A radio button is one of a group's options where it is in
#: a group, and pressed by itself where it is not (a bar of tabs).
AFFORDS = {
    "AXButton": PRESS, "AXLink": PRESS, "AXMenuButton": PRESS, "AXMenuItem": PRESS, "AXMenuBarItem": PRESS,
    "AXDisclosureTriangle": PRESS, "AXRadioButton": PRESS, "AXTab": PRESS,
    "AXTextField": TYPE, "AXTextArea": TYPE, "AXSearchField": TYPE, "AXSecureTextField": TYPE,
    "AXRadioGroup": CHOOSE, "AXPopUpButton": CHOOSE, "AXComboBox": CHOOSE, "AXTabGroup": CHOOSE,
    "AXOutline": CHOOSE, "AXTable": CHOOSE, "AXList": CHOOSE,
    "AXCheckBox": TOGGLE, "AXSwitch": TOGGLE,
    "AXSlider": SLIDE, "AXIncrementor": SLIDE, "AXStepper": SLIDE,
}
#: The roles whose elements are words to read: what stands before a control and says what it is.
WORDS = frozenset({"AXStaticText", "AXHeading"})
#: The options of a choice, by the role of the choice: its children of these roles.
OPTIONS_OF = {"AXRadioGroup": frozenset({"AXRadioButton"}), "AXTabGroup": frozenset({"AXRadioButton", "AXTab"})}
#: What holds rows to choose among: a list, a table, an outline. Each is a choice where it says it has rows, and where
#: it does not (a list on a web page, of links) what is in it is read as anything else is.
ROWS_OF = frozenset({"AXOutline", "AXTable", "AXList"})
#: What a row's words are written in: words, and fields (a list of files names each file in a field, to be renamed).
ROW_WORDS = WORDS | frozenset({"AXTextField"})
#: How many elements of a window are read at most. En Croissant's setup form is 136; a web page of a video site is a
#: few thousand (core/skills/their_player.py).
ELEMENTS_READ = 6000

Read = Callable[[Any, str], Any]
Frame = Callable[[Any], "tuple[tuple[float, float], tuple[float, float]] | None"]
#: Whether an element is what is drawn at its own middle, given what holds it from the window down: in view (True),
#: scrolled away or under another (False), or not said (None).
Uncovered = Callable[[Any, "list[Any]"], "bool | None"]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class OfferedRow:
    name: str
    box: Box
    at: tuple[int, ...]
    before: tuple[str, ...]
    described: str
    shown: bool | None
    enabled: bool
    selected: bool


@dataclass(frozen=True)
class Offered:
    """One control of a window, as the application says it is."""

    kind: str
    #: What the application calls it: its own title or description, or where it gives none, the words that label it.
    name: str
    #: The words read since the control before it, in the order they are read: a card's heading and its line; and
    #: where each is drawn, as ``box`` is.
    before: tuple[str, ...] = ()
    before_boxes: tuple[Box, ...] = ()
    #: What it holds now: a field's text, the option chosen, "1" or "0" for a box, a slider's number.
    value: str = ""
    #: What a choice could be set to, in the order shown; and where each is, as ``box`` is.
    options: tuple[str, ...] = ()
    option_boxes: tuple[Box, ...] = ()
    #: Where each option is in the window's tree, as ``at`` is: how it is found again to be chosen.
    option_at: tuple[tuple[int, ...], ...] = ()
    #: The words said before each option, where the choice says them: the heading of an outline's rows ("Favorites"
    #: over "Documents").
    option_before: tuple[tuple[str, ...], ...] = ()
    #: What the platform calls the kind of control, in the person's own language ("button", "pop up button"), and the
    #: kind of each option ("radio button", "outline row").
    described: str = ""
    option_described: tuple[str, ...] = ()
    #: What the application says of it to a person who asks (a tooltip).
    help: str = ""
    #: Where it is, as shares of the window: left, top, right, bottom. All nought where the tree does not say.
    box: Box = (0.0, 0.0, 0.0, 0.0)
    role: str = ""
    #: Where it is in the window's tree, child by child from the window: how it is found again to be pressed.
    at: tuple[int, ...] = ()
    enabled: bool = True
    #: Whether its name is its own (True), or read from the words or the choice before it.
    named_by_itself: bool = True
    #: Whether it can be seen: True where it is what the window draws at its middle, False where something else is
    #: drawn there (scrolled out of its panel, under another), None where that was not asked.
    shown: bool | None = None
    rows: tuple[OfferedRow, ...] = ()

    @property
    def says(self) -> tuple[str, ...]:
        """Everything that says what it is, in reading order: the words before it, then its name."""
        return tuple(dict.fromkeys(one for one in (*self.before, self.name) if one))

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


_NOWHERE: Box = (0.0, 0.0, 0.0, 0.0)


def _middle_within(one: Box, other: Box) -> bool:
    """Whether the middle of ``one`` is inside ``other``."""
    if one == _NOWHERE or other == _NOWHERE:
        return False
    x, y = (one[0] + one[2]) / 2, (one[1] + one[3]) / 2
    return other[0] <= x <= other[2] and other[1] <= y <= other[3]


def _on_one_line(one: Box, other: Box) -> bool:
    """Whether two things are drawn on one line: the middle of either is within the height of the other."""
    if one == _NOWHERE or other == _NOWHERE:
        return False
    return one[1] <= (other[1] + other[3]) / 2 <= one[3] or other[1] <= (one[1] + one[3]) / 2 <= other[3]


def _before_on_its_line(one: Box, other: Box) -> bool:
    """Whether ``one`` is drawn on the same line as ``other`` and ends where it begins or before."""
    return _on_one_line(one, other) and one[2] <= other[0]


def _plain(value: Any) -> str:
    return " ".join(str(value).split()) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""


@dataclass
class _Reading:
    read: Read
    frame: Frame
    window: Box
    most: int
    uncovered: Uncovered | None = None
    #: When reading stops, on the monotonic clock; None for no limit but ``most``.
    until: float | None = None
    seen: int = 0
    walked: set[Any] = field(default_factory=set)
    offered: list[Offered] = field(default_factory=list)
    #: The words read since the control before, each with where it is drawn.
    words: list[tuple[str, Box]] = field(default_factory=list)
    #: The control read last, where no words have been read since it.
    last: Offered | None = None
    #: The control read last, whatever has been read since.
    previous: Offered | None = None
    #: What holds the element being read, from the window down; and where each scrolled area among them is.
    holders: list[Any] = field(default_factory=list)
    scrolled: list[Box] = field(default_factory=list)

    def box(self, element: Any) -> Box:
        where = self.frame(element)
        left, top, width, height = self.window
        if where is None or width <= 0 or height <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        (x, y), (w, h) = where
        return ((x - left) / width, (y - top) / height, (x + w - left) / width, (y + h - top) / height)

    def first_time(self, element: Any) -> bool:
        """Each element once: a tree that lists an element under itself is walked in circles otherwise
        (core/perception/screen_highlight.py, LIVE 16 November 2026)."""
        try:
            key: Any = hash(element)
        except TypeError:
            key = id(element)
        if key in self.walked:
            return False
        self.walked.add(key)
        return True


def _own_name(read: Read, element: Any, *, by_its_kind: bool = True) -> str:
    """What an element calls itself: its title, its description, the words of the element it says titles it, or what a
    field shows while it is empty. A standard control the platform describes by its kind (a window's close button) is
    called by that description, where ``by_its_kind``."""
    for attribute in ("AXTitle", "AXDescription"):
        name = _plain(read(element, attribute))
        if name:
            return name
    titled_by = read(element, "AXTitleUIElement")
    if titled_by is not None:
        name = _plain(read(titled_by, "AXValue")) or _plain(read(titled_by, "AXTitle"))
        if name:
            return name
    name = _plain(read(element, "AXPlaceholderValue"))
    if name:
        return name
    if by_its_kind and read(element, "AXSubrole"):
        described = _plain(read(element, "AXRoleDescription"))
        generic = _plain(read(element, "AXRole")).removeprefix("AX").lower()
        if described and described.lower() != generic:
            return described
    return ""


#: The most elements inside a control looked through for the words written on it: a button's label is one or two
#: texts down; a control holding more than this is a panel, not a label.
WITHIN_A_CONTROL = 50


def _words_within(read: Read, element: Any, written_in: frozenset[str] = WORDS) -> str:
    """The words written inside an element that does not call itself anything: a button whose label is a text in it."""
    found: list[str] = []
    waiting = list(read(element, "AXChildren") or [])
    budget = WITHIN_A_CONTROL
    while waiting and budget > 0:
        budget -= 1
        one = waiting.pop(0)
        if read(one, "AXRole") in written_in:
            text = _plain(read(one, "AXValue")) or _plain(read(one, "AXTitle"))
            if text and text not in found:
                found.append(text)
            continue
        waiting.extend(read(one, "AXChildren") or [])
    return " ".join(found)


def _row_name(read: Read, row: Any) -> str:
    """What a row is called: its own name, or the words of its first cell that has any, as a person reads a row of a
    list by its first column (a file's name, before its date and its size)."""
    # A row's kind ("outline row") is not what it is called: its words are.
    own = _own_name(read, row, by_its_kind=False)
    if own:
        return own
    for cell in read(row, "AXChildren") or []:
        if _plain(read(cell, "AXRole")) in ROW_WORDS:
            text = _plain(read(cell, "AXValue")) or _plain(read(cell, "AXTitle"))
        else:
            text = _own_name(read, cell) or _words_within(read, cell, ROW_WORDS)
        if text:
            return text
    return ""


def name_of(element: Any, read: Read) -> str:
    """What a control is called by itself: its own name, for a button the words written on it, for a row the words
    of its first column. How a control found again by where it was in the tree is known to be the same control."""
    role = _plain(read(element, "AXRole"))
    if role == "AXRow":
        return _row_name(read, element)
    return _own_name(read, element) or (_words_within(read, element) if AFFORDS.get(role) == PRESS else "")


def _rows(r: _Reading, element: Any, at: tuple[int, ...]) -> tuple[OfferedRow, ...]:
    """Keep the application's row inventory with visibility and tree identity."""
    every = list(r.read(element, "AXRows") or [])
    said_visible = r.read(element, "AXVisibleRows")
    visible = tuple(said_visible) if said_visible is not None else None
    children = list(r.read(element, "AXChildren") or [])
    rows = []
    nested = r.read(every[0], "AXDisclosureLevel") is not None if every else False
    above: dict[int, Any] = {}
    for row in every:
        if r.seen >= r.most or (r.until is not None and time.monotonic() >= r.until):
            break
        r.seen += 1
        level = r.read(row, "AXDisclosureLevel") if nested else None
        level = int(level) if isinstance(level, int) and not isinstance(level, bool) else None
        if level is not None:
            above[level] = row
            for deeper in [one for one in above if one > level]:
                del above[deeper]
        name = _row_name(r.read, row)
        if not name:
            continue
        where = r.box(row)
        positioned = where[0] < where[2] and where[1] < where[3]
        within = positioned and all(_middle_within(where, area) for area in [(0, 0, 1, 1), *r.scrolled])
        if (visible is not None and row not in visible) or (positioned and not within):
            shown = False
        elif not positioned:
            shown = None
        else:
            hit = _in_view(r, row, where)
            shown = hit if hit is not None else within if visible is not None else None
        place = next((i for i, child in enumerate(children) if child == row), None)
        heading = above.get(level - 1) if level else None
        said = _row_name(r.read, heading) if heading is not None else ""
        rows.append(OfferedRow(
            name, where, (*at, place) if place is not None else (), (said,) if said else (),
            _plain(r.read(row, "AXRoleDescription")) or "row", shown,
            r.read(row, "AXEnabled") is not False, r.read(row, "AXSelected") is True,
        ))
    return tuple(rows)


def _in_view(r: _Reading, element: Any, box: Box) -> bool | None:
    """Whether a control is in view: as the application says what it draws at its middle, and where it does not say,
    by whether its middle is inside the window and every scrolled area it is in."""
    if r.uncovered is None:
        return None
    said = r.uncovered(element, r.holders)
    if said is not None or box == _NOWHERE:
        return said
    return all(_middle_within(box, area) for area in [(0.0, 0.0, 1.0, 1.0), *r.scrolled])


def _a_control(r: _Reading, element: Any, role: str, at: tuple[int, ...]) -> Offered:
    kind = AFFORDS[role]
    name = _own_name(r.read, element) or (_words_within(r.read, element) if kind == PRESS else "")
    options: list[str] = []
    option_boxes: list[Box] = []
    option_at: list[tuple[int, ...]] = []
    option_before: list[tuple[str, ...]] = []
    option_described: list[str] = []
    value = r.read(element, "AXValue")
    selected_names: list[str] = []
    rows: tuple[OfferedRow, ...] = ()
    if role in ROWS_OF:
        rows = _rows(r, element, at)
        for row in rows:
            if row.selected:
                selected_names.append(row.name)
            if row.shown is not False and row.box != _NOWHERE and row.enabled:
                options.append(row.name)
                option_boxes.append(row.box)
                option_at.append(row.at)
                option_before.append(row.before)
                option_described.append(row.described)
        holds = selected_names[0] if len(selected_names) == 1 else ""
    elif role in OPTIONS_OF:
        for index, child in enumerate(r.read(element, "AXChildren") or []):
            if r.read(child, "AXRole") not in OPTIONS_OF[role]:
                continue
            option = _own_name(r.read, child) or _words_within(r.read, child)
            if not option:
                continue
            options.append(option)
            option_boxes.append(r.box(child))
            option_at.append((*at, index))
            option_described.append(_plain(r.read(child, "AXRoleDescription")))
            marked = r.read(child, "AXValue")
            if marked is True or _plain(marked) in ("1", "True"):
                selected_names.append(option)
        holds = selected_names[0] if len(selected_names) == 1 else ""
    elif kind == TOGGLE:
        holds = str(int(value)) if isinstance(value, bool) else {"1": "1", "True": "1", "0": "0", "False": "0"}.get(_plain(value), "")
    else:
        holds = _plain(value)
    named_by_itself = bool(name)
    box = r.box(element)
    # Words read before it in the tree but drawn below it are not before it on the page: what is left over at the foot
    # of one panel is not the label of the window's close button at its top.
    kept = [(text, where) for text, where in r.words if box == _NOWHERE or where[1] <= box[3]]
    if not name and kind != PRESS:
        # A field that does not say what it is called is called by its label: the words on its line, before it, as a
        # form is read left to right; or, where none, what the choice before it on its line holds, as a field after a
        # choice of "Depth" holds a depth. A button is called by what is written on it, never by what stands beside it.
        name = next((text for text, where in reversed(r.words) if _before_on_its_line(where, box)), "")
        if not name and r.last is not None and r.last.kind == CHOOSE and _before_on_its_line(r.last.box, box):
            name = r.last.value
    return Offered(kind=kind, name=name, before=tuple(text for text, _where in kept),
                   before_boxes=tuple(where for _text, where in kept), value=holds, options=tuple(options),
                   option_boxes=tuple(option_boxes), option_at=tuple(option_at),
                   option_before=tuple(option_before), described=_plain(r.read(element, "AXRoleDescription")),
                   option_described=tuple(option_described), help=_plain(r.read(element, "AXHelp")),
                   box=box, role=role, at=at, enabled=r.read(element, "AXEnabled") is not False,
                   named_by_itself=named_by_itself, shown=_in_view(r, element, box), rows=rows)


def _walk(r: _Reading, element: Any, at: tuple[int, ...]) -> None:
    if r.seen >= r.most or (r.until is not None and time.monotonic() >= r.until) or not r.first_time(element):
        return
    r.seen += 1
    role = _plain(r.read(element, "AXRole"))
    subrole = _plain(r.read(element, "AXSubrole"))
    if subrole in AFFORDS and role not in AFFORDS:
        # A field the platform marks as a search field, a box it marks as a switch.
        role = subrole
    if role in AFFORDS and not (role in ROWS_OF and not r.read(element, "AXRows")):
        control = _a_control(r, element, role, at)
        r.offered.append(control)
        r.words, r.last, r.previous = [], control, control
        # What is inside a control is part of it: its label, its options.
        return
    if role in WORDS:
        text = _plain(r.read(element, "AXValue")) or _plain(r.read(element, "AXTitle"))
        where = r.box(element)
        # Words drawn inside the control just read are its own: the label of a box, written beside the box and read
        # after it, is not the label of the next control.
        if r.last is not None and _middle_within(where, r.last.box):
            return
        # Words on the line of the control before them, after it, are of its row: "Black" after the button that swaps
        # "White" and "Black" is not the heading of the choice drawn under the row.
        if r.previous is not None and _on_one_line(where, r.previous.box) and where[0] >= r.previous.box[2]:
            return
        if text and (not r.words or r.words[-1][0] != text):
            r.words.append((text, where))
            r.last = None
        # A text is written once however many texts it is drawn as.
        return
    scrolls = role == "AXScrollArea"
    r.holders.append(element)
    if scrolls:
        r.scrolled.append(r.box(element))
    try:
        for index, child in enumerate(r.read(element, "AXChildren") or []):
            _walk(r, child, (*at, index))
    finally:
        r.holders.pop()
        if scrolls:
            r.scrolled.pop()


def offered_by(window_element: Any, read: Read, frame: Frame, window: Box, most: int = ELEMENTS_READ, *,
               uncovered: Uncovered | None = None, within_s: float | None = None) -> list[Offered]:
    """Every control in a window's tree, in reading order. ``read`` gives an attribute of an element (None where it
    has none), ``frame`` where an element is ((left, top), (width, height)) on the screen, and ``window`` where the
    window is (left, top, width, height), so that each control's place is given as shares of the window.
    ``uncovered`` says whether a control is in view; ``within_s`` is the time the reading is given, after which what was
    read by then is what there is."""
    r = _Reading(read=read, frame=frame, window=window, most=most, uncovered=uncovered,
                 until=None if within_s is None else time.monotonic() + within_s)
    _walk(r, window_element, ())
    if r.until is not None and time.monotonic() >= r.until:
        logger.info("the window's tree was read for %.1f s, and %d elements of it were read in that time", within_s or 0,
                    r.seen)
    if r.offered and r.uncovered is not None and not any(one.shown for one in r.offered):
        # Nothing at all in view is a window under another application's, or one the question cannot be put to: what
        # is in view there is not known, rather than nothing.
        from dataclasses import replace

        return [replace(one, shown=None) for one in r.offered]
    return r.offered


def settings_offered(offered: Iterable[Offered]) -> dict[str, Offered]:
    """Each control that holds a setting, by what it is called: a field, a choice, a box or a slider. Where two are
    called alike, the first in reading order."""
    found: dict[str, Offered] = {}
    for one in offered:
        if one.kind != PRESS and one.name and one.name not in found:
            found[one.name] = one
    return found


def _read_attribute(element: Any, name: str) -> Any:
    from ApplicationServices import AXUIElementCopyAttributeValue

    error, value = AXUIElementCopyAttributeValue(element, name, None)
    return None if error else value


def _drawn_at_its_middle(application: Any, element: Any, window: Box, holders: list[Any]) -> bool | None:
    """Whether what the application draws at the middle of the part of ``element`` inside its window is the element
    or something inside it (True), or something beside it (False); None where it answers with what holds the element,
    which says nothing of what is drawn over it. A list longer than its window is in view where its part in the window
    is."""
    from ApplicationServices import AXUIElementCopyElementAtPosition

    where = _frame_of(element)
    if where is None:
        return None
    (x, y), (width, height) = where
    left, top = max(x, window[0]), max(y, window[1])
    right, bottom = min(x + width, window[0] + window[2]), min(y + height, window[1] + window[3])
    if right <= left or bottom <= top:
        return False
    error, hit = AXUIElementCopyElementAtPosition(application, (left + right) / 2, (top + bottom) / 2, None)
    if error or hit is None:
        return None
    # Up from what is drawn there to the application: the element is found on the way where it is what is drawn, or
    # holds it; what holds the element is found first where what is drawn there is beside it. Each element once, in
    # case a tree names an element as its own parent.
    passed: set[Any] = set()
    first = True
    while hit is not None:
        if hit == element:
            return True
        if any(hit == holder for holder in holders):
            return None if first else False
        first = False
        try:
            key: Any = hash(hit)
        except TypeError:
            key = id(hit)
        if key in passed:
            return False
        passed.add(key)
        hit = _read_attribute(hit, "AXParent")
    return False


def _frame_of(element: Any) -> tuple[tuple[float, float], tuple[float, float]] | None:
    from ApplicationServices import AXValueGetValue, kAXValueCGPointType, kAXValueCGSizeType

    position, size = _read_attribute(element, "AXPosition"), _read_attribute(element, "AXSize")
    if position is None or size is None:
        return None
    _ok, point = AXValueGetValue(position, kAXValueCGPointType, None)
    _ok, extent = AXValueGetValue(size, kAXValueCGSizeType, None)
    return (float(point.x), float(point.y)), (float(extent.width), float(extent.height))


def _the_window_element(pid: int, title: str, bounds: tuple[float, float, float, float], *, exact_window: bool = False) -> Any:
    """The accessibility element of a window the window server reports: the one with its title, or else the one where
    it is and as large as it is."""
    from ApplicationServices import AXUIElementCreateApplication

    windows = _read_attribute(AXUIElementCreateApplication(int(pid)), "AXWindows") or []
    if exact_window:
        matches = []
        for candidate in windows:
            if title and _plain(_read_attribute(candidate, "AXTitle")) != _plain(title):
                continue
            frame = _frame_of(candidate)
            if frame is not None and all(abs(a - b) <= 2.0 for a, b in zip((*frame[0], *frame[1]), bounds, strict=True)):
                matches.append(candidate)
        return matches[0] if len(matches) == 1 else None
    if title:
        for candidate in windows:
            if _plain(_read_attribute(candidate, "AXTitle")) == _plain(title):
                return candidate
    for candidate in windows:
        where = _frame_of(candidate)
        if where is not None and all(abs(a - b) <= 2.0 for a, b in zip((*where[0], *where[1]), bounds, strict=True)):
            return candidate
    return None


def offered_in(window: Any, *, within_s: float | None = None, exact_window: bool = False) -> list[Offered] | None:
    """What a window the window server reports (core/capabilities/window_server.py) offers, read from its application's
    accessibility tree, each control with whether it is in view; None where that cannot be read (no Accessibility
    access, no such window, no such module). Not on the event loop: it asks another process for every element."""
    try:
        from ApplicationServices import AXIsProcessTrusted, AXUIElementCreateApplication

        if not AXIsProcessTrusted():
            return None
        bounds = (float(window.left), float(window.top), float(window.width), float(window.height))
        title = str(getattr(window, "title", "") or "")
        element = (_the_window_element(int(window.pid), title, bounds, exact_window=True) if exact_window
                   else _the_window_element(int(window.pid), title, bounds))
        if element is None:
            return None
        application = AXUIElementCreateApplication(int(window.pid))
        return offered_by(element, _read_attribute, _frame_of, bounds,
                          uncovered=lambda one, holders: _drawn_at_its_middle(application, one, bounds, holders),
                          within_s=within_s)
    # not a failure: a window whose tree cannot be read is read from its pixels, as before
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as why:
        logger.debug("what the window offers could not be read: %s", type(why).__name__)
        return None


def scroll_into_view(window: Any, at: tuple[int, ...]) -> bool:
    """Scroll the control its window's tree has at ``at`` into view as a person scrolls a form to a setting further
    down: the wheel turned over what holds it, along each way it lies outside what is in view, as far as brings its
    middle to the middle of what is in view, and shown on the desktop as her hand. Where nothing moved, the application
    is asked to scroll it (AXScrollToVisible). Whether it moved or the application took the asking; nothing is pressed.

    LIVE 6 December 2026 the wheel moved every control of En Croissant's start page by the 200 points asked, its
    "Puzzles" card into view, in 38 steps over a third of a second."""
    try:
        from ApplicationServices import AXUIElementPerformAction

        element = element_at(window, at)
        if element is None:
            return False
        if _scrolled_by_the_wheel(window, element):
            return True
        return AXUIElementPerformAction(element, "AXScrollToVisible") == 0
    # not a failure: a control that cannot be brought into view is reported so by the caller
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _scrolled_by_the_wheel(window: Any, element: Any) -> bool:
    """Turn the wheel over what holds ``element`` until its middle is at the middle of what is in view; whether it
    moved."""
    from core.capabilities.her_hand_on_the_desktop import frames_per_second, scrolled, shown

    where = _frame_of(element)
    if where is None:
        return False
    bounds = (float(window.left), float(window.top), float(window.width), float(window.height))
    view = _in_view_of(_holder_that_scrolls(element), bounds)
    (x, y), (width, height) = where
    across = _toward_the_middle(x, width, view[0], view[2])
    down = _toward_the_middle(y, height, view[1], view[3])
    if not across and not down:
        return False
    wheel = (view[0] + view[2] / 2, view[1] + view[3] / 2)
    # A wheel turns what is uppermost under it: where another window covers this one there, it is not turned.
    if not _uppermost_at(int(window.pid), wheel):
        return False
    using = str(getattr(window, "owner", "") or "")
    posted = scrolled(wheel, across, down, using=using)
    shown("scroll", "completed" if posted else "failed", at=wheel, using=using)
    if not posted:
        return False
    # The application draws the last step a frame or two after it is posted.
    for _frame in range(3):
        if _frame_of(element) != where:
            return True
        time.sleep(1.0 / frames_per_second())
    return _frame_of(element) != where


def _uppermost_at(pid: int, point: tuple[float, float]) -> bool:
    """Whether what is drawn uppermost at ``point`` of the screen belongs to the process ``pid``."""
    from ApplicationServices import (
        AXUIElementCopyElementAtPosition,
        AXUIElementCreateSystemWide,
        AXUIElementGetPid,
    )

    error, hit = AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), point[0], point[1], None)
    if error or hit is None:
        return False
    error, owner = AXUIElementGetPid(hit, None)
    return not error and owner == pid


def _holder_that_scrolls(element: Any) -> Any:
    """The nearest of what holds ``element`` that scrolls; None where nothing does. Each element once, in case a tree
    names an element as its own parent."""
    passed: set[Any] = set()
    holder = _read_attribute(element, "AXParent")
    while holder is not None:
        if _read_attribute(holder, "AXRole") == "AXScrollArea":
            return holder
        try:
            key: Any = hash(holder)
        except TypeError:
            key = id(holder)
        if key in passed:
            return None
        passed.add(key)
        holder = _read_attribute(holder, "AXParent")
    return None


def _in_view_of(holder: Any, window: Box) -> Box:
    """The part of ``holder`` inside its window, on the screen, in points; the window where there is no holder."""
    where = _frame_of(holder) if holder is not None else None
    if where is None:
        return window
    (x, y), (width, height) = where
    left, top = max(x, window[0]), max(y, window[1])
    right, bottom = min(x + width, window[0] + window[2]), min(y + height, window[1] + window[3])
    return window if right <= left or bottom <= top else (left, top, right - left, bottom - top)


def _toward_the_middle(start: float, extent: float, view_start: float, view_extent: float) -> float:
    """How far to scroll along one way so that a control from ``start`` over ``extent`` has its middle at the middle
    of the view; nothing where it lies wholly in view that way. Positive brings what is before it into view."""
    if start >= view_start and start + extent <= view_start + view_extent:
        return 0.0
    return (view_start + view_extent / 2) - (start + extent / 2)


def middle_of(element: Any) -> tuple[float, float] | None:
    """The middle of an element on the screen, in points from the top left of the main display, as its application
    says it is drawn; None where it does not say."""
    try:
        where = _frame_of(element)
    # not a failure: an element that does not say where it is is acted on without her hand drawn on it
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if where is None:
        return None
    (x, y), (width, height) = where
    return x + width / 2, y + height / 2


def element_at(window: Any, at: tuple[int, ...]) -> Any:
    """The element of a window's tree at ``at``, child by child from the window; None where the tree has changed so
    that there is none."""
    try:
        bounds = (float(window.left), float(window.top), float(window.width), float(window.height))
        element = _the_window_element(int(window.pid), str(getattr(window, "title", "") or ""), bounds)
        for index in at:
            if element is None:
                return None
            children = list(_read_attribute(element, "AXChildren") or [])
            element = children[index] if 0 <= index < len(children) else None
        return element
    # not a failure: a tree that changed under the press is pressed by where it is drawn instead
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
