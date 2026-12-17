"""What a window offers is read from what its application says is in it: each control, the act it takes, what it is
called, what it holds and could be set to, and whether it is in view.

LIVE 27 November 2026 a form's row cut in half by the top of its panel read "Depul" "44" for "Depth" "24" from the
window's pixels; LIVE 5 December 2026 the pixels joined the heading of a panel under En Croissant's cards to the card
above it, and read its "+" as nothing. The trees here are built as the applications' own were read live on 6 December
2026: En Croissant's start page and setup form, Finder's sidebar, System Settings' panes.
"""
from __future__ import annotations

import pytest

from core.perception import what_a_window_offers as offers
from core.perception.what_a_window_offers import (
    CHOOSE,
    PRESS,
    SLIDE,
    TOGGLE,
    TYPE,
    name_of,
    offered_by,
    settings_offered,
)

WINDOW = (0.0, 0.0, 1000.0, 700.0)


class El:
    """An element of a fake tree: a role, where it is on the screen (left, top, width, height), its children."""

    def __init__(self, role: str, frame: tuple[float, float, float, float] | None = None, children=(), **attributes):
        self.attributes = {"AXRole": role, **attributes}
        self.frame = frame
        self.children = list(children)
        self.parent = None
        for child in self.children:
            child.parent = self

    __hash__ = object.__hash__


def read(element: El, name: str):
    if name == "AXChildren":
        return element.children
    if name == "AXParent":
        return element.parent
    return element.attributes.get(name)


def frame(element: El):
    if element.frame is None:
        return None
    x, y, w, h = element.frame
    return (x, y), (w, h)


def text(words: str, where: tuple[float, float, float, float]) -> El:
    return El("AXStaticText", where, AXValue=words)


def window_of(*children: El) -> El:
    return El("AXWindow", WINDOW, [El("AXGroup", WINDOW, list(children))])


def offered(window: El, **kw):
    return offered_by(window, read, frame, WINDOW, **kw)


def test_a_card_is_its_heading_its_line_and_its_button() -> None:
    window = window_of(
        text("Play Chess", (100, 100, 200, 20)), text("Play against an engine or a friend", (100, 125, 250, 20)),
        El("AXButton", (100, 160, 300, 30), AXTitle="Play"),
        text("Puzzles", (500, 100, 200, 20)), text("Train your chess skills", (500, 125, 250, 20)),
        El("AXButton", (500, 160, 300, 30), AXTitle="Train"),
    )
    play, train = offered(window)
    assert (play.kind, play.name, play.before) == (PRESS, "Play", ("Play Chess", "Play against an engine or a friend"))
    assert train.before == ("Puzzles", "Train your chess skills")
    assert play.box == pytest.approx((0.1, 160 / 700, 0.4, 190 / 700))
    assert play.at == (0, 2) and play.named_by_itself


def test_a_form_says_what_each_field_holds_and_what_it_could_be() -> None:
    radios = [El("AXRadioButton", (300 + 50 * i, 345, 50, 30), AXTitle=label, AXValue="1" if label == "4" else "0")
              for i, label in enumerate(("1", "2", "4", "8"))]
    window = window_of(
        El("AXComboBox", (100, 300, 200, 30), AXValue="Depth"),
        El("AXTextField", (310, 300, 200, 30), AXValue="4"),
        text("Number of threads", (100, 350, 150, 20)),
        El("AXRadioGroup", (300, 345, 200, 30), radios),
        text("Size of Hash", (100, 390, 100, 20)),
        El("AXSlider", (300, 390, 20, 20), AXValue=9.0),
        El("AXCheckBox", (100, 430, 150, 20), AXTitle="Same time control", AXValue=1),
        text("Same time control", (120, 430, 130, 20)),
        El("AXCheckBox", (100, 470, 170, 20), AXTitle="Enable opening book", AXValue=0),
    )
    combo, field, threads, hash_size, same, book = offered(window)
    assert (combo.kind, combo.value) == (CHOOSE, "Depth")
    # A field that does not say what it is called is called by what the choice before it on its line holds.
    assert (field.kind, field.name, field.value, field.named_by_itself) == (TYPE, "Depth", "4", False)
    assert (threads.kind, threads.name, threads.value, threads.options) == (CHOOSE, "Number of threads", "4",
                                                                              ("1", "2", "4", "8"))
    assert threads.option_at == ((0, 3, 0), (0, 3, 1), (0, 3, 2), (0, 3, 3))
    assert (hash_size.kind, hash_size.name, hash_size.value) == (SLIDE, "Size of Hash", "9.0")
    assert (same.kind, same.value, book.value) == (TOGGLE, "1", "0")
    # A box's own label, written beside it and read after it, is not the next box's.
    assert book.before == ()
    assert settings_offered([combo, field, threads, hash_size, same, book])["Number of threads"] is threads


def test_unobserved_or_conflicting_control_values_remain_open() -> None:
    radios = [El("AXRadioButton", (300 + 50 * i, 345, 50, 30), AXTitle=label, AXValue=1)
              for i, label in enumerate(("1", "2"))]
    window = window_of(
        El("AXRadioGroup", (300, 345, 200, 30), radios, AXTitle="Level"),
        El("AXCheckBox", (100, 430, 150, 20), AXTitle="Unavailable"),
    )
    choice, toggle = offered(window)
    assert choice.options == ("1", "2") and choice.value == ""
    assert toggle.value == ""


def test_a_button_is_called_by_what_is_written_on_it_never_by_what_stands_beside_it() -> None:
    window = window_of(
        text("White", (100, 50, 50, 20)), El("AXButton", (200, 48, 30, 25)), text("Black", (300, 50, 50, 20)),
        El("AXRadioGroup", (100, 90, 400, 30), [El("AXRadioButton", (100, 90, 200, 30), AXTitle="Human", AXValue="1"),
                                                El("AXRadioButton", (300, 90, 200, 30), AXTitle="Engine",
                                                   AXValue="0")]),
    )
    swap, side = offered(window)
    assert swap.name == "" and swap.before == ("White",)
    # "Black" is of the row the swap button is in, not the heading of the choice drawn under the row.
    assert side.before == () and side.name == "" and side.value == "Human"


def test_words_drawn_below_a_control_are_not_before_it() -> None:
    window = window_of(text("Recent Files", (100, 600, 200, 20)),
                       El("AXButton", (8, 8, 16, 16), AXSubrole="AXCloseButton", AXRoleDescription="close button"))
    (close,) = offered(window)
    assert close.name == "close button" and close.before == ()


def test_a_tree_that_holds_itself_is_read_once() -> None:
    group = El("AXGroup", WINDOW, [El("AXButton", (10, 10, 50, 20), AXTitle="Go")])
    group.children.append(group)
    assert [one.name for one in offered(El("AXWindow", WINDOW, [group]))] == ["Go"]


def test_reading_stops_at_its_count_and_its_time() -> None:
    window = window_of(*(El("AXButton", (10, 10 + 5 * i, 50, 5), AXTitle=f"b{i}") for i in range(100)))
    assert len(offered(window, most=10)) < 10
    assert offered(window, within_s=0.0) == []


def test_in_view_is_as_the_application_says_and_by_the_scrolled_area_where_it_does_not() -> None:
    seen, hidden = (El("AXButton", (10, 10, 50, 20), AXTitle=name) for name in ("Seen", "Hidden"))
    said = {id(seen): True, id(hidden): False}
    assert [one.shown for one in offered(window_of(seen, hidden), uncovered=lambda e, _h: said[id(e)])] == [True, False]
    # Nothing in view at all is a window that cannot be asked: not known, rather than nothing.
    assert [one.shown for one in offered(window_of(seen, hidden), uncovered=lambda e, _h: False)] == [None, None]
    # Where the application answers with what holds the control, its scrolled areas say.
    inside = El("AXButton", (10, 100, 50, 20), AXTitle="Inside")
    below = El("AXButton", (10, 500, 50, 20), AXTitle="Below")
    window = El("AXWindow", WINDOW, [El("AXScrollArea", (0, 0, 1000, 300), [inside, below])])
    assert [one.shown for one in offered(window, uncovered=lambda e, _h: None)] == [True, False]


def _outline() -> tuple[El, list[El]]:
    def row(words: str, level: int, selected: bool = False, *, in_field: bool = False) -> El:
        cell = El("AXCell", None, [El("AXTextField" if in_field else "AXStaticText", None, AXValue=words)])
        return El("AXRow", None, [cell], AXSubrole="AXOutlineRow", AXRoleDescription="outline row",
                  AXDisclosureLevel=level, AXSelected=selected)

    rows = [row("Recents", 0), row("Favorites", 0), row("Documents", 1), row("Applications", 1, True),
            row("", 0), row("Downloads", 1, in_field=True), row("Far below", 1)]
    for at, one in enumerate(rows):
        one.frame = (10, 100 + 30 * at, 120, 30) if at < 6 else (10, 900, 120, 30)
    outline = El("AXOutline", (10, 100, 120, 900), [*rows, El("AXColumn")], AXDescription="sidebar")
    outline.attributes["AXRows"] = rows
    outline.attributes["AXVisibleRows"] = rows[:6]
    return outline, rows


def test_the_rows_of_an_outline_are_its_options_each_under_its_heading() -> None:
    outline, _rows = _outline()
    (sidebar,) = offered(El("AXWindow", WINDOW, [outline]))
    assert (sidebar.kind, sidebar.name, sidebar.value) == (CHOOSE, "sidebar", "Applications")
    # Only the rows in view; a heading with no words is no heading; a row's kind ("outline row") is not its name.
    assert sidebar.options == ("Recents", "Favorites", "Documents", "Applications", "Downloads")
    assert sidebar.option_before == ((), (), ("Favorites",), ("Favorites",), ())
    assert sidebar.option_at == ((0, 0), (0, 1), (0, 2), (0, 3), (0, 5))


def test_a_list_with_no_rows_is_read_through() -> None:
    links = El("AXList", (0, 0, 300, 100), [El("AXGroup", (0, 0, 300, 50), [El("AXLink", (0, 0, 100, 20),
                                                                               AXTitle="Home")])])
    assert [(one.kind, one.name) for one in offered(window_of(links))] == [(PRESS, "Home")]


def test_a_control_found_again_is_known_by_its_name() -> None:
    _outline_element, rows = _outline()
    button = El("AXButton", None, [El("AXStaticText", None, AXValue="Start game")])
    assert name_of(button, read) == "Start game"
    assert name_of(rows[5], read) == "Downloads"


def test_what_is_drawn_at_a_middle_is_the_control_beside_it_or_what_holds_it(monkeypatch) -> None:
    services = pytest.importorskip("ApplicationServices")
    holder = El("AXGroup", WINDOW)
    control = El("AXButton", (100, 100, 100, 40), [El("AXStaticText", (110, 110, 50, 20))])
    holder.children = [control, El("AXGroup", (0, 0, 1000, 700))]
    control.parent = holder
    for child in holder.children:
        child.parent = holder
    hit: list[El] = []
    monkeypatch.setattr(offers, "_frame_of", frame)
    monkeypatch.setattr(offers, "_read_attribute", read)
    monkeypatch.setattr(services, "AXUIElementCopyElementAtPosition", lambda _app, _x, _y, _none: (0, hit[0]))
    for drawn, said in ((control.children[0], True), (holder.children[1], False), (holder, None)):
        hit[:] = [drawn]
        assert offers._drawn_at_its_middle(object(), control, WINDOW, [holder]) is said
    # A control wholly outside its window is not in view, whatever is asked.
    assert offers._drawn_at_its_middle(object(), El("AXButton", (100, 900, 50, 20)), WINDOW, [holder]) is False


def test_offscreen_rows_remain_discoverable_without_becoming_visible_actions(monkeypatch):
    from core.capabilities import window_server
    from core.perception import element_inventory as inventory

    outline, rows = _outline()
    window = El("AXWindow", WINDOW, [outline])
    [sidebar] = offered(window, uncovered=lambda _element, _holders: None)
    hidden = next(row for row in sidebar.rows if row.name == "Far below")
    assert hidden.at == (0, 6) and hidden.shown is False
    assert hidden.name not in sidebar.options
    original = inventory.inventory_from_elements(inventory.elements_from_offered([sidebar], WINDOW))
    candidate = next(element for element in original.elements if element.name == hidden.name)
    assert candidate.in_view is False
    monkeypatch.setattr(window_server, "window_of", lambda _app: window)
    monkeypatch.setattr(inventory, "SCROLLED_IN_S", 0)

    def scroll(_window, path):
        assert path == hidden.at
        outline.attributes["AXVisibleRows"] = [rows[-1]]
        rows[-1].frame = (10, 200, 120, 30)
        return True

    def reread(_app):
        result = offered(window, uncovered=lambda _element, _holders: None)
        return inventory.inventory_from_elements(inventory.elements_from_offered(result, WINDOW))

    monkeypatch.setattr(offers, "scroll_into_view", scroll)
    monkeypatch.setattr(inventory, "build_inventory", reread)
    _, resolved = inventory.resolved_in_view("Finder", candidate.element_id, inventory=original)
    assert resolved.resolved and resolved.element.name == hidden.name and resolved.element.in_view is True

    outline.attributes["AXVisibleRows"] = []
    [empty] = offered(window, uncovered=lambda _element, _holders: None)
    assert not empty.options and all(row.shown is False for row in empty.rows)
