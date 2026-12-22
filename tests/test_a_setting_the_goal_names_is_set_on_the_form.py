"""A setting the goal names is set to its number on a window of labelled controls, by the label nearest in meaning,
before the way on is taken (core/skills/screen_pursuit_a_setting.py).

Bryan, 27 November 2026: she plays the other player at the strength where her results vary. A game's setup shows the
other player's strength as a number beside a label, below the fold of its form.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.skills.screen_pursuit_a_setting as setting

pytestmark = pytest.mark.unit


def _form(depth: str) -> dict:
    """A setup form as a window's reading: a choice of who plays, a field beside a mode, and a row of choices."""
    regions = [("Human", 0.65, 0.20), ("Engine", 0.85, 0.20), ("Time Settings", 0.75, 0.26),
               ("Depth", 0.62, 0.40), (depth, 0.85, 0.40), ("Number of threads", 0.62, 0.48),
               ("1", 0.78, 0.48), ("2", 0.83, 0.48), ("4", 0.88, 0.48), ("8", 0.93, 0.48), ("Start game", 0.75, 0.70)]
    return {"layout": [{"text": t, "center_x": x, "center_y": y} for t, x, y in regions], "bounds": [0, 0, 1000, 800]}


def test_what_a_goal_sets_and_what_it_asks_done_are_read_apart() -> None:
    goal = "Play a game against the program, with the other player's strength set to 8."
    assert setting.settings_the_goal_sets(goal) == [("the other player's strength", "8")]
    assert setting.without_its_settings(goal) == "Play a game against the program."
    assert setting.settings_the_goal_sets("Play a game against the program.") == []


def test_each_number_goes_with_the_label_beside_it() -> None:
    beside = setting.numbers_beside_labels(_form("24"))
    assert [n["text"] for n in beside["Depth"]] == ["24"]
    assert [n["text"] for n in beside["Number of threads"]] == ["1", "2", "4", "8"]
    assert set(beside) == {"Depth", "Number of threads"}


def test_numbers_on_either_side_of_the_float_integer_limit_stay_distinct():
    assert setting._the_same_number("9007199254740993.000", "9007199254740993")
    assert not setting._the_same_number("9007199254740992", "9007199254740993")
    assert not setting._the_same_number("Infinity", "Infinity")


class _Hand:
    def __init__(self, shown: dict, focused: str = "AXTextField") -> None:
        self.shown, self.done, self.focused = shown, [], focused

    async def inspect_applescript(self, script, *, timeout_s=5.0, source=""):
        held = self.shown["depth"] if self.shown.get("in_the_field", True) else ""
        return SimpleNamespace(success=True, result=f"{self.focused}\t{held}", error="")

    async def scroll(self, dx=0, dy=0, *, at=None):
        self.done.append(("scroll", dy))

    async def hotkey(self, *keys, expect_app=""):
        self.done.append(("keys", keys))

    async def type_text(self, text, use_clipboard=True, *, expect_app=""):
        self.done.append(("type", text))
        self.shown["depth"] = text


def _set(monkeypatch, label_for, start: str = "24", focused: str = "AXTextField"):
    shown = {"depth": start}
    return _set_with(monkeypatch, _Hand(shown, focused), shown, label_for=label_for, start=start)


def _set_with(monkeypatch, hand, shown, *, label_for="Depth", start="24", unread_after_typing=False,
              windows=(None, None), click_accepted=True):
    clicks = []
    typed = hand.type_text

    async def type_text(text, use_clipboard=True, *, expect_app=""):
        await typed(text, use_clipboard, expect_app=expect_app)
        if unread_after_typing:
            shown["unread"] = True

    hand.type_text = type_text

    async def click(x, y, *, expect_app="", bounds=None):
        clicks.append((x, y))
        return click_accepted

    async def reading(read_screen, target_app, *, from_a_window=True):
        # A window's picture may miss what a field holds: a lone digit read as nothing.
        return {**_form("" if shown.get("unread") else shown["depth"]), "window_number": windows[1]}

    async def chosen(target_app, name, labels):
        return (labels.index(label_for) if label_for in labels else None), None

    import core.capabilities.host_automation as host_automation
    import core.skills.screen_pursuit as pursuit
    import core.skills.screen_pursuit_a_way_on as way_on
    import core.skills.screen_pursuit_surface as surface

    monkeypatch.setattr(host_automation, "get_host_automation", lambda: hand)
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr(way_on, "_a_reading", reading)
    monkeypatch.setattr(setting, "_the_label_for", chosen)
    monkeypatch.setattr(setting, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(pursuit, "_tell", lambda said: None)
    keep: dict = {}
    goal = "Play a game, with the other player's strength set to 8."
    before = {**_form(start), "window_number": windows[0]}
    done = asyncio.run(setting.set_what_the_goal_sets("A Board App", goal, keep, before, None, True))
    return done, keep, hand, clicks


def test_a_number_that_takes_no_typing_is_not_typed_over_and_its_label_is_set_aside(monkeypatch) -> None:
    done, keep, hand, clicks = _set(monkeypatch, "Depth", focused="AXGroup")
    assert not done and clicks == [(0.85, 0.40)]
    assert not [act for act in hand.done if act[0] in {"keys", "type"}]
    assert keep["settings_not_fields"] == ["Depth"] and not keep["settings_tried"].get("the other player's strength")


def test_the_field_beside_the_label_that_means_the_setting_is_typed_over_and_read_back(monkeypatch) -> None:
    done, keep, hand, clicks = _set(monkeypatch, "Depth")
    assert done and keep["settings_set"] == {"the other player's strength": "8"}
    assert clicks == [(0.85, 0.40)]
    assert ("keys", ("command", "a")) in hand.done and ("type", "8") in hand.done
    # Set once is not set again in the same pursuit.
    again = asyncio.run(setting.set_what_the_goal_sets("A Board App", "Play a game, with the other player's strength "
                                                       "set to 8.", keep, _form("8"), None, True))
    assert not again


def test_a_setting_filled_in_is_known_as_what_changed_the_screen_until_a_way_on_answers(monkeypatch) -> None:
    _done, keep, _hand, _clicks = _set(monkeypatch, "Depth")
    assert setting.only_filled_in_since(keep)
    keep["ways_on_answered"] = ["Start game"]
    assert not setting.only_filled_in_since(keep) and not setting.only_filled_in_since({})


@pytest.mark.parametrize("next_window", [12, 13, None])
def test_typed_setting_accepts_readback_only_from_its_observed_window(monkeypatch, next_window):
    shown = {"depth": "24"}
    _, keep, hand, clicks = _set_with(monkeypatch, _Hand(shown), shown, windows=(12, next_window))
    assert clicks == [(0.85, 0.40)] and ("type", "8") in hand.done
    expected = {"the other player's strength": "8"} if next_window == 12 else {}
    assert keep["settings_set"] == expected


def test_a_refused_field_click_does_not_type_into_the_current_focus(monkeypatch):
    shown = {"depth": "24"}
    done, keep, hand, clicks = _set_with(monkeypatch, _Hand(shown), shown, click_accepted=False)
    assert not done and clicks == [(0.85, 0.40)]
    assert not hand.done and not keep["settings_set"]


def test_a_setting_not_on_the_form_is_looked_down_for_once_and_scrolled_back(monkeypatch) -> None:
    done, keep, hand, _clicks = _set(monkeypatch, "nothing here")
    assert not done
    downs = [d for kind, *rest in hand.done if kind == "scroll" for d in rest if d < 0]
    ups = [d for kind, *rest in hand.done if kind == "scroll" for d in rest if d > 0]
    assert len(downs) == setting.SCROLLS_AT_MOST and sum(ups) == -sum(downs)


def test_what_her_practice_changed_is_put_back_for_the_next_game_she_is_asked_to_play() -> None:
    from core.runtime.what_she_learned import recall

    name = "the other player's strength"
    marked = setting.FOR_HER_PRACTICE.set(True)
    try:
        setting._noted("A Board App", name, "24", "8")
        # A second practice game does not replace what the setting held before practice changed it.
        setting._noted("A Board App", name, "8", "4")
    finally:
        setting.FOR_HER_PRACTICE.reset(marked)
    assert recall(setting.PUT_BACK)["A Board App"] == {name: "24"}
    asked = setting.with_what_she_puts_back("Play a game against the program.", "A Board App")
    assert setting.settings_the_goal_sets(asked) == [(name, "24")]
    practice_goal = f"Play a game, with {name} set to 4."
    assert setting.with_what_she_puts_back(practice_goal, "A Board App") == practice_goal
    assert setting.with_what_she_puts_back("Play a game.", "Another App") == "Play a game."
    # Set back and read back: nothing is left to put back.
    setting._noted("A Board App", name, "4", "24")
    assert recall(setting.PUT_BACK)["A Board App"] == {}


def test_a_setting_the_person_asked_for_is_not_put_back_later() -> None:
    from core.runtime.what_she_learned import recall

    setting._noted("A Board App", "the other player's strength", "24", "10")
    assert not (recall(setting.PUT_BACK) or {}).get("A Board App")


def test_a_number_the_window_s_picture_misses_is_read_from_the_field_it_was_typed_in(monkeypatch) -> None:
    shown = {"depth": "24"}
    done, keep, hand, _clicks = _set_with(monkeypatch, _Hand(shown), shown, unread_after_typing=True)
    assert done and keep["settings_set"] == {"the other player's strength": "8"}


def test_a_number_typed_and_not_seen_is_looked_at_again_before_the_form_is_sent(monkeypatch) -> None:
    shown = {"depth": "24", "in_the_field": False}
    done, keep, hand, _clicks = _set_with(monkeypatch, _Hand(shown), shown, unread_after_typing=True)
    # Not set, and the window is to be looked at again rather than what the goal asks pressed.
    assert done and "the other player's strength" not in keep["settings_set"]


@pytest.mark.parametrize("after_value,after_window,verified", [("4", 12, True), ("2", 12, False), ("4", 13, False)])
def test_a_choice_beside_a_label_is_pressed_and_read_back(monkeypatch, after_value, after_window, verified) -> None:
    import core.capabilities.host_automation as host_automation
    import core.skills.screen_pursuit as pursuit
    import core.skills.screen_pursuit_a_way_on as way_on
    import core.skills.screen_pursuit_surface as surface

    clicks = []

    def form(selected, window):
        return {**_form("24"), "window_number": window, "offered": [{
            "kind": "choose", "name": "Number of threads", "value": selected, "at": [0, 2],
            "box": [0.60, 0.45, 0.95, 0.51], "options": ["1", "2", "4", "8"],
            "option_boxes": [[x - .01, .47, x + .01, .49] for x in (.78, .83, .88, .93)],
        }]}

    async def click(x, y, *, expect_app="", bounds=None):
        clicks.append((x, y))
        return True

    async def reading(read_screen, target_app, *, from_a_window=True):
        return form(after_value, after_window)

    async def chosen(target_app, name, labels):
        return labels.index("Number of threads"), None

    monkeypatch.setattr(host_automation, "get_host_automation", lambda: _Hand({"depth": "24"}))
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr(way_on, "_a_reading", reading)
    monkeypatch.setattr(setting, "_the_label_for", chosen)
    monkeypatch.setattr(setting, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(pursuit, "_tell", lambda said: None)
    keep: dict = {}
    goal = "Play a game, with the number of threads set to 4."
    assert asyncio.run(setting.set_what_the_goal_sets("A Board App", goal, keep, form("2", 12), None, True))
    assert clicks == [(0.88, 0.48)]
    assert keep["settings_set"] == ({"the number of threads": "4"} if verified else {})


class _AField:
    """A control of a window's tree: what it is, what it holds, and whether it takes the typing when given it."""

    def __init__(self, role: str = "AXTextField", held: str = "24", takes: bool = True) -> None:
        self.is_, self.takes = {"AXRole": role, "AXValue": held, "AXFocused": False}, takes


def _a_window_holding(monkeypatch, field: _AField, *, in_front: str = "A Board App") -> None:
    import ApplicationServices

    from core.capabilities import window_server
    from core.perception import what_a_window_offers
    from core.skills import their_player

    def give(element, name, value):
        if element.takes:
            element.is_[name] = value
        return 0

    window = SimpleNamespace(number=7, owner="A Board App", bounds=(0, 0, 1000, 800))
    monkeypatch.setattr(window_server, "window_of", lambda app, **_kw: window)
    monkeypatch.setattr(window_server, "front_owner", lambda: in_front)
    monkeypatch.setattr(what_a_window_offers, "element_at", lambda _window, at: field if at == (0, 3) else None)
    monkeypatch.setattr(their_player, "_read", lambda element, name: element.is_.get(name))
    monkeypatch.setattr(ApplicationServices, "AXUIElementSetAttributeValue", give)


def _given(number: int = 7, at: tuple[int, ...] = (0, 3)) -> bool:
    return setting._typing_is_in("A Board App", number, [0, 0, 1000, 800], {"text": "24", "at": list(at)})


def test_a_field_a_press_did_not_give_the_typing_is_given_it_by_its_application(monkeypatch) -> None:
    field = _AField()
    _a_window_holding(monkeypatch, field)
    assert _given() and field.is_["AXFocused"] is True


@pytest.mark.parametrize(("field", "in_front"), [
    (_AField(role="AXGroup"), "A Board App"),  # words on a page, not a field
    (_AField(held="1"), "A Board App"),  # another field stands there now
    (_AField(takes=False), "A Board App"),  # the application did not give it
    (_AField(), "Another App"),  # what is typed would go to whatever is in front
])
def test_what_is_not_the_field_that_was_read_is_not_given_the_typing(monkeypatch, field, in_front) -> None:
    monkeypatch.setattr(setting, "SHOWS_IN_S", 0.0)
    _a_window_holding(monkeypatch, field, in_front=in_front)
    assert not _given() and not field.is_["AXFocused"]


def test_a_window_that_changed_since_it_was_read_is_left_alone(monkeypatch) -> None:
    field = _AField()
    _a_window_holding(monkeypatch, field)
    assert not _given(number=8) and not _given(at=(0, 4)) and not _given(at=())
    assert not field.is_["AXFocused"]


def test_a_number_whose_press_left_the_typing_elsewhere_is_set_once_its_field_is_given_it(monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(setting, "_typing_is_in", lambda *args: asked.append(args) or True)
    done, keep, hand, clicks = _set(monkeypatch, "Depth", focused="AXWebArea")
    assert done and keep["settings_set"] == {"the other player's strength": "8"}
    assert clicks == [(0.85, 0.40)] and len(asked) == 1 and ("type", "8") in hand.done


def test_a_field_that_says_it_has_the_typing_is_believed_where_the_application_names_none(monkeypatch) -> None:
    # A page drawn in a window: its application names the page, or nothing, as what has the typing.
    field = _AField(takes=False)
    field.is_["AXFocused"] = True
    _a_window_holding(monkeypatch, field)
    assert _given()


def test_what_was_typed_is_read_back_from_the_field_itself(monkeypatch) -> None:
    field = _AField(held="8")
    _a_window_holding(monkeypatch, field)
    assert setting._the_field_holds("A Board App", 7, [0, 0, 1000, 800], {"text": "24", "at": [0, 3]}) == "8"
    assert setting._the_field_holds("A Board App", 7, [0, 0, 1000, 800], {"text": "24"}) is None


@pytest.mark.parametrize(("chosen", "takes", "said"), [
    ("24", True, True),  # chosen by the keys
    ("", True, True),  # not chosen by them, and chosen when asked
    ("", False, False),  # not to be chosen: what is typed would go after what is there
    (None, True, None),  # a field that does not say
])
def test_a_number_is_typed_over_only_where_all_of_it_is_chosen(monkeypatch, chosen, takes, said) -> None:
    import ApplicationServices

    monkeypatch.setattr(setting, "SHOWS_IN_S", 0.0)
    field = _AField()
    field.is_["AXSelectedText"] = chosen
    _a_window_holding(monkeypatch, field)

    def choose(element, name, value):
        if takes and name == "AXSelectedTextRange":
            element.is_["AXSelectedText"] = element.is_["AXValue"]
        return 0

    monkeypatch.setattr(ApplicationServices, "AXUIElementSetAttributeValue", choose)
    assert setting._all_of_it_is_chosen("A Board App", 7, [0, 0, 1000, 800], {"text": "24", "at": [0, 3]}) is said


def test_a_number_not_all_chosen_is_left_as_it_was(monkeypatch) -> None:
    monkeypatch.setattr(setting, "_all_of_it_is_chosen", lambda *_args: False)
    done, keep, hand, _clicks = _set(monkeypatch, "Depth")
    assert not done and not keep["settings_set"] and not [act for act in hand.done if act[0] == "type"]
