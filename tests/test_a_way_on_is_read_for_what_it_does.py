"""She reads a control's words for whether they do what was asked, not only for how near they are to it.

LIVE 5 December 2026 at En Croissant's start page, asked to play a game of chess against Stockfish, "Puzzles: Train
your chess skills" was as near the request as "Play Chess: Play against an engine or a friend" (0.75 and 0.75), and she
pressed "Train". The words of the two are about the same thing; only one says it does what was asked. The reader here
is a stand-in that knows which runs of words a request asks for, so the test is of how the reading is used, not of the
reading itself (that was measured on 78 requests at 23 applications' screens: core/skills/screen_pursuit_a_way_on.py).
"""
from __future__ import annotations

import asyncio

import pytest

import core.skills.screen_pursuit as pursuit
import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_surface as surface
from core.epistemics import what_her_record_refutes

#: The start page as her reading gave it, 5 December 2026 (shares of the window), each run of words in its own box.
CARDS = [(0.03, "Play Chess", "Play against an engine or a friend", "Play"),
         (0.23, "Analysis Board", "Analyze a game or position", "Open"),
         (0.43, "Puzzles", "Train your chess skills", "Train")]
ASKED = "Could you play a game of chess against Stockfish in En Croissant?"


def _start_page() -> list[dict]:
    layout = []
    for left, heading, line, button in CARDS:
        card, box = [left, 0.08, left + 0.18, 0.28], [left + 0.01, 0.23, left + 0.17, 0.26]
        layout += [{"text": heading, "center_x": left + 0.09, "center_y": 0.15, "within": card},
                   {"text": line, "center_x": left + 0.09, "center_y": 0.17, "within": card},
                   {"text": button, "center_x": left + 0.09, "center_y": 0.245, "within": box}]
    return layout


def _equally_near(texts):
    """Every control as near the request as every other: nearness cannot tell them apart."""
    return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def screen(monkeypatch):
    layout = _start_page()
    pressed: list[str] = []

    async def read_screen(app, over=None):
        return {"layout": list(layout), "bounds": [0, 0, 1000, 800]}

    async def click(x, y, **_kwargs):
        pressed.append(next(r["text"] for r in layout if (r["center_x"], r["center_y"]) == (x, y)))
        layout[:] = [{"text": "Start game", "center_x": 0.75, "center_y": 0.5}]
        return True

    async def no_window(_app):  # the real desktop is never read in a test
        return None

    monkeypatch.setattr(pursuit, "read_screen", read_screen)
    monkeypatch.setattr(pursuit, "_tell", lambda line: None)
    monkeypatch.setattr(surface, "click_normalized", click)
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", _equally_near)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(way_on, "_its_own_pixels_read", no_window)
    return pressed


def _a_reader(asks_for: set[str]):
    read: list[tuple[str, list[str]]] = []

    def how_far_each_follows(premise, hypotheses):
        read.append((premise, list(hypotheses)))
        return [0.9 if any(f"to {words}." == h.split("asks ", 1)[1] for words in asks_for) else -0.1
                for h in hypotheses]

    how_far_each_follows.read = read
    return how_far_each_follows


def test_the_card_that_says_it_does_what_was_asked_is_pressed(screen, monkeypatch) -> None:
    reader = _a_reader({"play against an engine or a friend"})
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", reader)
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert len(screen) == 1 and screen[0] in CARDS[0][1:], "a run of the Play Chess card is what was pressed"
    premise, hypotheses = reader.read[-1]
    assert premise.startswith("Could you play a game of chess against Stockfish")
    assert "This asks to train your chess skills." in hypotheses


def test_where_the_words_cannot_be_read_for_what_they_do_nothing_stands_out_by_nearness_alone(screen) -> None:
    """The reader is not loaded in a test (tests/conftest.py): nearness decides, and here it cannot tell the cards
    apart, so nothing is pressed on it."""
    assert not asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert screen == []


@pytest.mark.parametrize("scores, taken", [
    ([0.97, 0.94, 0.53, 0.02], 0),    # two say it and neither stands out: LIVE 13 December 2026, a form with tabs open
    ([0.94, 0.97, 0.53], 1),
    ([0.03, 0.0, 0.0], None),         # the furthest ahead says nothing: the same day "+" was pressed on this
    ([0.45, 0.28, 0.0], None),
    ([0.6, 0.0, 0.0], 0),
    ([0.4], None),
    ([], None),
])
def test_of_controls_that_say_it_one_is_taken_and_of_those_that_do_not_none(scores, taken) -> None:
    assert way_on._the_one_that_says_it(scores, True) == taken


def test_by_nearness_alone_only_the_one_that_stands_out_is_taken() -> None:
    # Nearness has no point that means "says it", so what it tells is how the controls stand to each other.
    assert way_on._the_one_that_says_it([0.97, 0.94, 0.53], False) is None
    assert way_on._the_one_that_says_it([0.3, 0.1, 0.05], False) == 0


def test_where_two_controls_say_it_her_whole_mind_is_given_the_choice(screen, monkeypatch) -> None:
    """She was stuck at such a form, looked up how, and never pressed "Start game"."""
    from types import SimpleNamespace

    says = {"play against an engine or a friend": 0.94, "analyze a game or position": 0.97,
            "train your chess skills": 0.53}
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", lambda _asked, phrased: [
        next((how_far for words, how_far in says.items() if f"to {words}." in one), 0.0) for one in phrased])
    put: list[tuple[str, dict]] = []

    async def mind(_app, _act, texts, meant, meaning=None, **_kw):
        put.append((meant, meaning["of"]))
        return SimpleNamespace(chosen=next(text for text in texts if text.startswith("Play Chess")), answers=[])

    monkeypatch.setattr(way_on, "_which_leads_on", mind)
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    (meant, of), = put
    assert meant.startswith("Analysis Board") and sorted(of.values()) == [0.53, 0.94, 0.97]
    assert len(screen) == 1 and screen[0] in CARDS[0][1:], "what each has led to before decided between them"


def test_each_control_is_read_by_the_run_of_its_words_that_says_it_most_nearly(monkeypatch) -> None:
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", _a_reader({"train your chess skills"}))
    controls = [[{"text": "Puzzles"}, {"text": "Train your chess skills"}, {"text": "Train"}],
                [{"text": "Play Chess"}, {"text": "Play"}]]
    assert way_on.what_each_says_it_does("Practise some tactics", controls) == [0.9, -0.1]


def test_without_the_reader_there_is_no_reading() -> None:
    assert way_on.what_each_says_it_does("Practise some tactics", [[{"text": "Puzzles"}]]) is None


def test_where_the_steps_she_read_got_her_nowhere_she_reads_another_place_then_says_what_she_needs(screen) -> None:
    """Steps read for what she is doing, each found to be one she cannot do, and nothing on the screen standing out: she
    asks again with the place those steps came from passed over, and that look is no fruitless one. Where that gives
    nothing either, what she needs to be told is how what she is doing is done, and the next look that finds nothing is
    a fruitless one. A look at a screen with no controls to read puts the need down again."""
    doing = "open the engine settings"
    keep = {"finding_out_how": {"doing": doing, "app": "en-croissant", "asked": [f"How do I {doing}?"], "asking": {},
                                "read": {doing: {"steps": ["choose Engines", "press Configure"], "done": [],
                                                 "cannot": [0, 1], "where": "web: https://guide.example.org/engines",
                                                 "question": "", "depth": 0}}}}
    assert not asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert screen == []
    assert keep["finding_out_how"]["passed_over"] == ["web: https://guide.example.org/engines"]
    assert keep["way_on_found_nothing"] is False, "a look that read another place was counted as finding nothing"
    assert keep["needs_to_be_told"] == f"How do I {doing} in en croissant?"
    keep["way_on_looked_at"] = -1e9
    assert not asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert keep["way_on_found_nothing"] is True
    assert keep["needs_to_be_told"] == f"How do I {doing} in en croissant?"
    asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=False, seen={"layout": []}))
    assert "needs_to_be_told" not in keep


def _it_came_to(monkeypatch, tmp_path, **came: list[int]) -> str:
    """Her record of what each card came to for this request before; the request's act, as she reads it."""
    import core.runtime.what_she_learned as learned
    from core.cognition import a_decision_asked_of_her_mind as mind

    monkeypatch.setattr(learned, "_KEPT_IN", tmp_path)
    act = way_on._acts_still_to_do(ASKED, "en-croissant")[0]
    cards = {heading.split()[0]: f"{heading} {line} {button}" for _left, heading, line, button in CARDS}
    learned.remember(mind.KEPT, {way_on.WAY_ON: {"situations": {
        f"en-croissant|{act}": {cards[name]: counts for name, counts in came.items()}}}})
    return act


def test_what_led_on_every_time_is_pressed_without_reading_every_control_again(screen, monkeypatch, tmp_path) -> None:
    """LIVE 21 December 2026, asked to play Stockfish, she read all that the start page says for 13 s before pressing
    "Play", which had led on for the same request seven times of seven."""
    _it_came_to(monkeypatch, tmp_path, Play=[7, 7], Analysis=[0, 1])
    reader = _a_reader(set())
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", reader)
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert len(screen) == 1 and screen[0] in CARDS[0][1:]
    assert not [premise for premise, _runs in reader.read if premise.startswith("Could you play")]


def test_what_led_on_every_time_waits_for_no_reading_by_meaning(screen, monkeypatch, tmp_path) -> None:
    """LIVE 21 December 2026 her record knew the way on, and she waited 9 s for the labels to be read by meaning, by a
    reader her question to her sources held. The card has one button here, as its application says."""
    act = _it_came_to(monkeypatch, tmp_path, Play=[7, 7], Analysis=[0, 1])
    read: list[list[str]] = []
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", lambda texts: read.append(list(texts)) or [])
    regions = [{**region, "x": region["center_x"], "y": region["center_y"], "native_button": region["text"] == "Play"}
               for region in _start_page()]
    monkeypatch.setattr(way_on, "_regions", lambda reading: [
        dict(r) for r in regions] if len(reading.get("layout") or []) > 1 else [])
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert screen == ["Play"] and read == [], (act, read)


@pytest.mark.parametrize("came", [
    {"Play": [6, 7]},                        # it has failed once: weighed again
    {"Play": [1, 1]},                        # once is no more than it might have been
    {"Play": [3, 3], "Puzzles": [2, 2]},     # two have: which, is a question
    {},
])
def test_what_has_not_led_on_every_time_is_read_for_what_it_does(screen, monkeypatch, tmp_path, came) -> None:
    _it_came_to(monkeypatch, tmp_path, **came)
    reader = _a_reader({"play against an engine or a friend"})
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", reader)
    assert asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert reader.read[-1][0].startswith("Could you play") and screen[0] in CARDS[0][1:]


def test_what_led_on_every_time_and_answered_without_it_here_is_not_pressed_on_her_record(
        screen, monkeypatch, tmp_path) -> None:
    _it_came_to(monkeypatch, tmp_path, Play=[7, 7])
    reader = _a_reader({"play against an engine or a friend"})
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows", reader)
    label = " / ".join(CARDS[0][1:])
    asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {"ways_on_answered": [label]}, nothing_answered=True))
    assert reader.read and reader.read[-1][0].startswith("Could you play")


def test_presses_that_changed_nothing_are_kept_as_leading_nowhere(screen, monkeypatch, tmp_path) -> None:
    """LIVE 21 December 2026 at a finished game she pressed the tab she was in already, "Player vs. Stockfish", twice in
    every pursuit. Nothing changed for it, and nothing was kept of it, so she had it to learn again each time."""
    from core.cognition import a_decision_asked_of_her_mind as mind

    act = _it_came_to(monkeypatch, tmp_path, Puzzles=[0, 1])
    monkeypatch.setattr(what_her_record_refutes, "how_far_each_follows",
                        _a_reader({"play against an engine or a friend"}))
    here = {(r["center_x"], r["center_y"]): r["text"] for r in _start_page()}

    async def changes_nothing(x, y, **_kwargs):
        screen.append(here[(x, y)])
        return True

    monkeypatch.setattr(surface, "click_normalized", changes_nothing)
    keep: dict = {}
    for _look in range(way_on.PRESSES_OF_A_WAY_ON + 1):
        keep["way_on_looked_at"] = -1e9
        asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    cards = [f"{heading} {line} {button}" for _left, heading, line, button in CARDS]
    came = mind.what_each_came_to(mind.Asked(kind=way_on.WAY_ON, options=tuple(cards), key=f"en-croissant|{act}"))
    assert dict(came) == {cards[0]: (0, way_on.PRESSES_OF_A_WAY_ON),
                          next(card for card in cards if card.startswith("Puzzles")): (0, 1)}
    pressed = len(screen)
    asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, {}, nothing_answered=True))
    assert not set(screen[pressed:]) & set(CARDS[0][1:]), "the next time she does not press it at all"


def test_what_a_press_brought_is_read_at_once_and_a_page_nothing_changed_is_not(screen, monkeypatch) -> None:
    """LIVE 21 December 2026 she pressed "Play" 1.2 s after the look that chose it. The form it brought was within the
    interval between looks, was not read, and stood there 11 s before she pressed "Start game"."""
    changes, looks = [True, True, False], []

    async def pressed(*_args, **_kwargs) -> bool:
        looks.append(True)
        return changes[len(looks) - 1]

    monkeypatch.setattr(way_on, "_a_way_on_pressed", pressed)
    keep: dict = {}
    for _look in range(5):
        asyncio.run(way_on.took_a_way_on("en-croissant", ASKED, keep, nothing_answered=True))
    assert len(looks) == 3
