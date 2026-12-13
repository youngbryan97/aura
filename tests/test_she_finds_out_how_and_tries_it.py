"""Where nothing she can see shows the way on, she finds out how it is done, reads it as steps, and tries them.

LIVE 6 December 2026 she was asked to play Stockfish in En Croissant at a finished game. Nothing on the screen said "new
game"; she pressed the players' heading, then "Analyze game", and played no move. A guide to En Croissant says to open
a new tab with its "+" button and choose "Play Chess", and the "+" button had no name in its tree. The web and the
encoder are stand-ins here, so the test is of the reading and the trying, not of a search or a model.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_finding_out_how as how
from core.language.steps_a_text_gives import steps_in


@pytest.fixture
def the_parse():
    """Steps are read off the parse by Universal Dependencies, whose models are on her disk and not on every host."""
    from core.language.universal_dependencies import parse

    if not parse("Open it."):
        pytest.skip("no parse by Universal Dependencies here")


@pytest.mark.asyncio
async def test_dependency_parser_warms_once_without_holding_a_lock_or_running_on_the_loop(monkeypatch):
    from concurrent.futures import Future
    from threading import Event

    from core.language import universal_dependencies as dependencies
    from core.runtime.lockdep import get_validator

    entered, joined, proceed = Event(), Event(), Event()
    loaded, parsed = [], []

    class ObservedFuture(Future):
        def result(self, timeout=None):
            joined.set()
            return super().result(timeout)

    def load():
        assert not get_validator().held_names()
        loaded.append(True)
        entered.set()
        assert proceed.wait(5.0), "parser test did not release the loader"

        def read(words):
            parsed.append(words)
            return SimpleNamespace(sentences=[words])

        return read

    monkeypatch.setattr(dependencies, "_HELD", {})
    monkeypatch.setattr(dependencies, "_pending", None)
    monkeypatch.setattr(dependencies, "_load_pipeline", load)
    monkeypatch.setattr(dependencies, "Future", ObservedFuture)
    try:
        assert dependencies.parse("No inference on the loop.") == ()
        first = asyncio.create_task(asyncio.to_thread(dependencies.parse, "First worker sentence."))
        second = None
        try:
            assert await asyncio.to_thread(entered.wait, 5.0)
            second = asyncio.create_task(asyncio.to_thread(dependencies.parse, "Second worker sentence."))
            assert await asyncio.to_thread(joined.wait, 5.0)
        finally:
            proceed.set()
            results = await asyncio.gather(first, *([second] if second is not None else []))
        assert results == [("First worker sentence.",), ("Second worker sentence.",)]
        assert loaded == [True]
        assert dependencies.held()
        assert dependencies.parse("Still no inference on the loop.") == ()
        assert set(parsed) == {"First worker sentence.", "Second worker sentence."}
    finally:
        dependencies._parsed.cache_clear()


def test_a_guides_steps_are_read_in_order_and_a_list_is_read_by_its_items(the_parse):
    said = ("To start a game, open a new tab with the + button, choose the Play Chess card, and pick an opponent. "
            "Once you have picked one, you will see its settings on the right.")
    assert steps_in(said) == ["open a new tab with the + button", "choose the Play Chess card", "pick an opponent"]
    assert steps_in("1. Open the Settings app.\n2. Tap Wi-Fi.\n3. Turn on Wi-Fi and choose your network.") == [
        "Open the Settings app", "Tap Wi-Fi", "Turn on Wi-Fi", "choose your network"]


def test_a_step_named_with_capitals_is_still_a_step(the_parse):
    assert steps_in("Select Junk Email in the folder pane. Right-click the message and choose Mark as not junk.") == [
        "Select Junk Email in the folder pane", "Right-click the message", "choose Mark as not junk"]
    assert steps_in("Set Depth to 24.") == ["Set Depth to 24"]


def test_what_a_text_says_happens_or_is_tells_her_to_do_nothing(the_parse):
    assert steps_in("The engine searches to a fixed depth. Stockfish must be installed first.") == []
    assert steps_in("You will see the settings on the right side of the screen.") == []
    assert steps_in("Don't press Resign.") == []
    assert steps_in("If you want to keep it, press Save.") == ["press Save"]
    # What it is for, and who was to do it, are no part of the step.
    assert steps_in("You can click the board to move a piece.") == ["click the board"]


def test_an_act_asked_of_you_is_a_step_and_a_question_put_to_you_is_not(the_parse):
    """LIVE 7 December 2026 "Would you play a new game ...?" gave no act, and she asked "How do I would you play ...?".
    A modal set before "you" asks the act of them, whatever the modal; set after, "would" and "will" say what comes."""
    assert steps_in("Would you sort the tide table by height?") == ["sort the tide table by height"]
    assert steps_in("Will you open the settings and turn on dark mode?") == ["open the settings", "turn on dark mode"]
    assert steps_in("You would see the table change.") == []
    # Another verb that is the act offers a choice ("like to"), and asked what or why of them, it is a question.
    assert steps_in("Would you like to start this meeting?") == []
    assert steps_in("What can you share?") == []
    assert steps_in("Why should you check for apps that drain the battery?") == []
    # An asking word after the act is part of what is done.
    assert steps_in("You can also edit how changes are grouped.") == ["edit how changes are grouped"]


def test_steps_a_person_runs_together_are_read_apart(the_parse):
    # A news-trained parse read the first as the notes doing the writing, and the second's first step as a name.
    assert steps_in("please open Notes, then write down three things I need from the shop") == [
        "open Notes", "write down three things I need from the shop"]
    assert steps_in("open the settings, go to Sound and turn the volume down") == [
        "open the settings", "go to Sound", "turn the volume down"]
    assert steps_in("can you start a game against the computer and tell me how it went") == [
        "start a game against the computer", "tell me how it went"]
    assert steps_in("Make sure it's switched on and press Start.") == ["Make sure it's switched on", "press Start"]


def test_a_step_names_a_control_by_its_words_as_written():
    controls = [["Aura vs. Stockfish"], ["Stockfish", "WHITE"], ["Resign"], ["Analyze game"], ["+"]]
    assert how.named_in("open a new tab with the + button", controls) == 4
    assert how.named_in("press Resign to end the game", controls) == 2
    assert how.named_in("start a new game", controls) is None
    # The longest run it names decides; two named as fully as each other are not told apart.
    assert how.named_in("choose the Play Chess card", [["Play"], ["Play Chess", "Play"]]) == 1
    assert how.named_in("press Play", [["Play"], ["Play", "Analyze"]]) is None
    # An ellipsis says the control asks for more before it acts; the step that names it leaves it out.
    assert how.named_in("select Open Folder", [["New File..."], ["Open Folder..."], ["Save As…"]]) == 1
    assert how.named_in("choose Save As", [["New File..."], ["Open Folder..."], ["Save As…"]]) == 2


def test_a_path_through_menus_is_one_press_of_each_item_on_it(the_parse):
    """Read whole, the first press opened the menu, the screen changed, and the step was taken as done."""
    assert steps_in("Go to Settings > Privacy > Location Services.") == [
        "Go to Settings", "Go to Privacy", "Go to Location Services"]
    assert steps_in("Choose System Settings › General › About.") == [
        "Choose System Settings", "Choose General", "Choose About"]
    from core.language.steps_a_text_gives import _one_press_each

    assert _one_press_each("set the count > 5") == ["set the count > 5"]


def test_a_path_through_menus_inside_a_sentence_is_parsed_as_one_thing(the_parse):
    """Parsed as written, each ">" ended a sentence, and the items were read as steps of their own ("Display Show
    grid") or as none."""
    assert steps_in("Open Tools > Options > Display and select Show grid.") == [
        "Open Tools", "Open Options", "Open Display", "select Show grid"]
    assert steps_in("Open Sound & alerts > Ringtones") == ["Open Sound & alerts", "Open Ringtones"]
    # What is set in brackets is said beside the step, and is no part of the last press.
    assert steps_in("Choose View > Zoom In (from the menu bar at the top).") == ["Choose View", "Choose Zoom In"]
    # A path with no verb of its own is still a way through the menus: alone, or set off before a step by a comma.
    assert steps_in("View > Show Ruler") == ["View", "Show Ruler"]
    assert steps_in("Tools > Options > Display, then tick Show grid.") == ["Tools", "Options", "Display", "tick Show grid"]
    # Each later item stands where the first stood, however the step begins.
    assert steps_in("Close the panel. Choose View > Zoom In.") == ["Close the panel", "Choose View", "Choose Zoom In"]
    assert steps_in("In the sidebar, click Tools > Ruler.") == [
        "In the sidebar, click Tools", "In the sidebar, click Ruler"]


def _holding(steps, *, done=(), cannot=()):
    return {"finding_out_how": {"read": {"play a game": {"steps": list(steps), "done": list(done),
                                                         "cannot": list(cannot), "where": "", "question": "",
                                                         "depth": 0}},
                                "asked": [], "asking": {}}}


def test_the_step_she_is_at_is_the_first_not_done_that_names_what_she_can_see():
    steps = ["open a new tab with the + button", "choose the Play Chess card", "pick an opponent",
             "press Start Game"]
    keep = _holding(steps)
    # At a finished game only the first step's control is in view.
    assert how.the_step_now(keep, "play a game", [["Resign"], ["+"]]) == (0, steps[0], 1)
    # Already at the start page, the first steps are behind her.
    assert how.the_step_now(keep, "play a game", [["Play Chess"], ["Puzzles"]]) == (1, steps[1], 0)
    # Where no step names anything in view, the first not done is what she is trying to do now.
    keep = _holding(steps, done=[0, 1])
    assert how.the_step_now(keep, "play a game", [["Human"], ["Engine"]]) == (2, steps[2], None)
    assert how.the_step_now(_holding(steps, done=[3]), "play a game", [["Human"]]) is None
    assert how.the_step_now({}, "play a game", [["Human"]]) is None


def test_the_question_is_put_from_what_she_is_doing_where_she_is():
    assert how.the_question("Play a game of chess against Stockfish.", "en-croissant") == (
        "How do I play a game of chess against Stockfish in en croissant?")
    assert how.the_question("Play a game in En Croissant", "en-croissant") == "How do I play a game in En Croissant?"


@pytest.fixture
def her_running_mind(monkeypatch):
    """Her sources are asked only inside her running mind, where her workspace is."""
    from core.container import ServiceContainer

    held = ServiceContainer.get

    def get(name, default=None):
        return object() if name == "global_workspace" else held(name, default=default)

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(get))


def test_how_it_is_done_is_asked_of_her_sources_once_and_read_apart_from_what_acts(monkeypatch, her_running_mind):
    from core.cognition.asking_her_sources import WEB, Told
    from core.security.content_provenance import (
        ProvenanceClass,
        current_provenance,
        record_ingest,
        turn_scope,
    )

    asked = []

    async def her_sources(question, *, sources=(), **_kwargs):
        asked.append(question)
        record_ingest(ProvenanceClass.WEB, "a guide")
        return [Told(question, WEB, "Guide <https://example.org/guide>",
                     "To play a game, open a new tab with the + button. Then choose the Play Chess card.", 1.0)]

    monkeypatch.setattr("core.cognition.asking_her_sources.asked", her_sources)
    keep: dict = {}

    async def finding_out():
        with turn_scope() as acting:
            learned = await how.find_out_how(keep, "play a game", "en-croissant")
            again = await how.find_out_how(keep, "play a game", "en-croissant")
            return learned and again, acting.untrusted, current_provenance().untrusted

    learned, untrusted, still = asyncio.run(finding_out())
    assert learned and not untrusted and not still
    assert how.found_out_how(keep, "play a game")["steps"] == [
        "open a new tab with the + button", "choose the Play Chess card"]
    assert asked == ["How do I play a game in en croissant?"]


def test_asked_from_the_start_of_a_task_it_is_waited_on_where_she_is_stuck(monkeypatch, her_running_mind):
    from core.cognition.asking_her_sources import WEB, Told

    asked = []

    async def her_sources(question, *, sources=(), **_kwargs):
        asked.append(question)
        await asyncio.sleep(0.05)
        return [Told(question, WEB, "Guide", "Open a new tab with the + button.", 1.0)]

    monkeypatch.setattr("core.cognition.asking_her_sources.asked", her_sources)
    keep: dict = {}

    async def a_task():
        assert how.ask_beside(keep, "Play a game of chess against Stockfish", "en-croissant")
        assert not how.found_out_how(keep, "Play a game of chess against Stockfish")
        return await how.find_out_how(keep, "Play a game of chess against Stockfish", "en-croissant")

    assert asyncio.run(a_task())
    assert asked == ["How do I play a game of chess against Stockfish in en croissant?"]


def test_what_she_was_asked_is_asked_about_in_its_own_words_not_as_it_was_put_to_her(monkeypatch, her_running_mind,
                                                                                    the_parse):
    """LIVE 7 December 2026 she asked her sources "How do I can you play a game of chess ...?"."""
    from core.cognition.asking_her_sources import WEB, Told

    asked = []

    async def her_sources(question, *, sources=(), **_kwargs):
        asked.append(question)
        return [Told(question, WEB, "Guide", "Open a new tab with the + button.", 1.0)]

    monkeypatch.setattr("core.cognition.asking_her_sources.asked", her_sources)
    keep: dict = {}

    async def a_task():
        assert how.ask_beside(keep, "Could you sort the tide table by height?", "tide-charts")
        await asyncio.gather(*keep["finding_out_how"]["asking"].values())
        return how.what_she_is_doing(keep, [])

    assert asyncio.run(a_task()) == "sort the tide table by height"
    assert asked == ["How do I sort the tide table by height in tide charts?"]
    assert how.found_out_how(keep, "sort the tide table by height")



def test_asked_while_she_waits_for_a_screen_and_given_up_if_she_never_gets_one(monkeypatch, her_running_mind):
    """LIVE 7 December 2026 the Mac was locked when she was asked to play, and her question waited for the screen with
    her, though asking needs no screen."""
    import core.skills.screen_pursuit as pursuit
    import core.skills.screen_pursuit_a_setting as setting

    asked, given_up = [], []

    async def her_sources(question, **_kwargs):
        asked.append(question)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            given_up.append(question)
            raise
        return []

    async def a_locked_screen(**_kwargs):
        waited_until = asyncio.get_running_loop().time() + 20
        while not asked and asyncio.get_running_loop().time() < waited_until:
            await asyncio.sleep(0.01)
        return {"ok": False, "outcome": "stopped", "moves": [], "asked_while_waiting": list(asked)}

    async def from_where_it_is(_app):
        return None

    monkeypatch.setattr("core.cognition.asking_her_sources.asked", her_sources)
    monkeypatch.setattr(pursuit, "_set_out", a_locked_screen)
    monkeypatch.setattr(setting, "her_practice_begins_from_the_opening", from_where_it_is)

    async def asked_to_play():
        receipt = await pursuit.pursue_on_screen(goal="Plan a route to the harbour", success_when="",
                                                 target_app="tidewater-charts", narrate=False)
        await asyncio.sleep(0.05)
        return receipt, list(given_up)

    receipt, given_up_before_the_end = asyncio.run(asked_to_play())
    assert receipt["asked_while_waiting"] == ["How do I plan a route to the harbour in tidewater charts?"]
    assert given_up_before_the_end == receipt["asked_while_waiting"]


def test_a_numbered_list_is_read_from_its_first_item_where_a_later_one_answers(monkeypatch):
    """The step nearest the question is often a later one; steps are followed from where they begin."""
    from core.cognition.asking_her_sources import the_part_that_answers

    page = ("Planning a route\nRoutes are kept for a year.\n1. Open the chart view.\n2. Click Route.\n"
            "3. Pick the two ports of the route.\nThe route is drawn in blue.")

    def meaning(texts):
        return [[1.0, 0.0] if "ports" in text.lower() else [0.0, 1.0] for text in texts]

    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", meaning)
    assert the_part_that_answers("Which ports does a route go between?", page).splitlines() == [
        "Open the chart view.", "Click Route.", "Pick the two ports of the route.", "The route is drawn in blue."]
    miscounted = page.replace("2. Click Route.", "4. Click Route.")
    assert the_part_that_answers("Which ports does a route go between?", miscounted).splitlines()[0] == (
        "Pick the two ports of the route.")

def test_a_page_is_kept_by_the_part_of_it_that_answers(monkeypatch):
    from core.cognition.asking_her_sources import the_part_that_answers

    page = ("Zoom\nLearn more\nGrow more efficiently across teams.\n"
            "To schedule a meeting, click the Schedule icon. Then fill in the form.")

    def meaning(texts):
        return [[1.0, 0.0] if "schedule" in text.lower() else [0.0, 1.0] for text in texts]

    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", meaning)
    assert the_part_that_answers("How do I schedule a meeting in Zoom?", page) == (
        "To schedule a meeting, click the Schedule icon.\nThen fill in the form.")
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", lambda texts: [])
    assert the_part_that_answers("How do I schedule a meeting in Zoom?", page) == ""


def test_what_worked_is_kept_and_asked_first_the_next_time(monkeypatch):
    keep = _holding(["open a new tab with the + button", "choose the Play Chess card"], done=[0])
    keep["finding_out_how"]["app"] = "en-croissant"
    how.kept_as_worked(keep)

    async def no_sources(question, passed_over=(), **_how):
        raise AssertionError("her sources are not asked for what she found out before")

    monkeypatch.setattr(how, "_what_her_sources_say", no_sources)
    again: dict = {}
    assert asyncio.run(how.find_out_how(again, "play a game", "en-croissant"))
    assert how.found_out_how(again, "play a game")["steps"][0] == "open a new tab with the + button"


GETTING_STARTED = "Getting Started | En Croissant <https://encroissant.org/docs/getting-started>"


def _pages(monkeypatch, pages):
    async def asked(question, sources=(), **_how):
        return [SimpleNamespace(source="the web", where=where, words=words) for where, words in pages]

    monkeypatch.setattr("core.cognition.asking_her_sources.asked", asked)
    monkeypatch.setattr(how, "_in_her_running_mind", lambda: True)
    monkeypatch.setattr("core.language.steps_a_text_gives.steps_in",
                        lambda words, toward="": [step.strip() for step in words.split(".") if step.strip()])


def test_steps_that_did_not_get_her_there_are_passed_over_the_next_time(monkeypatch):
    """LIVE 7 December 2026, asked how to play the other player in En Croissant, she followed a getting-started page's
    steps for installing it, pressed "Open" on the analysis board for its "Open the .dmg", and nobody answered her move.
    The next time she asks, that page is passed over, and the next that gives steps is read."""
    _pages(monkeypatch, [(GETTING_STARTED, "Download the .dmg file. Open the .dmg."),
                         ("Playing | En Croissant <https://example.org/play>", "Open a new tab with the + button.")])
    keep = _holding(["Download the .dmg file", "Open the .dmg"], done=[1])
    keep["finding_out_how"]["app"] = "en-croissant"
    keep["finding_out_how"]["read"]["play a game"].update(where=f"the web: {GETTING_STARTED}",
                                                          **{"from": f"the web: {GETTING_STARTED}"})
    how.kept_as_not_working(keep)
    again: dict = {}
    assert asyncio.run(how.find_out_how(again, "play a game", "en-croissant"))
    assert how.found_out_how(again, "play a game")["steps"] == ["Open a new tab with the + button"]


def test_kept_steps_that_did_not_work_are_asked_first_no_longer(monkeypatch):
    _pages(monkeypatch, [(GETTING_STARTED, "Download the .dmg file. Open the .dmg."),
                         ("Playing | En Croissant <https://example.org/play>", "Open a new tab with the + button.")])
    keep = _holding(["Download the .dmg file", "Open the .dmg"], done=[1])
    keep["finding_out_how"]["app"] = "en-croissant"
    keep["finding_out_how"]["read"]["play a game"]["where"] = f"the web: {GETTING_STARTED}"
    how.kept_as_worked(keep)
    # The next pursuit asks what she kept first, follows it, and what she was doing does not come of it.
    later: dict = {}
    assert asyncio.run(how.find_out_how(later, "play a game", "en-croissant"))
    held = how.found_out_how(later, "play a game")
    assert (held["where"], held["from"]) == (how.BEFORE, f"the web: {GETTING_STARTED}")
    held["done"] = [1]
    how.kept_as_not_working(later)
    again: dict = {}
    assert asyncio.run(how.find_out_how(again, "play a game", "en-croissant"))
    assert how.found_out_how(again, "play a game")["steps"] == ["Open a new tab with the + button"]


def test_kept_steps_none_of_which_she_could_do_are_asked_first_no_longer(monkeypatch):
    """LIVE 7 December 2026, steps for installing En Croissant were kept as how a game is begun in it. None named
    anything she could see in it, so none was done, and every practice after asked them first."""
    _pages(monkeypatch, [(GETTING_STARTED, "Download the .dmg file. Open the .dmg."),
                         ("Playing | En Croissant <https://example.org/play>", "Open a new tab with the + button.")])
    keep = _holding(["Download the .dmg file", "Open the .dmg"], done=[1])
    keep["finding_out_how"]["app"] = "en-croissant"
    keep["finding_out_how"]["read"]["play a game"]["where"] = f"the web: {GETTING_STARTED}"
    how.kept_as_worked(keep)
    later: dict = {}
    assert asyncio.run(how.find_out_how(later, "play a game", "en-croissant"))
    assert how.found_out_how(later, "play a game")["where"] == how.BEFORE
    how.kept_as_not_working(later)
    again: dict = {}
    assert asyncio.run(how.find_out_how(again, "play a game", "en-croissant"))
    assert how.found_out_how(again, "play a game")["steps"] == ["Open a new tab with the + button"]


def test_the_place_a_question_is_asked_of_is_taken_out_of_it_whole(the_parse):
    from core.cognition.asking_her_sources import without_where_it_is_asked

    assert without_where_it_is_asked("How do I plan a route in Tidewater Charts?", "tidewater-charts") == (
        "How do I plan a route?")
    assert without_where_it_is_asked("How do I plan a route in Tidewater Charts?", "") == (
        "How do I plan a route in Tidewater Charts?")
    assert without_where_it_is_asked("How do I plan a route?", "tidewater charts") == "How do I plan a route?"


def test_a_page_is_read_for_what_is_done_not_for_the_name_every_page_found_shares(the_parse, monkeypatch):
    """Every sentence of a program's own guide names the program; asked how something is done in it, its "What is it?"
    was nearer the question than the sentence that says how, for the name alone."""
    from core.cognition.asking_her_sources import the_part_that_answers

    page = ("What is Tidewater Charts?\nThis guide gets you going with Tidewater Charts.\n"
            "Download the installer.\nExplore: open the chart view, log a voyage or plan a route with waypoints.")
    looked_for = []

    def meaning(texts):
        looked_for.append(texts[0])
        return [[1.0, 0.0] if "route" in text.lower() else [0.0, 1.0] for text in texts]

    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", meaning)
    part = the_part_that_answers("How do I plan a route in Tidewater Charts?", page, "tidewater-charts")
    assert looked_for == ["How do I plan a route?"]
    assert part.startswith("Explore: open the chart view")


def test_of_steps_offered_as_a_choice_she_takes_the_one_toward_what_she_is_doing(the_parse, monkeypatch):
    text = "Explore: open the chart view, log a voyage or plan a route with waypoints.\nThen save the route."
    assert steps_in(text)[-4:] == ["open the chart view", "log a voyage", "plan a route with waypoints",
                                   "save the route"]

    def meaning(texts):
        return [[1.0, 0.0] if "route" in text.lower() else [0.0, 1.0] for text in texts]

    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", meaning)
    taken = steps_in(text, "Plan a route to the harbour")
    assert "open the chart view" not in taken and "log a voyage" not in taken
    assert taken[-2:] == ["plan a route with waypoints", "save the route"]
    # Where what the words mean cannot be had, each is given in turn, as read toward nothing.
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", lambda texts: [])
    assert steps_in(text, "Plan a route to the harbour") == steps_in(text)


def test_steps_she_was_told_and_steps_that_worked_in_the_pursuit_stay(monkeypatch):
    from core.runtime.what_she_learned import recall

    told = _holding(["open a new tab", "choose Play Chess"], done=[0])
    told["finding_out_how"]["app"] = "en-croissant"
    told["finding_out_how"]["read"]["play a game"]["where"] = how.TOLD
    how.kept_as_not_working(told)
    assert "en-croissant" not in (recall(how.FOUND_OUT) or {})
    worked = _holding(["open a new tab", "choose Play Chess"], done=[0])
    worked["finding_out_how"]["app"] = "en-croissant"
    worked["finding_out_how"]["read"]["play a game"]["where"] = "the web: https://example.org/play"
    how.kept_as_worked(worked)
    how.kept_as_not_working(worked)
    assert recall(how.FOUND_OUT)["en-croissant"]["play a game"]["steps"] == ["open a new tab", "choose Play Chess"]


def test_a_step_she_cannot_do_is_asked_about_and_its_own_steps_stand_where_it_stood(monkeypatch):
    answers = {"open a new tab": ["press the + button", "wait for the start page"]}

    async def web(question, passed_over=(), **_how):
        for step, steps in answers.items():
            if step in question:
                return steps, "https://example.org"
        return [], ""

    monkeypatch.setattr(how, "_what_her_sources_say", web)
    keep = _holding(["open a new tab", "choose the Play Chess card"], cannot=[1])
    keep["finding_out_how"]["read"]["play a game"]["cannot"] = []
    assert asyncio.run(how.find_out_how_a_step_is_done(keep, "play a game", "en-croissant", 0))
    held = how.found_out_how(keep, "play a game")
    assert held["steps"] == ["press the + button", "wait for the start page", "choose the Play Chess card"]
    # A step nothing answers is passed over.
    assert not asyncio.run(how.find_out_how_a_step_is_done(keep, "play a game", "en-croissant", 2))
    assert held["cannot"] == [2]


def test_a_step_looked_up_in_place_of_one_she_was_told_leaves_what_she_was_told_to_be_done(at_a_finished_game,
                                                                                         monkeypatch):
    """LIVE 13 December 2026, asked to start a new game and play it to the end, she looked up how a game is started and
    a chess site's "Use online analysis" became what she was doing: "Start game", in view, was read for that and
    passed over."""
    current, _pressed, _asked = at_a_finished_game
    read_for: list[str] = []
    monkeypatch.setattr(way_on, "what_each_says_it_does",
                        lambda act, controls: read_for.append(act) or [0.0] * len(controls))

    async def web(question, passed_over=(), **_how):
        return ["Use online analysis", "Compare both approaches"], "https://example.org"

    monkeypatch.setattr(how, "_what_her_sources_say", web)
    goal = "Start a new game, and play it to the end"
    keep = _holding(["Start a new game", "play it to the end"])
    read = keep["finding_out_how"]["read"]
    read[goal] = read.pop("play a game")
    read[goal]["where"] = how.TOLD
    keep["finding_out_how"]["doing"] = goal
    assert asyncio.run(how.find_out_how_a_step_is_done(keep, goal, "en-croissant", 0))
    held = how.found_out_how(keep, goal)
    assert held["steps"] == ["Use online analysis", "Compare both approaches", "play it to the end"]
    assert [how.what_it_is_part_of(keep, goal, at) for at in range(3)] == [
        "Start a new game", "Start a new game", "play it to the end"]
    asyncio.run(way_on._a_way_on_pressed("en-croissant", goal, keep, current["screen"], None, False))
    assert read_for[0] == "Start a new game"


def test_steps_that_hold_the_step_again_do_not_stand_in_its_place_and_nothing_is_opened_twice(monkeypatch):
    """LIVE 7 December 2026 asked how a step was done, she was given the page she had read it on: its steps stood where
    it stood, she was at it again, and her steps grew at every look, so the run never ended."""
    answers = {"export the chart": ["export the chart", "pick a format", "save it"],
               "pick a format": ["open the format list", "choose PNG"],
               "open the format list": ["press Formats"]}

    async def web(question, passed_over=(), **_how):
        for step, steps in answers.items():
            if step in question:
                return steps, "https://example.org"
        return [], ""

    monkeypatch.setattr(how, "_what_her_sources_say", web)
    keep = _holding(["export the chart", "pick a format", "save it"])
    held = how.found_out_how(keep, "play a game")
    for _ in range(3):
        assert not asyncio.run(how.find_out_how_a_step_is_done(keep, "play a game", "tide-charts", 0))
    assert held["steps"] == ["export the chart", "pick a format", "save it"] and held["cannot"] == [0]
    # A step opened once into its own steps is not opened again when she comes back to where it stood.
    assert asyncio.run(how.find_out_how_a_step_is_done(keep, "play a game", "tide-charts", 1))
    opened = list(held["steps"])
    assert opened == ["export the chart", "open the format list", "choose PNG", "save it"]
    held["steps"][1] = "pick a format"
    assert not asyncio.run(how.find_out_how_a_step_is_done(keep, "play a game", "tide-charts", 1))
    assert held["steps"] == ["export the chart", "pick a format", "choose PNG", "save it"]


def test_a_button_with_no_name_is_called_by_what_is_drawn_on_it():
    reading = {
        "layout": [{"text": "Aura vs. Stockfish X", "center_x": 0.15, "center_y": 0.077},
                   {"text": "+", "center_x": 0.26, "center_y": 0.077}],
        "offered": [{"kind": "press", "name": "Aura vs. Stockfish", "box": (0.05, 0.05, 0.24, 0.10), "at": [0, 1],
                     "role": "AXButton", "shown": True},
                    {"kind": "press", "name": "", "box": (0.24, 0.05, 0.28, 0.10), "at": [0, 2], "role": "AXButton",
                     "shown": True}],
    }
    found = way_on._from_the_tree(reading)
    drawn = [one for one in found if one["text"] == "+"]
    assert drawn and drawn[0]["native_button"] and drawn[0]["at"] == [0, 2]
    # Known again when pressed by what its tree calls it, which is nothing.
    assert drawn[0]["name"] == ""
    assert "+" in [" ".join(r["text"] for r in c) for c in way_on._controls(way_on._regions(reading))]


FINISHED = [("Aura vs. Stockfish", 0.15, 0.08), ("Stockfish WHITE", 0.16, 0.15), ("Resign", 0.55, 0.65),
            ("Analyze game", 0.75, 0.65), ("+", 0.26, 0.08)]
START = [("New Tab", 0.15, 0.08), ("Play Chess", 0.31, 0.26), ("Puzzles", 0.31, 0.80), ("+", 0.26, 0.08)]
SETUP = [("New Game", 0.15, 0.08), ("Human", 0.6, 0.3), ("Engine", 0.8, 0.3), ("Start Game", 0.7, 0.9)]


def _screen(labels):
    return {"ok": True, "window_number": 7, "bounds": [0, 0, 1000, 700],
            "layout": [{"text": text, "x": x, "y": y, "native_button": True} for text, x, y in labels]}


@pytest.fixture
def at_a_finished_game(monkeypatch):
    current = {"screen": _screen(FINISHED)}
    pressed: list[str] = []
    asked: list[str] = []

    async def touch(region, *_args, **_kwargs):
        pressed.append(region["text"])
        if region["text"] == "+":
            current["screen"] = _screen(START)
        elif region["text"] == "Play Chess":
            current["screen"] = _screen(SETUP)
        return True

    async def read(*_args, **_kwargs):
        return current["screen"]

    async def web(question, passed_over=(), **_how):
        asked.append(question)
        return ["open a new tab with the + button", "choose the Play Chess card"], "https://example.org/guide"

    async def mind(target_app, act, texts, meant, meaning=None, **_kw):
        return SimpleNamespace(chosen=meant, answers=[])

    monkeypatch.setattr(way_on, "_a_reading", read)
    monkeypatch.setattr(way_on, "_touch_control", touch)
    monkeypatch.setattr(way_on, "_which_leads_on", mind)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(way_on, "what_each_says_it_does", lambda act, controls: [0.0] * len(controls))
    monkeypatch.setattr(way_on, "_stands_out", lambda scores: None)
    monkeypatch.setattr("core.language.what_she_is_asked_to_do.the_parts_that_ask_her", lambda said: [said])
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences",
                        lambda texts: [[1.0, float(i)] for i, _ in enumerate(texts)])
    monkeypatch.setattr(how, "_what_her_sources_say", web)
    monkeypatch.setattr("core.skills.screen_pursuit._tell", lambda *a, **k: None)
    return current, pressed, asked


def test_stuck_at_a_finished_game_she_finds_out_how_and_presses_what_the_steps_name(at_a_finished_game):
    current, pressed, asked = at_a_finished_game
    keep: dict = {}
    goal = "Play a game of chess against Stockfish"
    assert asyncio.run(way_on._a_way_on_pressed("en-croissant", goal, keep, current["screen"], None, False))
    assert pressed == ["+"]
    assert asked == ["How do I play a game of chess against Stockfish in en croissant?"]
    assert asyncio.run(way_on._a_way_on_pressed("en-croissant", goal, keep, current["screen"], None, False))
    assert pressed == ["+", "Play Chess"]
    assert how.found_out_how(keep, goal)["done"] == [0, 1]
    assert len(asked) == 1


def test_told_how_in_what_she_was_asked_she_follows_those_steps(at_a_finished_game, the_parse, monkeypatch,
                                                                  her_running_mind):
    current, pressed, asked = at_a_finished_game

    async def nothing_found(question, passed_over=(), **_how):
        asked.append(question)
        return [], ""

    monkeypatch.setattr(how, "_what_her_sources_say", nothing_found)
    keep: dict = {}
    goal = "Open a new tab with the + button, then choose Play Chess and pick an opponent"

    async def told():
        assert how.ask_beside(keep, goal, "en-croissant")
        await how.find_out_how(keep, how.what_she_is_doing(keep, [goal]), "en-croissant")
        first = await way_on._a_way_on_pressed("en-croissant", goal, keep, current["screen"], None, False)
        return first and await way_on._a_way_on_pressed("en-croissant", goal, keep, current["screen"], None, False)

    assert asyncio.run(told())
    assert how.what_she_is_doing(keep, [goal]) == goal
    held = how.found_out_how(keep, goal)
    assert held["where"] == how.TOLD and held["done"] == [0, 1]
    assert pressed == ["+", "Play Chess"]
    # Her sources were asked how the first step is done, beside her trying it.
    assert asked == ["How do I open a new tab with the + button in en croissant?"]


def test_where_the_words_and_the_step_differ_her_whole_mind_hears_both(at_a_finished_game, monkeypatch):
    current, pressed, _asked = at_a_finished_game
    heard = []

    async def mind(target_app, act, texts, meant, meaning=None, **kw):
        heard.append((meant, kw.get("step_names")))
        return SimpleNamespace(chosen=kw.get("step_names") or meant, answers=[])

    monkeypatch.setattr(way_on, "_which_leads_on", mind)
    # The words stand out for "Analyze game"; the step she read names "+".
    monkeypatch.setattr(way_on, "what_each_says_it_does",
                        lambda act, controls: [0.9 if "Analyze" in c[0]["text"] else 0.1 for c in controls])
    monkeypatch.setattr(way_on, "_stands_out", lambda scores: max(range(len(scores)), key=scores.__getitem__))
    goal = "Play a game of chess against Stockfish"
    keep = _holding(["open a new tab with the + button", "choose the Play Chess card"])
    keep["finding_out_how"]["read"][goal] = keep["finding_out_how"]["read"].pop("play a game")
    assert asyncio.run(way_on._a_way_on_pressed("en-croissant", goal, keep, current["screen"], None, False))
    assert heard == [("Analyze game", "+")]
    assert pressed == ["+"]


@pytest.mark.parametrize("where", ["https://example.org/guide", how.TOLD])
def test_the_controls_are_read_for_what_she_was_asked_unless_she_was_told_the_step(at_a_finished_game, monkeypatch,
                                                                                  where):
    """LIVE 7 December 2026, asked to play Stockfish, she read a guide's steps and pressed "Database" for its "Add
    Reference Database", then ">" for its "play a game against the computer": the controls were read for the step's own
    words, which always rate what the step names highest, with a "Player vs. Stockfish" tab on the screen."""
    current, _pressed, _asked = at_a_finished_game
    read_for: list[str] = []

    def says(act, controls):
        read_for.append(act)
        return [0.0] * len(controls)

    monkeypatch.setattr(way_on, "what_each_says_it_does", says)
    goal = "Play a game of chess against Stockfish"
    steps = ["Add Reference Database", "play a game against the computer"]
    keep = _holding(steps)
    keep["finding_out_how"]["read"][goal] = keep["finding_out_how"]["read"].pop("play a game")
    keep["finding_out_how"]["read"][goal]["where"] = where
    asyncio.run(way_on._a_way_on_pressed("en-croissant", goal, keep, current["screen"], None, False))
    # The first reading is of the screen she is at; where nothing stood out she looked up how again and read it anew.
    assert read_for[0] == (steps[0] if where == how.TOLD else goal)


def test_what_the_steps_she_read_came_to_decides_how_much_they_count():
    from core.cognition.a_decision_asked_of_her_mind import Answer, Asked, _kept_by, _weighed

    asked = Asked(kind=way_on.WAY_ON, options=("Analyze game", "+", "Resign"))
    words = Answer("her sense of what the words mean", {"Analyze game": 1.0, "+": 0.2, "Resign": -0.5})
    steps = Answer(how.STEPS_READ, {"+": 1.0})
    record_of_words, record_of_steps = _kept_by(way_on.WAY_ON, words), _kept_by(way_on.WAY_ON, steps)

    def kept(steps_right, steps_said):
        return {way_on.WAY_ON: {"faculties": {record_of_words: (30, 40), record_of_steps: (steps_right, steps_said)}}}

    # With no record of what the steps came to they are heard at the most they could be worth.
    assert _weighed(asked, [words, steps], kept(0, 0))[0] == "+"
    # Steps that have seldom led on count for little against words that often have.
    assert _weighed(asked, [words, steps], kept(2, 20))[0] == "Analyze game"
    # And steps that have led on count for more.
    assert _weighed(asked, [words, steps], kept(19, 20))[0] == "+"


def _stuck(steps, *, done=(), cannot=(), where="web: https://docs.example.org/charts/export", asking=None):
    return {"finding_out_how": {"doing": "export a chart", "app": "tide-charts",
                                "read": {"export a chart": {"steps": list(steps), "done": list(done),
                                                            "cannot": list(cannot), "where": where, "question": "",
                                                            "depth": 0}},
                                "asked": ["How do I export a chart in tide charts?"], "asking": dict(asking or {})}}


def test_what_she_needs_to_be_told_is_the_first_step_she_has_not_done_and_where_she_read_it():
    steps = ["open the File menu", "choose Export", "pick a size"]
    for cannot in ([], [1], [1, 2]):
        need = how.what_she_needs_to_be_told(_stuck(steps, done=[0], cannot=cannot))
        assert need.startswith("How do I choose Export in tide charts?")
        assert "step 2 of 3 of how to export a chart" in need and "docs.example.org" in need
        assert "https://" not in need
    # Every step done: she is not stuck at any of them.
    assert how.what_she_needs_to_be_told(_stuck(steps, done=[0, 1, 2])) == ""


def test_where_she_asked_nothing_she_needs_to_be_told_nothing():
    assert how.what_she_needs_to_be_told({}) == ""
    keep = _stuck(["choose Export"])
    keep["finding_out_how"]["asked"], keep["finding_out_how"]["read"] = [], {}
    assert how.what_she_needs_to_be_told(keep) == ""


def test_asked_and_given_no_steps_she_needs_to_be_told_how_what_she_is_doing_is_done():
    keep = _stuck([])
    keep["finding_out_how"]["read"] = {}
    assert how.what_she_needs_to_be_told(keep) == "How do I export a chart in tide charts?"


def test_steps_she_was_told_say_where_they_came_from_as_what_she_was_asked():
    need = how.what_she_needs_to_be_told(_stuck(["choose Export"], cannot=[0], where=how.TOLD))
    assert need.endswith(f"as {how.TOLD} gives it")


def test_where_every_step_she_read_got_her_nowhere_she_reads_another_place(monkeypatch):
    asked_of: list[tuple[str, list[str]]] = []

    async def web(question, passed_over=(), **_how):
        asked_of.append((question, list(passed_over)))
        if "web: https://one.example.org" not in passed_over:
            return ["open the File menu", "choose Export"], "web: https://one.example.org"
        return ["press the share button", "choose Save image"], "web: https://two.example.org"

    monkeypatch.setattr(how, "_what_her_sources_say", web)
    keep = _stuck(["open the File menu", "choose Export"], cannot=[0, 1], where="web: https://one.example.org")
    held = how.found_out_how(keep, "export a chart")
    held["from"] = held["where"]
    assert asyncio.run(how.read_another(keep, "export a chart", "tide-charts"))
    assert asked_of == [("How do I export a chart in tide charts?", ["web: https://one.example.org"])]
    assert how.found_out_how(keep, "export a chart")["steps"] == ["press the share button", "choose Save image"]
    assert len(keep["finding_out_how"]["asked"]) == 2


def test_she_reads_no_other_place_while_a_step_is_left_past_steps_she_was_told_or_past_her_questions(monkeypatch):
    async def web(question, passed_over=(), **_how):
        raise AssertionError("asked again when she should not have been")

    monkeypatch.setattr(how, "_what_her_sources_say", web)
    assert not asyncio.run(how.read_another(_stuck(["a", "b"], cannot=[0]), "export a chart", "tide-charts"))
    assert not asyncio.run(how.read_another(_stuck(["a", "b"], cannot=[0, 1], where=how.TOLD), "export a chart",
                                            "tide-charts"))
    spent = _stuck(["a", "b"], cannot=[0, 1])
    spent["finding_out_how"]["asked"] = ["q"] * how.QUESTIONS_AT_MOST
    assert not asyncio.run(how.read_another(spent, "export a chart", "tide-charts"))


def test_steps_kept_from_a_time_they_worked_are_not_taken_again_once_passed_over_in_the_pursuit(monkeypatch):
    async def web(question, passed_over=(), **_how):
        return ["press the share button"], "web: https://two.example.org"

    monkeypatch.setattr(how, "_what_her_sources_say", web)
    monkeypatch.setattr(how, "_kept_for", lambda app, doing: {"steps": ["open the File menu"], "where": "web: https://one"})
    keep = _stuck(["open the File menu"], cannot=[0], where=how.BEFORE)
    how.found_out_how(keep, "export a chart")["from"] = "web: https://one"
    assert asyncio.run(how.read_another(keep, "export a chart", "tide-charts"))
    assert how.found_out_how(keep, "export a chart")["steps"] == ["press the share button"]


def test_a_heading_over_steps_names_them_and_is_no_step_of_its_own(the_parse):
    """A heading marked as text marks one names what its section's steps do; read as a line like any other, a heading
    such as "Configure engines" was taken for a step of its own. Where nothing under it gives a step, it is read as any
    other line."""
    page = ("# Setting up the loom\n## Thread the warp\n1. Open the back beam.\n2. Pull each thread through a heddle.\n"
            "## Save your pattern\nThe pattern is kept between sessions.")
    assert steps_in(page) == ["Open the back beam", "Pull each thread through a heddle", "Save your pattern"]


def test_a_bracket_closed_within_a_step_is_part_of_it(the_parse):
    """A step that says what a control looks like in brackets keeps the bracket that closes it; a bracket left open by
    its own words reads as a slip of the page, and a step wholly in brackets is read without them."""
    assert steps_in("Tap the Send button (the paper plane).") == ["Tap the Send button (the paper plane)"]
    assert steps_in("(Close the lid.)") == ["Close the lid"]
