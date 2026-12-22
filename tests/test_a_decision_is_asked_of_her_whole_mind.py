"""A decision is asked of her whole mind: each faculty that can speak to it answers, what one rules out is out, and
each counts by what it has been worth on decisions of that kind (core/cognition/a_decision_asked_of_her_mind.py).

Bryan, 29 November 2026: "This is all one mind and can talk to and work together"; "Everything is at her disposal".
Her faculties met only in the workspace, and only one way: a decision made was noted there, and nothing answered it.
"""
from __future__ import annotations

import asyncio

import pytest

import core.cognition.a_decision_asked_of_her_mind as mind
from core.cognition.a_decision_asked_of_her_mind import (
    Answer,
    Asked,
    ask_her_mind,
    came_of_it,
    worth_of,
)

pytestmark = pytest.mark.unit

KIND = "a kind of decision for this test"


@pytest.fixture
def faculties(monkeypatch):
    """A registry of this test's own beside the seam's own faculties, so faculties registered elsewhere do not answer
    here."""
    own = ("her memory of her own decisions", "her sense of what can be done")
    monkeypatch.setattr(mind, "_ANSWERERS", {key: held for key, held in mind._ANSWERERS.items() if key[0] in own})
    asked_costly = []

    @mind.answers("one that likes b", kinds=(KIND,))
    def likes_b(asked):
        return Answer("one that likes b", {"b": 1.0})

    @mind.answers("one that rules out c", kinds=(KIND,))
    async def rules_out_c(asked):
        return Answer("one that rules out c", {"c": 1.0}, rules_out=frozenset({"c"}))

    @mind.answers("a costly one", kinds=(KIND,), costly=True)
    async def costly(asked):
        asked_costly.append(asked.id)
        return Answer("a costly one", {"a": 1.0})

    return asked_costly


def test_what_one_faculty_rules_out_is_out_and_the_rest_are_weighed(faculties) -> None:
    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b", "c"))))
    assert heard.chosen == "b" and "c" not in heard.standing
    # The others spoke for an option: the costly faculty was not asked.
    assert faculties == []


def test_a_costly_faculty_is_asked_only_where_the_others_leave_it_open(faculties, monkeypatch) -> None:
    @mind.answers("one that likes a as much", kinds=(KIND,))
    def likes_a(asked):
        return Answer("one that likes a as much", {"a": 1.0})

    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"))))
    assert len(faculties) == 1 and heard.chosen == "a"


def test_an_open_choice_needs_positive_support_beyond_elimination(faculties) -> None:
    opened = Asked(kind=KIND, options=("unverified", "c"), asks_her_sources=False)
    heard = asyncio.run(ask_her_mind(opened))
    assert heard.chosen is None and heard.standing == {"unverified": 0.0}

    closed = Asked(kind=KIND, options=opened.options, one_right=True, asks_her_sources=False)
    assert asyncio.run(ask_her_mind(closed)).chosen == "unverified"


def test_contradictory_prior_successes_cannot_establish_the_unique_answer(faculties, monkeypatch):
    kept = {KIND: {"situations": {"counter": {"old A": [1, 1], "old B": [1, 1]}}}}
    monkeypatch.setattr(mind, "_kept", lambda: kept)
    asked = Asked(kind=KIND, options=("b",), key="counter", one_right=True)
    heard = asyncio.run(ask_her_mind(asked))
    assert heard.chosen == "b"


def test_each_faculty_counts_by_what_its_views_have_come_to(faculties) -> None:
    assert worth_of(KIND, "one that likes b") == pytest.approx(0.5)
    for _ in range(3):
        heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), key="a place")))
        came_of_it(heard, "b", False)
    # b came out badly three times: the faculty that held for it is worth less, and her memory of her own decisions
    # now holds against b here.
    assert worth_of(KIND, "one that likes b") == pytest.approx(1 / 5)
    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), key="a place")))
    memory = next(a for a in heard.answers if a.faculty == "her memory of her own decisions")
    assert memory.favours["b"] < 0


def test_a_prior_success_cannot_rule_out_a_current_option(faculties) -> None:
    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), key="a form", one_right=True)))
    came_of_it(heard, "a", True)
    later = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), key="a form", one_right=True)))
    memory = next(answer for answer in later.answers if answer.faculty == "her memory of her own decisions")
    assert memory.favours["a"] > 0 and not memory.rules_out
    assert later.chosen == "b" and set(later.standing) == {"a", "b"}


def test_an_exhausted_retry_cannot_prove_the_sole_eligible_answer(faculties, monkeypatch) -> None:
    kept = {KIND: {"situations": {"a form": {"b": [0, 2]}}}}
    monkeypatch.setattr(mind, "_kept", lambda: kept)
    asked = Asked(kind=KIND, options=("unknown", "b", "c"), key="a form", one_right=True,
                  given_up_after=2, asks_her_sources=False)
    heard = asyncio.run(ask_her_mind(asked))
    assert heard.retry_exhausted == frozenset({"b"})
    assert heard.standing == {"unknown": 0.0}
    assert heard.chosen is None


def test_a_faculty_that_fails_does_not_stop_the_others(faculties) -> None:
    @mind.answers("one that breaks", kinds=(KIND,))
    def breaks(asked):
        raise RuntimeError("it broke")

    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"))))
    assert heard.chosen == "b"


def test_model_ancestry_survives_a_memory_transform_and_concurrent_faculties(faculties, monkeypatch, tmp_path):
    from core.runtime import what_she_learned as learned
    from core.runtime.evidence_ancestry import MODEL_ROOT, observe_evidence
    from core.runtime.who_asks_her_model import an_ask_of_her_model

    monkeypatch.setattr(learned, "_KEPT_IN", tmp_path)

    @an_ask_of_her_model
    async def generate():
        return {"text": "a", "ok": True}

    async def store_claim():
        with observe_evidence():
            result = await asyncio.create_task(generate())
            assert learned.remember("raw-claim", {"claim": result["text"]})

    asyncio.run(store_claim())
    with observe_evidence():
        claim = learned.recall("raw-claim")["claim"]
        assert learned.remember("derived-claim", {"hypothesis": claim.upper().lower()})

    # A new decision observes the transitive source on both a cold and cached read.
    @mind.answers("historical claim reader", kinds=(KIND,))
    def remembers(asked):
        option = learned.recall("derived-claim")["hypothesis"]
        return Answer("historical claim reader", {option: 1.0}, frozenset({"b"}))

    for _ in range(2):
        heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), asks_her_sources=False)))
        by_faculty = {answer.faculty: answer for answer in heard.answers}
        recalled = by_faculty["historical claim reader"]
        assert {MODEL_ROOT, "retained:raw-claim", "retained:derived-claim"} <= recalled.rests_on
        assert not recalled.decides and by_faculty["one that likes b"].decides
        assert heard.chosen == "b"


def test_kept_and_restored_state_cannot_drop_observed_roots(faculties, monkeypatch, tmp_path):
    from core.runtime import what_she_learned as learned
    from core.runtime.evidence_ancestry import MODEL_ROOT, UNKNOWN_ROOT, note_model_evidence, observe_evidence

    monkeypatch.setattr(learned, "_KEPT_IN", tmp_path)
    with observe_evidence():
        note_model_evidence()
        assert learned.remember("knowledge", {"claim": "a"})
        assert learned.remember_beside("knowledge", "capture", b"a")
    assert learned.keep_as_it_held("knowledge")

    @mind.answers("restored record reader", kinds=(KIND,))
    def remembers(asked):
        saved = learned.as_it_held("knowledge")
        assert saved == {"claim": "a"}
        option = learned.as_it_held_beside("knowledge", "capture").decode()
        return Answer("restored record reader", {option: 1.0}, frozenset({"b"}))

    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), asks_her_sources=False)))
    retained = next(answer for answer in heard.answers if answer.faculty == "restored record reader")
    assert {MODEL_ROOT, "retained:knowledge", "retained:knowledge.capture"} <= retained.rests_on
    assert not retained.decides and heard.chosen == "b"

    blob = tmp_path / "knowledge.capture"
    blob.write_bytes(blob.read_bytes()[:-1] + b"b")
    with observe_evidence() as trace:
        assert learned.recall_beside("knowledge", "capture") == b"b"
    assert UNKNOWN_ROOT in trace.snapshot()
    assert learned.put_back_as_it_held("knowledge")
    with observe_evidence() as trace:
        assert learned.recall_beside("knowledge", "capture") == b"a"
    assert MODEL_ROOT in trace.snapshot()


def test_separate_faculties_agreeing_via_one_shared_record_count_once(faculties, monkeypatch, tmp_path):
    from core.runtime import what_she_learned as learned
    from core.runtime.evidence_ancestry import note_evidence, observe_evidence

    monkeypatch.setattr(learned, "_KEPT_IN", tmp_path)
    with observe_evidence():
        note_evidence(frozenset({"observation:control-read-01"}))
        assert learned.remember("independent-observation", {"option": "a"})
    monkeypatch.setattr(mind, "_ANSWERERS", {
        key: value for key, value in mind._ANSWERERS.items() if key[0] != "a costly one"
    })

    def read(asked):
        return Answer("observer", {learned.recall("independent-observation")["option"]: 1.0})

    for name in ("first reader", "second reader"):
        mind.answers(name, kinds=(KIND,))(read)

    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), asks_her_sources=False)))
    assert heard.standing["a"] == pytest.approx(heard.standing["b"])
    assert not heard.chosen


def test_unattested_legacy_data_cannot_gain_authority_through_caching_or_rewriting(
    faculties, monkeypatch, tmp_path,
):
    from core.runtime import what_she_learned as learned
    from core.runtime.evidence_ancestry import UNKNOWN_ROOT

    monkeypatch.setattr(learned, "_KEPT_IN", tmp_path)
    assert learned.remember("unattested", {"option": "a"})
    assert learned.remember_beside("unattested", "capture", b"b")
    assert learned.recall("unattested") == {"option": "a"}
    learned.change("unattested", lambda state: {**state, "derived": state["option"].upper()})

    @mind.answers("unattested observation", kinds=(KIND,))
    def read(asked):
        data = learned.recall("unattested")
        binary = learned.recall_beside("unattested", "capture")
        return Answer("unattested observation", {data["derived"].lower(): 1.0},
                      rules_out=frozenset({binary.decode()}))

    for _ in range(2):
        heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), asks_her_sources=False)))
        answer = next(answer for answer in heard.answers if answer.faculty == "unattested observation")
        assert {UNKNOWN_ROOT, "retained:unattested", "retained:unattested.capture"} <= answer.rests_on
        assert not answer.decides and heard.chosen == "b"
    mind.came_of_it(heard, "a", True)
    counts = mind._kept()[KIND]["faculties"]
    assert counts["unattested observation, with unverified ancestry"] == [1, 1]
    assert mind.worth_of(KIND, "unattested observation") == 0.5


def test_a_malformed_faculty_response_does_not_exclude_a_valid_option(faculties) -> None:
    @mind.answers("a malformed faculty", kinds=(KIND,))
    def malformed(asked):
        return Answer("a malformed faculty", rules_out="b")

    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"))))
    assert heard.chosen == "b" and "b" in heard.standing


def test_which_control_sets_a_setting_is_asked_of_her_whole_mind_and_her_memory_of_it_holds(monkeypatch) -> None:
    """LIVE 29 November 2026 a finished game's window showed "Unknown ELO", and she set her own rating in the last
    game's record for the other player's strength; on 27 November and that morning she had set it by "Depth"."""
    import core.skills.screen_pursuit_a_setting as setting
    from core.runtime.what_she_learned import remember

    key = "A Board App|the other player's strength"
    remember(mind.KEPT, {setting.WHICH_CONTROL: {"situations": {key: {"Depth": [2, 2], "Unknown ELO": [0, 3]}}}})
    assert asyncio.run(setting._the_label_for("A Board App", "the other player's strength",
                                              ["Unknown ELO", "Moves"]))[0] is None
    # The form for a new game: the control that set it before.
    assert asyncio.run(setting._the_label_for("A Board App", "the other player's strength",
                                              ["Depth", "Unknown ELO", "Number of threads"]))[0] == 0


def test_a_setting_needs_its_observed_label_or_outcomes_for_this_application(monkeypatch):
    import core.skills.screen_pursuit_a_setting as setting
    from core.runtime.what_she_learned import remember

    remember(mind.KEPT, {setting.WHICH_CONTROL: {"situations": {"Recorder|input volume": {"Level": [8, 8]}}}})

    def forbidden(*_args):
        pytest.fail("Embedding similarity cannot pick a setting to change.")

    monkeypatch.setattr(mind, "_key_vectors", forbidden)
    assert asyncio.run(setting._the_label_for("Mixer", "input volume", ["Level", "Output volume"]))[0] is None
    assert asyncio.run(setting._the_label_for("Mixer", "input volume", ["Level", "Input Volume"]))[0] == 1
    assert asyncio.run(setting._the_label_for("Mixer", "input volume", ["INPUT VOLUME", "Input Volume"]))[0] is None


@pytest.mark.parametrize("number,app,window,expected", [
    ("8.00", "An App", 12, [1, 1]),
    ("24", "An App", 12, [0, 1]),
    ("8", "An App", 13, None),
    ("8", "Another App", 12, None),
    ("", "An App", 12, None),
])
def test_a_setting_is_graded_against_the_value_on_its_submitted_form(number, app, window, expected):
    import core.skills.screen_pursuit_a_setting as setting
    from core.runtime.what_she_learned import recall

    asked = Asked(kind=setting.WHICH_CONTROL, options=("Depth", "Level"), key="An App|strength", one_right=True)
    heard = mind.Heard(asked=asked, answers=[], chosen="Depth", why="")
    keep = {"settings_waiting": [{
        "heard": heard, "label": "Depth", "value": "8", "app": "An App", "window": 12, "choice": False,
    }]}
    form = {"window_number": window, "layout": [
        {"text": "Depth", "center_x": 0.6, "center_y": 0.4},
        {"text": number, "center_x": 0.8, "center_y": 0.4},
    ]}
    setting.note_a_way_on_pressed(keep, form, app)
    setting.what_was_asked_began(keep)
    situations = (recall(mind.KEPT) or {}).get(setting.WHICH_CONTROL, {}).get("situations", {})
    assert situations.get("An App|strength", {}).get("Depth") == expected
    assert "settings_waiting" not in keep


def test_a_costly_faculty_is_not_asked_where_every_option_is_ruled_out(faculties) -> None:
    """LIVE 29 November 2026 her model was asked, and waited on, after her memory had ruled out every control on a
    finished game's window: nothing it could say would bring one back."""
    @mind.answers("one that rules out everything", kinds=(KIND,))
    def rules_out_all(asked):
        return Answer("one that rules out everything", rules_out=frozenset(asked.options))

    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"))))
    assert heard.chosen is None and faculties == []


def test_a_facultys_own_budget_cannot_extend_a_decisions_deadline(faculties) -> None:
    @mind.answers("a slow one", kinds=(KIND,), within_s=2.0)
    async def slow(asked):
        await asyncio.sleep(0.3)
        return Answer("a slow one", {"a": 1.0})

    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("a", "b"), within_s=0.1)))
    assert "a slow one" not in {a.faculty for a in heard.answers}


def test_a_way_on_that_led_nowhere_is_given_up_across_pursuits(monkeypatch) -> None:
    """LIVE 23, 25, 26 and 29 November 2026 at a finished game "BLACK Stockfish" was pressed for a new game, and each
    pursuit learned only for itself that it led nowhere."""
    import core.skills.screen_pursuit_a_way_on as way_on

    act, texts = "play a game against the other player", ["BLACK Stockfish", "+ New Game", "Moves"]
    first = asyncio.run(way_on._which_leads_on("An App", act, texts, "BLACK Stockfish"))
    assert first.chosen == "BLACK Stockfish"
    # Pressed in two pursuits, and each ended without what was asked.
    for _ in range(way_on.PRESSES_OF_A_WAY_ON):
        # Each pursuit puts it to her again, and what came of one decision is counted once.
        heard = asyncio.run(way_on._which_leads_on("An App", act, texts, "BLACK Stockfish"))
        assert heard.asked.id != first.asked.id
        keep = {"ways_on_heard": [(heard, "BLACK Stockfish")]}
        way_on.ways_on_came_to(keep, led_on=False)
        assert "ways_on_heard" not in keep
    later = asyncio.run(way_on._which_leads_on("An App", act, texts, "BLACK Stockfish"))
    assert later.chosen is None
    assert "BLACK Stockfish" in later.retry_exhausted
    assert "BLACK Stockfish" not in {o for a in later.answers for o in a.rules_out}
    # Somewhere else, or for something else, it is not given up: it may be pressed there. What it came to here is
    # heard there as nearly as the one situation is like the other
    # (tests/test_a_request_in_other_words_keeps_what_it_led_to.py).
    elsewhere = asyncio.run(way_on._which_leads_on("Another App", act, texts, "BLACK Stockfish"))
    assert "BLACK Stockfish" not in elsewhere.retry_exhausted and "BLACK Stockfish" in elsewhere.standing
    memory = next(a for a in elsewhere.answers if a.faculty == "her memory of situations like this one")
    assert memory.favours["BLACK Stockfish"] < 0


def test_the_ways_on_to_what_began_all_led_on() -> None:
    import core.skills.screen_pursuit_a_way_on as way_on
    from core.runtime.what_she_learned import recall

    heard = asyncio.run(way_on._which_leads_on("An App", "open the game", ["Play", "Start"], "Play"))
    keep = {"ways_on_heard": [(heard, "Play"), (heard, "Start")]}
    way_on.ways_on_came_to(keep, led_on=True)
    here = recall(mind.KEPT)[way_on.WAY_ON]["situations"]["An App|open the game"]
    assert here == {"Play": [1, 1], "Start": [1, 1]}


def test_one_faculty_answers_several_kinds_of_decision_each_its_own_way(faculties) -> None:
    @mind.answers("test observer", kinds=("height",))
    def reads_height(_asked):
        return Answer("test observer", {"tall": 1.0})

    @mind.answers("test observer", kinds=("width",))
    def reads_width(_asked):
        return Answer("test observer", {"wide": 1.0})

    for kind, expected in [("height", "tall"), ("width", "wide")]:
        heard = asyncio.run(ask_her_mind(Asked(kind=kind, options=("tall", "wide"))))
        assert heard.chosen == expected


def test_malformed_measurements_do_not_count_as_support(faculties):
    import math

    kind = "malformed measurement fixture"

    @mind.answers("invalid measurements", kinds=(kind,))
    def invalid(_asked):
        return Answer("invalid measurements", {"a": math.nan, "b": math.inf, "c": True})

    heard = asyncio.run(ask_her_mind(Asked(kind=kind, options=("a", "b", "c"), asks_her_sources=False)))
    assert heard.chosen is None and heard.standing == {"a": 0.0, "b": 0.0, "c": 0.0}


def test_a_sync_faculty_cannot_stall_other_faculties(faculties):
    import threading

    released = threading.Event()
    kind = "independent decision deadline fixture"

    @mind.answers("busy synchronous faculty", kinds=(kind,))
    def busy(_asked):
        released.wait(2.0)
        return Answer("busy synchronous faculty", {"b": 1.0})

    @mind.answers("responsive faculty", kinds=(kind,))
    async def responsive(_asked):
        return Answer("responsive faculty", {"a": 1.0})

    async def run():
        try:
            return await asyncio.wait_for(
                ask_her_mind(Asked(kind=kind, options=("a", "b"), within_s=0.05, asks_her_sources=False)),
                timeout=0.5,
            )
        finally:
            released.set()

    assert asyncio.run(run()).chosen == "a"
