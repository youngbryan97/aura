"""On-page questionnaire choices and their reasons come from measured evidence."""
from __future__ import annotations


import pytest

from core.self.where_i_stand import Choice, Lean
from core.skills.sovereign_browser import SovereignBrowserSkill as S

pytestmark = pytest.mark.unit


def _row(group: str = "Q1", count: int = 5, left: str = "makes lists",
         right: str = "relies on memory"):
    asks = f"{left} " + " ".join(f"[{n}]" for n in range(1, count + 1)) + f" {right}"
    return [
        {"group": group, "role": "radio", "name": group, "value": str(n),
         "selector": f"#{group}V{n}", "asks": asks}
        for n in range(1, count + 1)
    ]


def _lean(toward: float) -> Lean:
    return Lean(
        toward=toward, first=0.5, second=0.5,
        because=("truth is the value I hold above every other",), measured=True,
        # The unsaturated distance, which is what a screen is placed against.
        gap=toward * 0.05,
    )


def test_the_two_sides_are_read_from_the_page(monkeypatch):
    seen: dict[str, Any] = {}

    def _stands(first: str, second: str, record=None) -> Lean:
        seen["sides"] = (first, second)
        return _lean(-0.9)

    monkeypatch.setattr("core.self.where_i_stand.where_she_stands", _stands)
    reading = S()._measure_where_she_stands(_row())
    assert reading is not None
    assert seen["sides"] == ("makes lists", "relies on memory")


@pytest.mark.parametrize(
    ("toward", "expected"),
    [(-1.0, 0), (-0.5, 1), (0.0, 2), (0.5, 3), (1.0, 4)],
)
def test_the_lean_decides_the_position(monkeypatch, toward, expected):
    monkeypatch.setattr(
        "core.self.where_i_stand.where_she_stands",
        lambda first, second, record=None: _lean(toward),
    )
    index, _lean_out, _first, _second = S()._measure_where_she_stands(_row())
    assert index == expected


def test_an_unmeasured_record_measures_nothing(monkeypatch):
    monkeypatch.setattr(
        "core.self.where_i_stand.where_she_stands",
        lambda first, second, record=None: Lean(
            toward=0.0, first=0.0, second=0.0, because=(), measured=False
        ),
    )
    assert S()._measure_where_she_stands(_row()) is None


def test_options_with_their_own_words_take_the_other_measured_path(monkeypatch):
    """A statement with labelled answers is the same act, measured the same way."""
    called: list[str] = []
    monkeypatch.setattr(
        "core.self.where_i_stand.where_she_stands",
        lambda first, second, record=None: called.append("wrong") or _lean(-0.9),
    )
    descriptions: list[str] = []

    def choose(named, record=None):
        descriptions.extend(named)
        return Choice(index=2, support=(0.1, 0.2, 0.7),
                      because=("measured choice",), measured=True)

    monkeypatch.setattr("core.self.where_i_stand.which_is_most_her", choose)
    labelled = [
        {"group": "q", "role": "radio", "name": name, "selector": f"#q{n}",
         "asks": f"how much? agree [1] neutral [2] disagree [3]"}
        for n, name in enumerate(("agree", "neutral", "disagree"), start=1)
    ]
    reading = S()._measure_where_she_stands(labelled)
    assert reading is not None, "a labelled question must be measured too"
    assert descriptions == ["how much? agree", "how much? neutral", "how much? disagree"]
    assert reading[0] == 2 and reading[1].because == ("measured choice",)
    assert not called, "it is not a run between two ends"


def test_labelled_answers_without_record_support_remain_unmeasured(monkeypatch):
    monkeypatch.setattr("core.self.where_i_stand.which_is_most_her",
                        lambda named, record=None: Choice(index=0, measured=False))
    labelled = [{"name": name, "asks": "how much? agree [1] neutral [2] disagree [3]"}
                for name in ("agree", "neutral", "disagree")]
    assert S()._measure_where_she_stands(labelled) is None


@pytest.mark.asyncio
async def test_each_measurement_is_said_beside_its_own_action(monkeypatch):
    from core.skills import sovereign_browser

    events = []
    skill = S()

    async def must_not_generate(*_args, **_kwargs):
        pytest.fail("a language lane was asked to supply measured answers")

    async def interact(_browser, _url, actions, **_kwargs):
        events.append(("click", actions[0].selector))
        return {"ok": True, "action_report": [{"ok": True}]}

    async def hold(_line):
        events.append(("hold", None))

    def measured(first, second, record=None):
        return _lean(-0.9 if first == "makes lists" else 0.8)

    monkeypatch.setattr("core.self.where_i_stand.where_she_stands", measured)
    monkeypatch.setattr(skill, "_asked_of_her", must_not_generate)
    monkeypatch.setattr(skill, "_handle_interact", interact)
    monkeypatch.setattr(skill, "_hold_for_reading", hold)
    monkeypatch.setattr(skill, "_say_out_loud", lambda line, *_args: events.append(("say", line)))
    elements = _row("Q1") + _row("Q2", left="sceptical", right="wants to believe")
    decision = await skill._answer_each_question("take it", {"elements": elements}, [], None)
    moves = sovereign_browser._moves_from_the_decision(decision, [])
    report = await skill._make_each_move(None, moves)

    assert report["ok"]
    assert [kind for kind, _ in events] == ["say", "click", "hold"] * 2
    assert events[1][1] == "#Q1V1"
    assert events[4][1] == "#Q2V5"
    assert events[0][1] == decision["answered"][0]
    assert events[3][1] == decision["answered"][1]
    assert all(row["why"] for row in decision["resolved_actions"])


@pytest.mark.asyncio
async def test_one_unmeasured_question_remains_open(monkeypatch):
    skill = S()
    monkeypatch.setattr(
        "core.self.where_i_stand.where_she_stands",
        lambda *_args, **_kwargs: Lean(toward=0.0, first=0.0, second=0.0, measured=False),
    )
    decision = await skill._answer_each_question("take it", {"elements": _row()}, [], None)
    assert decision == {"error": "browser_question_placement_unmeasured"}


def test_the_measure_is_not_tuned_to_any_instrument():
    import inspect

    from core.self import where_i_stand

    source = inspect.getsource(where_i_stand)
    for tuned in ("jungian", "extravert", "oejts", "likert", "myers"):
        assert tuned not in source.lower()
