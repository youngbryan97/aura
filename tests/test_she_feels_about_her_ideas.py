"""F26: what she imagines is present to her feelings, as anything she attends to is, so she comes to feel about her ideas;
what she felt about an idea goes when the idea fades; and her page shows it where it may be read."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.affect import feelings_about as about
from core.agency import what_she_imagines as imagining
from interface import what_the_panels_show as show


@pytest.fixture(autouse=True)
def _fresh_ledger():
    about.reset_for_test()
    yield
    about.reset_for_test()


def _a_turn_of_her_own() -> SimpleNamespace:
    return SimpleNamespace(cognition=SimpleNamespace(current_partner="", discourse_topic="", attention_focus="",
                                                     active_goals=[]))


def test_what_is_brought_to_mind_is_present_on_her_next_turn_and_not_after():
    ledger = about.get_feelings_about()
    about.bring_to_mind(["idea:abc", "idea:abc"])
    assert about.objects_of(_a_turn_of_her_own(), ledger, person_turn=False) == ["self", "idea:abc"]
    assert about.objects_of(_a_turn_of_her_own(), ledger, person_turn=False) == ["self"]


def test_what_she_felt_about_an_idea_goes_when_the_idea_fades():
    ledger = about.get_feelings_about()
    ledger.attach(["idea:a", "idea:b", "topic:tides"], {"joy": 0.5}, 0.4, 0.3)
    about.no_longer_held("idea", ["a"])
    about.bring_to_mind(["idea:b", "idea:a"])
    assert about.objects_of(_a_turn_of_her_own(), ledger, person_turn=False) == ["self", "idea:a"]
    assert ledger.profile("idea:b") is None
    assert ledger.profile("idea:a") is not None and ledger.profile("topic:tides") is not None


def test_how_she_feels_about_an_idea_is_shown_only_where_its_time_may_be_read():
    ledger = about.get_feelings_about()
    ledger.attach(["idea:a"], {"curiosity": 0.7, "fear": 0.1}, 0.5, 0.4, at=1_500.0)
    shown = ledger.felt_about(["idea:a", "idea:never"], ())
    assert set(shown) == {"idea:a"}
    assert shown["idea:a"]["seen"] == 1 and shown["idea:a"]["most"] == "curiosity" and shown["idea:a"]["pull"] > 0
    assert ledger.felt_about(["idea:a"], ((1_000.0, 2_000.0),)) == {}
    assert ledger.felt_about(["idea:a"], ((3_000.0, 4_000.0),))["idea:a"]["seen"] == 1


def test_imagining_brings_the_ideas_it_reached_to_mind(tmp_path, monkeypatch):
    from tests.test_she_imagines_from_what_she_holds import _alike_worlds

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(imagining, "_times", lambda: ())
    monkeypatch.setattr(imagining, "READERS", {"worlds": lambda times: list(_alike_worlds().elements.values())})
    # Each way is tried by a draw, so a time of imagining can reach nothing; each time is checked as it comes.
    for _ in range(40):
        came = imagining.imagined_once(("world", "spark"))
        reached = {item.split(":", 1)[1] for item in came.evidence}
        present = about.objects_of(_a_turn_of_her_own(), about.get_feelings_about(), person_turn=False)
        kept = set(imagining.load().ideas)
        assert {name for name in present if name.startswith("idea:")} == {f"idea:{i}" for i in reached & kept}
        if reached & kept:
            break
    assert reached & kept


def test_her_page_shows_how_she_feels_about_each_idea_and_only_to_the_owner():
    from interface.routes.system import _runtime_revision_response_projection

    record = {"times": 2, "ideas": {"a": {"spark": ["source", "core.a"], "ways": ["remembered"], "reached": [2],
                                          "holds": 0.6, "chance": 0.2}},
              "trials": [{"idea": "a", "spark": ["source", "core.a"], "foresaw": {"beyond chance": True},
                          "came": {"rank": 0.7, "borne out": True}}]}
    page = show.imagining(record, {}, {"a": {"seen": 3, "pull": 0.4, "most": "curiosity"}})
    assert page["taking_shape"][0]["felt"] == {"seen": 3, "pull": 0.4, "most": "curiosity"}
    assert page["tried"][0]["felt"]["most"] == "curiosity"
    assert show.imagining(record)["taking_shape"][0]["felt"] is None
    public = _runtime_revision_response_projection({"panels": {"imagining": page}}, include_diagnostics=False)
    assert all(item["felt"] is None for key in ("taking_shape", "tried") for item in public["panels"]["imagining"][key])
