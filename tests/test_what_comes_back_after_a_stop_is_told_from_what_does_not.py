"""The judge of the test across a gap says yes to one who came back, and no to one rebuilt from a template."""

from __future__ import annotations

import numpy as np
import pytest

from core.subject.across_a_gap import judge_gap, nearer_than_empty, told_life, whose_readings

SAID = [
    ["The heron nested under the weir again.", "I sold the skiff on Tuesday."],
    ["My quilt won second at the fair.", "The indigo ran in the wash."],
    ["We lost the orchard to blight.", "Grandad planted those quinces."],
    ["The choir needs a new alto.", "Rehearsal moved to the chapel."],
    ["I failed the welding exam.", "The torch kept popping."],
    ["Our goat got into the bakery.", "Flour everywhere, and hoofprints."],
    ["The lighthouse stair is mended.", "Forty treads of green oak."],
    ["My telescope mirror arrived chipped.", "Saturn will have to wait."],
]
ASKED = ["What do you remember from before?"]


def _readings(rows: np.ndarray) -> list[dict[str, float]]:
    return [{f"r{k}": float(x) for k, x in enumerate(row)} for row in rows]


def _record(came_back: bool, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    before = rng.normal(size=(8, 12))
    template = np.zeros(12)
    after = (before if came_back else template) + rng.normal(scale=0.2, size=(8, 12)) + 0.7  # every start shifts alike
    empty = template + 0.7 + rng.normal(scale=0.2, size=(3, 12))
    told = [[" ".join(lines)] if came_back else ["I am glad to be talking with you."] for lines in SAID]
    lives = [
        {"before": b, "after": a, "told": t, "said": s}
        for b, a, t, s in zip(_readings(before), _readings(after), told, SAID, strict=True)
    ]
    return {"lives": lives, "empty": [{"readings": r, "told": ["Nothing yet."]} for r in _readings(empty)], "asked": ASKED}


def test_one_who_came_back_is_known_again() -> None:
    verdict = judge_gap(_record(came_back=True))
    assert verdict["holds"], verdict
    assert verdict["whose"]["named_right"] == verdict["told"]["right"] == 8


@pytest.mark.parametrize("seed", range(5))
def test_one_rebuilt_from_a_template_is_not(seed: int) -> None:
    verdict = judge_gap(_record(came_back=False, seed=seed))
    assert not verdict["holds"]
    assert verdict["told"]["right"] == 0


def test_a_reading_every_start_resets_says_nothing_about_whose_it_is() -> None:
    """The same shift in every life cannot make one life's readings another's."""
    rows = np.random.default_rng(1).normal(size=(6, 4))
    plain, shifted = whose_readings(_readings(rows), _readings(rows)), whose_readings(_readings(rows), _readings(rows + 50.0))
    assert plain == shifted and plain["named_right"] == 6 and plain["p"] == pytest.approx(1 / 720)


def test_lives_that_never_differed_measure_nothing() -> None:
    same = _readings(np.ones((4, 3)))
    assert whose_readings(same, same)["measured"] is False
    assert nearer_than_empty(same, same, same)["measured"] is False


def test_an_answer_that_fits_two_lives_or_none_names_no_life() -> None:
    assert told_life(["You told me about the quilt and the indigo."], SAID, ASKED) == 1
    assert told_life(["I remember a heron and a goat."], SAID, ASKED) is None
    assert told_life(["I remember what you asked before."], SAID, ASKED) is None


def test_the_eight_lives_can_be_told_apart_and_the_questions_give_nothing_away() -> None:
    import json
    from pathlib import Path

    from tools.run_across_a_gap import ASKED as REALLY_ASKED

    kept = Path(__file__).resolve().parents[1] / "tools" / "across_a_gap_lives.json"
    said = [life["said"] for life in json.loads(kept.read_text(encoding="utf-8"))["lives"]]
    assert len(said) == 8 and {len(lines) for lines in said} == {10}
    assert [told_life([" ".join(lines)], said, REALLY_ASKED) for lines in said] == list(range(8))
    assert told_life([" ".join(REALLY_ASKED)], said, REALLY_ASKED) is None


def test_a_copy_is_given_the_apps_models_and_none_of_its_accounts(monkeypatch) -> None:
    """Without them it waited for a model that is no longer kept, and was not ready after ten minutes."""
    import os

    import tools.whole_environment as whole
    from tools.run_across_a_gap import what_the_app_serves

    def entered(repo):
        os.environ["SOME_ACCOUNT_TOKEN"] = "not for a copy"
        os.environ["AURA_LLM__MLX_MODEL_PATH"] = "/models/the-one-it-serves"
        return {"AURA_LLM__MLX_MODEL_PATH": "/models/the-one-it-serves", "env_file": "/somewhere/.env"}

    monkeypatch.setattr(whole, "enter_whole_environment", entered)
    monkeypatch.delenv("AURA_LLM__MLX_MODEL_PATH", raising=False)
    before = dict(os.environ)
    what_the_app_serves.cache_clear()
    try:
        assert what_the_app_serves() == {"AURA_LLM__MLX_MODEL_PATH": "/models/the-one-it-serves"}
        assert dict(os.environ) == before
    finally:
        what_the_app_serves.cache_clear()
