"""A request to mend somebody's program reaches the repair, and names the file it means."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

from core.skills.default_trigger_patterns import default_trigger_patterns
from core.skills.repairing_a_program import the_file_named_in

#: A person's own folder, wherever this runs: what they name is in it.
HOME = str(Path.home())

pytestmark = pytest.mark.unit


def _routes(message: str) -> list[str]:
    return [skill for skill, patterns in default_trigger_patterns().items() if any(re.search(p, message, re.IGNORECASE) for p in patterns)]


@pytest.mark.parametrize(
    "message",
    [
        f"The Pong game at {HOME}/Desktop/pong/pong.html is broken. Fix it, then play it against the computer until you win.",
        "Can you fix this game? It is at ~/Desktop/pong/pong.html",
        "repair the broken page ~/work/index.html",
    ],
)
def test_a_broken_program_reaches_the_repair(message):
    assert "repair_a_program" in _routes(message)


def test_her_own_bug_does_not():
    assert "repair_a_program" not in _routes("fix the bug in your memory")


@pytest.mark.parametrize(
    ("message", "path"),
    [
        (f"The Pong game at {HOME}/Desktop/pong/pong.html is broken.", f"{HOME}/Desktop/pong/pong.html"),
        ("fix ~/games/pong.html, please", "~/games/pong.html"),
        ("open file:///tmp/x/game.html and fix it", "/tmp/x/game.html"),
        ("fix my game", ""),
    ],
)
def test_the_file_a_request_names(message, path):
    assert the_file_named_in(message) == path


def test_an_order_to_fix_a_named_file_may_write_files(tmp_path):
    """Asking for a file to be changed is asking for that effect, as asking for one to exist is."""
    from core.phases.response_contract import requested_effect_ceiling

    game = tmp_path / "pong.html"
    game.write_text("<canvas></canvas>")
    assert requested_effect_ceiling(f"The Pong game at {game} is broken. Fix it, then play it.")[0] == "read_write_artifacts"
    assert requested_effect_ceiling(f"What is in {game}?")[0] != "read_write_artifacts"
    assert requested_effect_ceiling(f"I don't want you to change {game}; describe it.")[0] != "read_write_artifacts"


def test_a_turn_that_asks_for_a_repair_can_be_offered_it():
    """Rated by scope alone, a file-writing skill needs a confirmation the turn cannot ask for."""
    from core.brain.inference_gate import _needs_a_confirmation_nobody_can_give

    assert not _needs_a_confirmation_nobody_can_give("repair_a_program", "read_write_artifacts")


@pytest.mark.asyncio
@pytest.mark.parametrize(("changed", "won"), [(False, True), (True, False), (True, True)])
async def test_completion_includes_the_requested_win_even_when_no_edit_is_needed(tmp_path, monkeypatch, changed, won):
    from core.self_modification import repairing_by_behaviour as repairer
    from core.skills import repairing_a_program as skill

    path = tmp_path / "index.html"
    path.write_text("<canvas></canvas>")
    repair = repairer.Repair(path=str(path), checked=["controls", "errors"],
                            kept=[{"change": "a measured correction"}] if changed else [])

    async def repair_it(*args, **kwargs):
        return repair

    calls = []

    async def play_it(address, request):
        calls.append(address)
        return {"completed": True, "won": won, "runs": ["won" if won else "lost"]}

    monkeypatch.setattr(repairer, "repair_by_behaviour", repair_it)
    monkeypatch.setattr(skill, "_play_it", play_it)
    result = await skill.RepairAProgramSkill().execute({"path": str(path)},
              {"message": "Fix this game, then play until you win."})
    assert calls == [path.as_uri()]
    assert result["ok"] is won
    assert result["checked"] == ["controls", "errors"]


@pytest.mark.asyncio
async def test_no_measured_behaviour_is_not_a_successful_repair(tmp_path, monkeypatch):
    from core.self_modification import repairing_by_behaviour as repairer
    from core.skills.repairing_a_program import RepairAProgramSkill

    path = tmp_path / "index.html"
    path.write_text("<canvas></canvas>")

    async def repair_it(*args, **kwargs):
        return repairer.Repair(path=str(path), kept=[{"change": "a structural correction"}])

    monkeypatch.setattr(repairer, "repair_by_behaviour", repair_it)
    result = await RepairAProgramSkill().execute({"path": str(path)}, {"message": "Fix this file."})
    assert not result["ok"] and not result["checked"]


@pytest.mark.parametrize("runs", [["won", "lost", "won"], ["lost", "lost", "lost"]])
def test_an_earlier_win_cannot_hide_other_attempt_outcomes(runs):
    from core.skills.repairing_a_program import _how_the_play_went

    report = _how_the_play_went({"runs": runs, "requested_attempts": 3, "won": "won" in runs})
    assert "3 attempts" in report
    assert ", ".join(runs) in report


@pytest.mark.asyncio
async def test_an_input_held_across_a_schema_reload_is_revalidated_as_data(tmp_path, monkeypatch):
    from pydantic import BaseModel
    from core.self_modification import repairing_by_behaviour as repairer
    from core.skills.repairing_a_program import RepairAProgramSkill

    class PreviousInput(BaseModel):
        path: str
        checks: list | None = None

    path = tmp_path / "index.html"
    path.write_text("<canvas></canvas>")
    async def repair_it(*args, **kwargs):
        return repairer.Repair(path=str(path), checked=["controls"])
    monkeypatch.setattr(repairer, "repair_by_behaviour", repair_it)
    result = await RepairAProgramSkill().execute(PreviousInput(path=str(path)), {"message": "Fix this file."})
    assert result["ok"] and result["path"] == str(path)
