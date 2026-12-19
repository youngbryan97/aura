from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from core.skills import self_repair


@pytest.fixture
def repair_skill(tmp_path, monkeypatch):
    folder = tmp_path / "core" / "skills"
    folder.mkdir(parents=True)
    component = folder / "test_component.py"
    component.write_text("def example():\n    return 42\n")
    monkeypatch.setattr(self_repair, "config", SimpleNamespace(paths=SimpleNamespace(base_dir=tmp_path, data_dir=tmp_path / "data")))
    return self_repair.SelfRepairSkill(), component


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", [False, True])
async def test_saving_a_patch_creates_a_draft_with_no_repair_success(repair_skill, monkeypatch, saved):
    skill, component = repair_skill
    brain = SimpleNamespace(think=AsyncMock(return_value=SimpleNamespace(content="Draft mentions `pip install sampletool` as a possible dependency.")))
    learning = SimpleNamespace(record_fix=Mock())
    world = SimpleNamespace(record_event=Mock())
    services = {"cognitive_engine": brain, "learning_system": learning}
    monkeypatch.setattr(self_repair.ServiceContainer, "get", lambda key, default=None: services.get(key, default))
    monkeypatch.setattr("core.world_state.get_world_state", lambda: world)
    execute = AsyncMock(return_value={"ok": True, "effect_verified": saved, "post_action_receipt_id": "saved-draft"})
    monkeypatch.setattr(self_repair.ActionExecutor, "execute", execute)

    result = await skill.execute({"component": "test_component"})

    assert result["ok"] is saved and result["repair_verified"] is False
    assert result["file"] == str(component)
    assert result["status"] == ("proposal_saved" if saved else "proposal_write_unconfirmed")
    assert ("patch_path" in result) is saved
    assert world.record_event.call_count == int(saved)
    learning.record_fix.assert_not_called()
    execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("merged,live", [(False, False), (True, False), (True, True)])
async def test_apply_uses_the_fault_owner_and_reports_source_and_runtime_separately(repair_skill, monkeypatch, merged, live):
    skill, component = repair_skill
    outcome = {"status": "merged", "commit": "source-revision"} if merged else {"status": "offered", "commit": "candidate"}
    if live:
        outcome["loaded"] = {"commit": "source-revision", "functions": ["example"]}
    mend = AsyncMock(return_value=outcome)
    monkeypatch.setattr(self_repair, "get_runtime_service", lambda name, default=None: mend)
    execute = AsyncMock()
    monkeypatch.setattr(self_repair.ActionExecutor, "execute", execute)

    result = await skill.execute({"component": "core.skills.test_component", "auto_apply": True})

    assert result["ok"] is merged and result["repair_verified"] is merged
    assert result["runtime_loaded"] is live
    mend.assert_awaited_once_with(str(component), seconds=50.0)
    execute.assert_not_awaited()
