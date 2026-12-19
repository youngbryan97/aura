"""An ability can be planned only where it says what it takes, and is used by what it was given."""
from __future__ import annotations

import pytest

from core.skills.environment_info import EnvironmentSkill
from core.skills.inter_agent_comm import InterAgentCommSkill
from core.skills.plan_mode import PlanModeSkill

#: Those that say nothing yet of what they take, so no plan can use them. This only shrinks.
SAY_NOTHING = {"coding_skill", "curiosity", "embodiment", "native_chat", "train_self"}


@pytest.fixture(scope="module")
def abilities():
    from core.capability_engine import CapabilityEngine
    from core.cognition.invoking_herself import discoverable_skills
    from core.container import ServiceContainer

    held = ServiceContainer.get("capability_engine", default=None)
    ServiceContainer.register_instance("capability_engine", CapabilityEngine())
    try:
        yield discoverable_skills()
    finally:
        ServiceContainer.register_instance("capability_engine", held)


def test_every_other_ability_can_be_given_what_it_takes(abilities):
    from core.cognition.invoking_herself import form_of

    assert len(abilities) > 50
    assert {name for name, one in abilities.items() if form_of(one) is None} <= SAY_NOTHING


def test_one_that_takes_nothing_is_ready_as_it_is(abilities):
    from core.cognition.invoking_herself import _validated_skill_arguments

    for name in ("clock", "voice_mute", "voice_unmute", "voice_stop_tts", "dream_sleep", "force_dream_cycle", "uplink_local"):
        assert _validated_skill_arguments(abilities[name], given={}, inquiry="") == ({}, ""), name


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [{"detail": "full"}, {"params": {"detail": "full"}}])
async def test_the_detail_asked_for_is_the_detail_given(held, monkeypatch):
    monkeypatch.setattr(EnvironmentSkill, "_full_detail", staticmethod(lambda: {"memory": "all of it"}))
    skill = EnvironmentSkill()
    assert (await skill.execute(held, {}))["result"]["memory"] == "all of it"
    assert "memory" not in (await skill.execute({}, {}))["result"]


@pytest.mark.asyncio
async def test_planning_can_be_left_as_well_as_entered():
    skill = PlanModeSkill()
    await skill.execute(skill.given({"action": "enter"}), {})
    assert PlanModeSkill.is_active
    await skill.execute(skill.given({"action": "exit"}), {})
    assert not PlanModeSkill.is_active


def test_what_was_given_is_read_however_it_is_held():
    skill = InterAgentCommSkill()
    flat = skill.given({"agent_name": "Iris", "message": "are you there"})
    assert skill.given({"params": {"recipient": "Iris", "message": "are you there"}}) == flat == skill.given(flat)
    assert (flat.agent_name, flat.message) == ("Iris", "are you there")
