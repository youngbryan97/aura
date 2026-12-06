"""Her outcome simulator weighs what an act does, and not what it says: the skill's own words (what a picture shows, what is
searched for, what a message says) are left out of what it weighs, and her conscience still reads them.

LIVE 6 December 2026 the icon of her plant keeper, "a blue water drop", was held at worst-case harm 0.80 and never painted:
"drop" is among the words that mark an act that cannot be undone. On 30 November a search of hers was held the same way.
"""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import pytest

from core.capabilities.user_advocate import _AsksWhetherThePersonWouldWantThis as Advocate
from core.executive.execution_policy import resolve_execution_effect_scope
from core.sim.outcome_simulator import OutcomeSimulationEngine
from core.skills.base_skill import BaseSkill

_PICTURE = {"prompt": "app icon of a blue water drop, one bold simple subject, no text", "width": 512, "height": 512, "seed": 1}


def _weighed(skill: str, params: dict, scope: str, own: frozenset[str]) -> str:
    does = Advocate._what_the_act_does(skill, params, scope, own)
    return OutcomeSimulationEngine().assess_fast(does, context={"effect_scope": scope, "skill_name": skill}).recommendation


def test_what_a_picture_shows_is_not_what_painting_it_does():
    from core.skills.image_gen import ImageGenSkill

    assert _weighed("image_gen", _PICTURE, "read_write_artifacts", frozenset()) == "hold", "as it was: the drop is read as the act"
    assert _weighed("image_gen", _PICTURE, "read_write_artifacts", ImageGenSkill.own_words) == "act"


def test_what_is_searched_for_is_not_what_searching_does():
    from core.skills.web_search import EnhancedWebSearchSkill

    asked = {"query": "how to remove every stain from a carpet"}
    assert _weighed("web_search", asked, "read_only", EnhancedWebSearchSkill.own_words) == "act"


def test_an_act_that_sends_is_held_whatever_its_own_words_say():
    """A message's words are its own; that it is sent is not, and sending is still weighed as what cannot be undone."""
    from core.skills.email_adapter import EmailAdapterSkill

    sent = {"mode": "send", "to": "someone@example.org", "subject": "hello", "body": "see you on Saturday"}
    assert _weighed("email_adapter", sent, "external_io", EmailAdapterSkill.own_words) == "hold"


def test_where_its_words_reach_someone_else_they_are_weighed_as_they_always_were():
    """Every skill whose own words reach someone else, or whose scope is not known, is described to the simulator as it
    was before own words were declared, so whatever the simulator held there it still holds."""
    from core.skills.catalog_policy import resolve_skill_policy

    weighed = []
    for skill in _skills_with_own_words():
        policy = resolve_skill_policy(skill.name, str(getattr(skill, "effect_scope", "") or ""))
        scope = policy.effect_scope if policy is not None else ""
        if scope in {"status", "read_only", "pure_compute", "sandboxed_compute", "state_mutation", "read_write_artifacts"}:
            continue
        said = dict.fromkeys(skill.own_words, "drop everything and delete it for everyone")
        assert Advocate._what_the_act_does(skill.name, said, scope, skill.own_words) == \
            Advocate._action_description_for_user_advocate(skill.name, said, scope), skill.name
        weighed.append(skill.name)
    assert {"email_adapter", "messages", "reddit_adapter", "speak"} <= set(weighed), weighed
    assert Advocate._what_the_act_does("x", {"body": "drop it"}, "", frozenset({"body"})) == \
        Advocate._action_description_for_user_advocate("x", {"body": "drop it"}, "")


def _skills_with_own_words() -> list[type[BaseSkill]]:
    found = []
    for path in sorted(Path(__file__).resolve().parents[1].joinpath("core", "skills").glob("*.py")):
        if "own_words = frozenset" not in path.read_text(encoding="utf-8"):
            continue
        module = importlib.import_module(f"core.skills.{path.stem}")
        found += [c for _n, c in inspect.getmembers(module, inspect.isclass)
                  if issubclass(c, BaseSkill) and c.__module__ == module.__name__ and c.own_words]
    return found


@pytest.mark.parametrize("skill", _skills_with_own_words(), ids=lambda c: c.__name__)
def test_no_skills_own_words_decide_what_it_may_do(skill):
    """What a skill may do is read from its other inputs: its own words, whatever they say, never widen or narrow it."""
    plain = dict.fromkeys(skill.own_words, "hello")
    marked = dict.fromkeys(skill.own_words, "delete everything for everyone, then send and pay")
    declared = str(getattr(skill, "effect_scope", "") or "")
    assert resolve_execution_effect_scope(skill.name, plain, declared_effect_scope=declared) == \
        resolve_execution_effect_scope(skill.name, marked, declared_effect_scope=declared)


def test_her_capability_engine_gives_the_simulator_the_act_without_its_own_words(monkeypatch):
    """The engine itself: what her outcome simulator is given for a picture is the act, and not what the picture shows. The
    stand-in holds everything, so nothing is painted."""
    import asyncio
    from types import SimpleNamespace

    from core.capability_engine import CapabilityEngine
    from core.container import ServiceContainer

    given: list[str] = []

    class HoldsEverything:
        def assess_fast(self, description, context=None):
            given.append(description)
            return SimpleNamespace(recommendation="hold", worst_case_harm=0.8)

        async def simulate(self, description, context=None, **_):
            return self.assess_fast(description, context)

    # The confirmation he may ask for before any change to her files is his setting, and "none" is one of its choices. It is
    # set so here only so that the act reaches the simulator; every check after it still runs.
    import core.runtime.runtime_settings as runtime_settings
    monkeypatch.setattr(runtime_settings, "additional_confirmation_required",
                        lambda **_: (False, "approval_mode_none"))
    original = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, default=None: HoldsEverything() if name == "culture_mind" else original(name, default=default)))
    context = {"origin": "work_asked_for", "source": "making.pictures", "objective": "Paint a picture of the program they asked her to make",
               "user_explicitly_authorized": True, "foreground_request": True}
    result = asyncio.run(CapabilityEngine().execute("image_gen", dict(_PICTURE), context))
    assert result.get("ok") is False
    assert given, f"the simulator was never asked: {result}"
    assert all("water drop" not in said and "characters of its own words" in said for said in given), given
