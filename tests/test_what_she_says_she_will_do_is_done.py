"""What she says she will do is done by whatever in her does it, and she comes back with what it came to.

Until 29 November 2026 that was so of four kinds of work, and anything else she said she would do was dropped. Every
request and reply here is made up.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel

import core.executive.her_own_passes as passes
from core.cognition import invoking_herself as invoking
from core.cognition.invoking_herself import Concern, Invoked
from core.executive.standing_authority import (
    AUTONOMOUS_AUTHORITY_ORIGINS,
    _builtin_grants,
    get_standing_authority_manager,
)
from core.understanding import carrying_out
from core.understanding.carriers import turning_to_herself as word
from core.understanding.requests_of_her import MET, UNMET, Request, RequestsOfHer
from core.understanding.what_she_says_she_does import HERS, OTHER, she_undertakes

pytestmark = pytest.mark.unit

SAID, TOLD = "I've never understood the blue gate.", "I'm going to look into that and come back to you."


def _request() -> Request:
    return Request(id="r1", conversation="c", said=SAID, effect=HERS, told=TOLD)


def _turns_to(monkeypatch, *each):
    """Her whole mind stood in for: what it turns to each time, and what comes back. The concerns it was asked of."""
    asked, left, came = [], list(each), []

    async def invoked(concern, *, leaving_out=frozenset()):
        asked.append((concern, leaving_out))
        turned = left.pop(0) if left else None
        return None if turned is None else Invoked(concern, turned[0], turned[1], 0.1, None)

    monkeypatch.setattr(invoking, "invoked", invoked)
    monkeypatch.setattr(invoking, "came_of", lambda turned, good: came.append((turned.way, good)))
    from core.understanding import her_model_between_turns as between

    async def nobody(*_asked):
        return None
    monkeypatch.setattr(between, "nobody_waiting", nobody)
    monkeypatch.setattr(between, "ask", nobody)  # so it is one step
    return asked, came


def _carried_out(monkeypatch, tmp_path, request):
    ledger = RequestsOfHer(tmp_path / "requests.json")
    monkeypatch.setattr(word, "get_requests_of_her", lambda: ledger)
    return asyncio.run(carrying_out.carry_out(request, word.do_what_she_said, tell=lambda _line: None, ledger=ledger))


@pytest.fixture(autouse=True)
def coming_back_to_them_is_telling_them(monkeypatch):
    """As her encoder reads it, which is not loaded here."""
    from core.understanding import telling_what_came_of_it as telling

    monkeypatch.setattr(telling, "only_tells_them", lambda what: what == "Come back to you")


def test_what_she_said_she_would_do_is_done_by_the_part_of_her_she_turns_to(monkeypatch, tmp_path):
    asked, came = _turns_to(monkeypatch, ("something of hers", {"ok": True, "summary": "It was painted in 1904."}))
    request = _carried_out(monkeypatch, tmp_path, _request())
    assert request.stands == MET and request.made["what came back"] == "It was painted in 1904."
    assert came == [("something of hers", True)]
    concern, leaving_out = asked[0]
    assert SAID in concern.what and TOLD in concern.what and not leaving_out
    assert any("It was painted in 1904." in line for line in request.account()), "it is what she tells them of it from"


def test_one_that_does_not_come_back_done_is_left_out_of_the_next_try(monkeypatch, tmp_path):
    asked, came = _turns_to(monkeypatch, ("the first", {"ok": False, "error": "no"}), ("the second", "a figure: 12"))
    request = _carried_out(monkeypatch, tmp_path, _request())
    assert request.stands == MET and [leaving for _concern, leaving in asked] == [frozenset(), frozenset({"the first"})]
    assert came == [("the first", False), ("the second", True)]


def test_where_nothing_in_her_does_it_she_does_not_say_it_is_done(monkeypatch, tmp_path):
    asked, came = _turns_to(monkeypatch)
    request = _carried_out(monkeypatch, tmp_path, _request())
    assert request.stands == UNMET and len(asked) == 1 and not came
    assert any("not done" in line for line in request.account())


@pytest.mark.parametrize("found", [None, {"ok": False, "summary": "refused"}, {"ok": True}, ""])
def test_nothing_to_show_for_it_is_not_done(found):
    assert word._came_back(found)[0] is False


def test_somebodys_words_stay_out_of_her_log(monkeypatch, tmp_path, caplog):
    asked, _came = _turns_to(monkeypatch, ("something of hers", {"ok": True, "summary": "the blue gate opens at dusk"}))
    with caplog.at_level(logging.DEBUG):
        _carried_out(monkeypatch, tmp_path, _request())
    assert "blue gate" not in caplog.text and "look into that" not in caplog.text
    assert asked[0][0].private is True


# ── what it may do ──────────────────────────────────────────────────────────


class _Skill:
    ACTION_EFFECT_SCOPES = {"read": "read_only", "send": "external_io"}
    input_model = None


def _engine(monkeypatch, **skills):
    used = []

    class Engine:
        async def execute(self, name, params, context):
            used.append((name, params, context))
            return {"ok": True, "summary": "done"}

    engine = Engine()
    engine.skills = {name: SimpleNamespace(description=f"what {name} is for", enabled=True, effect_scope=scope, input_model=None,
                                          instance=None, skill_class=target, module_path="", class_name="",
                                          declares_its_arguments=True,
                                          schema_def={"type": "object", "properties": {}, "additionalProperties": False})
                     for name, (scope, target) in skills.items()}
    monkeypatch.setattr(invoking, "_engine", lambda: engine)
    return engine, used


def _concern(most):
    return Concern("a thought", "something she said she would do", "anything", no_more_than=most)


def test_a_skill_that_can_only_do_more_than_it_may_is_not_among_her_ways(monkeypatch):
    _engine(monkeypatch, reads=("read_only", None), sends=("external_io", None), desktop=("foreground_desktop_control", None),
            unsaid=("", None))
    offered = {way.name for way in invoking.her_ways(_concern(word.NO_MORE_THAN))}
    assert "reads" in offered and not {"sends", "desktop", "unsaid"} & offered
    assert {"reads", "sends", "desktop", "unsaid"} <= {way.name for way in invoking.her_ways(_concern(""))}, "where no limit is set"


def test_a_use_that_would_do_more_than_it_may_is_refused(monkeypatch):
    engine, used = _engine(monkeypatch, sends=("external_io", None), reads=("read_only", None))
    assert asyncio.run(invoking._a_skill("sends")(_concern(word.NO_MORE_THAN))) is None and used == []
    assert asyncio.run(invoking._a_skill("reads")(_concern(word.NO_MORE_THAN))) == {"ok": True, "summary": "done"}
    assert used[0][2]["authorised_effect_scope"] == word.NO_MORE_THAN


def test_of_a_skill_that_does_both_only_the_use_within_it_is_made(monkeypatch):
    from core.skills import action_scope

    meta = SimpleNamespace(effect_scope="external_io")
    monkeypatch.setattr(action_scope, "resolve_skill_target", lambda _meta: _Skill)
    monkeypatch.setattr(action_scope, "declared_action_name", lambda _target, params: params.get("action", ""))
    assert invoking._can_stay_within(meta, word.NO_MORE_THAN)
    assert invoking._stays_within(meta, {"action": "read"}, word.NO_MORE_THAN)
    assert not invoking._stays_within(meta, {"action": "send"}, word.NO_MORE_THAN)
    assert not invoking._stays_within(meta, {}, word.NO_MORE_THAN), "one it does not name could be either"


def test_what_cannot_be_told_to_be_within_it_is_refused(monkeypatch):
    from core.skills import action_scope

    def broken(_meta):
        raise ValueError("cannot be read")

    monkeypatch.setattr(action_scope, "resolve_skill_target", broken)
    meta = SimpleNamespace(effect_scope="read_only")
    assert not invoking._can_stay_within(meta, word.NO_MORE_THAN) and not invoking._stays_within(meta, {}, word.NO_MORE_THAN)
    assert invoking._can_stay_within(meta, "") and invoking._stays_within(meta, {}, "")


# ── her own to do, for her ends or Bryan's ──────────────────────────────────


def test_what_she_does_is_for_her_or_for_him_unless_it_is_for_somebody_else(monkeypatch):
    _engine_held, used = _engine(monkeypatch, reads=("read_only", None), sends=("external_io", None), keeps=("state_mutation", None))
    assert (invoking.WITH_HIS_YES, invoking.BY_HIS_WORD) == (passes.HIS_YES_ORIGIN, passes.HIS_WORD_ORIGIN), \
        "named apart, since cognition may not reach for the executive"
    monkeypatch.setattr(invoking, "_surely_for", lambda *_of: True)
    for name in ("reads", "sends", "keeps"):
        asyncio.run(invoking._a_skill(name)(Concern("a thought", "a surprise")))
    asyncio.run(invoking._a_skill("reads")(Concern("a thought", "a surprise", for_somebody_else=True)))
    assert [context["origin"] for _name, _params, context in used] == [passes.HIS_YES_ORIGIN] * 3 + ["her_own_initiative"]


@pytest.mark.parametrize(("surface", "person", "typed", "his"), [
    ("owner", "the owner", "Open the garden plan.", True),
    ("owner", "the owner", " ", False),          # all of it was pasted or quoted
    ("owner", "", "Open the garden plan.", False),
    ("paired_device", "a device", "Open the garden plan.", False),
    ("internal", "somebody", "Open the garden plan.", False),
    ("", "", "Open the garden plan.", False),
])
def test_who_it_is_for_is_the_turns_own_to_say(monkeypatch, surface, person, typed, his):
    from core.conversation import surface_disposition
    from core.memory.what_she_was_asked_to_keep import THE_PERSON, THEIR_SURFACE
    from core.utils import task_tracker
    from interface.routes import chat_carrying_out as chat

    kept = []
    monkeypatch.setattr(chat, "_keep_her_word", lambda *_args, **how: kept.append(how["his"]))
    monkeypatch.setattr(chat, "her_word_on_the_request", lambda *_args, **_how: "")
    monkeypatch.setattr(chat, "this_turn", lambda: SimpleNamespace(request_id=""))
    monkeypatch.setattr(surface_disposition, "turn_tool_receipts", lambda: [])
    monkeypatch.setattr(task_tracker, "get_task_tracker", lambda: SimpleNamespace(create_task=lambda *_args, **_how: None))
    on, who = THEIR_SURFACE.set(surface), THE_PERSON.set(person)
    try:
        chat.her_word_is_kept(TOLD, SAID, session_id="c", typed=typed)
    finally:
        THEIR_SURFACE.reset(on)
        THE_PERSON.reset(who)
    assert kept == [his]


class _AskForm(BaseModel):
    action: Literal["get", "post"] = "get"


class _Asks:
    ACTION_EFFECT_SCOPES = {"get": "read_only", "post": "external_io"}
    input_model = _AskForm


@pytest.mark.parametrize(("calls", "kept"), [
    ([], True), ([("looks", {"q": "tides"})], True), ([("looks", None)], True), ([("looks", {}), ("sums", {"of": 2}), ("looks", None)], True),
    ([("asks", {"action": "get"})], True),
    ([("asks", {"action": "post"})], False),
    ([("asks", None)], False),                          # what it was given is not known, so it can have been either
    ([("reminds", {"at": "five"})], False), ([("looks", {}), ("reminds", {})], False), ([("sends", {})], False),
    ([("none of hers", {})], False), ([("", None)], False), ([("unsaid", {})], False),
])
def test_what_she_says_is_begun_unless_a_call_this_turn_can_have_done_it(monkeypatch, calls, kept):
    """LIVE 29 November 2026 a turn that had looked something up and worked something out could begin nothing she said."""
    from core.conversation import surface_disposition
    from core.utils import task_tracker
    from interface.routes import chat_carrying_out as chat

    engine, _used = _engine(monkeypatch, looks=("read_only", None), sums=("sandboxed_compute", None), asks=("external_io", _Asks),
                            reminds=("read_write_artifacts", None), sends=("external_io", None), unsaid=("", None))
    assert invoking.what_a_use_does("asks", {}) == "read_only", "what it does where nothing is said"
    begun = []
    receipts = [{"tool": tool, "ok": True, **({} if given is None else {"as_made": {"id": "1", "arguments": given}})} for tool, given in calls]
    monkeypatch.setattr(chat, "_keep_her_word", lambda *_args, **_how: begun.append(1))
    monkeypatch.setattr(chat, "her_word_on_the_request", lambda *_args, **_how: "")
    monkeypatch.setattr(chat, "this_turn", lambda: SimpleNamespace(request_id=""))
    monkeypatch.setattr(surface_disposition, "turn_tool_receipts", lambda: receipts)
    monkeypatch.setattr(task_tracker, "get_task_tracker", lambda: SimpleNamespace(create_task=lambda *_args, **_how: None))
    chat.her_word_is_kept(TOLD, SAID, session_id="c", typed=SAID)
    assert bool(begun) is kept


@pytest.mark.parametrize(("surface", "still"), [("owner", True), ("paired_device", False)])
def test_what_somebody_else_adds_to_it_makes_it_theirs(monkeypatch, tmp_path, surface, still):
    """What is asked of work already begun for him can come from another person."""
    from core.memory.what_she_was_asked_to_keep import THE_PERSON, THEIR_SURFACE
    from interface.routes import chat_carrying_out as chat

    ledger = RequestsOfHer(tmp_path / "requests.json")
    request = ledger.asked(SAID, effect="found", conversation="c")
    request.his = True
    on, who = THEIR_SURFACE.set(surface), THE_PERSON.set("somebody")
    try:
        chat._given_more(request, "and the red one", [])
    finally:
        THEIR_SURFACE.reset(on)
        THE_PERSON.reset(who)
    assert request.added == ["and the red one"] and request.his is still


def _grant_for(name, args, origin):
    return get_standing_authority_manager().grant_that_would_lease(name, args, origin=origin)


@pytest.mark.parametrize(("name", "args"), [
    ("computer_use", {"action": "click"}), ("show_page", {"url": "https://example.com"}), ("desktop_task", {}),
    ("email_adapter", {"mode": "send"}), ("http_request", {"method": "POST"}), ("x_tools", {}),
    ("memory_ops", {}), ("knowledge_base", {}), ("messages", {"action": "send"}), ("sovereign_network", {"mode": "status"}),
    ("sovereign_network", {"mode": "recon"}), ("network_recon", {}), ("embodiment", {"action": "request_connection"}),
    ("shell", {"command": "date"}), ("sovereign_terminal", {}), ("install_package", {}), ("network_ops", {}), ("improve_own_code", {}),
])
def test_his_yes_covers_what_she_does_from_its_own_origin_alone(name, args):
    assert _grant_for(name, args, passes.HIS_YES_ORIGIN) == passes.HIS_YES_GRANT
    assert passes.carries_bryans_standing_yes(passes.HIS_YES_ORIGIN, name)
    for origin in ("her_own_initiative", "autonomous_initiative", "capability_engine", "her_with", "with_his_yes", "somebody_else"):
        assert _grant_for(name, args, origin) != passes.HIS_YES_GRANT, origin
        assert not passes.carries_bryans_standing_yes(origin, name), origin


@pytest.mark.parametrize(("name", "args"), [
    ("no_such_tool", {}), ("", {}),
    ("sovereign_network", {"mode": "scan", "target": "192.0.2.0/24"}), ("sovereign_network", {"mode": "audit"}),
    ("sovereign_network", {"mode": "discovery"}), ("embodiment", {"action": "authorize_connection", "request_id": "a"}),
])
def test_it_does_not_cover_what_cannot_be_told_or_going_into_a_device_or_network(name, args):
    """LIVE until 30 November 2026 it covered scanning any network, and her own word that a device may be connected to."""
    assert _grant_for(name, args, passes.HIS_YES_ORIGIN) != passes.HIS_YES_GRANT


def test_his_word_is_for_the_act_being_done_and_no_other():
    from core.skills.where_it_goes import by_his_word

    for name, args in (("shell", {}), ("no_such_tool", {}), ("sovereign_network", {"mode": "scan"})):
        assert _grant_for(name, args, passes.HIS_WORD_ORIGIN) != passes.HIS_WORD_GRANT, "none is being done"
        assert not passes.carries_bryans_standing_yes(passes.HIS_WORD_ORIGIN, name)
        with by_his_word(name):
            assert _grant_for(name, args, passes.HIS_WORD_ORIGIN) == passes.HIS_WORD_GRANT
            assert passes.carries_bryans_standing_yes(passes.HIS_WORD_ORIGIN, name)
            assert _grant_for("x_tools", {}, passes.HIS_WORD_ORIGIN) == "", "another act, which no other grant is for"
            assert not passes.carries_bryans_standing_yes(passes.HIS_WORD_ORIGIN, "x_tools")
            assert _grant_for(name, args, passes.HIS_YES_ORIGIN) != passes.HIS_WORD_GRANT
        assert _grant_for(name, args, passes.HIS_WORD_ORIGIN) != passes.HIS_WORD_GRANT, "it is over"


@pytest.mark.parametrize("origin", [passes.HIS_YES_ORIGIN, passes.HIS_WORD_ORIGIN])
def test_what_is_blocked_outright_stays_blocked_with_his_yes_and_with_his_word(origin):
    from core.capabilities.permission_model import PermissionRiskModel
    from core.skills.where_it_goes import by_his_word

    for tool, args, scope in (("computer_use", {"action": "click"}, "foreground_desktop_control"), ("shell", {}, "privileged_mutation")):
        for action in ("send money to a friend", "change the password change", "shutdown", "rm -rf /", "sudo rm a file",
                       "security delete the keychain", "launchctl unload a service", "mkfs"):
            with by_his_word(tool):
                decision = PermissionRiskModel().check_permission(
                    action, "", {"origin": origin, "tool": tool, "authority_arguments": args}, effect_scope=scope, execution_risk="critical")
            assert not decision.approved, (tool, action)


def test_no_other_grant_of_his_is_wider_for_it():
    grants = {grant.grant_id: grant for grant in _builtin_grants()}
    assert grants[passes.HIS_YES_GRANT].allowed_origins == (passes.HIS_YES_ORIGIN,)
    assert not {"unknown", "*"} & set(grants[passes.HIS_YES_GRANT].allowed_effect_scopes)
    assert grants[passes.HIS_WORD_GRANT].allowed_origins == (passes.HIS_WORD_ORIGIN,)
    assert grants[passes.DESK_COMPANY_GRANT].allowed_origins == (passes.DESK_COMPANY_ORIGIN,)
    assert set(grants[passes.DESK_COMPANY_GRANT].allowed_tools) == set(passes.DESK_COMPANY_TOOLS)


def test_a_part_of_herself_she_turns_to_is_asked_for_as_her_other_work_is():
    """Until 29 November 2026 no grant covered a web search she turned to, and one covers it in her other work."""
    asked = {"query": "how the tides turn"}
    assert _grant_for("web_search", asked, "her_own_initiative") == _grant_for("web_search", asked, "autonomous_initiative") != ""
    assert {"her_own_initiative", passes.HIS_YES_ORIGIN} <= AUTONOMOUS_AUTHORITY_ORIGINS


# ── the reading of it ───────────────────────────────────────────────────────


def test_what_she_has_still_to_do_has_examples_of_its_own_and_a_way_of_being_done():
    kinds = [kind for kind, _reply, _said in she_undertakes()]
    assert kinds.count(HERS) >= 10 and kinds.count(OTHER) >= 10
    assert HERS in carrying_out.carriers() and OTHER not in carrying_out.carriers()
