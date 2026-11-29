"""A goal she set herself is worked by her: her model's calls to her tools, kept across passes, a draft in a workspace
of her own, offered to Bryan, and in the source she runs on only once he takes it.

LIVE 8 November 2026: her goal "Implement persistent cold-store memory for user-specific context", held since 25
August and chosen hundreds of times, got an empty plan every time since dda8ab337 and nothing was built.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from core.agency import her_goal_at_work as work
from core.skills import her_draft

GOAL = "[AUTONOMOUS INITIATIVE] Keep a small note store for user-specific context"


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", "-c", "core.fsmonitor=false", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def her_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "core").mkdir(parents=True)
    (source / "core" / "notes.py").write_text("def note_count():\n    return 0\n")
    (source / ".env").write_text("SECRET=1\n")
    _git("init", "-q", "-b", "main", cwd=source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "core/notes.py", cwd=source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "start", cwd=source)
    monkeypatch.setattr(work, "source_root", lambda: source)
    monkeypatch.setattr(work, "workspaces_dir", lambda: tmp_path / "her_goals")
    monkeypatch.setattr(work, "records_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(work, "MEASURING_HOLD", tmp_path / "measuring.hold")
    # This small repository has no Makefile or suite; what her own yes asks is tested in
    # tests/test_her_own_yes_asks_the_gates.py.
    monkeypatch.setattr(work, "_run_a_gate", lambda argv, *, cwd, env, seconds=0.0: (True, "stood in"))
    return source


class _HerModelStandIn:
    """Makes the calls a pass of hers would, through her real tools, as the tool loop does."""

    def __init__(self, passes):
        self.passes = list(passes)
        self.seen_prior = []

    async def think_and_act(self, objective, *, system_prompt, tools, max_turns, context, origin, prior_turns,
                            work_in_background, native_tools_only, her_plan, her_needs, her_ends, conversation):
        assert work_in_background and native_tools_only
        # Her goal reaches her as her own call's reading after nobody's turn, never as a person's words.
        assert conversation[0] == {"role": "user", "content": ""}
        assert conversation[1]["tool_calls"][0]["function"]["name"] == "my_goal"
        assert json.loads(conversation[2]["content"])["goal"].startswith(objective.split("\n\n")[0])
        # Her way through a goal is hers: the steps, which waits on which, and which ends it come with the pass.
        assert list(her_plan) == list(work.HER_WAY) and her_needs == work.HER_WAY_NEEDS
        assert tuple(her_ends) == work.HER_WAY_ENDS
        assert set(tools) == {skill.name for skill in her_draft.HER_TOOLS} and origin == work.ORIGIN
        self.seen_prior.append(list(prior_turns))
        if not self.passes:
            return {"content": "", "turns": 0, "tool_calls": []}
        made = []
        for number, (name, args) in enumerate(self.passes.pop(0)):
            skill = next(skill for skill in her_draft.HER_TOOLS if skill.name == name)()
            result = await skill.execute(args, context)
            made.append({"id": f"call_{len(self.seen_prior)}_{number}", "tool": name, "args": args, "result": str(result)})
        return {"content": "", "turns": len(made), "tool_calls": made}


def test_the_goal_record_gets_a_fresh_grant_after_directory_io(her_source, monkeypatch):
    from core.governance_context import get_active_governance
    from core.runtime.file_write_gateway import get_file_write_gateway

    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL), passes=3)
    gateway = get_file_write_gateway()
    ensure_directory = gateway.ensure_directory_async
    monkeypatch.setenv("AURA_GOVERNANCE_MODE", "enforce")
    expired = []

    async def ensure_then_expire(*args, **kwargs):
        token = get_active_governance()
        assert token is not None and token.domain == "state_mutation"
        result = await ensure_directory(*args, **kwargs)
        token.mono_timestamp -= token.ttl + 1
        expired.append(token.lease_id)
        return result

    monkeypatch.setattr(gateway, "ensure_directory_async", ensure_then_expire)
    asyncio.run(work.save(record))
    restored = work.load(record.slug)
    assert expired and restored is not None and restored.passes == 3


@pytest.mark.parametrize("existing", [False, True])
def test_a_draft_edit_gets_a_fresh_grant_after_directory_io(her_source, monkeypatch, existing):
    from core.governance_context import get_active_governance, local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL))
    workspace = work.ensure_workspace(record)
    asyncio.run(work.save(record))
    gateway = get_file_write_gateway()
    ensure_directory = gateway.ensure_directory_async
    monkeypatch.setenv("AURA_GOVERNANCE_MODE", "enforce")
    expired = []

    async def ensure_then_expire(*args, **kwargs):
        token = get_active_governance()
        result = await ensure_directory(*args, **kwargs)
        if kwargs.get("source") == "her_draft":
            assert token is not None and token.domain == "state_mutation"
            token.mono_timestamp -= token.ttl + 1
            expired.append(token.lease_id)
        return result

    monkeypatch.setattr(gateway, "ensure_directory_async", ensure_then_expire)
    params = ({"path": "core/notes.py", "old_text": "return 0", "new_text": "return 1"} if existing else
              {"path": "draft/new.py", "old_text": "", "new_text": "VALUE = 1\n"})
    with local_internal_governed_scope("test.her_draft", domain="tool_execution", receipt_prefix="test-draft"):
        result = asyncio.run(her_draft.EditDraftSkill().execute(
            params, {"her_goal": record.slug, "her_goal_workspace": str(workspace)}))
    assert result["ok"] and expired
    assert params["new_text"] in (workspace / params["path"]).read_text()
    assert work.load(record.slug).last_edit_at > 0


@pytest.mark.parametrize("slug", ["", ".", "..", "../outside", "nested/goal", "absolute"])
def test_a_goal_identifier_cannot_name_another_path(her_source, tmp_path, slug):
    if slug == "absolute":
        slug = str(tmp_path / "outside")
    record = work.GoalRecord(goal=GOAL, slug=slug)
    with pytest.raises(ValueError, match="goal identifier"):
        asyncio.run(work.save(record))
    with pytest.raises(ValueError, match="goal identifier"):
        work._write_now(record)
    with pytest.raises(ValueError, match="goal identifier"):
        _ = record.workspace
    assert work.load(slug) is None
    assert not work.records_dir().exists()
    assert not (tmp_path / "outside.json").exists()


def test_a_record_cannot_claim_another_goal_identifier(her_source):
    path = work.records_dir() / "safe.json"
    path.parent.mkdir()
    path.write_text(json.dumps(work.GoalRecord(goal=GOAL, slug="../outside").to_dict()))
    assert work.load("safe") is None


@pytest.mark.parametrize("slug", ["legacy_123", "old.goal", "Previous goal"])
def test_an_existing_plain_filename_still_round_trips(her_source, slug):
    record = work.GoalRecord(goal=GOAL, slug=slug)
    asyncio.run(work.save(record))
    assert work.load(slug).slug == slug


def test_the_goal_identifier_has_a_registered_invariant_and_validation():
    from core.organism.model_validation import ValidationSuite, _install_repair_executor_claims

    assert work._goal_identifier_invariant() == ()
    suite = ValidationSuite()
    _install_repair_executor_claims(suite)
    check = next(test for test in suite.tests() if test.name == "goal_identifier_guard")
    assert check.predict(None) is True
    assert any(claim.test == check.name for claim in suite.claims())


NEW_TEST = "from core.notes import note_count\n\n\ndef test_counts_nothing_yet():\n    assert note_count() == 0\n"


@pytest.mark.parametrize("fault", ["permission", "json", "fields", "identifier", "encoding"])
def test_an_unreadable_goal_record_is_not_replaced_by_a_new_goal(her_source, monkeypatch, fault):
    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL), passes=9,
                             said=[{"words": "Kept across passes.", "at": 1.0}])
    work._write_now(record)
    path = work.records_dir() / f"{record.slug}.json"
    bad_bytes = {"json": b"{unfinished", "fields": b'{"goal": "kept"}', "encoding": b"\xff",
                 "identifier": json.dumps({**record.to_dict(), "slug": "another-goal"}).encode()}
    if fault in bad_bytes:
        path.write_bytes(bad_bytes[fault])
    before = path.read_bytes()
    read_text = Path.read_text

    def unreadable(target, *args, **kwargs):
        if target == path:
            raise PermissionError("goal record temporarily unreadable")
        return read_text(target, *args, **kwargs)

    if fault == "permission":
        monkeypatch.setattr(Path, "read_text", unreadable)
    her, errors = _HerModelStandIn([]), []
    try:
        asyncio.run(work.work_a_while(GOAL, router=her))
    except (OSError, ValueError, TypeError) as exc:
        errors.append(exc)
    assert path.read_bytes() == before, "an unknown record must keep its bytes"
    assert errors and not her.seen_prior
    assert work.load(record.slug) is None, "inspection can still report no readable record"


def test_a_failed_read_after_a_pass_preserves_what_her_tool_kept(her_source, monkeypatch):
    from core.agency.autonomous_task_engine import _worked_by_her

    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL), passes=3)
    work._write_now(record)
    path = work.records_dir() / f"{record.slug}.json"
    read_text, kept = Path.read_text, []

    def unreadable(target, *args, **kwargs):
        if target == path:
            raise PermissionError("the tool's record is temporarily unreadable")
        return read_text(target, *args, **kwargs)

    class KeepsMoreWork:
        async def think_and_act(self, *args, **kwargs):
            await work.save(work.GoalRecord(goal=GOAL, slug=record.slug, passes=17,
                                           said=[{"words": "Kept by the tool.", "at": 2.0}]))
            kept.append(path.read_bytes())
            monkeypatch.setattr(Path, "read_text", unreadable)
            return {"content": "A pass with new work kept.", "turns": 1}

    work_a_while = work.work_a_while

    async def pass_with_tool(goal):
        return await work_a_while(goal, router=KeepsMoreWork())

    monkeypatch.setattr(work, "work_a_while", pass_with_tool)
    result = asyncio.run(_worked_by_her(GOAL, "plan", "trace"))
    assert kept and path.read_bytes() == kept[0], "the last readable copy is older than the tool's record"
    assert not result.succeeded and "temporarily unreadable" in result.summary
    assert "did not run" not in result.summary, "the tool already kept work during this pass"


def test_the_task_reports_an_unreadable_goal_without_starting_a_pass(her_source, monkeypatch):
    from core.agency.autonomous_task_engine import _worked_by_her

    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL), passes=9)
    work._write_now(record)
    path = work.records_dir() / f"{record.slug}.json"
    before, read_text, on_loop, called = path.read_bytes(), Path.read_text, [], []

    def unreadable(target, *args, **kwargs):
        if target == path:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                on_loop.append(target)
            raise PermissionError("goal record temporarily unreadable")
        return read_text(target, *args, **kwargs)

    async def unexpected(goal):
        called.append(goal)
        raise RuntimeError("a pass must wait for its record")

    monkeypatch.setattr(Path, "read_text", unreadable)
    monkeypatch.setattr(work, "work_a_while", unexpected)
    result = asyncio.run(_worked_by_her(GOAL, "plan", "trace"))
    assert not result.succeeded and "temporarily unreadable" in result.summary
    assert not called and not on_loop
    assert path.read_bytes() == before


@pytest.mark.parametrize("status", [work.WORKING, work.OFFERED, work.MERGED, work.STALLED])
def test_an_unchanged_goal_is_reported_by_its_actual_status(her_source, monkeypatch, status):
    from core.agency.autonomous_task_engine import _worked_by_her

    (her_source.parent / "measuring.hold").write_text("held")
    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL), status=status,
                             passes=3, stalled_on=work.source_head())
    work._write_now(record)
    her = _HerModelStandIn([])
    monkeypatch.setattr(work, "HerCortex", lambda: her)
    result = asyncio.run(_worked_by_her(GOAL, "plan", "trace"))
    assert result.succeeded == (status in (work.OFFERED, work.MERGED))
    assert result.deferred_reason == ("her_model_held" if status == work.WORKING else "")
    assert result.steps_completed == result.steps_total == 0
    if status != work.WORKING:
        assert f"the goal is {status}" in result.summary
    assert len(her.seen_prior) == (1 if status == work.WORKING else 0)


def test_goal_record_reads_leave_the_event_loop_free(her_source, monkeypatch):
    (her_source.parent / "measuring.hold").write_text("held")
    read_text = Path.read_text
    reads, on_loop = [], []

    def read_record(path, *args, **kwargs):
        if path.parent == work.records_dir():
            reads.append(path.name)
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                on_loop.append(path.name)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_record)
    her = _HerModelStandIn([[
        ("edit_draft", {"path": "tests/test_notes.py", "old_text": "", "new_text": NEW_TEST}),
        ("check_draft", {}), ("offer_draft", {"summary": "A first test."}),
    ]])
    first = asyncio.run(work.work_a_while(GOAL, router=her))
    second = asyncio.run(work.work_a_while(GOAL, router=her))
    assert first.status == second.status == work.OFFERED
    assert first.passes == second.passes == 1
    assert len(reads) >= 10, "the pass and the held offer both read their kept record"
    assert not on_loop, f"record reads on the event loop: {on_loop}"


def test_her_passes_build_a_draft_she_offers_and_bryan_takes(her_source):
    # Held as a measuring run holds it, so the draft waits for Bryan instead of being taken by her
    # (tests/test_her_own_goal_work_is_hers_to_do.py has the draft she takes herself).
    (her_source.parent / "measuring.hold").write_text("held")
    her = _HerModelStandIn([
        [("read_source", {"path": "core/notes.py"}), ("find_in_source", {"pattern": "note_count"})],
        [("edit_draft", {"path": "core/notes.py", "old_text": "return 0", "new_text": "return len(NOTES)"}),
         ("edit_draft", {"path": "core/notes.py", "old_text": "def note_count", "new_text": "NOTES = []\n\n\ndef note_count"}),
         ("edit_draft", {"path": "tests/test_notes.py", "old_text": "", "new_text": NEW_TEST}),
         ("check_draft", {}),
         ("offer_draft", {"summary": "Notes kept in a list, and counted from it."})],
    ])
    first = asyncio.run(work.work_a_while(GOAL, router=her))
    assert first.status == work.WORKING and [step["tool"] for step in first.steps] == ["read_source", "find_in_source"]
    assert "1: def note_count():" in first.steps[0]["result"]

    second = asyncio.run(work.work_a_while(GOAL, router=her))
    assert len(her.seen_prior[1]) == 4, "her next pass reads the calls she made before"
    assert second.status == work.OFFERED, second.steps[-2]["result"]
    assert "return 0" in (her_source / "core" / "notes.py").read_text(), "a draft changes nothing she runs on"

    assert work.approve(second.slug)["ok"]
    assert "return len(NOTES)" in (her_source / "core" / "notes.py").read_text()
    assert work.load(second.slug).status == work.MERGED
    assert "Drafted by Aura toward her goal" in _git("log", "-1", "--format=%B", cwd=her_source)


def test_a_draft_that_fails_its_check_cannot_be_offered(her_source):
    her = _HerModelStandIn([[
        ("edit_draft", {"path": "tests/test_notes.py", "old_text": "",
                        "new_text": "def test_wrong():\n    assert 1 == 2\n"}),
        ("check_draft", {}),
        ("offer_draft", {"summary": "A test that fails."}),
    ]])
    record = asyncio.run(work.work_a_while(GOAL, router=her))
    assert record.status == work.WORKING
    assert "has not passed a check" in record.steps[-1]["result"]


def test_bryan_s_no_goes_back_to_her_in_his_words(her_source):
    (her_source.parent / "measuring.hold").write_text("held")
    her = _HerModelStandIn([[
        ("edit_draft", {"path": "tests/test_notes.py", "old_text": "", "new_text": NEW_TEST}),
        ("check_draft", {}), ("offer_draft", {"summary": "A first test."}),
    ]])
    record = asyncio.run(work.work_a_while(GOAL, router=her))
    assert work.decline(record.slug, "Keep the notes on disk, not in a list.")["ok"]
    back = work.load(record.slug)
    assert back.status == work.WORKING
    assert work.what_she_works_toward(back).endswith("Bryan, on your draft: Keep the notes on disk, not in a list.")


@pytest.mark.parametrize("path", ["../outside.py", ".git/config", ".env", "keys/server.pem"])
def test_her_tools_stay_in_her_workspace_and_out_of_secrets(her_source, path):
    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL))
    workspace = work.ensure_workspace(record)
    result = asyncio.run(her_draft.ReadSourceSkill().execute({"path": path}, {"her_goal_workspace": str(workspace)}))
    assert result["ok"] is False


def test_a_pass_her_model_cannot_take_now_changes_nothing(her_source):
    record = asyncio.run(work.work_a_while(GOAL, router=_HerModelStandIn([])))
    assert record.passes == 0 and work.load(record.slug).steps == []


def test_two_passes_without_a_call_are_a_goal_she_is_not_working(her_source):
    class SaysOnly:
        async def think_and_act(self, *args, **kwargs):
            return {"content": "I will get to it.", "turns": 1, "tool_calls": []}

    asyncio.run(work.work_a_while(GOAL, router=SaysOnly()))
    assert asyncio.run(work.work_a_while(GOAL, router=SaysOnly())).status == work.STALLED


def test_what_she_did_before_reaches_her_model_as_her_own_calls():
    from core.brain.llm.mlx_client import _prior_tool_turns

    steps = [{"id": "a", "tool": "read_source", "args": {"path": "x.py"}, "result": "1: x"}]
    turns = work.turns_from(steps, room=10_000)
    assert _prior_tool_turns(turns) == turns
    assert _prior_tool_turns(turns[:1]) == [], "a call without its answer is left out"


def test_the_task_engine_hands_her_own_unplanned_goal_to_her():
    import inspect

    from core.agency import autonomous_task_engine as engine

    assert engine._her_own_goal({"requested_by": "aura", "initiative": {"goal": GOAL}})
    assert not engine._her_own_goal({"requested_by": "user"})
    assert "_worked_by_her(goal, plan.plan_id, trace_id)" in inspect.getsource(engine.AutonomousTaskEngine.execute_goal)


def test_her_tools_say_their_limits_as_they_are():
    assert "as many lines as one result holds" in her_draft.ReadSourceSkill.description
    assert "as many as one result holds" in her_draft.FindInSourceSkill.description
    assert her_draft.CheckDraftSkill.timeout_seconds > her_draft.CHECK_SECONDS


def test_her_loop_on_her_own_goal_is_background_work_and_never_given_written_rules():
    import inspect

    from core.brain.llm import mlx_client

    assert mlx_client._how_the_loop_generates({}) == {}
    assert mlx_client._how_the_loop_generates({"work_in_background": True, "origin": work.ORIGIN}) == {
        "origin": work.ORIGIN, "is_background": True}
    source = inspect.getsource(mlx_client.MLXLocalClient.think_and_act)
    assert 'if native_tools and tools and kwargs.get("native_tools_only"):\n                    # Tools offered' in source


def test_a_pass_runs_on_her_cortex_s_own_tool_loop_under_the_lane_s_lease(monkeypatch):
    import core.brain.llm_health_router as router
    import core.runtime.service_access as access

    taken, given_back, asked = [], [], []

    class Client:
        async def think_and_act(self, objective, **kwargs):
            asked.append((objective, kwargs))
            return {"content": "", "turns": 1, "tool_calls": []}

    async def acquire(*, owner, timeout_s, wait_s):
        taken.append(owner)
        return 7

    monkeypatch.setattr(access, "resolve_inference_gate", lambda default=None: type("Gate", (), {"_mlx_client": Client()})())
    monkeypatch.setattr(router, "acquire_external_generation_gate_lease", acquire)
    monkeypatch.setattr(router, "release_external_generation_gate_lease", given_back.append)
    asyncio.run(work.HerCortex().think_and_act(GOAL, tools={}))
    # An empty generation is tried once more: one lease each, each handed back.
    assert taken == [f"{work.ORIGIN}:her_goal"] * 2 and given_back == [7, 7] and asked[0][0] == GOAL
    assert all(kwargs["max_turns"] == 1 for _goal, kwargs in asked)


def test_a_pass_the_lane_cannot_admit_now_is_not_now(monkeypatch):
    import core.brain.llm_health_router as router
    import core.runtime.service_access as access

    async def full(**_kwargs):
        return None

    class Client:
        async def think_and_act(self, objective, **kwargs):
            raise AssertionError("a pass the lane did not admit does not run")

    monkeypatch.setattr(access, "resolve_inference_gate", lambda default=None: type("Gate", (), {"_mlx_client": Client()})())
    monkeypatch.setattr(router, "acquire_external_generation_gate_lease", full)
    assert asyncio.run(work.HerCortex().think_and_act(GOAL))["deferred"] is True


def test_without_her_cortex_there_is_no_pass(monkeypatch):
    import core.runtime.service_access as access

    monkeypatch.setattr(access, "resolve_inference_gate", lambda default=None: None)
    with pytest.raises(RuntimeError):
        asyncio.run(work.HerCortex().think_and_act(GOAL))


def test_a_file_she_names_that_is_not_there_is_answered_with_where_that_name_is(her_source):
    """LIVE 10 November 2026: her goal pass asked for core/governance/permission_model.py, which is in
    core/capabilities, and it came back as a skill error, a warning in her stream and a surprise of 1.00."""
    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL))
    workspace = work.ensure_workspace(record)
    result = asyncio.run(her_draft.ReadSourceSkill().execute({"path": "lib/notes.py"},
                                                             {"her_goal_workspace": str(workspace)}))
    assert result["ok"] is True and result["exists"] is False and result["same_name"] == ["core/notes.py"]
    assert result["summary"] == "lib/notes.py is not in her source; a file of that name is at core/notes.py"
    none = asyncio.run(her_draft.ReadSourceSkill().execute({"path": "core/absent.py"},
                                                           {"her_goal_workspace": str(workspace)}))
    assert none["summary"].endswith("no file of that name is in it")


def test_her_own_words_reach_her_next_pass_with_her_calls_in_order():
    """From 9 November her goal "Find something productive" read its way to one gap pass after pass and never edited:
    each pass was given her calls and their results and not what she had concluded of them."""
    steps = [{"id": "c1", "tool": "read_source", "args": {"path": "core/memory/cold_store.py"}, "result": "1: class",
              "at": 10.0},
             {"id": "c2", "tool": "find_in_source", "args": {"pattern": "evict"}, "result": "0 line(s) match",
              "at": 20.0}]
    said = [{"words": "The cold store has no way to forget an entry.", "at": 15.0},
            {"words": "So I will add a forget method. <tool_call> <function=read_source> <parameter=path> core/",
             "at": 25.0},
            {"words": "<tool_call> <function=find_in_source>", "at": 26.0}]
    turns = work.turns_from(steps, room=10_000, said=said)
    shown = [turn.get("content") if turn["role"] == "assistant" and not turn.get("tool_calls") else turn["role"]
             for turn in turns]
    assert shown == ["assistant", "tool", "The cold store has no way to forget an entry.", "assistant", "tool",
                     "So I will add a forget method."], shown
    assert work.turns_from(steps, room=40, said=said)[-1]["content"] == "So I will add a forget method.", (
        "the room keeps the latest first")


def test_her_words_between_her_calls_reach_her_model_and_every_call_after_them_does_too():
    from core.brain.llm.mlx_client import _prior_tool_turns

    steps = [{"id": "a", "tool": "read_source", "args": {"path": "x.py"}, "result": "1: x", "at": 1.0},
             {"id": "b", "tool": "read_source", "args": {"path": "y.py"}, "result": "1: y", "at": 3.0}]
    turns = work.turns_from(steps, room=10_000, said=[{"words": "x.py has no forget.", "at": 2.0}])
    assert _prior_tool_turns(turns) == turns, "pairing by position dropped every call after her words"


def test_she_finds_in_her_source_with_the_patterns_she_writes(her_source):
    """Live, 13 November 2026: "(?i)quantum error correction|qec\\b|..." was fatal to git grep -E, so her search failed
    on the inline flag she writes as a matter of course. She searches in the Perl-compatible dialect now."""
    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL))
    workspace = work.ensure_workspace(record)
    found = asyncio.run(her_draft.FindInSourceSkill().execute({"pattern": r"(?i)NOTE_COUNT\b|qec\b"},
                                                              {"her_goal_workspace": str(workspace)}))
    assert found["ok"] is True and found["matches"] == 1 and "core/notes.py:1:" in found["text"]
