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

import core.agency.working_a_goal_by_evidence as by_evidence_now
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


class _AWorker:
    """Does in each pass what it is told to, with her tools, as what works a goal does. What a pass comes to after that is
    the same whatever worked it."""

    def __init__(self, passes):
        self.passes, self.worked = list(passes), 0

    async def __call__(self, record):
        self.worked += 1
        if not self.passes:
            return {"content": "", "turns": 0, "tool_calls": []}
        context = {"origin": work.ORIGIN, "her_goal": record.slug, "requested_by": "aura",
                   "her_goal_workspace": str(await asyncio.to_thread(work.ensure_workspace, record))}
        await work.save(record)
        made = []
        for number, (name, args) in enumerate(self.passes.pop(0)):
            skill = next(skill for skill in her_draft.HER_TOOLS if skill.name == name)()
            result = await skill.execute(args, context)
            made.append({"id": f"call_{self.worked}_{number}", "tool": name, "args": args, "result": json.dumps(result, default=str)})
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
    her, errors = _AWorker([]), []
    try:
        asyncio.run(work.work_a_while(GOAL, works=her))
    except (OSError, ValueError, TypeError) as exc:
        errors.append(exc)
    assert path.read_bytes() == before, "an unknown record must keep its bytes"
    assert errors and not her.worked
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
        async def __call__(self, _record):
            await work.save(work.GoalRecord(goal=GOAL, slug=record.slug, passes=17,
                                           said=[{"words": "Kept by the tool.", "at": 2.0}]))
            kept.append(path.read_bytes())
            monkeypatch.setattr(Path, "read_text", unreadable)
            return {"content": "A pass with new work kept.", "turns": 1}

    work_a_while = work.work_a_while

    async def pass_with_tool(goal):
        return await work_a_while(goal, works=KeepsMoreWork())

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
    her = _AWorker([])
    monkeypatch.setattr(by_evidence_now, "by_evidence", her)
    result = asyncio.run(_worked_by_her(GOAL, "plan", "trace"))
    assert result.succeeded == (status in (work.OFFERED, work.MERGED))
    assert result.deferred_reason == ("her_model_held" if status == work.WORKING else "")
    assert result.steps_completed == result.steps_total == 0
    if status != work.WORKING:
        assert f"the goal is {status}" in result.summary
    assert her.worked == (1 if status == work.WORKING else 0)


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
    her = _AWorker([[
        ("edit_draft", {"path": "tests/test_notes.py", "old_text": "", "new_text": NEW_TEST}),
        ("check_draft", {}), ("offer_draft", {"summary": "A first test."}),
    ]])
    first = asyncio.run(work.work_a_while(GOAL, works=her))
    second = asyncio.run(work.work_a_while(GOAL, works=her))
    assert first.status == second.status == work.OFFERED
    assert first.passes == second.passes == 1
    assert len(reads) >= 10, "the pass and the held offer both read their kept record"
    assert not on_loop, f"record reads on the event loop: {on_loop}"


def test_her_passes_build_a_draft_she_offers_and_bryan_takes(her_source):
    # Held as a measuring run holds it, so the draft waits for Bryan instead of being taken by her
    # (tests/test_her_own_goal_work_is_hers_to_do.py has the draft she takes herself).
    (her_source.parent / "measuring.hold").write_text("held")
    her = _AWorker([
        [("read_source", {"path": "core/notes.py"}), ("find_in_source", {"pattern": "note_count"})],
        [("edit_draft", {"path": "core/notes.py", "old_text": "return 0", "new_text": "return len(NOTES)"}),
         ("edit_draft", {"path": "core/notes.py", "old_text": "def note_count", "new_text": "NOTES = []\n\n\ndef note_count"}),
         ("edit_draft", {"path": "tests/test_notes.py", "old_text": "", "new_text": NEW_TEST}),
         ("check_draft", {}),
         ("offer_draft", {"summary": "Notes kept in a list, and counted from it."})],
    ])
    first = asyncio.run(work.work_a_while(GOAL, works=her))
    assert first.status == work.WORKING and [step["tool"] for step in first.steps] == ["read_source", "find_in_source"]
    assert "1: def note_count():" in first.steps[0]["result"]

    second = asyncio.run(work.work_a_while(GOAL, works=her))
    assert second.status == work.OFFERED, second.steps[-2]["result"]
    assert "return 0" in (her_source / "core" / "notes.py").read_text(), "a draft changes nothing she runs on"

    assert work.approve(second.slug)["ok"]
    assert "return len(NOTES)" in (her_source / "core" / "notes.py").read_text()
    assert work.load(second.slug).status == work.MERGED
    assert "Drafted by Aura toward her goal" in _git("log", "-1", "--format=%B", cwd=her_source)


def test_a_draft_that_fails_its_check_cannot_be_offered(her_source):
    her = _AWorker([[
        ("edit_draft", {"path": "tests/test_notes.py", "old_text": "",
                        "new_text": "def test_wrong():\n    assert 1 == 2\n"}),
        ("check_draft", {}),
        ("offer_draft", {"summary": "A test that fails."}),
    ]])
    record = asyncio.run(work.work_a_while(GOAL, works=her))
    assert record.status == work.WORKING
    assert "has not passed a check" in record.steps[-1]["result"]


def test_bryan_s_no_goes_back_to_her_in_his_words(her_source):
    (her_source.parent / "measuring.hold").write_text("held")
    her = _AWorker([[
        ("edit_draft", {"path": "tests/test_notes.py", "old_text": "", "new_text": NEW_TEST}),
        ("check_draft", {}), ("offer_draft", {"summary": "A first test."}),
    ]])
    record = asyncio.run(work.work_a_while(GOAL, works=her))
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


def test_a_pass_that_cannot_be_made_now_changes_nothing(her_source):
    record = asyncio.run(work.work_a_while(GOAL, works=_AWorker([])))
    assert record.passes == 0 and work.load(record.slug).steps == []


def test_two_passes_in_which_nothing_is_done_are_a_goal_she_is_not_working(her_source):
    class SaysOnly:
        async def __call__(self, _record):
            return {"content": "I will get to it.", "turns": 1, "tool_calls": []}

    asyncio.run(work.work_a_while(GOAL, works=SaysOnly()))
    assert asyncio.run(work.work_a_while(GOAL, works=SaysOnly())).status == work.STALLED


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
    import re

    from core.brain.llm import mlx_client

    assert mlx_client._how_the_loop_generates({}) == {}
    assert mlx_client._how_the_loop_generates({"work_in_background": True, "origin": work.ORIGIN}) == {
        "origin": work.ORIGIN, "is_background": True}
    source = inspect.getsource(mlx_client.MLXLocalClient.think_and_act)
    assert re.search(r'if native_tools and tools and kwargs\.get\("native_tools_only"\):\n\s+# Tools offered', source)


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


def test_she_finds_in_her_source_with_the_patterns_she_writes(her_source):
    """Live, 13 November 2026: "(?i)quantum error correction|qec\\b|..." was fatal to git grep -E, so her search failed
    on the inline flag she writes as a matter of course. She searches in the Perl-compatible dialect now."""
    record = work.GoalRecord(goal=GOAL, slug=work.slug_of(GOAL))
    workspace = work.ensure_workspace(record)
    found = asyncio.run(her_draft.FindInSourceSkill().execute({"pattern": r"(?i)NOTE_COUNT\b|qec\b"},
                                                              {"her_goal_workspace": str(workspace)}))
    assert found["ok"] is True and found["matches"] == 1 and "core/notes.py:1:" in found["text"]
