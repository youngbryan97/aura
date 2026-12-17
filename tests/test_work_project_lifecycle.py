from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from core.understanding import project_lifecycle as projects
from core.understanding.requests_of_her import MET, PARTLY, SET_ASIDE, WORKING, RequestsOfHer
from interface.routes import work


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    root = tmp_path / "experiments"
    held = RequestsOfHer(tmp_path / "requests.json")
    monkeypatch.setattr(projects, "experiment_root", lambda: root)
    monkeypatch.setattr(projects, "_lock", projects.checked_async_lock("test.project_lifecycle"))
    monkeypatch.setattr(work, "get_requests_of_her", lambda: held)
    return held


def _project(ledger, *, temporary=True):
    project = ledger.asked("Offline test project", effect="program", conversation="herself")
    project.experiment = temporary
    project.stands = MET
    return project


def _write(root: Path) -> Path:
    root.mkdir(parents=True)
    page = root / "index.html"
    page.write_text("<!doctype html>")
    (root / "program.json").write_text("{}")
    return page


@pytest.mark.asyncio
async def test_work_artifact_routes_resolve_the_project_and_hide_removed_artifacts(ledger, tmp_path):
    project = _project(ledger)
    page = _write(tmp_path / "project")
    icon = page.with_name("icon.png")
    icon.write_bytes(b"picture")
    page.with_name("program.json").write_text(json.dumps({
        "design": {"kind": "site"}, "parts": {"functions": {"main": "const example = 1;"}},
    }), encoding="utf-8")
    project.made = {"page": str(page)}

    preview = await work.preview(project.id, None)
    assert preview.body == b"<!doctype html>" and work.OFFLINE_CSP in preview.headers["Content-Security-Policy"]
    program = await work.program(project.id, None)
    assert json.loads(program.body) == {"parts": {"main": "const example = 1;"}, "language": "html"}
    picture = await work.picture(project.id, "icon", None)
    assert Path(picture.path) == icon

    project.removed_at = time.time()
    for work_id in (project.id, "absent"):
        with pytest.raises(HTTPException) as no_preview:
            await work.preview(work_id, None)
        assert no_preview.value.status_code == 404
        with pytest.raises(HTTPException) as no_picture:
            await work.picture(work_id, "icon", None)
        assert no_picture.value.status_code == 404
        assert json.loads((await work.program(work_id, None)).body) == {"parts": {}}


@pytest.mark.asyncio
async def test_failed_experiment_admission_does_not_use_a_slot(ledger, tmp_path, monkeypatch):
    from core.runtime.file_write_gateway import get_file_write_gateway

    gateway = get_file_write_gateway()

    async def fail(*args, **kwargs):
        raise OSError("storage unavailable")

    with monkeypatch.context() as override:
        override.setattr(gateway, "write_text_async", fail)
        with pytest.raises(OSError, match="storage unavailable"):
            await projects.start_experiment(ledger, "An experiment", effect="program", basis="interest")

    assert ledger.all() == []
    assert projects.experiment_budget(ledger)["slots"] == 0
    result = await projects.start_experiment(
        ledger, "An experiment", effect="program", basis="interest", purpose="Test the relation",
        made={"objective": True}, added=["Measure the result"],
    )
    restored = RequestsOfHer(tmp_path / "requests.json").get(result.id)
    assert restored is not None
    assert restored.experiment and restored.experiment_basis == "interest"
    assert restored.purpose == "Test the relation"
    assert restored.made == {"objective": True}
    assert restored.added == ["Measure the result"]


@pytest.mark.asyncio
async def test_cancelled_experiment_admission_keeps_slot_until_the_write_finishes(ledger, monkeypatch):
    from core.runtime.file_write_gateway import get_file_write_gateway

    gateway = get_file_write_gateway()
    write_text = gateway.write_text_async
    entered = asyncio.Event()
    finish = asyncio.Event()
    monkeypatch.setattr(projects, "EXPERIMENT_LIMIT", 1)

    async def wait_for_commit(*args, **kwargs):
        entered.set()
        await finish.wait()
        return await write_text(*args, **kwargs)

    monkeypatch.setattr(gateway, "write_text_async", wait_for_commit)
    first = asyncio.create_task(projects.start_experiment(ledger, "First", effect="program"))
    await asyncio.wait_for(entered.wait(), timeout=5)
    second = asyncio.create_task(projects.start_experiment(ledger, "Second", effect="program"))
    first.cancel()
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.sleep(0)
    assert not first.done() and not second.done() and ledger.all() == []
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    with pytest.raises(projects.ProjectConflictError, match="slots"):
        await second
    assert [request.said for request in ledger.all()] == ["First"]


@pytest.mark.asyncio
async def test_a_cancelled_stop_is_published_before_the_next_work_snapshot(ledger, monkeypatch):
    request = ledger.asked("Check the retained measurements", effect="found", conversation="owner")
    await ledger.changed(request, stands=PARTLY)
    write = ledger._write_snapshot
    landed = asyncio.Event()
    finish = asyncio.Event()

    async def wait_after_commit(snapshot):
        await write(snapshot)
        if not landed.is_set():
            landed.set()
            await finish.wait()

    monkeypatch.setattr(ledger, "_write_snapshot", wait_after_commit)
    stopped = asyncio.create_task(ledger.keep_work_hold(request, held=False, stopped=True))
    await asyncio.wait_for(landed.wait(), timeout=5)
    stopped.cancel()
    following = asyncio.create_task(ledger.changed(request, now="Saved the last observation"))
    await asyncio.sleep(0)
    assert not stopped.done() and not following.done()
    assert request.stands == PARTLY
    assert RequestsOfHer(ledger._where()).get(request.id).stands == SET_ASIDE

    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await stopped
    await following
    restored = RequestsOfHer(ledger._where()).get(request.id)
    assert restored.stands == request.stands == SET_ASIDE
    assert restored.user_held is request.user_held is False
    assert restored.now == request.now == "Saved the last observation"


@pytest.mark.asyncio
async def test_work_snapshot_serialization_leaves_the_loop_available(ledger, monkeypatch):
    request = ledger.asked("Check the retained measurements", effect="found", conversation="owner")
    await ledger.changed(request, stands=PARTLY)
    encode = json.dumps
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    encoding = asyncio.Event()
    release = threading.Event()

    def encode_snapshot(value, *args, **kwargs):
        if isinstance(value, dict) and "requests" in value and "gave" in value:
            assert threading.get_ident() != loop_thread
            loop.call_soon_threadsafe(encoding.set)
            assert release.wait(5)
        return encode(value, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", encode_snapshot)
    stopped = asyncio.create_task(ledger.keep_work_hold(request, held=False, stopped=True))
    try:
        await asyncio.wait_for(encoding.wait(), timeout=5)
        assert not stopped.done()
        assert request.stands == PARTLY
        assert RequestsOfHer(ledger._where()).get(request.id).stands == PARTLY
    finally:
        release.set()
        await stopped

    assert RequestsOfHer(ledger._where()).get(request.id).stands == request.stands == SET_ASIDE


@pytest.mark.asyncio
async def test_expiry_releases_exact_workspace_and_keep_survives_a_new_ledger(ledger, tmp_path):
    held, expired = (_project(ledger) for _ in range(2))
    for item in (held, expired):
        item.opened_at = time.time() - 2 * projects.EXPERIMENT_LIFETIME_S
        item.made["page"] = str(_write(projects.project_root(item) / "app"))
    await projects.retain(held, ledger)
    await projects.expire(ledger)
    assert projects.project_root(held).is_dir()
    assert not projects.project_root(expired).exists()
    assert projects.experiment_budget(ledger)["slots"] == 0
    restored = RequestsOfHer(tmp_path / "requests.json")
    assert restored.get(held.id).retained_at
    assert restored.get(expired.id).removed_at
    assert all(item.id != expired.id for item in restored.of("herself"))


@pytest.mark.asyncio
async def test_api_fences_nonowner_working_and_shared_deletions(ledger, tmp_path, monkeypatch):
    project = _project(ledger, temporary=False)
    root = tmp_path / "legacy"
    monkeypatch.setattr(projects, "_known_build_roots", lambda: (root,))
    page = _write(root / project.id)
    project.made["page"] = str(page)
    monkeypatch.setattr(work, "request_access_profile", lambda request: {"surface": "paired_device"})
    with pytest.raises(work.HTTPException) as error:
        await work.retention(project.id, "delete", None)
    assert error.value.status_code == 403
    monkeypatch.setattr(work, "request_access_profile", lambda request: {"surface": "owner"})
    project.stands = WORKING
    with pytest.raises(work.HTTPException) as error:
        await work.retention(project.id, "delete", None)
    assert error.value.status_code == 409
    project.stands = MET

    revision = _project(ledger, temporary=False)
    revision.made["page"] = str(page)
    with pytest.raises(work.HTTPException) as error:
        await work.retention(project.id, "delete", None)
    assert error.value.status_code == 409
    assert page.is_file() and not project.removed_at

    revision.effect = "program_changed"
    result = await work.retention(project.id, "delete", None)
    assert result.status_code == 200 and project.removed_at and not page.exists()
    assert revision.removed_at and revision.removed_with == project.id


@pytest.mark.asyncio
async def test_failed_initial_removal_write_unfences_the_project_and_its_revisions(ledger, tmp_path, monkeypatch):
    from core.understanding.carrying_out import begin

    base = tmp_path / "builds"
    monkeypatch.setattr(projects, "_known_build_roots", lambda: (base,))
    request, revision = (_project(ledger, temporary=False) for _ in range(2))
    revision.effect = "program_changed"
    page = _write(base / request.id)
    request.made["page"] = revision.made["page"] = str(page)
    await ledger.keep()
    original_write = ledger._write_snapshot
    preparing, release = asyncio.Event(), asyncio.Event()

    async def fail_initial(kept):
        staged = [row for row in kept["requests"] if row["id"] in {request.id, revision.id}]
        assert len(staged) == 2 and all(row["removed_at"] for row in staged)
        preparing.set()
        await release.wait()
        raise OSError("could not commit deletion")

    monkeypatch.setattr(ledger, "_write_snapshot", fail_initial)
    deletion = asyncio.create_task(projects.remove(request, ledger))
    try:
        await asyncio.wait_for(preparing.wait(), timeout=5)
        assert all(projects.removal_is_preparing(item) and not item.removed_at for item in (request, revision))
        assert not begin(revision, tell=None, told=None, carrier=object(), ledger=ledger)
        assert not projects.claim_existing_build(request, page.parent, ledger)
        assert page.exists() and all(work._visible(item) for item in (request, revision))
    finally:
        release.set()
    with pytest.raises(OSError, match="could not commit deletion"):
        await deletion

    restored = RequestsOfHer(tmp_path / "requests.json")
    assert page.exists()
    for item in (request, revision):
        assert not item.removed_at and not item.removal_paths and not projects.removal_is_preparing(item)
        assert not restored.get(item.id).removed_at
    monkeypatch.setattr(ledger, "_write_snapshot", original_write)
    await projects.remove(request, ledger)
    assert not page.exists() and revision.removed_with == request.id


@pytest.mark.asyncio
async def test_interrupted_delete_is_fenced_and_retries_after_reload(ledger, tmp_path, monkeypatch):
    from core.runtime.file_write_gateway import get_file_write_gateway

    project = _project(ledger)
    root = projects.project_root(project)
    _write(root)
    gateway = get_file_write_gateway()
    real = gateway.delete_path_async

    async def interrupted(*args, **kwargs):
        raise OSError("unavailable")

    monkeypatch.setattr(gateway, "delete_path_async", interrupted)
    with pytest.raises(OSError):
        await projects.remove(project, ledger)
    assert project.removed_at and list(project.removal_paths) == [str(root)] and root.exists()

    from core.understanding.carrying_out import begin

    restored = RequestsOfHer(tmp_path / "requests.json")
    pending = restored.get(project.id)
    assert not begin(pending, tell=None, told=None)
    monkeypatch.setattr(gateway, "delete_path_async", real)
    # A partial delete can already have removed witnesses inside the directory.
    (root / "program.json").unlink()
    await projects.remove(pending, restored)
    assert not pending.removal_paths and not root.exists()


@pytest.mark.asyncio
async def test_maintenance_recovers_committed_deletion_without_an_autonomous_build(ledger, tmp_path, monkeypatch):
    from core.runtime.file_write_gateway import get_file_write_gateway

    request = _project(ledger, temporary=False)
    base = tmp_path / "programs"
    monkeypatch.setattr(projects, "_known_build_roots", lambda: (base,))
    page = _write(base / request.id)
    request.made["page"] = str(page)
    gateway = get_file_write_gateway()

    async def fail_once(*args, **kwargs):
        raise OSError("delete unavailable")

    with monkeypatch.context() as override:
        override.setattr(gateway, "delete_path_async", fail_once)
        with pytest.raises(OSError, match="unavailable"):
            await projects.remove(request, ledger)
    assert page.exists() and request.removal_paths
    restored = RequestsOfHer(tmp_path / "requests.json")
    monkeypatch.setattr("core.understanding.requests_of_her.get_requests_of_her", lambda: restored)
    runs = iter((True, False))
    monkeypatch.setattr(projects, "RETENTION_CHECK_INTERVAL_S", 0)
    await projects.maintain_project_storage(lambda: next(runs))
    assert not page.exists() and not restored.get(request.id).removal_paths


@pytest.mark.asyncio
async def test_successful_gateway_return_without_artifact_removal_leaves_work_pending(ledger, monkeypatch):
    from core.runtime.file_write_gateway import get_file_write_gateway

    project = _project(ledger)
    root = projects.project_root(project)
    _write(root)
    gateway = get_file_write_gateway()

    async def reported_success(*_args, **_kwargs):
        return True

    with monkeypatch.context() as override:
        override.setattr(gateway, "delete_path_async", reported_success)
        with pytest.raises(OSError, match="still present"):
            await projects.remove(project, ledger)
        assert root.is_dir() and work._visible(project)

    await projects.remove(project, ledger)
    assert not root.exists() and not work._visible(project)


@pytest.mark.asyncio
async def test_completed_file_removal_is_listed_as_pending_until_a_durable_receipt(ledger, tmp_path, monkeypatch):
    project = _project(ledger)
    root = projects.project_root(project)
    _write(root)
    write = ledger._write_snapshot
    committed = asyncio.Event()
    finish = asyncio.Event()

    async def interrupted_final(kept):
        row = next(row for row in kept["requests"] if row["id"] == project.id)
        if row["removed_at"] and not row["removal_paths"]:
            committed.set()
            await finish.wait()
            raise OSError("durable completion is unavailable")
        await write(kept)

    monkeypatch.setattr(ledger, "_write_snapshot", interrupted_final)
    deletion = asyncio.create_task(projects.remove(project, ledger))
    try:
        await asyncio.wait_for(committed.wait(), timeout=5)
        assert not root.exists() and work._visible(project)
    finally:
        finish.set()
    with pytest.raises(OSError, match="durable completion"):
        await deletion
    assert work._visible(project) and project.removal_paths
    restored = RequestsOfHer(tmp_path / "requests.json").get(project.id)
    assert restored is not None and restored.removal_paths == project.removal_paths

    monkeypatch.setattr(ledger, "_write_snapshot", write)
    await projects.remove(project, ledger)
    assert not work._visible(project) and not project.removal_paths


def test_slot_limit_and_storage_budget_are_admission_authority(ledger, monkeypatch):
    monkeypatch.setattr(projects, "EXPERIMENT_LIMIT", 1)
    project = _project(ledger)
    with pytest.raises(projects.ProjectConflictError, match="slots"):
        projects.require_experiment_room(ledger, new=True)
    page = _write(projects.project_root(project) / "app")
    assert projects.experiment_budget(ledger)["bytes"] > 0
    monkeypatch.setattr(projects, "EXPERIMENT_BYTES", projects.experiment_budget(ledger)["bytes"])
    with pytest.raises(projects.ProjectConflictError, match="storage"):
        projects.check_build_write(project, ledger, page, 100)


@pytest.mark.asyncio
async def test_deleting_a_project_ends_an_open_work_stream(ledger):
    from core.understanding.workbench import Work

    project = _project(ledger)
    root = projects.project_root(project)
    project.made["page"] = str(_write(root))
    (root / "program.json").write_text(json.dumps({"tried": [{"ok": True}, {"ok": False}]}))
    current = Work(project.id, project.said, kind=project.effect)
    current.state = "done"
    stream = work._as_it_goes(current, 0)
    try:
        first = await anext(stream)
        assert first.startswith("event: seen")
        assert json.loads(first.split("data: ", 1)[1])["saved_checks"] == {"passing": 1, "total": 2}
        await projects.remove(project, ledger)
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_work_catalogue_and_experiment_budget_use_one_ledger_read(ledger, monkeypatch):
    from core.understanding.workbench import Workbench

    project = _project(ledger)
    project.made["page"] = str(_write(projects.project_root(project)))
    bench = Workbench()
    monkeypatch.setattr(work, "get_workbench", lambda: bench)
    read = ledger.all
    reads = []

    def held():
        reads.append("catalogue")
        return read()

    def unexpected_get(_id):
        pytest.fail("work catalogue reopened the ledger after taking its inventory")

    monkeypatch.setattr(ledger, "all", held)
    monkeypatch.setattr(ledger, "get", unexpected_get)
    inventory = json.loads((await work.works()).body)
    assert reads == ["catalogue"]
    assert [row["id"] for row in inventory["works"]] == [project.id]
    assert inventory["experiments"]["slots"] == 1


@pytest.mark.asyncio
async def test_unavailable_disk_measurement_leaves_projects_visible_and_deletable(ledger, monkeypatch):
    monkeypatch.setattr(work, "request_access_profile", lambda _request: {"surface": "owner"})
    project = _project(ledger)
    project.stands = PARTLY
    project.project_name = "Current Lab"
    project.purpose = "Observed gain of 0.25"
    root = projects.project_root(project)
    project.made["page"] = str(_write(root))
    (root / "program.json").write_text(json.dumps({"design": {"about": "A simulation of changing currents."}}))

    def offline(_path):
        raise OSError("volume reading is unavailable")

    monkeypatch.setattr("core.runtime.disk_budget.free_space", offline)
    inventory = json.loads((await work.works()).body)
    row = next(row for row in inventory["works"] if row["id"] == project.id)
    assert row["state"] == "done" and row["progress"] == PARTLY
    assert row["name"] == "Current Lab"
    assert row["project"]["description"] == "A simulation of changing currents."
    assert row["project"]["objective"] == project.said
    assert row["project"]["purpose"] == "Observed gain of 0.25"
    assert inventory["experiments"]["bytes"] > 0
    assert inventory["experiments"]["volume_free_bytes"] is None
    with pytest.raises(projects.ProjectConflictError, match="could not measure"):
        await projects.start_experiment(ledger, "Second experiment", effect="program")

    response = await work.retention(project.id, "delete", None)
    assert response.status_code == 200 and not root.exists()


def test_storage_budget_counts_one_allocation_for_a_hard_link_across_projects(ledger):
    import os

    left, right = _project(ledger), _project(ledger)
    root = projects.experiment_root()
    left_dir, right_dir = projects.project_root(left), projects.project_root(right)
    left_dir.mkdir(parents=True)
    right_dir.mkdir()
    artifact = left_dir / "artifact"
    artifact.write_bytes(b"a" * 65536)
    os.link(artifact, right_dir / "shared-artifact")

    expected = sum(path.lstat().st_blocks for path in (root, left_dir, right_dir, artifact)) * 512
    assert projects.experiment_budget(ledger)["bytes"] == expected


def test_interrupted_storage_scan_never_admits_new_work_from_a_partial_count(ledger, monkeypatch):
    from core.runtime import file_read_gateway

    project = _project(ledger)
    _write(projects.project_root(project))
    observed = file_read_gateway.iter_stable_tree_entries

    def interrupted(*args, **kwargs):
        for entry in observed(*args, **kwargs):
            yield entry
            raise FileNotFoundError("an observed artifact disappeared")

    monkeypatch.setattr(file_read_gateway, "iter_stable_tree_entries", interrupted)
    assert projects.experiment_budget(ledger)["bytes"] is None
    assert projects.project_bytes(project) is None
    with pytest.raises(projects.ProjectConflictError, match="could not measure"):
        projects.require_experiment_room(ledger, new=True)


@pytest.mark.asyncio
async def test_cancelled_delete_keeps_file_effect_owned_through_a_retry(ledger, monkeypatch):
    from core.runtime.file_write_gateway import get_file_write_gateway

    project = _project(ledger)
    root = projects.project_root(project)
    _write(root)
    gateway = get_file_write_gateway()
    delete = gateway.delete_path_async
    entered = asyncio.Event()
    finish = asyncio.Event()
    calls = []

    async def delete_when_released(path, **kwargs):
        calls.append(path)
        entered.set()
        await finish.wait()
        return await delete(path, **kwargs)

    monkeypatch.setattr(gateway, "delete_path_async", delete_when_released)
    first = asyncio.create_task(projects.remove(project, ledger))
    await asyncio.wait_for(entered.wait(), timeout=5)
    retry = asyncio.create_task(projects.remove(project, ledger))
    try:
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done() and not retry.done()
        assert calls == [root]
        assert project.removed_at and project.removal_paths
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    await retry
    assert calls == [root]
    assert not root.exists() and not project.removal_paths


@pytest.mark.asyncio
async def test_objective_resumes_its_durable_experiment_after_interrupted_handoff(ledger, tmp_path, monkeypatch):
    from core.agency import her_objectives as objectives
    from core.agency import what_she_could_do as could
    from core.agency.her_own_time import HerOwnTime
    from core.agency.projects import Lifecycle, Milestone, ProjectLedger
    from core.understanding import requests_of_her

    path = tmp_path / "objectives.jsonl"
    objectives_ledger = ProjectLedger(path=path)
    step = Milestone(id="prototype", description="Build a small local explorer.", kind="make")
    project = objectives_ledger.propose(
        origin_drive="curiosity", thesis="Check whether the data can be explored locally.",
        acceptance_criteria=["The experiment can open without a network connection."],
        milestones=[step],
    )
    objectives_ledger.transition(project.project_id, Lifecycle.ACTIVE)
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(projects, "EXPERIMENT_LIMIT", 1)
    attempts = []

    async def interrupted(request):
        attempts.append(request.id)
        await ledger.changed(request, stands=MET)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await objectives.take_a_step(project.project_id, step.id, could.doers_of_her_objectives(HerOwnTime(), None, interrupted),
                                     ledger=objectives_ledger)

    reloaded_objectives = ProjectLedger(path=path)
    assert reloaded_objectives.get(project.project_id).milestones[0].key == ""
    reloaded_work = RequestsOfHer(tmp_path / "requests.json")
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: reloaded_work)
    request, = reloaded_work.all()
    assert request.id == attempts[0] and request.purpose == project.thesis

    result = await objectives.take_a_step(
        project.project_id, step.id, could.doers_of_her_objectives(HerOwnTime(), None, interrupted),
        ledger=reloaded_objectives,
    )
    resumed = reloaded_objectives.get(project.project_id).milestones[0]
    assert result.got == 1.0 and resumed.completed_at and resumed.key == request.id
    assert attempts == [request.id]
    assert [row.id for row in reloaded_work.all()] == [request.id]


@pytest.mark.asyncio
async def test_experiment_recovery_requires_the_same_assignment(ledger):
    first = await projects.start_experiment(
        ledger, "Build a local explorer.", effect="program", basis="objective:1", purpose="Investigate depth."
    )
    with pytest.raises(projects.ProjectConflictError):
        await projects.start_experiment(
            ledger, "Build a local explorer.", effect="program", basis="objective:1", purpose="Investigate brightness.",
            recover_existing=True,
        )
    second = await projects.start_experiment(
        ledger, "Build a local explorer.", effect="program", basis="objective:2", purpose="Investigate depth.",
        recover_existing=True,
    )
    assert first.id != second.id


@pytest.mark.asyncio
async def test_autonomous_variants_own_the_workspace_through_the_last_write(ledger, tmp_path, monkeypatch):
    from contextlib import asynccontextmanager
    from threading import Event
    from types import SimpleNamespace

    from core.making import maker
    from core.making.design import Design
    from core.rebuilding import her_build_writes
    from core.understanding import carrying_out, requests_of_her, workbench
    from core.understanding.carriers import building

    request = _project(ledger)
    folder = projects.project_root(request)
    request.made["page"] = str(_write(folder))
    bench = workbench.Workbench(tmp_path / "workbench.json")
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(building, "get_workbench", lambda: bench)
    monkeypatch.setattr(carrying_out, "get_workbench", lambda: bench)
    monkeypatch.setattr(work, "get_workbench", lambda: bench)
    monkeypatch.setattr(work, "request_access_profile", lambda _request: {"surface": "owner"})

    @asynccontextmanager
    async def browser(*, experiment):
        assert experiment == folder
        yield object()

    monkeypatch.setattr(building, "_a_browser", browser)
    design = Design(name="Test", kind="app", about="Keep an offline field.")
    monkeypatch.setattr(maker, "parts_of", lambda _folder: (design, maker.Parts(), request.said))

    async def variants(*_args, **_kwargs):
        change = SimpleNamespace(said=lambda: "Use one field", kind="field", at=(), course={}, far_from_hers=1, far_from_any=1)
        from core.making.trying import Result, Trial

        return [(change, Trial(generic=[Result("fixture check", True)]))]

    monkeypatch.setattr(maker._Maker, "what_else_it_could_be", variants)
    writing = asyncio.Event()
    commit = Event()
    loop = asyncio.get_running_loop()
    governed = her_build_writes.governed

    def wait_for_variant_write(operation, path, *args, **kwargs):
        if path.name == maker.WHAT_ELSE:
            loop.call_soon_threadsafe(writing.set)
            assert commit.wait(timeout=10)
        return governed(operation, path, *args, **kwargs)

    monkeypatch.setattr(her_build_writes, "governed", wait_for_variant_write)
    active = asyncio.create_task(building.what_else_it_could_be(request, within_s=1))
    started = asyncio.create_task(writing.wait())
    try:
        done, _ = await asyncio.wait((started, active), timeout=5, return_when=asyncio.FIRST_COMPLETED)
        if active in done:
            await active
            pytest.fail("Variant ended before writing its record.")
        assert started in done
        assert projects.project_is_busy(request)
        assert bench.get(request.id).state == "going"
        assert await building.taken_up(request, {}) is None
        assert not carrying_out.begin(request, tell=None, told=None, carrier=object(), ledger=ledger)
        for operation in ("keep", "delete"):
            with pytest.raises(work.HTTPException) as error:
                await work.retention(request.id, operation, None)
            assert error.value.status_code == 409
        request.opened_at = time.time() - 2 * projects.EXPERIMENT_LIFETIME_S
        await projects.expire(ledger)
        assert folder.is_dir() and not request.removed_at
        stopped = await work._control_work(request.id, "stop")
        assert stopped.status_code == 200 and request.stands == SET_ASIDE
        assert projects.project_is_busy(request) and bench.get(request.id).state == "going"
        active.cancel()
        await asyncio.sleep(0)
        active.cancel()
        await asyncio.sleep(0)
        assert not active.done() and projects.project_is_busy(request)
    finally:
        commit.set()
        started.cancel()
        await asyncio.gather(started, return_exceptions=True)
    with pytest.raises(asyncio.CancelledError):
        await active
    assert (folder / maker.WHAT_ELSE).is_file()
    assert bench.get(request.id).state == "stopped"
    restored = workbench.Workbench(tmp_path / "workbench.json")
    restored.load()
    assert restored.get(request.id).state == "stopped"
    assert not projects.project_is_busy(request)
    assert await building.what_else_it_could_be(request, within_s=1) is None
    await projects.expire(ledger)
    assert not folder.exists() and request.removed_at
    assert await building.what_else_it_could_be(request, within_s=1) is None


@pytest.mark.asyncio
async def test_periodic_work_snapshot_copies_the_ledger_off_the_event_loop(tmp_path, monkeypatch):
    from threading import get_ident

    ledger = RequestsOfHer(tmp_path / "requests.json")
    request = ledger.asked("Keep the working notes.", effect="record", conversation="work")
    thread_ids = []
    snapshot = ledger._snapshot

    def capture(*args, **kwargs):
        thread_ids.append(get_ident())
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(ledger, "_snapshot", capture)
    event_loop_thread = get_ident()
    await ledger.keep()
    assert len(thread_ids) == 1 and thread_ids[0] != event_loop_thread
    restored = RequestsOfHer(tmp_path / "requests.json").get(request.id)
    assert restored is not None and restored.said == request.said
