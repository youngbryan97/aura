"""A bounded instrument learns effects from SQLite and checks persisted work."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from core.cognition.finite_state_abstraction import abstract_finite_world
from core.cognition.finite_trace_acquisition import (
    PublicHistoryInstrument,
    PublicObservation,
    acquire_public_history,
)
from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation
from core.cognition.observed_task_learning import (
    ObservedTask,
    fit_observed_task_evaluator,
    replay_observed_task,
)


class _Transaction:
    """A fresh database with one attempt per exposed control in an episode."""

    def __init__(self, database: Path, record: int) -> None:
        self.database = database
        self.record = record
        self.connection: sqlite3.Connection | None = None
        self.attempts: list[tuple[str, bool]] = []
        self.commands = {
            "commit": ("COMMIT", ()),
            "defer checks": ("PRAGMA defer_foreign_keys=ON", ()),
            "write invoice": ("INSERT INTO invoice(account) VALUES (?)", (record,)),
            "write account": ("INSERT INTO account(id) VALUES (?)", (record,)),
        }

    def reset(self) -> PublicObservation:
        if self.connection is not None:
            self.connection.close()
        self.database.unlink(missing_ok=True)
        self.connection = sqlite3.connect(self.database, isolation_level=None)
        self.connection.executescript(
            "PRAGMA foreign_keys=ON;"
            "CREATE TABLE account(id INTEGER PRIMARY KEY);"
            "CREATE TABLE invoice(account INTEGER NOT NULL REFERENCES account(id));"
            "BEGIN;"
        )
        self.attempts.clear()
        return self.read()

    def read(self, *, controls: bool = False) -> PublicObservation:
        assert self.connection is not None
        tried = dict(self.attempts)
        committed = "commit" in tried
        invoice = self.connection.execute("SELECT count(*) FROM invoice").fetchone()[0]
        account = self.connection.execute("SELECT count(*) FROM account").fetchone()[0]
        body = {"record": self.record, "invoice": invoice, "account": account, "tried": tried}
        offered = [] if committed else sorted(self.commands.keys() - tried.keys())
        goal = bool(invoice and account and not self.connection.in_transaction)
        return PublicObservation(StateObservation(
            observation=json.dumps(body, separators=(",", ":"), sort_keys=True),
            legal_actions=offered if controls else None,
            terminal=(1 if goal else -1) if committed else None,
        ))

    def attempt(self, action: str) -> tuple[bool, PublicObservation]:
        assert self.connection is not None
        if action not in self.read(controls=True).reading.legal_actions:
            return False, self.read()
        sql, parameters = self.commands[action]
        try:
            self.connection.execute(sql, parameters)
        except sqlite3.IntegrityError:
            self.attempts.append((action, False))
        else:
            self.attempts.append((action, True))
        return True, self.read()

    def persisted(self) -> bool:
        with closing(sqlite3.connect(self.database)) as reader:
            rows = reader.execute(
                "SELECT account.id FROM account JOIN invoice ON account.id = invoice.account"
            ).fetchall()
        return rows == [(self.record,)]

    def instrument(self) -> PublicHistoryInstrument:
        return PublicHistoryInstrument(self.reset, self.attempt, lambda: self.read(controls=True))

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()


def _learn(port: PublicHistoryInstrument) -> tuple[ObservedTask, dict]:
    result = acquire_public_history(instrument=port, history_depth=4, observation_budget=160, transition_budget=600)
    assert result["status"] == "proved", (result["termination"], result.get("stopped_read"))
    return ObservedTask.from_trace(FiniteTraceSpec.model_validate(result["trace"])), result


def _features(sample: StateObservation) -> tuple[int, bool]:
    reading = json.loads(sample.observation)
    return reading["invoice"], "write invoice" in reading["tried"]


def test_learns_transaction_rules_and_replays_a_verified_commit(tmp_path: Path) -> None:
    from core.cognition.observed_task_learning import ObservedTaskEvaluation, evaluate_observed_task

    db = _Transaction(tmp_path / "training.sqlite", 31)
    holdout = _Transaction(tmp_path / "unseen.sqlite", 97)
    try:
        task, evidence = _learn(db.instrument())
        assert evidence["instrument_activity"]["control_reads"] > 0
        assert evidence["instrument_activity"]["accepted_actions"] > 3
        evaluator = fit_observed_task_evaluator(task, _features)
        start = holdout.reset()
        assert start.reading.observation != task.world.states[task.world.start].observation
        assert evaluator[_features(start.reading)].mean == 1
        failed = holdout.attempt("write invoice")[1]
        assert evaluator[_features(failed.reading)].mean == -1
        assert not holdout.persisted()
        completed = replay_observed_task(task, db.instrument(), db.persisted, max_actions=4)
        assert completed["status"] == "verified"
        assert completed["actions"] == ["write account", "write invoice", "commit"]
        assert db.persisted()
        unconfirmed = replay_observed_task(task, db.instrument(), lambda: False, max_actions=4)
        assert unconfirmed["reason"] == "independent_goal_unconfirmed"
        assert unconfirmed["status"] == "unresolved"
        rejected = replay_observed_task(task, holdout.instrument(), holdout.persisted, max_actions=4)
        assert rejected["reason"] == "start_observation_changed"
        assert rejected["actions"] == []
        plan_for_holdout, held_evidence = _learn(holdout.instrument())
        frozen = evaluate_observed_task(ObservedTaskEvaluation.model_validate({
            "trace": evidence["trace"], "discover_feature_fields": True,
            "holdout": {"trace": held_evidence["trace"]},
        }))
        scored = frozen["holdout"]
        assert scored["scored"] == scored["observations"] > 0
        assert scored["mean_absolute_error"] < scored["baseline_mean_absolute_error"]
        assert replay_observed_task(plan_for_holdout, holdout.instrument(), holdout.persisted, max_actions=4)[
            "status"
        ] == "verified"
    finally:
        db.close()
        holdout.close()


def test_replay_stops_before_next_action_when_a_reading_changes(tmp_path: Path) -> None:
    db = _Transaction(tmp_path / "changed.sqlite", 31)
    try:
        port = db.instrument()
        task, _ = _learn(port)

        def changed(action: str) -> tuple[bool, PublicObservation]:
            accepted, sample = port.attempt(action)
            return accepted, replace(sample, reading=sample.reading.model_copy(update={"observation": "changed"}))

        observed = replay_observed_task(task, replace(port, attempt=changed), db.persisted, max_actions=4)
        assert observed["reason"] == "action_or_observation_changed"
        assert observed["actions"] == ["write account"]
        assert not db.persisted()
    finally:
        db.close()


def test_a_browser_task_discovers_a_download_workflow_from_visible_controls(tmp_path: Path) -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    document = """<!doctype html><main>
      <p role="status"></p><div id="controls"></div>
      <script>(() => {
        const status = document.querySelector('[role=status]');
        const controls = document.querySelector('#controls');
        function phase(label, choices) {
          status.textContent = label;
          controls.replaceChildren();
          for (const [name, action] of choices) {
            const button = document.createElement('button');
            button.textContent = name;
            button.onclick = action;
            controls.append(button);
          }
        }
        function exportReport() {
          const report = new Blob(['category,total\\nallocations,19\\n'], {type: 'text/csv'});
          const link = document.createElement('a');
          link.download = 'allocation.csv';
          link.href = URL.createObjectURL(report);
          link.click();
          phase('Report exported', []);
        }
        const discard = () => phase('Draft discarded', []);
        const preview = () => phase('Report preview', [['Discard draft', discard], ['Export CSV', exportReport]]);
        const prepare = () => phase('Allocation draft', [['Discard draft', discard], ['Preview draft', preview]]);
        phase('Awaiting input', [['Close workbench', discard], ['Prepare allocations', prepare]]);
      })();</script></main>"""
    with playwright.sync_playwright() as driver:
        try:
            browser = driver.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Chromium is unavailable")
            raise
        try:
            page = browser.new_page(accept_downloads=True)
            page.route("**/*", lambda route: route.abort())

            def read(*, include_controls=False):
                output = page.get_by_role("status").inner_text(timeout=1000)
                terminal = {"Report exported": 1, "Draft discarded": -1}.get(output)
                buttons = [button.inner_text(timeout=1000) for button in page.get_by_role("button").all()
                           if button.is_visible() and button.is_enabled()]
                return PublicObservation(StateObservation(
                    observation=output, terminal=terminal,
                    legal_actions=buttons if include_controls and terminal is None else None,
                ), action_hints=tuple(buttons))

            def reset():
                page.set_content(document, timeout=3000)
                return read()

            def attempt(action):
                page.get_by_role("button", name=action, exact=True).click(timeout=1000)
                return True, read()

            instrument = PublicHistoryInstrument(reset, attempt, lambda: read(include_controls=True))
            task, report = _learn(instrument)
            assert report["instrument_activity"]["control_reads"] > 0
            assert fit_observed_task_evaluator(task, lambda reading: reading.observation)["Awaiting input"].mean == 1

            page.close()
            page = browser.new_page(accept_downloads=True)
            page.route("**/*", lambda route: route.abort())
            downloads = []
            page.on("download", lambda download: downloads.append(download))

            def check_export():
                if not downloads:
                    try:
                        page.wait_for_event("download", timeout=1000)
                    except playwright.TimeoutError:
                        return False
                if len(downloads) != 1 or downloads[0].suggested_filename != "allocation.csv":
                    return False
                artifact = tmp_path / "allocation.csv"
                downloads[0].save_as(artifact)
                return artifact.read_bytes() == b"category,total\nallocations,19\n"

            replay = replay_observed_task(task, instrument, check_export, max_actions=3)
            assert replay["status"] == "verified"
            assert replay["actions"] == ["Prepare allocations", "Preview draft", "Export CSV"]
        finally:
            browser.close()


def test_execution_uses_the_checked_snapshot_even_if_the_caller_changes_its_copy(tmp_path: Path) -> None:
    db = _Transaction(tmp_path / "mutable-input.sqlite", 31)
    try:
        port = db.instrument()
        task, _ = _learn(port)

        def reset() -> PublicObservation:
            actions = task.certificate["optimal_actions"][task.certificate["start_class"]]
            actions[:] = ["commit"]
            return port.reset()

        selected = replay_observed_task(task, replace(port, reset=reset), db.persisted, max_actions=4)
        assert selected["actions"] == ["write account", "write invoice", "commit"]
        assert selected["status"] == "verified"
        with pytest.raises(ValueError, match="did not replay"):
            replay_observed_task(task, port, db.persisted, max_actions=4)
    finally:
        db.close()


def test_a_checked_adversarial_graph_does_not_grant_control_of_another_actors_turn(tmp_path: Path) -> None:
    db = _Transaction(tmp_path / "wrong-owner.sqlite", 31)
    try:
        task, _ = _learn(db.instrument())
        world = task.world.model_copy(deep=True)
        start = world.start
        world.states[start] = world.states[start].model_copy(update={"owner": "against"})
        against = ObservedTask(world, abstract_finite_world(world))
        with pytest.raises(ValueError, match="requires control of each step"):
            replay_observed_task(against, db.instrument(), db.persisted, max_actions=4)
    finally:
        db.close()


@pytest.mark.parametrize(("branch", "read_controls", "expected_actions", "expected_status"), [
    ("accept", True, ["sample", "accept"], "verified"),
    ("adjust", True, ["sample", "adjust"], "verified"),
    ("unobserved", True, ["sample"], "unresolved"),
    ("accept", False, ["sample"], "unresolved"),
])
def test_replay_follows_only_the_measured_branch_of_an_uncertain_task(branch, read_controls, expected_actions, expected_status):
    spec = FiniteTraceSpec.model_validate({
        "start": "idle",
        "states": {
            "idle": {"observation": "awaiting sample", "legal_actions": ["sample"]},
            "accept": {"observation": "sample ready", "legal_actions": ["accept"]},
            "adjust": {"observation": "sample ready", "legal_actions": ["adjust"]},
            "done": {"observation": "measurement recorded", "terminal": 1},
        },
        "observations": [
            {"before": "idle", "action": "sample", "after": "accept"},
            {"before": "idle", "action": "sample", "after": "adjust"},
            {"before": "accept", "action": "accept", "after": "done"},
            {"before": "adjust", "action": "adjust", "after": "done"},
        ],
        "outcome_inventories": [{"state": "idle", "action": "sample", "successors": ["accept", "adjust"]}],
    })
    task = ObservedTask.from_trace(spec)
    attempts = []

    def reset():
        return PublicObservation(spec.states["idle"])

    def attempt(action):
        attempts.append(action)
        if action != "sample":
            assert action == branch
            return True, PublicObservation(spec.states["done"])
        if branch == "unobserved":
            return True, PublicObservation(StateObservation(observation="unrecognized sample"))
        return True, PublicObservation(StateObservation(observation="sample ready"))

    def controls():
        return PublicObservation(spec.states[branch])

    port = PublicHistoryInstrument(reset, attempt, controls if read_controls else None)
    assert replay_observed_task(task, port, lambda: False, max_actions=1)["reason"] == "no_bounded_winning_policy"
    assert not attempts
    receipt = replay_observed_task(task, port, lambda: attempts == ["sample", branch], max_actions=2)
    assert receipt["status"] == expected_status
    assert receipt["actions"] == attempts == expected_actions
    if expected_status == "verified":
        assert receipt["resolved_outcomes"] == [{"before": "idle", "action": "sample", "after": branch}]
    fitted = fit_observed_task_evaluator(task, lambda reading: reading.observation)
    assert set(fitted) == {"awaiting sample", "sample ready"}


@pytest.mark.asyncio
async def test_observed_task_evaluation_can_run_as_a_native_problem(tmp_path: Path) -> None:
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, work_out_native_problem

    db = _Transaction(tmp_path / "evaluation.sqlite", 31)
    try:
        _, training = _learn(db.instrument())
    finally:
        db.close()
    categories = {
        raw["observation"]: str(_features(StateObservation.model_validate(raw)))
        for raw in training["trace"]["states"].values() if raw["terminal"] is None
    }
    request = {
        "schema": "aura.native_problem.v1", "backend": "observed task evaluation",
        "inputs": {"trace": training["trace"], "feature_classes": categories,
                   "estimate": ["(0, False)", "(0, True)", "outside observed support"]},
    }
    answer = await work_out_native_problem(json.dumps(request), max_chars=OBSERVED_PROBLEM_CHARS, within_s=8)
    assert answer is not None and answer.complete
    assert answer.receipt["worker_evidence"]["estimates"] == {
        "(0, False)": {"mean": 1.0, "samples": 4},
        "(0, True)": {"mean": -1.0, "samples": 4},
        "outside observed support": None,
    }
    assert "has no fitted estimate" in answer.text


def test_replay_requires_an_unambiguous_current_control_inventory(tmp_path: Path) -> None:
    db = _Transaction(tmp_path / "control-inventory.sqlite", 31)
    try:
        port = db.instrument()
        task, _ = _learn(port)
        missing = replay_observed_task(task, replace(port, read_controls=None), db.persisted, max_actions=4)
        assert missing["actions"] == [] and missing["reason"] == "start_observation_changed"

        def read_duplicate() -> PublicObservation:
            sample = db.read(controls=True)
            choices = sample.reading.legal_actions
            assert choices
            return replace(sample, reading=sample.reading.model_copy(update={"legal_actions": [*choices, choices[0]]}))

        ambiguous = replay_observed_task(task, replace(port, read_controls=read_duplicate), db.persisted, max_actions=4)
        assert ambiguous["actions"] == [] and ambiguous["reason"] == "start_observation_changed"
    finally:
        db.close()


def test_symbolic_outcomes_bound_an_independently_observed_sqlite_task(tmp_path: Path) -> None:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld,
        abstract_finite_outcomes,
    )

    path = tmp_path / "classes.sqlite"
    source = FiniteObservationWorld.model_validate({"start": "expression", "states": {
        "expression": {"observation": "x - x", "transitions": {"cancel": "zero"}},
        "zero": {"observation": "0", "terminal": 1},
    }})
    abstract_finite_outcomes(source, memory=FiniteOutcomeMemory(path))
    db = _Transaction(tmp_path / "target.sqlite", 719)
    try:
        baseline, trials = _learn(db.instrument())
        memory = FiniteOutcomeMemory(path)
        task = ObservedTask.from_trace(FiniteTraceSpec.model_validate(trials["trace"]), memory=memory)
        assert 0 < memory.reused_decisions < task.certificate["classes"]
        assert baseline.certificate == task.certificate
        checked = replay_observed_task(task, db.instrument(), db.persisted, max_actions=4)
        assert checked["status"] == "verified" and db.persisted()
    finally:
        db.close()


def _ambiguous_trial(*, bridge: bool = True) -> FiniteTraceSpec:
    rows = {
        "idle": ("waiting", {"sample": "left"}),
        "left": ("same sample", {"choose left": "goal", "choose right": "lost"}),
        "right": ("same sample", {"choose left": "lost", "choose right": "goal"}),
    }
    if bridge:
        for name in ("left", "right"):
            rows[name][1]["stabilize"] = "buffer"
        rows["buffer"] = ("stable sample", {"commit": "goal"})
    return FiniteTraceSpec.model_validate({
        "start": "idle",
        "states": {
            **{name: {"observation": text, "legal_actions": list(actions)} for name, (text, actions) in rows.items()},
            "goal": {"observation": "committed", "terminal": 1},
            "lost": {"observation": "failed", "terminal": -1},
        },
        "observations": [
            {"before": name, "action": action, "after": destination}
            for name, (_, actions) in rows.items() for action, destination in actions.items()
        ] + [{"before": "idle", "action": "sample", "after": "right"}],
        "outcome_inventories": [{"state": "idle", "action": "sample", "successors": ["left", "right"]}],
    })


@pytest.mark.parametrize("branch", ("left", "right"))
def test_policy_chooses_a_slower_action_that_works_for_every_state_with_the_same_reading(branch):
    trace = _ambiguous_trial()
    task = ObservedTask.from_trace(trace)
    actions = []

    def attempt(action):
        actions.append(action)
        return True, PublicObservation(trace.states[{"sample": branch, "stabilize": "buffer", "commit": "goal"}[action]])

    port = PublicHistoryInstrument(lambda: PublicObservation(trace.states["idle"]), attempt)
    short = replay_observed_task(task, port, lambda: False, max_actions=2)
    assert short["reason"] == "no_bounded_winning_policy" and not actions
    checked = replay_observed_task(task, port, lambda: actions[-1] == "commit", max_actions=3)
    assert checked["status"] == "verified" and checked["actions"] == ["sample", "stabilize", "commit"]
    assert "resolved_outcomes" not in checked
    assert checked["possible_outcomes"] == [
        {"before": ["idle"], "action": "sample", "after": ["left", "right"]},
        {"before": ["left", "right"], "action": "stabilize", "after": ["buffer"]},
    ]


def test_perfect_information_win_does_not_authorize_actions_under_ambiguous_readings():
    task = ObservedTask.from_trace(_ambiguous_trial(bridge=False))

    def unexpected(*args):
        pytest.fail("a task without an observable winning policy touched the instrument")

    checked = replay_observed_task(task, PublicHistoryInstrument(unexpected, unexpected), unexpected, max_actions=8)
    assert checked["reason"] == "no_observation_compatible_winning_policy"
    assert checked["actions"] == []


@pytest.mark.asyncio
async def test_native_evaluator_checks_the_policy_against_indistinguishable_states():
    from core.agency.autonomous_task_engine import AutonomousTaskEngine
    from core.cognition.native_problem import work_out_native_problem
    from core.runtime.chat_delivery_journal import canonical_request_hash

    trace = _ambiguous_trial()
    request = json.dumps({
        "schema": "aura.native_problem.v1", "backend": "observed task evaluation",
        "inputs": {"trace": trace.model_dump(mode="json"), "check_replay_policy": True,
                   "feature_classes": {row.observation: "observed" for row in trace.states.values()
                                       if row.terminal is None}, "estimate": ["observed"]},
    })
    answer = await work_out_native_problem(request, within_s=8)
    assert answer is not None and answer.complete
    assert answer.receipt["worker_evidence"]["replay_policy"] == {
        "status": "proved", "worst_case_actions": 3, "initial_action": "sample",
    }
    check = AutonomousTaskEngine._checked_computation_receipt
    retained = {"summary": answer.text, "computation_receipt": json.loads(json.dumps(answer.receipt))}
    assert check(retained, request)
    assert not check({**retained, "summary": "A single action always succeeds."}, request)

    receipt = retained["computation_receipt"]
    receipt.pop("receipt_sha256")
    method = receipt["method"]
    receipt["method"] = "A single action always succeeds."
    receipt["receipt_sha256"] = canonical_request_hash(receipt)
    assert not check({"computation_receipt": receipt}, request)

    receipt.pop("receipt_sha256")
    receipt["method"] = method
    evidence = receipt["worker_evidence"]
    evidence.pop("receipt_sha256")
    evidence["replay_policy"]["worst_case_actions"] = 1
    evidence["receipt_sha256"] = canonical_request_hash(evidence)
    receipt["receipt_sha256"] = canonical_request_hash(receipt)
    assert not check(retained, request)


@pytest.mark.asyncio
async def test_held_out_evaluator_delivers_a_bound_result_to_the_active_owner(tmp_path, monkeypatch):
    from hashlib import sha256
    from unittest.mock import AsyncMock

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_preflight
    from interface.routes.chat_floor_analysis import run_explicit_native_problem

    databases = [_Transaction(tmp_path / f"chat-{i}.sqlite", i) for i in (31, 63, 97)]
    try:
        training, additional, holdout = [_learn(db.instrument())[1]["trace"] for db in databases]
    finally:
        for db in databases:
            db.close()
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "observed task evaluation",
                          "inputs": {"trace": training, "holdout": {"trace": holdout},
                                     "additional_training": [additional],
                                     "discover_feature_fields": True}})
    logged = AsyncMock()
    monkeypatch.setattr(chat_preflight, "_log_exchange", logged)
    session = "observed-evaluator"
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id=session, turn_id=turn.turn_id):
        with bind_shared_past_scope(SharedPastScope("other-session", "owner", "owner")):
            assert await run_explicit_native_problem(request) is None
        with bind_shared_past_scope(SharedPastScope(session, "owner", "owner")):
            reply = await run_explicit_native_problem(request)
    assert reply is not None
    delivered = json.loads(reply.body)
    assert delivered["status"] == "native_problem_checked"
    assert delivered["live_turn_contract"]["semantic_completion_satisfied"]
    assert not delivered["live_turn_contract"]["model_generation_used"]
    assert "Scored " in delivered["response"] and "held-out observations" in delivered["response"]
    assert "Leaving each of 2 training traces out" in delivered["response"]
    logged.assert_awaited_once()
    assert logged.await_args.args == (request, delivered["response"])
    evidence, = (row["payload"] for row in turn.receipts() if row["kind"] == "observed_native_problem")
    assert evidence["complete"] and evidence["observation_sha256"] == sha256(request.encode()).hexdigest()


@pytest.mark.asyncio
async def test_native_evaluator_scores_held_out_sqlite_readings_and_keeps_unsupported_classes_open(tmp_path):
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, work_out_native_problem

    first = _Transaction(tmp_path / "training.sqlite", 31)
    second = _Transaction(tmp_path / "holdout.sqlite", 97)
    try:
        traces = [_learn(db.instrument())[1]["trace"] for db in (first, second)]
    finally:
        first.close()
        second.close()

    def project(trace):
        return {
            observation: str(_features(StateObservation.model_validate(row)))
            for row in trace["states"].values() if row["terminal"] is None
            for observation in (row["observation"],)
        }

    training = project(traces[0])
    held = project(traces[1])
    held[next(iter(held))] = "new class"
    request = {"schema": "aura.native_problem.v1", "backend": "observed task evaluation", "inputs": {
        "trace": traces[0], "feature_classes": training, "estimate": ["new class"],
        "holdout": {"trace": traces[1], "feature_classes": held},
    }}
    result = await work_out_native_problem(json.dumps(request), max_chars=OBSERVED_PROBLEM_CHARS, within_s=8)
    assert result is not None and result.complete
    evidence = result.receipt["worker_evidence"]
    assert evidence["estimates"] == {"new class": None}
    measured = evidence["holdout"]
    assert 0 < measured["scored"] < measured["observations"]
    assert measured["unsupported_classes"] == ["new class"]
    assert measured["certificate_sha256"] != evidence["source_certificate_sha256"]
    assert measured["mean_absolute_error"] < measured["baseline_mean_absolute_error"]

    request["inputs"]["holdout"] = {"trace": traces[0], "feature_classes": training}
    leaked = await work_out_native_problem(json.dumps(request), max_chars=OBSERVED_PROBLEM_CHARS, within_s=8)
    assert leaked is not None and not leaked.complete and "absent from training" in leaked.text


@pytest.mark.asyncio
async def test_native_evaluator_applies_the_same_measured_fields_to_both_sqlite_traces(tmp_path):
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, work_out_native_problem

    databases = [_Transaction(tmp_path / f"{i}.sqlite", i) for i in (31, 97)]
    try:
        first, second = [_learn(db.instrument())[1]["trace"] for db in databases]
    finally:
        for db in databases:
            db.close()
    request = {"schema": "aura.native_problem.v1", "backend": "observed task evaluation", "inputs": {
        "trace": first, "feature_fields": [["invoice"], ["account"]], "holdout": {"trace": second},
    }}
    async def read():
        reply = await work_out_native_problem(json.dumps(request), within_s=8, max_chars=OBSERVED_PROBLEM_CHARS)
        assert reply is not None
        return reply

    done = await read()
    assert done.complete
    evidence = done.receipt["worker_evidence"]
    assert evidence["feature_fields"] == [["invoice"], ["account"]]
    assert evidence["fitted_classes"] == len(evidence["estimates"]) == 4
    assert evidence["holdout"]["scored"] == evidence["holdout"]["observations"]
    assert evidence["holdout"]["mean_absolute_error"] < evidence["holdout"]["baseline_mean_absolute_error"]
    request["inputs"]["feature_fields"] = [["missing"]]
    invalid = await read()
    assert not invalid.complete and "select bounded scalars" in invalid.text

    del request["inputs"]["feature_fields"]
    request["inputs"]["discover_feature_fields"] = True
    inferred = await read()
    assert inferred.complete
    checked = inferred.receipt["worker_evidence"]
    assert ["record"] not in checked["feature_fields"]
    assert checked["projection_discovery"]["candidate_projections"] >= 2
    assert checked["holdout"]["scored"] == checked["holdout"]["observations"]
    assert checked["holdout"]["mean_absolute_error"] < checked["holdout"]["baseline_mean_absolute_error"]


def test_field_discovery_rejects_unique_identifiers_and_holdout_reformatting():
    from core.cognition.observed_task_learning import ObservedTaskEvaluation, evaluate_observed_task

    trace = _ambiguous_trial()
    for name, state in trace.states.items():
        trace.states[name] = state.model_copy(update={
            "observation": json.dumps({"unique": name, "constant": True}),
        })
    with pytest.raises(ValueError, match="no supported field projection"):
        evaluate_observed_task(ObservedTaskEvaluation(trace=trace, discover_feature_fields=True))

    reformatted = trace.model_copy(deep=True)
    for name, state in reformatted.states.items():
        reformatted.states[name] = state.model_copy(update={
            "observation": json.dumps(json.loads(state.observation), sort_keys=True, separators=(",", ":")),
        })
    with pytest.raises(ValueError, match="absent from training"):
        evaluate_observed_task(ObservedTaskEvaluation.model_validate({
            "trace": trace, "feature_fields": [["constant"]], "holdout": {"trace": reformatted},
        }))
    with pytest.raises(ValueError, match="training traces must use distinct"):
        evaluate_observed_task(ObservedTaskEvaluation(
            trace=trace, additional_training=[reformatted], discover_feature_fields=True,
        ))


def test_projection_requires_support_and_checks_each_training_trace():
    from core.cognition.observed_task_learning import (
        ObservedTaskEvaluation,
        ObservedTaskProjection,
        describe_observed_task_evaluation,
        evaluate_observed_task,
    )

    def trial(name, winning, losing):
        # The route, training-only proxy and reading identity change
        # between trials. Only the measured signal can transfer.
        routes = {
            "start": {f"try {i}": f"branch {i}" for i in range(winning + losing)},
            **{f"branch {i}": {f"{name} operation": "success" if i < winning else "fail"}
               for i in range(winning + losing)},
        }
        states = {}
        for i, (state, actions) in enumerate(routes.items()):
            supported = i <= winning
            reading = json.dumps({"signal": supported, "proxy": supported if name == "calibration" else not supported,
                                  "label": f"{name} {i}"})
            states[state] = StateObservation(observation=reading, legal_actions=list(actions))
        states["success"] = StateObservation(observation="finished", terminal=1)
        states["fail"] = StateObservation(observation="stopped", terminal=-1)
        return FiniteTraceSpec.model_validate({
            "start": "start", "states": states,
            "observations": [{"before": state, "action": action, "after": target}
                             for state, actions in routes.items() for action, target in actions.items()],
        })

    training = trial("calibration", 2, 2)
    second = trial("inspection", 2, 3)
    holdout = trial("translation", 1, 3)
    request = ObservedTaskEvaluation(
        trace=training, additional_training=[second], discover_feature_fields=True,
        holdout=ObservedTaskProjection(trace=holdout),
    )
    result = evaluate_observed_task(request)
    assert result["feature_fields"] == [["signal"]]
    _, _, summary = describe_observed_task_evaluation(result)
    assert 'For "signal" = false, the mean outcome was -1 across 5 observations.' in summary
    assert 'For "signal" = true, the mean outcome was 1 across 6 observations.' in summary
    assert 'Training selected "signal"' in summary
    assert "[[" not in summary
    assert len(set(result["training_certificates"])) == 2
    assert [fold["observations"] for fold in result["projection_discovery"]["leave_trace_out"]] == [5, 6]
    assert all(fold["mean_absolute_error"] == 0 < fold["baseline_mean_absolute_error"]
               for fold in result["projection_discovery"]["leave_trace_out"])
    assert result["holdout"]["observations"] == result["holdout"]["scored"] == 5
    assert result["holdout"]["mean_absolute_error"] == 0
    with pytest.raises(ValueError, match="absent from training"):
        evaluate_observed_task(request.model_copy(update={"holdout": ObservedTaskProjection(trace=second)}))

    # Reverse the relationship inside the second trace. Per-trace checks
    # prevent a large or easier trace from concealing the regression.
    for state, row in second.states.items():
        if row.terminal is None:
            reading = json.loads(row.observation)
            reading["signal"] = not reading["signal"]
            reading["proxy"] = reading["signal"]
            second.states[state] = row.model_copy(update={"observation": json.dumps(reading)})
    with pytest.raises(ValueError, match="no supported field projection"):
        evaluate_observed_task(request)


def test_holdout_scores_known_fields_without_guessing_at_missing_readings():
    from core.cognition.observed_task_learning import (
        ObservedTaskEvaluation,
        ObservedTaskProjection,
        describe_observed_task_evaluation,
        evaluate_observed_task,
    )

    training, holdout = _ambiguous_trial(), _ambiguous_trial()
    for name, state in training.states.items():
        observed = {"trial": "training", "point": name, "signal": None if name == "idle" else True}
        training.states[name] = state.model_copy(update={"observation": json.dumps(observed)})
        observed["trial"] = "holdout"
        if name == "buffer":
            del observed["signal"]
        holdout.states[name] = state.model_copy(update={"observation": json.dumps(observed)})

    result = evaluate_observed_task(ObservedTaskEvaluation(
        trace=training, feature_fields=[["signal"]], holdout=ObservedTaskProjection(trace=holdout),
    ))
    assert result["estimates"]["[null]"]["samples"] == 1
    scored = result["holdout"]
    assert scored["missing_feature_observations"] == 1
    assert scored["scored"] == scored["observations"] - 1
    assert scored["unsupported_classes"] == []
    assert "missing from 1 held-out observation" in describe_observed_task_evaluation(result)[2]

    with pytest.raises(ValueError, match="select bounded scalars"):
        evaluate_observed_task(ObservedTaskEvaluation(trace=holdout, feature_fields=[["signal"]]))


def _task_with_measured_margin(domain, accepted, rejected):
    outcomes = [(value, "satisfied") for value in accepted] + [(value, "failed") for value in rejected]
    branches = [f"{domain} {index}" for index in range(len(outcomes))]
    states = {
        domain: StateObservation(
            observation=json.dumps({"prior": domain, "measure": {"margin": 10}}), legal_actions=branches,
        ),
        "satisfied": StateObservation(observation="target reached", terminal=1),
        "failed": StateObservation(observation="target missed", terminal=-1),
    }
    observations = []
    operation = f"{domain} operation"
    for branch, (value, outcome) in zip(branches, outcomes, strict=True):
        states[branch] = StateObservation(
            observation=json.dumps({"prior": branch, "measure": {"margin": value}}), legal_actions=[operation],
        )
        observations.extend((
            {"before": domain, "action": branch, "after": branch},
            {"before": branch, "action": operation, "after": outcome},
        ))
    return FiniteTraceSpec.model_validate({"start": domain, "states": states, "observations": observations})


def _numeric_margin_trial():
    from core.cognition.observed_task_learning import ObservedTaskEvaluation, ObservedTaskProjection

    task = _task_with_measured_margin
    return ObservedTaskEvaluation(
        trace=task("cure", [11, 14], [1, 4]), additional_training=[task("test load", [12, 15], [2, 5])],
        discover_feature_fields=True,
        holdout=ObservedTaskProjection(trace=task("route survey", [10.5, 13.2], [3.4, 1.9, 0, "unmeasured"])),
    )


def test_fitted_numeric_projection_transfers_to_unseen_measurements_and_actions():
    from core.cognition.observed_task_learning import describe_observed_task_evaluation, evaluate_observed_task

    spec = _numeric_margin_trial()
    result = evaluate_observed_task(spec)
    assert result["feature_fields"] == [["measure", "margin"]]
    assert result["numeric_projection"] == {"split": "15/2", "range": ["1", "15"]}
    folds = result["projection_discovery"]["leave_trace_out"]
    assert [fold["in_range_observations"] for fold in folds] == [4, 4]
    assert [fold["mean_absolute_error"] for fold in folds] == pytest.approx([0.24, 0.16])
    assert all(fold["mean_absolute_error"] < fold["baseline_mean_absolute_error"] for fold in folds)
    validation = result["holdout"]
    assert validation["scored"] == 5 and validation["observations"] == 7
    assert validation["missing_feature_observations"] == 1
    assert validation["unsupported_classes"] == ["outside the measured numeric range"]
    assert validation["mean_absolute_error"] == 0 < validation["baseline_mean_absolute_error"]
    assert '"measure" → "margin" > 15/2' in describe_observed_task_evaluation(result)[2]

    incompatible = _task_with_measured_margin("reversed outcome relation", [2.5, 3], [12.5, 13])
    with pytest.raises(ValueError, match="no supported field projection"):
        evaluate_observed_task(spec.model_copy(update={"additional_training": [incompatible]}))


def test_numeric_projection_cannot_gain_cross_trace_credit_outside_measured_ranges():
    from fractions import Fraction

    from core.cognition.observed_task_numeric_projection import fit_checked_numeric_projection

    values = {"high a": Fraction(40), "high b": Fraction(41), "low a": Fraction(2), "low b": Fraction(3)}
    # The first fold's low readings cannot establish the second fold's high
    # range, even if a training-only bin boundary would classify them.
    assert fit_checked_numeric_projection(
        ("reading",), values, [{"high a": (1,), "high b": (1,)}, {"low a": (-1,), "low b": (-1,)}],
    ) is None


@pytest.mark.asyncio
async def test_native_evaluator_preserves_the_measured_numeric_range():
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, work_out_native_problem
    from core.cognition.observed_task_learning import evaluate_observed_task
    from core.cognition.worked_apart import passes_required_replay
    from core.runtime.chat_delivery_journal import canonical_request_hash

    spec = _numeric_margin_trial()
    backend = "observed task evaluation"
    inputs = spec.model_dump(mode="json")
    native = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs,
    }), max_chars=OBSERVED_PROBLEM_CHARS, within_s=8)
    assert native is not None and native.complete
    assert native.receipt["worker_evidence"] == evaluate_observed_task(spec)
    receipt = native.receipt
    original = (receipt["asked"], receipt["answer"], receipt["method"], receipt["worker_evidence"])
    assert passes_required_replay(backend, inputs, original)
    forged = {**original[3], "holdout": {**original[3]["holdout"], "scored": 7}}
    forged["receipt_sha256"] = canonical_request_hash({key: value for key, value in forged.items() if key != "receipt_sha256"})
    assert not passes_required_replay(backend, inputs, (*original[:3], forged))


def test_two_small_proofs_survive_unrelated_work_and_compose_into_a_new_observed_world(tmp_path):
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_state_abstraction import FiniteObservationWorld, abstract_finite_outcomes, recheck_finite_outcomes

    path = tmp_path / "reusable-classes.sqlite3"

    def single(owner, outcome, name):
        return FiniteObservationWorld.model_validate({"start": name, "states": {
            name: {"observation": name, "owner": owner, "transitions": {"choose": "end"}},
            "end": {"observation": "settled", "terminal": outcome},
        }})

    def remember(world, owner="same-owner"):
        memory = FiniteOutcomeMemory(path, scope=owner)
        assert abstract_finite_outcomes(world, memory=memory)["status"] == "proved"
        assert memory.retained

    remember(single("hers", 1, "cancel terms"))
    remember(single("against", -1, "rejected shipment"))
    for owner, outcome, name in (
        ("hers", -1, "missed alignment"), ("hers", 0, "same frame"),
        ("against", 0, "held update"), ("against", 1, "duplicate accepted"),
        ("hers", 0, "read only"),
    ):
        remember(single(owner, outcome, name))

    # Newest-family lookup used to discard both useful sources before
    # comparing their structures. Each intervening family is distinct.
    for length in range(1, 16):
        states = {f"check-{i}": {
            "observation": "unrelated",
            "owner": "against",
            "transitions": {"advance": f"check-{i + 1}"},
        } for i in range(length)}
        states[f"check-{length}"] = {"observation": "settled", "terminal": 0}
        other = FiniteObservationWorld.model_validate({"start": "check-0", "states": states})
        new_store = FiniteOutcomeMemory(path, scope="same-owner")
        new_store.keep(other, abstract_finite_outcomes(other))
        assert new_store.retained

    target = FiniteObservationWorld.model_validate({"start": "prepare", "states": {
        "prepare": {"observation": "waiting", "transitions": {"open": "commit", "retry": "decline"}},
        "commit": {"observation": "can commit", "transitions": {"save": "complete"}},
        "decline": {"observation": "other party may withhold", "owner": "against",
                    "transitions": {"stop": "aborted"}},
        "complete": {"observation": "saved", "terminal": 1},
        "aborted": {"observation": "refused", "terminal": -1},
    }})
    expected = abstract_finite_outcomes(target)
    restored = FiniteOutcomeMemory(path, scope="same-owner")
    actual = abstract_finite_outcomes(target, memory=restored)
    assert restored.reused_decisions == 2
    assert actual == expected and recheck_finite_outcomes(target, actual)

    foreign = FiniteOutcomeMemory(path, scope="another-owner")
    assert abstract_finite_outcomes(target, memory=foreign) == expected
    assert foreign.reused_decisions == 0
