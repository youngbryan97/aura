"""Behavioral contracts for the canonical consequential-action transaction."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


class _FakeWill:
    def __init__(self) -> None:
        self.decisions: list[dict[str, Any]] = []
        self.outcomes: list[tuple[str, Any]] = []

    def decide(self, **kwargs: Any) -> Any:
        from core.governance.will import WillDecision, WillOutcome

        self.decisions.append(dict(kwargs))
        return WillDecision(
            receipt_id=f"will-test-{len(self.decisions)}",
            outcome=WillOutcome.PROCEED,
            domain=kwargs["domain"],
            reason="test_approved",
            source=str(kwargs.get("source") or "test"),
        )

    def record_outcome(self, receipt_id: str, outcome: Any) -> None:
        self.outcomes.append((receipt_id, outcome))


@pytest.fixture
def action_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    import core.runtime.action_executor as executor
    from core.runtime.post_action_receipt import PostActionReceiptStore

    fake_will = _FakeWill()
    body = SimpleNamespace(snapshot=lambda: None)
    welfare = SimpleNamespace(last_outputs=None)
    store = PostActionReceiptStore(tmp_path / "post_action.jsonl")

    monkeypatch.setattr(executor, "get_will", lambda: fake_will)
    monkeypatch.setattr(executor.BodyStateService, "get", classmethod(lambda _cls: body))
    monkeypatch.setattr(executor.WelfareState, "get", classmethod(lambda _cls: welfare))
    monkeypatch.setattr(executor, "get_post_action_receipt_store", lambda: store)
    return executor, fake_will, store


@pytest.mark.asyncio
async def test_file_write_requires_readback_and_emits_complete_causal_receipt(
    action_runtime: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.agency.autonomous_task_engine import AutonomousTaskEngine, TaskStep
    from core.being.self_ownership import assess_ownership
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    executor, fake_will, store = action_runtime
    target = tmp_path / "artifact.txt"

    turn = TurnOutcome(origin="effect_test")
    with bind_turn(turn):
        before = assess_ownership(intended_action="write", predicted_outcome="written", actual_outcome="written")
        result = await executor.ActionExecutor.execute(
            domain="file_write",
            action_name="write_artifact",
            params={"path": str(target), "text": "verified body"},
            source="effect_test",
            action_id="action-file-write-1",
        )
        after = assess_ownership(intended_action="write", predicted_outcome="absent", actual_outcome="present")
    assert before.attribution == after.attribution == "unobserved"
    assert before.predicted_action_match is after.predicted_action_match is None
    assert (before.verified_executions, after.verified_executions) == (0, 1)
    assert assess_ownership().verified_executions == 0

    assert target.read_text(encoding="utf-8") == "verified body"
    assert result["ok"] is True
    assert result["status"] == "success_verified"
    assert result["transport_succeeded"] is True
    assert result["effect_verified"] is True
    assert result["welfare_transaction_completed"] is True
    assert result["receipt_persisted"] is True
    assert result["manual_reconciliation_required"] is False
    assert result["retry_safe"] is False
    assert result["action_id"] == "action-file-write-1"
    assert result["request_digest"].startswith("sha256:")
    assert len(fake_will.decisions) == 1
    assert len(fake_will.outcomes) == 1

    receipt = store.get_receipt(result["post_action_receipt_id"])
    assert receipt is not None
    assert receipt.action_id == result["action_id"]
    assert receipt.request_digest == result["request_digest"]
    assert receipt.domain == "file_write"
    assert receipt.transport_succeeded is True
    assert receipt.effect_verified is True
    assert receipt.welfare_transaction_completed is True
    turn.record_verified_execution(receipt)
    turn.record_verified_execution(replace(receipt, receipt_id="unverified", effect_verified=False))
    assert turn.verified_execution_count() == 1
    monkeypatch.setattr("core.runtime.post_action_receipt.get_post_action_receipt_store", lambda: store)
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    step = TaskStep(step_id="write", description="Write the artifact", tool="file_operation", args={},
                    success_criterion="the file contains the requested bytes")
    assert await engine._verify_step(step, result)
    assert not await engine._verify_step(step, {**result, "request_digest": "different request"})


@pytest.mark.asyncio
async def test_directory_creation_uses_receipted_file_transaction(
    action_runtime: Any,
    tmp_path: Path,
) -> None:
    executor, _fake_will, store = action_runtime
    target = tmp_path / "screenshots"

    result = await executor.ActionExecutor.execute(
        domain="file_write",
        action_name="ensure_screenshot_directory",
        params={"path": str(target), "op": "ensure_directory"},
        source="effect_test",
    )

    assert target.is_dir()
    assert result["ok"] is True
    assert result["effect_verified"] is True
    assert result["receipt_persisted"] is True
    assert result["directory_created"] is True
    receipt = store.get_receipt(result["post_action_receipt_id"])
    assert receipt is not None
    assert receipt.domain == "file_write"


@pytest.mark.asyncio
async def test_malformed_file_action_fails_before_dispatch_but_is_receipted(
    action_runtime: Any,
) -> None:
    executor, _fake_will, store = action_runtime

    result = await executor.ActionExecutor.execute(
        domain="file_write",
        action_name="missing_path",
        params={"text": "must not write"},
        source="effect_test",
    )

    assert result["ok"] is False
    assert result["transport_succeeded"] is False
    assert result["effect_verified"] is False
    assert result["status"] == "failed_recoverable"
    assert result["receipt_persisted"] is True
    assert "file action path" in result["error"]
    receipt = store.get_receipt(result["post_action_receipt_id"])
    assert receipt is not None and receipt.actual_outcome == "failure"


@pytest.mark.asyncio
async def test_desktop_transport_success_is_not_completion_without_observed_effect(
    action_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.agency.autonomous_task_engine import AutonomousTaskEngine, TaskStep

    executor, _fake_will, store = action_runtime

    class Gateway:
        async def run_applescript_async(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "exit_code": 0, "stdout": "fired", "stderr": ""}

    monkeypatch.setattr(executor, "get_desktop_action_gateway", lambda: Gateway())
    result = await executor.ActionExecutor.execute(
        domain="environment_action",
        action_name="focus_window",
        params={"script": "tell application \"Finder\" to activate"},
        source="effect_test",
    )

    assert result["transport_succeeded"] is True
    assert result["effect_verified"] is False
    assert result["ok"] is False
    assert result["status"] == "partial_success"
    assert result["manual_reconciliation_required"] is True
    assert result["retry_safe"] is False
    receipt = store.get_receipt(result["post_action_receipt_id"])
    assert receipt is not None and receipt.actual_outcome == "partial"
    monkeypatch.setattr("core.runtime.post_action_receipt.get_post_action_receipt_store", lambda: store)
    engine = AutonomousTaskEngine.__new__(AutonomousTaskEngine)
    step = TaskStep(step_id="focus", description="Focus the window", tool="computer_use", args={},
                    success_criterion="the requested window is in front")
    assert not await engine._verify_step(step, {**result, "ok": True, "verified": True})


@pytest.mark.asyncio
async def test_custom_verifier_must_supply_evidence_and_receives_full_context(
    action_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor, _fake_will, _store = action_runtime

    class Gateway:
        async def run_applescript_async(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "exit_code": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(executor, "get_desktop_action_gateway", lambda: Gateway())

    async def bare_claim(context: dict[str, Any]) -> dict[str, Any]:
        assert context["domain"] == "external_action"
        assert context["params"]["script"] == "do something"
        assert context["result"]["ok"] is True
        return {"effect_verified": True}

    rejected = await executor.ActionExecutor.execute(
        domain="external_action",
        action_name="bare_claim",
        params={"script": "do something"},
        effect_verifier=bare_claim,
        source="effect_test",
    )
    assert rejected["effect_verified"] is False
    assert rejected["verification_evidence"]["custom_verifier"]["error"] == (
        "verifier_evidence_missing"
    )

    async def empty_evidence(_context: dict[str, Any]) -> dict[str, Any]:
        return {"effect_verified": True, "evidence": {}}

    still_rejected = await executor.ActionExecutor.execute(
        domain="external_action",
        action_name="empty_evidence",
        params={"script": "do something"},
        effect_verifier=empty_evidence,
        source="effect_test",
    )
    assert still_rejected["effect_verified"] is False

    async def observed(context: dict[str, Any]) -> dict[str, Any]:
        return {
            "effect_verified": context["result"]["exit_code"] == 0,
            "observed_state": {"frontmost_app": "Finder"},
        }

    accepted = await executor.ActionExecutor.execute(
        domain="external_action",
        action_name="observed_effect",
        params={"script": "do something"},
        effect_verifier=observed,
        source="effect_test",
    )
    assert accepted["ok"] is True
    assert accepted["effect_verified"] is True
    verifier_evidence = accepted["verification_evidence"]["custom_verifier"]
    assert verifier_evidence["observed_state"]["frontmost_app"] == "Finder"
    assert verifier_evidence["verifier"].endswith("observed")


@pytest.mark.asyncio
async def test_capability_self_assertion_needs_passed_durable_expectation_receipt(
    action_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor, _fake_will, _store = action_runtime
    from core.container import ServiceContainer

    class Engine:
        def __init__(self, result: dict[str, Any]) -> None:
            self.result = result

        async def execute(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return dict(self.result)

    current = {
        "engine": Engine({"ok": True, "effect_verified": True}),
    }
    monkeypatch.setattr(
        ServiceContainer,
        "get",
        classmethod(lambda _cls, _name, default=None: current["engine"]),
    )

    claimed = await executor.ActionExecutor.execute(
        domain="tool_execution",
        action_name="self_claiming_skill",
        params={},
        source="effect_test",
    )
    assert claimed["ok"] is False
    observation = claimed["verification_evidence"]["observation"]
    assert observation["downstream_effect_claimed"] is True
    assert observation["effect_verified"] is False

    current["engine"] = Engine(
        {
            "ok": True,
            "effect_verified": True,
            "expectation_receipt_id": "tool-receipt-1",
            "expectation_verdict": {"passed": True},
        }
    )
    receipted = await executor.ActionExecutor.execute(
        domain="tool_execution",
        action_name="receipted_skill",
        params={},
        source="effect_test",
    )
    assert receipted["ok"] is True
    assert receipted["effect_verified"] is True


@pytest.mark.asyncio
async def test_mutating_network_transport_requires_readback_verifier(
    action_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor, _fake_will, _store = action_runtime

    class Gateway:
        async def request_async(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "status_code": 204, "content": b""}

    monkeypatch.setattr(executor, "get_network_gateway", lambda: Gateway())
    mutation = await executor.ActionExecutor.execute(
        domain="network_call",
        action_name="update_remote_record",
        params={"method": "POST", "url": "https://example.test/items/1"},
        source="effect_test",
    )
    assert mutation["transport_succeeded"] is True
    assert mutation["effect_verified"] is False
    assert mutation["status"] == "partial_success"

    read = await executor.ActionExecutor.execute(
        domain="network_call",
        action_name="read_remote_record",
        params={"method": "GET", "url": "https://example.test/items/1"},
        source="effect_test",
    )
    assert read["ok"] is True
    assert read["effect_verified"] is True


@pytest.mark.asyncio
async def test_custom_effect_handler_runs_inside_canonical_transaction(
    action_runtime: Any,
) -> None:
    executor, fake_will, store = action_runtime
    handler_contexts: list[dict[str, Any]] = []

    async def browser_handler(context: dict[str, Any]) -> dict[str, Any]:
        handler_contexts.append(context)
        return {
            "ok": True,
            "observed_url": "https://example.test/final",
            "navigation_confirmed": True,
        }

    def browser_verifier(context: dict[str, Any]) -> dict[str, Any]:
        observed_url = context["result"].get("observed_url")
        return {
            "effect_verified": bool(observed_url),
            "observation": {"observed_url": observed_url},
        }

    result = await executor.ActionExecutor.execute(
        domain="network_call",
        action_name="browser_navigation",
        params={"url": "https://example.test/start"},
        source="effect_test",
        effect_handler=browser_handler,
        effect_verifier=browser_verifier,
        execution_timeout_s=2.0,
    )

    assert result["ok"] is True
    assert result["effect_verified"] is True
    assert result["receipt_persisted"] is True
    assert len(handler_contexts) == 1
    assert handler_contexts[0]["will_receipt_id"] == result["will_receipt_id"]
    assert handler_contexts[0]["params"]["url"].endswith("/start")
    assert len(fake_will.decisions) == 1
    receipt = store.get_receipt(result["post_action_receipt_id"])
    assert receipt is not None and receipt.effect_verified is True


@pytest.mark.asyncio
async def test_action_governance_lease_covers_declared_transaction_budget(
    action_runtime: Any,
) -> None:
    executor, _fake_will, _store = action_runtime
    observed: dict[str, float | bool] = {}

    async def bounded_handler(_context: dict[str, Any]) -> dict[str, Any]:
        from core.governance_context import get_active_governance

        token = get_active_governance()
        observed["authorizes"] = bool(token and token.authorizes)
        observed["ttl"] = float(token.ttl if token else 0.0)
        return {"ok": True, "observed": True}

    result = await executor.ActionExecutor.execute(
        domain="network_call",
        action_name="long_browser_action",
        params={"url": "https://example.test"},
        source="effect_test",
        effect_handler=bounded_handler,
        effect_verifier=lambda context: {
            "effect_verified": context["result"].get("observed") is True,
            "observation": {"observed": context["result"].get("observed")},
        },
        execution_timeout_s=90.0,
        verification_timeout_s=7.0,
    )

    assert result["ok"] is True
    assert observed["authorizes"] is True
    assert observed["ttl"] == pytest.approx(112.0)


@pytest.mark.asyncio
async def test_custom_effect_handler_requires_verifier_and_permitted_domain(
    action_runtime: Any,
    tmp_path: Path,
) -> None:
    executor, fake_will, _store = action_runtime

    async def handler(_context: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    with pytest.raises(ValueError, match="independent effect_verifier"):
        await executor.ActionExecutor.execute(
            domain="network_call",
            action_name="unverified_handler",
            params={},
            effect_handler=handler,
        )

    with pytest.raises(ValueError, match="not permitted"):
        await executor.ActionExecutor.execute(
            domain="file_write",
            action_name="bypass_file_gateway",
            params={"path": str(tmp_path / "forbidden")},
            effect_handler=handler,
            effect_verifier=lambda _context: {
                "effect_verified": True,
                "observation": {"claimed": True},
            },
        )

    assert fake_will.decisions == []


@pytest.mark.asyncio
async def test_custom_effect_handler_timeout_is_failed_and_receipted(
    action_runtime: Any,
) -> None:
    executor, _fake_will, store = action_runtime

    async def slow_handler(_context: dict[str, Any]) -> dict[str, Any]:
        import asyncio

        await asyncio.sleep(0.1)
        return {"ok": True}

    result = await executor.ActionExecutor.execute(
        domain="external_action",
        action_name="bounded_handler",
        params={},
        effect_handler=slow_handler,
        effect_verifier=lambda _context: {
            "effect_verified": True,
            "observation": {"completed": True},
        },
        execution_timeout_s=0.01,
        source="effect_test",
    )

    assert result["ok"] is False
    assert result["transport_succeeded"] is False
    assert result["effect_verified"] is False
    assert result["receipt_persisted"] is True
    assert "TimeoutError" in result["verification_evidence"]["observation"]["error_type"]
    receipt = store.get_receipt(result["post_action_receipt_id"])
    assert receipt is not None and receipt.actual_outcome == "failure"


@pytest.mark.asyncio
async def test_copy_verification_uses_gateway_final_destination(
    action_runtime: Any,
    tmp_path: Path,
) -> None:
    executor, _fake_will, _store = action_runtime
    source = tmp_path / "source.txt"
    destination_dir = tmp_path / "destination"
    source.write_text("copy me", encoding="utf-8")
    destination_dir.mkdir()

    result = await executor.ActionExecutor.execute(
        domain="file_write",
        action_name="copy_into_directory",
        params={
            "op": "copy",
            "path": str(source),
            "destination": str(destination_dir),
        },
        source="effect_test",
    )

    final_path = destination_dir / source.name
    assert final_path.read_text(encoding="utf-8") == "copy me"
    assert result["destination"] == str(final_path)
    assert result["effect_verified"] is True
    observation = result["verification_evidence"]["observation"]
    assert observation["destination"] == str(final_path)
    assert observation["requested_destination"] == str(destination_dir)
    assert observation["source_preserved"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["copy", "move"])
async def test_file_skill_reports_the_verified_child_inside_a_folder(
    action_runtime: Any,
    tmp_path: Path,
    operation: str,
) -> None:
    from core.skills.file_operation import FileOperationSkill

    source = tmp_path / "original.txt"
    source.write_text("planned transfer", encoding="utf-8")
    folder = tmp_path / "folder"
    folder.mkdir()
    skill = FileOperationSkill()
    skill.root_dir = str(tmp_path)

    result = await skill.execute({"action": operation, "path": source.name, "destination": folder.name})

    expected = folder / source.name
    assert result["ok"] and result["effect_verified"]
    assert result["actual_destination"] == str(expected)
    assert result["is_file"] and result["sha256"]
    assert expected.read_text(encoding="utf-8") == "planned transfer"
    assert source.exists() == (operation == "copy")


@pytest.mark.asyncio
async def test_directory_copy_verifies_its_tree_and_preserves_the_original(
    action_runtime: Any,
    tmp_path: Path,
) -> None:
    executor, _fake_will, _store = action_runtime
    source = tmp_path / "original"
    nested = source / "nested"
    nested.mkdir(parents=True)
    (nested / "payload.txt").write_text("nested content", encoding="utf-8")
    (source / "shortcut").symlink_to("nested/payload.txt")
    destination = tmp_path / "copy"

    result = await executor.ActionExecutor.execute(
        domain="file_write", action_name="copy_tree",
        params={"op": "copy", "path": str(source), "destination": str(destination)},
        source="effect_test",
    )

    assert result["effect_verified"] is True
    observed = result["verification_evidence"]["observation"]
    assert observed["source_preserved"] is True
    assert observed["destination_state"]["entries"] == 3
    assert (destination / "shortcut").readlink() == Path("nested/payload.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("violation", ["different_destination", "source_changed", "source_replaced"])
async def test_copy_cannot_verify_from_one_matching_file_alone(
    action_runtime: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    violation: str,
) -> None:
    executor, _fake_will, _store = action_runtime
    source = tmp_path / "before"
    destination = tmp_path / "desired"
    source.write_text("original", encoding="utf-8")

    async def routed_effect(original: Path, target: Path, *, source: str, exact_destination: bool = False) -> str:
        assert source == "effect_test" and exact_destination
        original, target = Path(original), Path(target)
        if violation == "different_destination":
            return str(original)
        target.write_text("original", encoding="utf-8")
        if violation == "source_replaced":
            replacement = original.with_suffix(".replacement")
            replacement.write_text("original", encoding="utf-8")
            replacement.replace(original)
        else:
            original.write_text("changed", encoding="utf-8")
        return str(target)

    monkeypatch.setattr(executor, "get_file_write_gateway", lambda: SimpleNamespace(copy_path_async=routed_effect))
    result = await executor.ActionExecutor.execute(
        domain="file_write", action_name="copy_with_separate_readback",
        params={"op": "copy", "path": str(source), "destination": str(destination)},
        source="effect_test",
    )

    assert result["transport_succeeded"] is True
    assert result["effect_verified"] is False
    assert result["manual_reconciliation_required"] is True
    assert result["retry_safe"] is False
    observation = result["verification_evidence"]["observation"]
    if violation == "different_destination":
        assert observation["reason"] == "dispatch_destination_differs_from_expected_location"
    else:
        assert observation["content_equivalent"] is True
        assert observation["source_preserved"] is False


@pytest.mark.asyncio
async def test_delete_removes_broken_symlink_and_reports_real_change(
    action_runtime: Any,
    tmp_path: Path,
) -> None:
    executor, _fake_will, _store = action_runtime
    link = tmp_path / "broken-link"
    link.symlink_to(tmp_path / "missing-target")

    result = await executor.ActionExecutor.execute(
        domain="file_write",
        action_name="delete_broken_symlink",
        params={"op": "delete", "path": str(link)},
        source="effect_test",
    )

    assert result["ok"] is True
    assert not link.is_symlink()
    observation = result["verification_evidence"]["observation"]
    assert observation["existed_before"] is True
    assert observation["changed"] is True


@pytest.mark.asyncio
async def test_copy_preserves_symlink_identity_for_effect_verification(
    action_runtime: Any,
    tmp_path: Path,
) -> None:
    executor, _fake_will, _store = action_runtime
    target = tmp_path / "target.txt"
    target.write_text("target", encoding="utf-8")
    source_link = tmp_path / "source-link"
    source_link.symlink_to(target.name)
    destination = tmp_path / "copied-link"

    result = await executor.ActionExecutor.execute(
        domain="file_write",
        action_name="copy_symlink",
        params={
            "op": "copy",
            "path": str(source_link),
            "destination": str(destination),
        },
        source="effect_test",
    )

    assert result["ok"] is True
    assert destination.is_symlink()
    assert destination.readlink() == Path(target.name)
    assert result["verification_evidence"]["observation"]["content_equivalent"] is True


@pytest.mark.asyncio
async def test_state_mutation_verifies_fresh_domain_specific_durable_readback(
    action_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executor, _fake_will, _store = action_runtime
    from core.state.state_gateway import ConcreteStateGateway

    gateway = ConcreteStateGateway(root=tmp_path / "state")
    monkeypatch.setattr(executor, "get_state_gateway", lambda: gateway)

    result = await executor.ActionExecutor.execute(
        domain="state_mutation",
        action_name="set_focus_mode",
        params={
            "key": "mode",
            "new_value": "focused",
            "state_domain": "cognition",
        },
        source="effect_test",
    )

    assert result["ok"] is True
    assert result["effect_verified"] is True
    assert result["receipt_id"].startswith("statemut-")
    assert await gateway.read("mode", domain="cognition", fresh=True) == "focused"
    assert await gateway.read("mode", domain="world_state", fresh=True) is None


@pytest.mark.asyncio
async def test_receipt_persistence_failure_is_non_retryable_partial_after_effect(
    action_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executor, _fake_will, _store = action_runtime

    class FailingStore:
        async def record_async(self, _receipt: Any) -> None:
            raise OSError("disk unavailable")

    monkeypatch.setattr(executor, "get_post_action_receipt_store", lambda: FailingStore())
    target = tmp_path / "effect_happened.txt"
    result = await executor.ActionExecutor.execute(
        domain="file_write",
        action_name="write_without_receipt",
        params={"path": str(target), "text": "persisted effect"},
        source="effect_test",
    )

    assert target.read_text(encoding="utf-8") == "persisted effect"
    assert result["transport_succeeded"] is True
    assert result["effect_verified"] is True
    assert result["ok"] is False
    assert result["status"] == "partial_success"
    assert result["receipt_persisted"] is False
    assert result["retry_safe"] is False
    assert result["manual_reconciliation_required"] is True
    assert result["post_action_receipt_attempt_id"].startswith("post-")


def test_action_summary_redacts_nested_command_secrets_and_url_credentials() -> None:
    from core.runtime.action_executor import _safe_action_summary

    summary = _safe_action_summary(
        "remote_call",
        {
            "password": "top-secret-password",
            "url": "https://alice:pw@example.test/path?token=query-secret",
            "argv": [
                "curl",
                "--token",
                "argv-secret",
                "https://bob:pw@example.test/private?api_key=hidden",
            ],
            "actions": [
                {
                    "type": "type",
                    "selector": "input[type=password]",
                    "value": "nested-action-secret",
                }
            ],
        },
    )

    assert "top-secret-password" not in summary
    assert "query-secret" not in summary
    assert "argv-secret" not in summary
    assert "alice" not in summary and "bob" not in summary
    assert "pw" not in summary
    assert "nested-action-secret" not in summary
    assert "[REDACTED]" in summary


def test_post_action_store_snapshots_bounds_and_tail_loads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import core.runtime.post_action_receipt as receipts

    monkeypatch.setattr(receipts._HOT_LIMIT_FLAG, "value", lambda: 64)
    path = tmp_path / "post_action.jsonl"
    store = receipts.PostActionReceiptStore(path)
    template = receipts.PostActionReceipt(
        receipt_id="post-0",
        will_receipt_id="will-0",
        executor_name="unit",
        actual_outcome="success",
        output_hash="sha256:" + "0" * 64,
        error_status="",
        welfare_transaction_id="tx-0",
        verification_evidence={"observation": {"effect_verified": True}},
    )
    for index in range(70):
        store.record(
            replace(
                template,
                receipt_id=f"post-{index}",
                will_receipt_id=f"will-{index}",
                welfare_transaction_id=f"tx-{index}",
            )
        )

    template.verification_evidence["observation"]["effect_verified"] = False
    assert len(store.list_receipts()) == 64
    assert store.get_receipt("post-0") is None
    retained = store.get_receipt("post-69")
    assert retained is not None
    assert retained.verification_evidence["observation"]["effect_verified"] is True

    reloaded = receipts.PostActionReceiptStore(path)
    assert len(reloaded.list_receipts()) == 64
    assert reloaded.get_receipt("post-6") is not None
    assert reloaded.get_receipt("post-5") is None


def test_post_action_receipts_remain_readable_during_an_append(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import core.runtime.post_action_receipt as receipts
    from core.runtime.lockdep import assert_no_locks_held

    path = tmp_path / "post_action.jsonl"
    store = receipts.PostActionReceiptStore(path)
    first = receipts.PostActionReceipt(
        receipt_id="first", will_receipt_id="will", executor_name="test",
        actual_outcome="success", output_hash="sha256:" + "0" * 64, error_status="",
        welfare_transaction_id="first-tx",
    )
    second = replace(first, receipt_id="second", welfare_transaction_id="second-tx")
    store.record(first)
    began, release = Event(), Event()
    append = receipts.atomic_append_line

    def stalled_append(*args):
        assert assert_no_locks_held("receipt append", strict=True) == []
        began.set()
        assert release.wait(10)
        append(*args)

    monkeypatch.setattr(receipts, "atomic_append_line", stalled_append)
    with ThreadPoolExecutor(max_workers=3) as pool:
        writer = pool.submit(store.record, second)
        try:
            assert began.wait(5)
            before_sync = pool.submit(store.list_receipts)
            assert before_sync.result(timeout=5) == [first]
            duplicate = pool.submit(store.record, second)
        finally:
            release.set()
        writer.result(timeout=5)
        with pytest.raises(ValueError, match="duplicate post-action receipt_id"):
            duplicate.result(timeout=5)

    assert store.list_receipts() == [first, second]
    assert receipts.PostActionReceiptStore(path).list_receipts() == [first, second]


@pytest.mark.parametrize("failed_sync", ["file", "directory"])
def test_post_action_receipt_requires_a_confirmed_sync(monkeypatch, tmp_path, failed_sync):
    from core.runtime import atomic_writer
    from core.runtime.post_action_receipt import PostActionReceipt, PostActionReceiptStore

    store = PostActionReceiptStore(tmp_path / "post_action.jsonl")
    receipt = PostActionReceipt(
        receipt_id="pending", will_receipt_id="will", executor_name="test",
        actual_outcome="success", output_hash="sha256:" + "0" * 64, error_status="",
        welfare_transaction_id="tx",
    )

    sync_name = "_fsync_file" if failed_sync == "file" else "_fsync_dir"
    sync = getattr(atomic_writer, sync_name)

    def interrupted_sync(_target, *, require_sync=False, **_kwargs):
        if require_sync:
            raise atomic_writer.FileDurabilityError("injected file sync failure")

    monkeypatch.setattr(atomic_writer, sync_name, interrupted_sync)
    with pytest.raises(atomic_writer.AppendOutcomeUnknownError):
        store.record(receipt)

    assert store.get_receipt(receipt.receipt_id) is None
    assert store.list_receipts() == []
    written = store.persist_path.read_bytes()
    assert written.count(b"\n") == 1

    monkeypatch.setattr(atomic_writer, sync_name, sync)
    with pytest.raises(atomic_writer.AppendOutcomeUnknownError, match="expected line is absent"):
        store.record(replace(receipt, actual_outcome="failure"))
    store.record(receipt)
    assert store.persist_path.read_bytes() == written
    assert store.list_receipts() == [receipt]
    assert PostActionReceiptStore(store.persist_path).list_receipts() == [receipt]


def test_post_action_recovery_ignores_an_unterminated_line(tmp_path):
    from core.runtime.post_action_receipt import PostActionReceipt, PostActionReceiptStore

    path = tmp_path / "post_action.jsonl"
    store = PostActionReceiptStore(path)
    receipt = PostActionReceipt(
        receipt_id="committed", will_receipt_id="will", executor_name="test",
        actual_outcome="success", output_hash="sha256:" + "0" * 64, error_status="",
        welfare_transaction_id="tx",
    )
    store.record(receipt)
    with path.open("a", encoding="utf-8") as journal:
        journal.write(json.dumps(replace(receipt, receipt_id="interrupted").to_dict()))

    assert PostActionReceiptStore(path).list_receipts() == [receipt]


def test_post_action_store_rejects_oversized_receipt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import core.runtime.post_action_receipt as receipts

    monkeypatch.setattr(receipts._MAX_BYTES_FLAG, "value", lambda: 16_384)
    store = receipts.PostActionReceiptStore(tmp_path / "post_action.jsonl")
    receipt = receipts.PostActionReceipt(
        receipt_id="post-large",
        will_receipt_id="will-large",
        executor_name="unit",
        actual_outcome="success",
        output_hash="sha256:" + "0" * 64,
        error_status="",
        welfare_transaction_id="tx-large",
        verification_evidence={"blob": "x" * 20_000},
    )

    with pytest.raises(ValueError, match="exceeds maximum serialized size"):
        store.record(receipt)
    assert not store.persist_path.exists()
