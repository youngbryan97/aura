"""Source-qualified multi-step plans keep their original delivery constraints."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.agency.autonomous_task_engine import AutonomousTaskEngine, StepStatus, TaskPlan
from core.agency.steps_worked_out import steps_worked_out
from core.conversation.our_shared_past import SharedPastScope
from core.knowledge.local_corpus import LocalCorpusStore
from core.skills.local_reference import LocalReferenceInput, LocalReferenceSearchSkill
from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.fixture
def registered_sources(monkeypatch, tmp_path):
    corpus = LocalCorpusStore(tmp_path / "reference.sqlite3")
    corpus.add_documents([
        ("Basalt formations", "Basalt is formed from cooled lava.", "Field Survey"),
        ("Glacial deposits", "A glacier carries sediment into a moraine.", "Field Survey"),
    ])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: corpus)
    catalog = {}
    for skill, form in ((EnhancedWebSearchSkill, WebSearchInput), (LocalReferenceSearchSkill, LocalReferenceInput)):
        catalog[skill.name] = SimpleNamespace(
            name=skill.name, enabled=True, effect_scope="read_only", description=skill.description,
            input_model=form, skill_class=skill, schema_def=form.model_json_schema(),
        )
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda **_: catalog)
    # The same authenticated scope the actual foreground binder receives.
    monkeypatch.setattr("core.cognition.inquiry_sources._active_scope",
                        lambda: SharedPastScope("source-trial", "operator", "owner"))
    return catalog


WEB = "Find two fresh results on the web about ‘tidal energy storage’."
LOCAL = "Find one entry in the Field Survey collection on ‘glacial deposits’."


def page(index):
    return {
        "title": f"Tidal experiment {index}", "url": f"https://example.test/tidal/{index}",
        "text": "The experiment measured a storage reservoir. " * 50,
        "evidence_kind": "article_body", "fetched": True, "fetched_at": time.time(),
        "document_sha256": f"{index:064x}",
    }


@pytest.mark.parametrize("web_count", [1, 2])
def test_plan_runs_bound_sources_and_checks_counts(monkeypatch, registered_sources, web_count):
    async def trial():
        engine = AutonomousTaskEngine(None)
        engine._persist_plan_state = AsyncMock(return_value=True)
        engine._safety_registry = SimpleNamespace(is_allowed=AsyncMock(return_value=True))
        calls = []

        async def dispatch(name, arguments, **options):
            calls.append((name, arguments, options))
            assert options["origin"] == "user"
            context = options["payload_context"]
            assert context["evidence_only"] and context["supporting_evidence_read"]
            if name == "web_search":
                assert context["required_inquiry_source"] == "public_web" and context["read_result_pages"]
                assert arguments == {"query": "tidal energy storage", "num_results": 2, "require_uncached": True}
                return {"ok": True, "observed_documents": [page(index) for index in range(web_count)],
                        "results": [{"url": "https://example.test/unread", "title": "Unread listing"}]}
            assert name == "local_reference_search"
            assert context["required_inquiry_source"] == "local_corpus"
            assert arguments == {"query": "glacial deposits", "collection": "Field Survey", "limit": 1}
            result = await LocalReferenceSearchSkill().execute(arguments, context)
            return {**result, "ok": result["success"]}

        monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                            lambda: SimpleNamespace(execute_tool=dispatch))
        # An adapter with the same name must not discard source fields or
        # replace the actual registered invocation.
        async def lossy(query):
            raise AssertionError("Source request went to a lossy adapter")
        lossy.effect_scope = "read_only"
        lossy.result_ports = engine._tool_registry["web_search"].result_ports
        engine._tool_registry["web_search"] = lossy

        goal = f"{WEB} {LOCAL}"
        reading = steps_worked_out(goal, registered_sources)
        assert reading is not None and not reading.still_open
        assert [step.inquiry_source for step in reading.steps] == ["public_web", "local_corpus"]
        plan = await engine._decompose_goal(goal, "sources", {"origin": "user"})
        assert [step.inquiry_source for step in plan.steps] == ["public_web", "local_corpus"]
        assert all(step.bound_operation_digest for step in plan.steps)
        plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
        await engine._execute_plan(plan, None)
        assert len(calls) == 2
        assert plan.steps[0].status == (StepStatus.SUCCEEDED if web_count == 2 else StepStatus.FAILED)
        assert plan.steps[1].status == StepStatus.SUCCEEDED

        restored = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
        result = await engine._synthesize_result(restored, 0)
        assert result.steps_completed == web_count
        assert "Glacial deposits" in result.summary and "Tidal experiment 0" in result.summary
        assert "Unread listing" not in result.summary
        if web_count == 1:
            assert "1 of 2 requested entries" in result.summary
        else:
            assert "Tidal experiment 1" in result.summary
            restored.steps[0].raw_result["inquiry_receipt"]["observation"]["observed_documents"][0]["title"] = "forged"
            with pytest.raises(ValueError, match="source receipt"):
                engine._check_retained_step_inputs(restored, restored.steps[0])
        restored.steps[0].args["num_results"] = 1
        with pytest.raises(ValueError, match="changed"):
            engine._verify_bound_operation(restored, restored.steps[0], restored.steps[0].args)

    asyncio.run(trial())


@pytest.mark.parametrize("complete", [False, True])
def test_dependent_write_uses_only_the_verified_source_documents(monkeypatch, registered_sources, complete):
    async def trial():
        engine = AutonomousTaskEngine(None)
        engine._persist_plan_state = AsyncMock(return_value=True)
        engine._safety_registry = SimpleNamespace(is_allowed=AsyncMock(return_value=True))
        calls = []

        async def dispatch(name, arguments, **options):
            calls.append((name, arguments))
            if name == "web_search":
                # The source listing and synthesis are not observed documents.
                return {"ok": True, "answer": "Unsupported synthesis", "sources": [
                    {"url": "https://example.test/untested", "text": "Unverified listing"},
                ], "observed_documents": [page(0), page(1)] if complete else [page(0)]}
            return {"ok": True, "effect_verified": True, "result": "file written"}

        monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                            lambda: SimpleNamespace(execute_tool=dispatch))
        goal = WEB + " Save the result to survey.md."
        plan = await engine._decompose_goal(goal, "chain", {"origin": "user"})
        assert [step.tool for step in plan.steps] == ["web_search", "write_file"]
        assert plan.steps[0].inquiry_source == "public_web"
        plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
        # Run the read through the ordinary task path. Inspect the transferred
        # port before the dependent effect, without writing a real user file.
        await engine._execute_step_with_retry(plan.steps[0], plan)
        if complete:
            assert plan.steps[0].verified
            recovered = TaskPlan.from_runtime_dict(json.loads(json.dumps(plan.to_runtime_dict())))
            args = engine._resolve_step_args(recovered.steps[1].args, recovered, recovered.steps[1])
            assert "https://example.test/tidal/0" in args["content"]
            assert "https://example.test/tidal/1" in args["content"]
            assert "Unverified listing" not in args["content"]
        else:
            assert not plan.steps[0].verified
            assert not plan.steps[0].observed_outputs
            await engine._execute_plan(plan, None)
            assert plan.steps[1].status == StepStatus.SKIPPED
        assert [name for name, _ in calls] == ["web_search"]

    asyncio.run(trial())


@pytest.mark.parametrize("fulfilled", [False, True])
def test_one_plan_keeps_a_source_and_an_exact_registered_read(monkeypatch, registered_sources, fulfilled):
    from typing import Annotated

    from pydantic import BaseModel

    from core.runtime.argument_types import ArgumentType, LocatedAction

    class InspectionInput(BaseModel):
        label: Annotated[str, LocatedAction("inspect", "in", "viewer", "inspect", ArgumentType.QUOTED_TEXT)]

    class Viewer:
        name = "viewer_inspection"
        input_model = InspectionInput
        effect_scope = "read_only"

    registered_sources[Viewer.name] = SimpleNamespace(
        name=Viewer.name, enabled=True, effect_scope="read_only", description="Inspect an observed label.",
        input_model=InspectionInput, skill_class=Viewer, schema_def=InspectionInput.model_json_schema(),
    )

    async def trial():
        engine = AutonomousTaskEngine(None)
        engine._persist_plan_state = AsyncMock(return_value=True)
        engine._safety_registry = SimpleNamespace(is_allowed=AsyncMock(return_value=True))

        async def dispatch(name, arguments, **options):
            if name == "web_search":
                assert options["payload_context"]["required_inquiry_source"] == "public_web"
                return {"ok": True, "observed_documents": [page(0), page(1)] if fulfilled else [page(0)]}
            assert name == Viewer.name and arguments == {"label": "survey label"}
            return {"ok": True, "text": "Verified reading of the label."}

        dispatch_calls = AsyncMock(side_effect=dispatch)
        monkeypatch.setattr("core.agency.autonomous_task_engine.resolve_orchestrator",
                            lambda: SimpleNamespace(execute_tool=dispatch_calls))
        plan = await engine._decompose_goal(
            WEB + " Then inspect `survey label` in the viewer.", "mixed", {"origin": "user"},
        )
        assert [step.tool for step in plan.steps] == ["web_search", Viewer.name]
        assert plan.steps[0].inquiry_source == "public_web"
        assert plan.steps[1].depends_on == ["mixed_s0"]
        assert all(step.bound_operation_digest for step in plan.steps)
        plan.token_id = engine._capability_manager.generate_token([step.tool for step in plan.steps]).token_id
        await engine._execute_plan(plan, None)
        assert [call.args[0] for call in dispatch_calls.await_args_list] == (
            ["web_search", Viewer.name] if fulfilled else ["web_search"]
        )
        assert plan.steps[1].status == (StepStatus.SUCCEEDED if fulfilled else StepStatus.SKIPPED)

    asyncio.run(trial())
