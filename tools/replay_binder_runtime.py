"""Replay the twelve open binder cases through isolated foreground dispatch.

Run with ``python -m tools.replay_binder_runtime`` from a source checkout.
The replay uses temporary state and a real local corpus. It observes arguments
at the capability engine boundary and withholds file and network effects.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

# These are the incomplete rows of the 52-request replay at c8c188e59.
_COHORT = (0, 1, 2, 4, 5, 8, 9, 10, 27, 29, 30, 31)

_COLLECTIONS = {29: "Reference Books", 31: "Local Encyclopaedia"}
_DESTINATION_MODES = {0: "exact", 1: "exact", 9: "endpoint", 10: "directory"}


@dataclass(frozen=True)
class Observation:
    status: str
    detail: str = ""
    arguments: dict[str, Any] | None = None
    lookup_collections: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnResult:
    binding: Observation
    dispatch: Observation


@dataclass(frozen=True)
class CaseResult:
    row: int
    request: str
    first: TurnResult
    clarification: str = ""
    after_clarification: TurnResult | None = None


async def replay(root: Path) -> list[CaseResult]:
    """Keep the runtime binder, source catalog, and authority checks in the path."""
    from core.brain.inference_gate_living_context import _BuildsTheLivingContext
    from core.capability_engine import SkillMetadata
    from core.cognition.invoking_herself import bind_observed_read_arguments
    from core.cognition.what_each_input_is import bind_exact_operation_request
    from core.container import ServiceContainer
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.session_scope import set_user_question
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.knowledge.local_corpus import LocalCorpusStore
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.runtime.what_this_turn_asks import in_request_reading
    from core.skills.catalog_policy import effect_scope_of
    from core.skills.file_operation import FileOperationSkill, FileOpInput
    from core.skills.local_reference import LocalReferenceSearchSkill
    from core.skills.web_search import EnhancedWebSearchSkill
    from core.skills.web_search_skill import WebSearchSkill
    from interface.routes.chat_file_binding import run_bound_file_operation
    from interface.routes.chat_inquiry_clarification import build_binding_clarification, run_bound_inquiry
    from tools.measure_what_each_input_is import BLIND, ITS_SKILL, SHORT, WRONG, judged

    store = LocalCorpusStore(root / "library.sqlite3")
    store.add_documents([
        ("Thermometry handbook", "The melting point of gold is a calibration point in thermometry.", "Reference Books"),
        ("Ada Lovelace", "Ada Lovelace wrote notes on the Analytical Engine.", "Local Encyclopaedia"),
        ("Glaciers", "Glaciers are masses of ice formed by accumulated snow.", "Field Notes"),
        ("Mountain glaciers", "Glaciers can move across a mountain valley.", "Field Notes"),
        ("Tidewater glaciers", "Glaciers that reach the sea can calve icebergs.", "Field Notes"),
        ("Analytical Engine collection", "Ada Lovelace and the Analytical Engine.", "Archive"),
    ])

    skills = (FileOperationSkill, LocalReferenceSearchSkill, EnhancedWebSearchSkill, WebSearchSkill)

    class ReplayEngine:
        def __init__(self) -> None:
            self.skills = {
                skill.name: SkillMetadata(
                    name=skill.name, description=skill.description, effect_scope=effect_scope_of(skill.name),
                    skill_class=skill, input_model=skill.input_model,
                )
                for skill in skills
            }
            self.executions: list[tuple[str, dict[str, Any], tuple[str, ...]]] = []

        def get_tool_definitions(self) -> list[dict[str, Any]]:
            return [
                {"function": {"name": name, "description": meta.description, "parameters": meta.schema_def}}
                for name, meta in self.skills.items()
            ]

        async def execute(self, name: str, arguments: dict[str, Any], _context: dict[str, Any]) -> dict[str, Any]:
            collections: tuple[str, ...] = ()
            result = {"ok": False, "input_dispatched": False, "status": "replay_observed_arguments"}
            if name == LocalReferenceSearchSkill.name:
                result = await LocalReferenceSearchSkill().safe_execute(arguments, {})
                if not result.get("success"):
                    raise AssertionError("the isolated reference query failed")
                collections = tuple(sorted({item["source"] for item in result["results"]}))
            self.executions.append((name, dict(arguments), collections))
            return result

    engine = ReplayEngine()
    get_service = ServiceContainer.get
    fallback_calls: list[str] = []

    def service(name: str, *args: Any, **kwargs: Any) -> Any:
        return engine if name == "capability_engine" else get_service(name, *args, **kwargs)

    def no_scored_fallback(objective: str) -> list[str]:
        fallback_calls.append(objective)
        return []

    def evaluate(row: int, arguments: dict[str, Any], *, execution: bool = False) -> Observation:
        case = BLIND[row]
        if (collection := _COLLECTIONS.get(row)) is not None:
            case = replace(case, given=case.given | {"collection": collection})
        if execution and (destination_mode := _DESTINATION_MODES.get(row)) is not None:
            case = replace(case, given=case.given | {"destination_mode": destination_mode})
        status, details = judged(case, arguments)
        return Observation(status, ", ".join(details), arguments)

    def observe_binding(row: int, said: str) -> Observation:
        metadata = engine.skills[ITS_SKILL[BLIND[row].ability]]
        if metadata.name == FileOperationSkill.name:
            proof, detail = bind_exact_operation_request(
                FileOpInput, said, eligible=FileOperationSkill.ACTION_EFFECT_SCOPES.keys(),
            )
            arguments = proof.given if proof is not None else None
        else:
            arguments, detail = bind_observed_read_arguments(metadata, said)
        if arguments is None:
            return Observation(SHORT, detail or "No complete native argument binding was established")
        return evaluate(row, arguments)

    async def observe(row: int, said: str, *, revision: int) -> tuple[TurnResult, str]:
        case = BLIND[row]
        scope = SharedPastScope(f"binder-replay-{row}", "binder-replay-owner", "owner")
        turn = TurnOutcome(turn_id=f"binder-replay-{row}-{revision}")
        engine.executions.clear()
        fallback_calls.clear()
        with (
            bind_turn(turn),
            bind_turn_evidence_custody(session_id=scope.session_id, turn_id=turn.turn_id),
            bind_shared_past_scope(scope),
            in_request_reading(),
        ):
            set_user_question(said)
            binding = await asyncio.to_thread(observe_binding, row, said)
            # The chat route offers this read-only choice before discovery.
            prompt = await asyncio.to_thread(build_binding_clarification, said)
            if prompt is not None:
                choice = next((item.message for item in prompt.choices if item.role in {"source", "display"}), "")
                return TurnResult(binding, Observation(SHORT, prompt.question)), choice if revision == 0 else ""
            changed = await run_bound_file_operation(said) or await run_bound_inquiry(said)
            if changed is None:
                outcome = await _BuildsTheLivingContext.dispatch_foreground_capability(
                    None, visible=said, timeout_s=20.0, origin="user",
                )
                notice = outcome.notice
            else:
                notice = json.loads(changed.body).get("notice")

        if len(engine.executions) > 1:
            dispatch = Observation(WRONG, "More than one capability reached the engine")
            return TurnResult(binding, dispatch), ""
        if not engine.executions:
            reason = str(notice or "") or (
                "The request reached scored capability discovery" if fallback_calls
                else "The native foreground path did not reach the capability engine"
            )
            return TurnResult(binding, Observation(SHORT, reason)), ""

        skill, arguments, collections = engine.executions[0]
        if skill != ITS_SKILL[case.ability]:
            dispatch = Observation(WRONG, f"Unexpected capability {skill}", arguments, collections)
            return TurnResult(binding, dispatch), ""
        expected_collection = _COLLECTIONS.get(row)
        if expected_collection is not None and collections != (expected_collection,):
            dispatch = Observation(WRONG, "The lookup read a different collection", arguments, collections)
            return TurnResult(binding, dispatch), ""
        if case.ability == "library" and not collections:
            dispatch = Observation(SHORT, "The bound local inquiry returned no documents", arguments)
            return TurnResult(binding, dispatch), ""
        dispatch = replace(evaluate(row, arguments, execution=True), lookup_collections=collections)
        return TurnResult(binding, dispatch), ""

    results = []
    async def observe_governed_call(name: str, arguments: dict[str, Any], *, objective: str, extra_context: dict[str, Any]) -> dict[str, Any]:
        if not objective:
            raise AssertionError("the invocation lost its observed objective")
        if name == FileOperationSkill.name:
            if extra_context.get("explicit_local_file_objective") is not True:
                raise AssertionError("the owner change lost its governed route contract")
        elif (extra_context.get("authorised_effect_scope") != "read_only"
              or extra_context.get("evidence_only") is not True):
            raise AssertionError("the inquiry lost its governed read contract")
        return await engine.execute(name, arguments, extra_context)

    with ExitStack() as patching:
        patching.enter_context(patch.object(ServiceContainer, "get", side_effect=service))
        patching.enter_context(patch("core.knowledge.local_corpus.get_local_corpus_store", return_value=store))
        patching.enter_context(patch("core.brain.llm.mlx_client.get_mlx_client", return_value=None))
        patching.enter_context(patch("interface.routes.chat_capability_inventory._execute_governed_live_skill",
                                     side_effect=observe_governed_call))
        patching.enter_context(patch("interface.routes.chat._emit_chat_output_receipt", return_value=None))
        patching.enter_context(patch("interface.routes.chat_no_reply.close_unanswered", return_value="committed"))
        # Decline the computation scorer that precedes legacy discovery.
        # Reaching discovery still leaves the request inexact in this replay.
        patching.enter_context(patch("core.intent.asks_for_a_computation.asks_for_a_computation", return_value=None))
        patching.enter_context(patch("core.phases.response_contract.derive_capability_set", side_effect=no_scored_fallback))
        for row in _COHORT:
            request = BLIND[row].said
            first, clarification = await observe(row, request, revision=0)
            confirmed = None
            if clarification:
                confirmed, _ = await observe(row, clarification, revision=1)
            results.append(CaseResult(row, request, first, clarification, confirmed))
    return results


def _remaining_reference_replay() -> list[Observation]:
    """Use the published binder procedure for the rows outside the runtime cohort."""
    import torch

    from core.cognition.evidence_relevance import prewarm_evidence_relevance, semantic_routing_ready
    from core.cognition.what_fits import how_each_fits
    from core.language.english_grammar import prewarm_english_grammar
    from tools.measure_what_each_input_is import BLIND, installed_distributions, worked_out

    with patch.object(torch.backends.mps, "is_available", return_value=False):
        prewarm_evidence_relevance()
        if not prewarm_english_grammar() or not semantic_routing_ready():
            raise RuntimeError("the reference replay's grammar or encoder is unavailable")
        scores = {}

        def near(part, fields):
            key = (part, tuple(sorted(fields.items())))
            if key not in scores:
                scores[key] = how_each_fits(part, fields)
            return scores[key]

        cases = [case for row, case in enumerate(BLIND) if row not in _COHORT]
        return [Observation(status, ", ".join(details)) for _, status, details in worked_out(
            cases, near, {}, references=installed_distributions(), explain=True,
        )]


def _counts(observations: list[Observation]) -> dict[str, int]:
    totals = Counter(observation.status for observation in observations)
    return {status: totals[status] for status in ("exact", "short", "wrong")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true", help="fail if any conversation remains inexact")
    parser.add_argument("--all", action="store_true", help="also replay other requests in the full benchmark with its normal scorer")
    arguments = parser.parse_args()
    with TemporaryDirectory(prefix="aura-binder-replay-") as directory:
        root = Path(directory)
        with patch.dict(os.environ, {
            "AURA_LOG_DIR": str(root / "logs"),
            "AURA_STATE_ROOT": str(root / "state"),
            "AURA_KNOWLEDGE_DB": str(root / "library.sqlite3"),
            "AURA_TEST_MODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }):
            results = asyncio.run(replay(root))
            reference = _remaining_reference_replay() if arguments.all else []

    original = [case.first for case in results]
    after_clarification = [case.after_clarification or case.first for case in results]
    original_binding = _counts([turn.binding for turn in original])
    original_dispatch = _counts([turn.dispatch for turn in original])
    clarified_binding = _counts([turn.binding for turn in after_clarification])
    clarified_dispatch = _counts([turn.dispatch for turn in after_clarification])
    data = {
        "probe": "isolated foreground dispatch at the capability engine boundary",
        "original_turns": {"binding": original_binding, "dispatch": original_dispatch},
        "with_replayed_clarifications": {"binding": clarified_binding, "dispatch": clarified_dispatch},
        "cases": [asdict(case) for case in results],
    }
    layers = [original_binding, original_dispatch, clarified_binding, clarified_dispatch]
    incomplete = clarified_binding["short"] or clarified_dispatch["short"]
    if arguments.all:
        reference_counts = _counts(reference)
        data["other_requests_reference_replay"] = reference_counts
        data["combined_original_binding"] = _counts(reference + [turn.binding for turn in original])
        data["combined_resolved_binding"] = _counts(reference + [turn.binding for turn in after_clarification])
        layers.append(reference_counts)
        incomplete = incomplete or reference_counts["short"]
    print(json.dumps(data, indent=2))
    return int(any(layer["wrong"] for layer in layers) or bool(arguments.require_all and incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
