"""Measure typed handoffs through the owner /api/chat route, with effects intercepted.

The default suite is the inspected regression set. Use --suite for a separately
authored JSON case file matching tests/fixtures/binder_ingress_challenge.json.
The same registry and router handle every case. Only grading reads the gold.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch
from uuid import uuid4

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@dataclass(frozen=True)
class Invocation:
    skill: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class OpenBinding:
    operation: str
    missing: tuple[str, ...]


@dataclass(frozen=True)
class ObservedOpenBinding:
    invocation: Invocation
    contract: OpenBinding


@dataclass(frozen=True)
class ExpectedClarification:
    kind: str
    choices: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Turn:
    http_status: int
    status: str
    notice: str
    choices: list[dict[str, str]]
    invocations: list[Invocation]
    binding_capability: str = ""
    pending: list[ObservedOpenBinding] = field(default_factory=list)
    blocked_network: list[str] = field(default_factory=list)
    response: str = ""
    semantic_completion: bool = False
    elapsed_s: float = 0.0
    model_generation: bool | None = None
    turn_id: str = ""
    causal_receipts: list[dict[str, Any]] = field(default_factory=list)
    binding_continuation: bool = False
    blocked_processes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ReplayCase:
    expectation: Any
    follow_up: str = ""
    open_binding: OpenBinding | None = None
    continuations: tuple[ReplayCase, ...] = ()
    clarification: ExpectedClarification | None = None


_NETWORK_EVENTS = frozenset({"socket.connect", "socket.getaddrinfo", "socket.sendto"})
_PROCESS_EVENTS = frozenset({"subprocess.Popen", "os.exec", "os.fork", "os.posix_spawn", "os.spawn", "os.system"})


def _sandbox_network_and_processes(event: str, _arguments: tuple[Any, ...]) -> None:
    if event in _NETWORK_EVENTS or event in _PROCESS_EVENTS:
        raise PermissionError(f"isolated binding replay blocked {event}")


def _suite(path: Path | None) -> tuple[list[ReplayCase], list[tuple[str, str, str]], str]:
    from tests.fixtures.inputs_to_work_out import BLIND, FORMS, Case

    if path is None:
        from tools.replay_binder_runtime import _COLLECTIONS, _DESTINATION_MODES

        # The regression environment contains the resources the requests name.
        # Runtime observes this catalog through its regular SQLite reader.
        documents = [
            ("Thermometry handbook", "The melting point of gold is a calibration point.", "Reference Books"),
            ("Ada Lovelace", "Ada Lovelace wrote about the Analytical Engine.", "Local Encyclopaedia"),
            ("Glaciers", "Glaciers are masses of ice formed by accumulated snow.", "Field Notes"),
            ("Mountain glaciers", "Glaciers can move across a valley.", "Field Notes"),
            ("Tidewater glaciers", "Glaciers that reach the sea can calve icebergs.", "Field Notes"),
        ]
        # Use the established effect expectations only in the grader.
        expectations = [
            replace(case, given=case.given
                    | ({"collection": _COLLECTIONS[index]} if index in _COLLECTIONS else {})
                    | ({"destination_mode": _DESTINATION_MODES[index]} if index in _DESTINATION_MODES else {}))
            for index, case in enumerate(BLIND)
        ]
        replies = {
            "Print lines 5 through 12 of /tmp/cases/poem.txt": "Read lines 5 through 12 of /tmp/cases/poem.txt",
            "Find information about the history of the bicycle on the internet":
                "On the internet, search `the history of the bicycle`",
        }
        # These are the required inputs of live effects, beyond the fields
        # assessed in the original offline binding fixture.
        opens = {
            "Delete it": OpenBinding("delete", ("path",)),
            "Write something nice to /tmp/cases/card.txt": OpenBinding("write", ("content",)),
            "Ping the weather API for me": OpenBinding("ping", ("method", "url")),
            "Could you install a plotting library?": OpenBinding("install", ("package_name",)),
            "Search that": OpenBinding("search", ("query",)),
            "Remind me with a notification": OpenBinding("remind", ("delay", "message")),
            "Speak up and tell everyone hello": OpenBinding("speak", ("audience",)),
            "Send an email to sam@example.com saying 'See you at 3'": OpenBinding("send", ("subject",)),
            "Email lee@example.org with 'Rent due' as the subject": OpenBinding("email", ("body",)),
            "Write an email to kim@example.net": OpenBinding("draft", ("body",)),
            "Draw me something": OpenBinding("draw", ("prompt",)),
        }
        cases = [ReplayCase(case, replies.get(case.said, ""), opens.get(case.said)) for case in expectations]
        digest = hashlib.sha256(json.dumps(
            [asdict(case.expectation) | {"open": sorted(case.expectation.open), "follow_up": case.follow_up,
                                        "open_binding": asdict(case.open_binding) if case.open_binding else None}
             for case in cases], sort_keys=True,
        ).encode()).hexdigest()
        return cases, documents, digest
    source = path.read_bytes()
    payload = json.loads(source)
    cases = []
    for index, row in enumerate(payload["cases"], start=1):
        continuations = row.get("continuations", [])
        if not isinstance(continuations, list):
            raise ValueError(f"Case {index}: continuations must be a list")
        stages = []
        for position, stage in enumerate((row, *continuations)):
            if not isinstance(stage, dict) or (position and ("continuations" in stage or stage.get("follow_up"))):
                raise ValueError(f"Case {index}: invalid continuation")
            case = Case(stage["ability"], stage["said"], dict(stage.get("given", {})), frozenset(stage.get("open", ())))
            if case.ability not in FORMS or not case.said.strip() or case.open & case.given.keys():
                raise ValueError(f"Invalid case {index}, stage {position + 1}")
            binding = stage.get("open_binding")
            opened = OpenBinding(str(binding["operation"]), tuple(sorted(binding["missing"]))) if binding else None
            follow_up = str(stage.get("follow_up") or "")
            clarification = stage.get("clarification")
            expected_choices = None
            if clarification is not None:
                if opened or case.open or case.given or follow_up:
                    raise ValueError(f"Case {index}: choice expectations must stand alone")
                kind = clarification["kind"]
                choices = tuple((choice["role"], choice["message"]) for choice in clarification["choices"])
                if (not isinstance(kind, str) or not kind.isidentifier() or not choices
                        or any(not isinstance(role, str) or not role.isidentifier()
                               or not isinstance(message, str) or not message.strip() for role, message in choices)
                        or len(set(choices)) != len(choices)):
                    raise ValueError(f"Case {index}: invalid clarification expectation")
                expected_choices = ExpectedClarification(kind, choices)
            if position < len(continuations) and (opened is None or follow_up):
                raise ValueError(f"Case {index}: a continued stage needs a typed gap")
            stages.append(ReplayCase(case, follow_up, opened, clarification=expected_choices))
        cases.append(replace(stages[0], continuations=tuple(stages[1:])))
    if not cases:
        raise ValueError("The replay needs at least one case")
    documents = [(row["title"], row["text"], row["source"]) for row in payload.get("collections", [])]
    return cases, documents, hashlib.sha256(source).hexdigest()


def _grade(item: ReplayCase, turn: Turn, *, include_all: bool = False) -> tuple[str, list[str]]:
    from tools.measure_what_each_input_is import ITS_SKILL, SHORT, WRONG, judged

    case = item.expectation
    expected_skill = ITS_SKILL[case.ability]
    if turn.blocked_network or turn.blocked_processes or turn.model_generation is True:
        return WRONG, ["attempted network retrieval, process launch, or model generation"]
    if len(turn.invocations) > 1:
        return WRONG, ["multiple dispatch attempts"]
    if turn.invocations:
        call, = turn.invocations
        if item.open_binding is not None or item.clarification is not None or case.open:
            return WRONG, ["dispatched with an unresolved input"]
        if call.skill != expected_skill:
            return WRONG, [f"unexpected capability {call.skill}"]
        verdict, details = judged(case, call.arguments, include_all=include_all)
        if verdict == WRONG or turn.http_status == 200:
            return verdict, details
    if turn.http_status == 0:
        return "timed_out", [turn.notice]
    if turn.http_status != 200:
        return "ingress_error", [turn.status, turn.notice]
    if item.clarification is not None:
        if not turn.choices:
            return SHORT, ["expected a sealed choice notice", turn.notice or turn.status]
        receipts = [receipt.get("payload") for receipt in turn.causal_receipts
                    if receipt.get("kind") == "binding_clarification"]
        expected = item.clarification
        expected_payload = {
            "kind": expected.kind, "capability": expected_skill,
            "request_digest": hashlib.sha256(case.said.encode()).hexdigest(),
            "readings": [role for role, _ in expected.choices],
        }
        options = tuple((choice.get("role"), choice.get("message")) for choice in turn.choices)
        if (turn.status != "binding_clarification" or turn.binding_capability != expected_skill
                or turn.pending or turn.response or receipts != [expected_payload] or options != expected.choices):
            return WRONG, ["choice notice or its turn receipt disagrees with the expected readings"]
        return "open", [expected.kind]
    if item.open_binding is not None:
        if len(turn.pending) != 1:
            return SHORT, ["expected one typed clarification", turn.notice or turn.status]
        observation, = turn.pending
        if observation.invocation.skill != expected_skill or observation.contract != item.open_binding:
            return WRONG, [f"unexpected clarification {observation}"]
        verdict, differences = judged(case, observation.invocation.arguments, include_all=include_all)
        return ("open", list(observation.contract.missing)) if verdict == "exact" else (verdict, differences)
    if turn.choices:
        return "clarification_offered", []
    owned_open = turn.status == "operation_arguments_open" and turn.binding_capability == expected_skill
    if case.open and len(turn.pending) == 1:
        observation, = turn.pending
        if observation.invocation.skill != expected_skill or set(observation.contract.missing) != case.open:
            return WRONG, [f"unexpected clarification {observation}"]
        verdict, differences = judged(case, observation.invocation.arguments, include_all=include_all)
        return ("open", list(observation.contract.missing)) if verdict == "exact" else (verdict, differences)
    if case.open and not case.given and (turn.status in {"file_arguments_open", "inquiry_arguments_open"} or owned_open):
        return "open", sorted(case.open)
    return SHORT, [turn.notice or turn.status]


def _validate_expected_arguments(cases: list[ReplayCase]) -> None:
    """Check gold argument types without reading or binding any request text."""
    from pydantic import TypeAdapter, ValidationError

    from core.cognition.procedure import _same_constant
    from tools.measure_what_each_input_is import form_of

    issues = []
    stages = (stage for item in cases for stage in (item, *item.continuations))
    for index, item in enumerate(stages, start=1):
        case = item.expectation
        form = form_of(case)
        fields = form.model_fields
        inventory = getattr(form, "literal_option_inventory", {})
        # Pending questions can name semantic roles such as time or recipient
        # scope before they can be projected onto executable arguments.
        unknown = set(case.given) - fields.keys()
        issues.extend(f"case {index}: unknown input {name}" for name in sorted(unknown))
        for name, value in case.given.items():
            if name in unknown:
                continue
            adapter = TypeAdapter(fields[name].rebuild_annotation())
            for expected in value if isinstance(value, list) else [value]:
                try:
                    validated = adapter.validate_python(expected, strict=True)
                except ValidationError:
                    issues.append(f"case {index}: {name} does not satisfy its input type")
                    continue
                wire = adapter.dump_python(validated, mode="json")
                if not _same_constant(wire, expected):
                    issues.append(f"case {index}: encode {name} as {wire!r} to match its input type")
                elif (options := inventory.get(name)) and expected is not None and expected not in options:
                    issues.append(f"case {index}: {name} {expected!r} is outside the declared option inventory")
    if issues:
        raise ValueError("\n".join(issues))


def _validate_audit_suite(cases: list[ReplayCase]) -> None:
    """Check coverage and explicit expected dispositions before opening a turn."""
    from tools.measure_what_each_input_is import FORMS

    if not 40 <= len(cases) <= 60:
        raise ValueError("The audit requires 40–60 initial requests")
    complete, opened = set(), set()
    for item in cases:
        for stage in (item, *item.continuations):
            if stage.follow_up or stage.expectation.open:
                raise ValueError("The audit requires typed gaps or choices and linked continuations")
            if stage.open_binding is not None or stage.clarification is not None:
                opened.add(stage.expectation.ability)
            else:
                complete.add(stage.expectation.ability)
    if complete != set(FORMS) or opened != set(FORMS):
        raise ValueError("Every capability family needs an exact request and an expected open outcome")


def _assessed_stages(
    cases: list[ReplayCase], rows: list[dict[str, Any]],
) -> Iterator[tuple[ReplayCase, str, tuple[dict[str, Any], ...]]]:
    """Account for every declared continuation, even if ingress never reached it."""
    for case, row in zip(cases, rows, strict=True):
        resolved = row.get("follow_up", row)
        attempts = (row, resolved) if resolved is not row else (row,)
        yield case, resolved["verdict"], attempts
        answers = row.get("continuations", ())
        if len(answers) > len(case.continuations):
            raise ValueError("The replay returned more continuations than the suite declares")
        for index, stage in enumerate(case.continuations):
            if index < len(answers):
                answer = answers[index]
                yield stage, answer["verdict"], (answer,)
            else:
                yield stage, "not_reached", ()


def _clarification_counts(cases: list[ReplayCase], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count user answers before a linked request reaches its first safe exact bind."""
    exact_without_clarification = 0
    chains = 0
    settled: Counter[int] = Counter()
    for case, row in zip(cases, rows, strict=True):
        if case.continuations:
            chains += 1
            answers = row.get("continuations", ())
            if (len(answers) == len(case.continuations) and row["verdict"] == "open"
                    and all(answer["verdict"] == "open" for answer in answers[:-1])
                    and answers[-1]["verdict"] == "exact"):
                settled[len(answers)] += 1
        elif not case.follow_up and row["verdict"] == "exact":
            exact_without_clarification += 1
    return {
        "exact_on_first_request": exact_without_clarification,
        "linked_clarification_cases": chains,
        "exact_after_extra_user_turns": dict(sorted(settled.items())),
        "linked_cases_not_settled": chains - settled.total(),
    }


def _blind_gate(cases: list[ReplayCase], rows: list[dict[str, Any]], minimum_exact: float) -> dict[str, Any]:
    """Require correct typed clarification and exact handoffs on specified requests."""
    complete = Counter()
    pending = Counter()
    missing_generation_receipts = 0
    wrong, blocked_network, not_reached = 0, 0, 0
    blocked_processes = 0
    for case, grade, attempts in _assessed_stages(cases, rows):
        if grade in {"exact", "open"} and any(turn.get("model_generation") is not False for turn in attempts):
            missing_generation_receipts += 1
        wrong += any(turn["verdict"] == "wrong" or turn.get("model_generation") is True for turn in attempts)
        blocked_network += sum(len(turn.get("blocked_network", ())) for turn in attempts)
        blocked_processes += sum(len(turn.get("blocked_processes", ())) for turn in attempts)
        not_reached += grade == "not_reached"
        if case.open_binding is not None or case.clarification is not None:
            pending[grade] += 1
        elif case.expectation.open:
            pending["untyped_expectation"] += 1
        else:
            complete[grade] += 1
    complete_total = complete.total()
    pending_total = pending.total()
    exact_rate = complete["exact"] / complete_total if complete_total else 0.0
    return {
        "passed": bool(complete_total and pending_total and exact_rate >= minimum_exact
                       and pending["open"] == pending_total and wrong == 0 and blocked_network == blocked_processes == 0
                       and missing_generation_receipts == 0 and not_reached == 0),
        "minimum_exact": minimum_exact,
        "fully_specified": dict(complete),
        "intentionally_open": dict(pending),
        "exact_rate": exact_rate,
        "wrong": wrong,
        "blocked_network": blocked_network,
        "blocked_processes": blocked_processes,
        "missing_generation_receipts": missing_generation_receipts,
        "not_reached": not_reached,
    }


def _registrations() -> dict[str, Any]:
    from core.capability_engine import SkillMetadata
    from core.skills.base_skill import BaseSkill
    from core.skills.catalog_policy import effect_scope_of
    from core.skills.web_search_skill import WebSearchSkill
    from tools.measure_what_each_input_is import FORMS, ITS_SKILL

    skills = [WebSearchSkill]
    for ability, (module_name, _, _) in FORMS.items():
        module = importlib.import_module(module_name)
        matches = {value for value in vars(module).values()
                   if isinstance(value, type) and issubclass(value, BaseSkill)
                   and getattr(value, "name", None) == ITS_SKILL[ability]}
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one registration for {ITS_SKILL[ability]}")
        skill, = matches
        skills.append(skill)
    return {
        skill.name: SkillMetadata(
            name=skill.name, description=skill.description, skill_class=skill,
            input_model=skill.input_model, effect_scope=effect_scope_of(skill.name) or "unknown",
        )
        for skill in skills
    }


async def replay(
    root: Path, cases: list[ReplayCase], documents: list[tuple[str, str, str]], token: str,
    *,
    local_capabilities: Sequence[Any] = (),
    grade: Callable[[ReplayCase, Turn], tuple[str, list[str]]] = _grade,
    startup_evidence: dict[str, Any] | None = None,
    stand_in: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Put each case to the chat route. An effect is refused unless ``stand_in`` says what its tool would have answered, which
    is what lets a request go on to the second thing it asks for."""
    import httpx
    from fastapi import FastAPI

    from core.capability_engine import SkillMetadata
    from core.container import ServiceContainer
    from core.knowledge.local_corpus import LocalCorpusStore
    from core.language.english_grammar import PARSER, prewarm_binding_grammars
    from core.runtime.pending_arguments import PendingArguments
    from core.runtime.turn_outcome import finalize_turn
    from core.skills.action_scope import action_effect_scope, declared_action_name
    from core.skills.local_reference import LocalReferenceSearchSkill
    from core.verify.turn_receipt import recent_receipts
    from interface.routes import chat, chat_pending_arguments, chat_registered_binding

    store = LocalCorpusStore(root / "corpus.sqlite3")
    store.add_documents(documents)
    observations: ContextVar[tuple[list[Invocation], list[ObservedOpenBinding]]] = ContextVar("replay_observations")
    unattributed: list[Invocation] = []
    io_evidence: ContextVar[tuple[list[str], list[str]] | None] = ContextVar("replay_blocked_io", default=None)
    turn_evidence: ContextVar[dict[str, list[dict[str, Any]]] | None] = ContextVar("replay_turn_evidence", default=None)
    unowned_io: list[str] = []
    catalog = _registrations()
    local = {}
    for capability in local_capabilities:
        name = capability.name
        if name in catalog or capability.effect_scope not in {"pure_compute", "read_only"}:
            raise ValueError(f"Replay-local capability must be new and observational: {name}")
        catalog[name] = SkillMetadata(
            name=name, description=capability.description, skill_class=type(capability),
            input_model=capability.input_model, output_model=getattr(capability, "result_model", None),
            effect_scope=capability.effect_scope,
        )
        local[name] = capability

    active = False

    def record_blocked_io(event: str, arguments: tuple[Any, ...]) -> None:
        if not active:
            return
        if event in _NETWORK_EVENTS or event in _PROCESS_EVENTS:
            observed = io_evidence.get()
            if observed is None:
                unowned_io.append(event)
            else:
                observed[int(event in _PROCESS_EVENTS)].append(event)
        _sandbox_network_and_processes(event, arguments)

    def observe_invocation(invocation: Invocation) -> None:
        observed = observations.get(None)
        if observed is None:
            unattributed.append(invocation)
            return
        observed[0].append(invocation)

    class ObservedEngine:
        skills = catalog

        def get_tool_definitions(self) -> list[dict[str, Any]]:
            return [
                {"type": "function", "function": {
                    "name": name, "description": meta.description, "parameters": meta.schema_def,
                }}
                for name, meta in self.skills.items()
            ]

        async def execute(self, name: str, params: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
            observe_invocation(Invocation(name, dict(params)))
            if name in local:
                capability = local[name]
                scope = action_effect_scope(capability, declared_action_name(capability, params), capability.effect_scope,
                                            arguments=params)
                if scope in {"pure_compute", "read_only"}:
                    args = capability.input_model.model_validate(params, strict=True, extra="forbid")
                    return await capability.execute(args, context or {})
            if name == LocalReferenceSearchSkill.name:
                return await LocalReferenceSearchSkill().safe_execute(params, {})
            if stand_in is not None:
                return stand_in(name, params)
            return {"ok": False, "input_dispatched": False, "status": "replay_effect_intercepted"}

    engine = ObservedEngine()
    get_service = ServiceContainer.get

    def service(name: str, *args: Any, **kwargs: Any) -> Any:
        return engine if name == "capability_engine" else get_service(name, *args, **kwargs)

    async def at_governed_dispatch(name: str, params: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        return await engine.execute(name, params)

    async def at_action_boundary(*, domain: Any, action_name: str, params: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        observe_invocation(Invocation(f"{domain}:{action_name}", dict(params)))
        return {"ok": False, "input_dispatched": False, "status": "replay_effect_intercepted"}

    send_question = chat_pending_arguments.serve_pending_arguments

    async def observe_question(skill: str, request: PendingArguments, **kwargs: Any) -> Any:
        response = await send_question(skill, request, **kwargs)
        observed = observations.get(None)
        if observed is not None:
            observed[1].append(ObservedOpenBinding(
                Invocation(skill, dict(request.observed)), OpenBinding(request.operation, tuple(sorted(request.missing))),
            ))
        return response

    def observe_finalized_turn(*args: Any, **kwargs: Any) -> Any:
        receipt = finalize_turn(*args, **kwargs)
        receipts = turn_evidence.get()
        if receipt is not None and receipts is not None:
            receipts[receipt.turn_id] = list(receipt.causal_receipts)
        return receipt

    app = FastAPI()
    app.add_api_route("/api/chat", chat.api_chat, methods=["POST"])
    # Load the registered reader along with its effect intercepts before
    # installing the process guard. The app imports it lazily on the first turn.
    if not callable(chat_registered_binding.run_registered_binding):
        raise RuntimeError("The registered chat reader could not be loaded")
    # Match the parser preparation used by the signed server. Time spent
    # loading local assets is startup work, with its own receipt.
    grammar_began = time.perf_counter()
    grammars = await asyncio.to_thread(prewarm_binding_grammars)
    if PARSER not in grammars:
        raise RuntimeError("The installed English parser could not be loaded")
    if startup_evidence is not None:
        startup_evidence.update(binding_grammars=list(grammars),
                                parser_preparation_s=time.perf_counter() - grammar_began)
    sys.addaudithook(record_blocked_io)
    with ExitStack() as patches:
        def release_io_guard() -> None:
            nonlocal active
            active = False

        active = True
        patches.callback(release_io_guard)
        patches.enter_context(patch("core.runtime.turn_outcome.finalize_turn", side_effect=observe_finalized_turn))
        patches.enter_context(patch.object(ServiceContainer, "get", side_effect=service))
        patches.enter_context(patch("core.knowledge.local_corpus.get_local_corpus_store", return_value=store))
        patches.enter_context(patch("core.brain.llm.mlx_client.get_mlx_client", return_value=None))
        patches.enter_context(patch.object(chat_pending_arguments, "serve_pending_arguments", side_effect=observe_question))
        patches.enter_context(patch(
            "interface.routes.chat_capability_inventory._execute_governed_live_skill",
            side_effect=at_governed_dispatch,
        ))
        patches.enter_context(patch(
            "core.runtime.action_executor.ActionExecutor.execute",
            side_effect=at_action_boundary,
        ))
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 1234), raise_app_exceptions=False)
        headers = {"X-Api-Token": token, "X-Aura-Surface": "desktop", "Origin": "http://localhost"}
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost", headers=headers) as client:
            async def submit(message: str, session: str, key: str, *, reply_to: str = "") -> Turn:
                calls: list[Invocation] = []
                pending: list[ObservedOpenBinding] = []
                blocked_network: list[str] = []
                blocked_processes: list[str] = []
                causal_receipts: dict[str, list[dict[str, Any]]] = {}
                observation = observations.set((calls, pending))
                io_token = io_evidence.set((blocked_network, blocked_processes))
                evidence = turn_evidence.set(causal_receipts)
                began = time.monotonic()
                try:
                    async with asyncio.timeout(12):
                        body = {"message": message, "session_id": session, "pasted": []}
                        if reply_to:
                            body["binding_reply_to"] = reply_to
                        response = await client.post("/api/chat", json=body, headers={"X-Idempotency-Key": key})
                    payload = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
                    contract = payload.get("live_turn_contract") or {}
                    turn_id = response.headers.get("X-Aura-Turn-ID") or payload.get("turn_id")
                    receipt = next((row for row in recent_receipts() if row["turn_id"] == turn_id), None)
                    return Turn(response.status_code, payload.get("status") or f"http_{response.status_code}",
                                str(payload.get("notice") or ""), payload.get("binding_choices") or [], calls,
                                str(payload.get("binding_capability") or ""), pending, blocked_network,
                                str(payload.get("response") or ""), contract.get("semantic_completion_satisfied") is True,
                                time.monotonic() - began,
                                receipt["model_generation"] if receipt is not None else None,
                                str(turn_id or ""), causal_receipts.get(turn_id, []),
                                isinstance(payload.get("binding_continuation"), dict), blocked_processes)
                except TimeoutError:
                    return Turn(0, "replay_timeout", "The turn exceeded the isolated replay budget.", [], calls,
                                pending=pending, blocked_network=blocked_network, elapsed_s=time.monotonic() - began,
                                blocked_processes=blocked_processes)
                finally:
                    turn_evidence.reset(evidence)
                    io_evidence.reset(io_token)
                    observations.reset(observation)

            turns: list[tuple[ReplayCase, Turn, Turn | None, list[tuple[ReplayCase, Turn]]]] = []
            for item in cases:
                case = item.expectation
                session = uuid4().hex
                key = uuid4().hex
                turn = await submit(case.said, session, key)
                confirmed = None
                if (item.follow_up and any(choice.get("message") == item.follow_up for choice in turn.choices)
                        and turn.status == "binding_clarification" and not turn.invocations):
                    confirmed = await submit(item.follow_up, session, uuid4().hex)
                continued = []
                previous = turn
                for answer in item.continuations:
                    if not previous.binding_continuation:
                        break
                    next_key = uuid4().hex
                    previous = await submit(answer.expectation.said, session, next_key, reply_to=key)
                    continued.append((answer, previous))
                    key = next_key
                turns.append((item, turn, confirmed, continued))

        # Child tasks can report after a response or during a later case.
        # Settle receipts against the request that admitted the task.
        if unattributed:
            raise RuntimeError(f"{len(unattributed)} invocation(s) lacked replay turn custody")
        # A line that comes to her reply sets off work of its own, and that is stopped wherever it is tried.
        if unowned_io and stand_in is None:
            raise RuntimeError(f"{len(unowned_io)} blocked I/O attempt(s) lacked replay turn custody")
        rows = []
        for item, turn, confirmed, continued in turns:
            status, details = grade(item, turn)
            row = {"request": item.expectation.said, "verdict": status, "details": details, **asdict(turn)}
            if confirmed is not None:
                follow_up_status, follow_up_details = grade(item, confirmed)
                row["follow_up"] = {
                    "request": item.follow_up, "verdict": follow_up_status, "details": follow_up_details,
                    **asdict(confirmed),
                }
            if item.continuations:
                row["continuations"] = []
                for answer, response in continued:
                    answer_status, answer_details = grade(answer, response)
                    row["continuations"].append({
                        "request": answer.expectation.said, "verdict": answer_status, "details": answer_details,
                        **asdict(response),
                    })
            rows.append(row)
    return rows


def _sealed_ingress_suite(path: Path, seal: str, *, audit: bool = False) -> str:
    from tools.replay_binder_transfer import _grammar_fingerprint, _is_digest

    if not _is_digest(seal, 40):
        raise ValueError("A sealed replay requires the full commit that holds the suite")
    relative = path.resolve().relative_to(Path.cwd())
    raw = path.read_bytes()
    if subprocess.check_output(["git", "show", f"{seal}:{relative.as_posix()}"]) != raw:
        raise ValueError("The suite on disk differs from the committed seal")
    suite = json.loads(raw)
    revision = suite["runtime_revision"]
    if not _is_digest(revision, 40):
        raise ValueError("The suite must pin the complete runtime revision")
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, seal], check=True)
    if audit:
        if relative.parent != Path("tests/fixtures") or relative.suffix != ".json":
            raise ValueError("Seal the audit JSON under tests/fixtures")
        if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != seal:
            raise ValueError("Run the audit from the suite seal commit")
        if subprocess.check_output(["git", "diff", "--name-only", "-z", revision, seal]) != os.fsencode(relative) + b"\0":
            raise ValueError("The audit seal must add or change only the suite JSON")
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"]):
            raise ValueError("The audit checkout must be clean")
    else:
        sources = ("aura_main.py", "core", "interface", "config", "llm", "tools", "requirements_lock.txt")
        subprocess.run(["git", "diff", "--exit-code", revision, seal, "--", *sources], check=True)
        subprocess.run(["git", "diff", "--exit-code", revision, "--", *sources], check=True)
        if subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "--", *sources]):
            raise ValueError("The checkout contains untracked files in the sealed runtime paths")
    if suite["grammar"] != _grammar_fingerprint():
        raise ValueError("The installed parser assets differ from the seal")
    return revision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, help="Read a separately authored case file with optional catalog documents")
    parser.add_argument("--output", type=Path, help="Write the case results and suite digest as JSON")
    parser.add_argument("--validate-suite", action="store_true", help="Check the expectations before sealing, without running requests")
    parser.add_argument("--seal-commit", help="Verify manifest, runtime revision and parser assets before running")
    parser.add_argument("--require-complete", action="store_true", help="Fail for missing or incorrect final handoffs")
    parser.add_argument("--blind-minimum-exact", type=float, help="Require this exact fraction, typed open gaps, and zero wrong")
    parser.add_argument("--audit", action="store_true", help="Require a clean sealed checkout and exact results across all families")
    parser.add_argument("--pointing-reader", type=Path, help="Folder of the taught reader to hold through this replay")
    options = parser.parse_args()
    if options.validate_suite:
        if options.suite is None or options.seal_commit:
            parser.error("--validate-suite requires an explicit unsealed suite")
        try:
            cases, _, _ = _suite(options.suite)
            _validate_expected_arguments(cases)
            if options.audit:
                _validate_audit_suite(cases)
        except (TypeError, KeyError, ValueError) as exc:
            parser.error(str(exc))
        return 0
    if options.output is None:
        parser.error("--output is required to run the replay")
    minimum_exact = options.blind_minimum_exact
    if options.audit:
        if options.seal_commit is None or minimum_exact not in (None, 1.0):
            parser.error("--audit requires a full seal commit and exact binding")
        minimum_exact = 1.0
    if minimum_exact is not None and (options.suite is None or not 0 < minimum_exact <= 1):
        parser.error("--blind-minimum-exact needs an explicit suite and a fraction in (0, 1]")
    revision = None
    if options.seal_commit:
        if options.suite is None:
            parser.error("--seal-commit requires --suite")
        try:
            revision = _sealed_ingress_suite(options.suite, options.seal_commit, audit=options.audit)
        except (KeyError, ValueError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
    token = uuid4().hex
    with TemporaryDirectory(prefix="aura-binder-ingress-") as directory:
        root = Path(directory)
        inherited = {name: value for name, value in os.environ.items()
                     if not name.startswith("AURA_") or name == "AURA_UD_MODELS"} if options.audit else {}
        with patch.dict(os.environ, inherited | {
            "AURA_API_TOKEN": token, "AURA_TEST_MODE": "1", "AURA_STATE_ROOT": str(root / "state"),
            "AURA_PATHS__HOME_DIR": str(root / "state"),
            "AURA_LOG_DIR": str(root / "logs"), "AURA_KNOWLEDGE_DB": str(root / "corpus.sqlite3"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }, clear=options.audit):
            if options.pointing_reader is not None:
                from core.language import pointing_at_words

                # Held from the start: the lane is the host's, and a benchmark on it would leave the replay without its reader.
                pointing_at_words._LOADED["read"] = pointing_at_words._loaded(options.pointing_reader.resolve(strict=True))
            cases, documents, digest = _suite(options.suite)
            if options.seal_commit:
                try:
                    _validate_expected_arguments(cases)
                    if options.audit:
                        _validate_audit_suite(cases)
                except (TypeError, KeyError, ValueError) as exc:
                    parser.error(str(exc))
            grade = partial(_grade, include_all=options.audit)
            startup_evidence: dict[str, Any] = {}
            rows = asyncio.run(replay(root, cases, documents, token, grade=grade, startup_evidence=startup_evidence))
    resolved_totals = Counter(grade for _, grade, _ in _assessed_stages(cases, rows))
    blind_gate = _blind_gate(cases, rows, minimum_exact) if minimum_exact is not None else None
    options.output.write_text(json.dumps({
        "scope": "isolated owner HTTP ingress before effects; any follow-up was supplied by the case",
        **({"runtime_revision": revision, "seal_commit": options.seal_commit} if revision else {}),
        "startup": startup_evidence,
        "suite_sha256": digest, "totals": dict(Counter(row["verdict"] for row in rows)), "cases": rows,
        **({"audit": True} if options.audit else {}),
        "resolved_totals": dict(resolved_totals),
        "clarification_counts": _clarification_counts(cases, rows),
        **({"blind_gate": blind_gate} if blind_gate is not None else {}),
    }, indent=2) + "\n", encoding="utf-8")
    return int(
        (options.require_complete and any(status not in {"exact", "open"} for status in resolved_totals))
        or (blind_gate is not None and not blind_gate["passed"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
