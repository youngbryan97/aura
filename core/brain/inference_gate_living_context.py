"""The living context a turn is answered inside, and the tool evidence it rests on.

Lifted whole out of InferenceGate, which is the second largest module in
this tree. Assembling what she knows right now and deciding whether a
grounded tool result is present are one subject: both answer what the model
is allowed to treat as true for this turn.

Every name taken from `inference_gate` is imported at CALL time. The module
these came from imports this one to build the class, so a module-level
import would be a cycle, and a test patches the name on `inference_gate`
rather than on wherever it came from.
"""
from __future__ import annotations

import asyncio
import contextvars
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from core.brain.living_mind_context import PRIORITY_COLOUR, TRUST_LEARNED, render_affect_observation
from core.conversation.surface_disposition import capabilities_run_this_turn
from core.intent.capability_selection import foreground_instruction, the_one_asked_for
from core.utils.completed_capability import completed_capabilities, remaining_capabilities
from core.verify.turn_receipt import timed_as

if TYPE_CHECKING:
    from core.cognition.what_each_input_is import InquiryScopeGap
    from core.runtime.pending_arguments import PendingArguments


@dataclass(frozen=True)
class ForegroundDispatch:
    """Action evidence for this request, bounded by the runtime's authority."""

    notice: str | None = None
    calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class _ReadBinding:
    name: str
    registration: Any
    arguments: dict[str, Any] | None
    detail: str
    inquiry_scope: InquiryScopeGap | None = None
    pending: PendingArguments | None = None

    @property
    def has_request_evidence(self) -> bool:
        return self.arguments is not None or self.inquiry_scope is not None or self.pending is not None


def _prior_bound_read(binding: _ReadBinding) -> tuple[dict[str, Any], ...]:
    """Reuse a successful reading of the same inputs within this turn."""
    import json

    from core.conversation.surface_disposition import turn_tool_receipts
    from core.runtime.tool_result_contracts import tool_receipt_is_unconfirmed

    if binding.arguments is None:
        return ()
    try:
        requested = json.dumps(binding.arguments, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return ()
    matching = []
    for receipt in turn_tool_receipts():
        made = receipt.get("as_made")
        if (receipt.get("tool") != binding.name or receipt.get("ok") is not True
                or receipt.get("input_dispatched") is False or tool_receipt_is_unconfirmed(receipt)
                or not receipt.get("observed_content") or not isinstance(made, dict)):
            continue
        try:
            recorded = json.dumps(made.get("arguments"), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError):
            continue
        if recorded == requested:
            matching.append(receipt)
    return tuple(matching)


async def _call_the_one(
    name: str, text: str, loop_context: dict[str, Any], *, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch one capability through the authority check using its bound inputs."""
    import uuid

    from core.brain.llm.mlx_client import (
        _agent_execution_context,
        _refuse_action_beyond_authority,
        _serialize_tool_result_for_model,
        _tool_effect_observed,
        _tool_turn_outcome,
    )
    from core.container import ServiceContainer
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.tool_result_contracts import tool_requires_reconciliation

    from .inference_gate import _what_a_tool_returned

    engine = ServiceContainer.get("capability_engine", default=None)
    call_id = f"call_{uuid.uuid4().hex[:12]}"
    args = dict(arguments)
    raw: Any = {"ok": False, "error": f"{name} is unavailable"}
    refusal = _refuse_action_beyond_authority(engine, name, args, loop_context)
    if refusal:
        raw = refusal
    elif engine is not None:
        custody = current_turn_evidence_custody()
        if custody is not None and not custody.claim_capability_dispatch(name, call_id):
            return {"unbound_capability": {
                "tool": name, "reason": "previous_capability_attempt_owns_turn",
                "detail": "The runtime already has an attempt for this action in this turn.",
            }}
        raw = await engine.execute(
            name, args, _agent_execution_context(loop_context, objective=text, tool_name=name, tool_call_id=call_id, model_path="")
        )
        if (custody is not None and isinstance(raw, dict)
                and raw.get("input_dispatched") is False and raw.get("ok") is not True
                and not tool_requires_reconciliation(raw)):
            custody.release_undispatched_capability(name, call_id)
    outcome = _tool_turn_outcome(raw)
    ok = outcome == "ok"
    observed = _what_a_tool_returned(raw)
    if name == "http_request":
        from core.skills.http_request import READ_METHODS, observed_http_response

        if http := observed_http_response(raw):
            observed = http.render(body_limit=1600 if args.get("method") in READ_METHODS else 0)
    # What the capability says, refused, failed or done, goes back as her call's result, and the reply is hers to
    # write. LIVE 2026-10-28 (seed 89's reports run) a refusal ("'file_operation' with action 'unspecified' needs
    # state_mutation authority ... Ask for it explicitly") was served as her reply to "Write today's plan into
    # notes.txt" and stored in 21 of her memories. A success's own summary stood as her reply until 18 November 2026:
    # LIVE 17 November at 07:34, the summary of system_proprioception was her "draft", the reply check read it as cut
    # off, two retries without the reading degraded, and the person got "I couldn't get to an answer I'd stand behind".
    # Her model reads the call and its result after the person's message (surface_disposition.her_calls_this_turn).
    return {
        "content": "",
        "capability_served": name if ok and isinstance(raw, dict) and raw.get("ok") is True else None,
        "tool_calls": [{
            "id": call_id, "tool": name, "args": args, "ok": ok,
            "effect_observed": _tool_effect_observed(raw),
            "outcome": outcome,
            "input_dispatched": raw.get("input_dispatched") if isinstance(raw, dict) else None,
            "observed_content": observed,
            "result": _serialize_tool_result_for_model(name, raw),
        }],
    }



def what_is_left_once_the_world_was_read(required: list[str], text: str) -> list[str]:
    """The capabilities a turn still needs after it read the world for its answer: none of the lookups, which were done,
    and none of the ones that compute, when her reading by meaning says the request is about the world and not work on
    code (core/intent/asks_for_code_work.py). Blocking: it may read with her encoder.

    LIVE 19 November 2026, evening, typed into her window, "Can you look up what the latest stable release of Python is
    right now?": the words named code_repl by "Python", the lookups were set aside because the turn had read the web,
    and code_repl was all that was left, so her answer went through a tool loop offering only a code runner.
    """
    from core.intent.asks_for_code_work import asks_for_code_work
    from core.skills.catalog_policy import effect_scope_of

    left = [name for name in required if effect_scope_of(name) != "read_only" and name != "http_request"]
    if left and asks_for_code_work(text) is False:
        left = [name for name in left if effect_scope_of(name) != "sandboxed_compute"]
    return left

def _native_read_bindings(
    text: str, required_skill: str = "", *, allow_default_source: bool = True,
) -> tuple[_ReadBinding, ...]:
    from core.cognition.invoking_herself import foreground_readings
    from core.runtime.pending_arguments import PendingArguments

    plausible = []
    for name, registration, bound, gap in foreground_readings(
        text, required_skill=required_skill, allow_default_source=allow_default_source,
    ):
        if isinstance(gap, str):
            plausible.append(_ReadBinding(name, registration, bound, gap))
        elif isinstance(gap, PendingArguments):
            plausible.append(_ReadBinding(name, registration, None, gap.question, pending=gap))
        else:
            plausible.append(_ReadBinding(name, registration, bound, gap.question, gap))
    return tuple(plausible)


def _foreground_capabilities(text: str, required_skill: str = "") -> tuple[list[str], tuple[_ReadBinding, ...]]:
    """Resolve complete native read contracts before widening to semantic discovery."""
    from core.intent.asks_for_a_computation import asks_for_a_computation
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )
    from core.phases.response_contract import derive_capability_set

    plausible = _native_read_bindings(text, required_skill)
    # An unresolved native rival cannot be displaced by the candidate that
    # bound more readily. Keep the same working set for dispatch to resolve.
    if plausible:
        return [binding.name for binding in plausible], plausible
    if required_skill:
        return [required_skill], ()
    instruction = foreground_instruction(text)
    # Discovery ranks relevant capabilities. Open conversation, including
    # fragments about what the runtime does, provides no action to rank.
    # Native contracts above can establish their own read request.
    if not (the_acts_asked_of_her(instruction) or the_questions_put_to_her(instruction)):
        return [], ()
    asks_for_a_computation(instruction)
    return derive_capability_set(instruction), ()


class _BuildsTheLivingContext:
    """Lifted whole out of InferenceGate; see inference_gate.py."""

    #: One budget for assembling live context, whichever shape it takes.
    #: Only the FULL assembly was ever bounded; the compact builder — including
    #: the one used as the full builder's timeout fallback — was awaited bare,
    #: so a slow personality, phenomenology, goal or opinion service ate the
    #: generation budget with nothing to stop it. Both are bounded now, and the
    #: fallback gets what is left rather than a fresh full budget.
    _LIVE_CONTEXT_ASSEMBLY_TIMEOUT_S = 5.0

    @timed_as("retrieval")
    async def _assemble_live_context(self, prompt: str, origin: str, *, full: bool) -> str:
        """Build live context under one deadline, falling back never past it.

        Timed on the turn as retrieval: what she reads for it. Untimed, its seconds fell between her gate's entry and
        her cortex's call and were reported as queue (R11: 4.87, 5.03 and 4.00 s of it on three chat turns, 12 November).
        """
        import time

        from .inference_gate import _record_inference_degradation, logger

        started = time.monotonic()
        if full:
            try:
                return await asyncio.wait_for(
                    self._build_living_mind_context(prompt, origin),
                    timeout=self._LIVE_CONTEXT_ASSEMBLY_TIMEOUT_S,
                )
            except TimeoutError:
                logger.warning(
                    "[STABILITY] Full live context assembly exceeded %.0fs; "
                    "using compact live context without downgrading the turn.",
                    self._LIVE_CONTEXT_ASSEMBLY_TIMEOUT_S,
                )
        remaining = self._LIVE_CONTEXT_ASSEMBLY_TIMEOUT_S - (time.monotonic() - started)
        if remaining <= 0.0:
            # The full attempt spent the whole budget. A compact attempt now
            # would spend it twice, which is what the deadline exists to stop.
            _record_inference_degradation(
                TimeoutError("live context assembly budget exhausted"),
                action="sent the turn without live context after assembly used its whole budget",
            )
            return ""
        try:
            return await asyncio.wait_for(
                # A full attempt that timed out has already advanced CRSM, the
                # hedonic gradient, personality and circadian state for this
                # turn. Advancing them again on the fallback would integrate
                # the same axes twice for one turn.
                self._build_compact_living_mind_context(
                    prompt, origin, advance_state=not full
                ),
                timeout=remaining,
            )
        except TimeoutError:
            _record_inference_degradation(
                TimeoutError("compact live context assembly timed out"),
                action="sent the turn without live context after compact assembly timed out",
            )
            return ""

    @staticmethod
    async def _tool_grounded_answer_part_1(
        ceiling: str,
        client: Any,
        origin: str,
        required: list[str],
        text: str,
        timeout_s: float,
        tools: dict[str, Any],
        observed_read: _ReadBinding | None = None,
        on_execution_start: Callable[[str], None] | None = None,
    ) -> dict[str, Any] | None:
        from core.brain.llm.mlx_client import _tool_arguments_schema_error
        from core.cognition.invoking_herself import (
            bind_observed_read_arguments,
            bind_skill_arguments,
        )
        from core.container import ServiceContainer
        from core.conversation.turn_evidence_custody import record_turn_tools_offered
        from core.runtime.named_referents import named_referents

        from .inference_gate import (
            _REQUESTED_ARTIFACT_EFFECT_CEILING,
            _SELF_SERVICE_EFFECT_CEILING,
            _answer_reserve_seconds,
            _tool_loop_budget,
        )

        record_turn_tools_offered(sorted(tools))
        instruction = foreground_instruction(text)
        engine = ServiceContainer.get("capability_engine", default=None)
        previous = capabilities_run_this_turn()
        budget = min(timeout_s, _tool_loop_budget(timeout_s, _answer_reserve_seconds(client, len(text))))
        deadline = time.monotonic() + budget

        def bind() -> tuple[str | None, Any, dict[str, Any] | None, str]:
            skills = getattr(engine, "skills", None) or {}
            chosen = the_one_asked_for(instruction, tools) if instruction.strip() else None
            if chosen is not None:
                meta = skills.get(chosen)
                if chosen in previous or meta is None:
                    return chosen, meta, None, "The capability registration is unavailable"
                args, detail = bind_observed_read_arguments(meta, text)
                if args is not None or detail:
                    return chosen, meta, args, detail
                args = bind_skill_arguments(meta, inquiry=text)
                return chosen, meta, args, ""
            observed = []
            for name in tools:
                if (meta := skills.get(name)) is None:
                    continue
                args, detail = bind_observed_read_arguments(meta, text)
                if args is not None or detail:
                    observed.append((name, meta, args, detail))
            # A competing interpretation with unresolved arguments stays open.
            # Another candidate completing first cannot resolve this ambiguity.
            if len(observed) == 1:
                return observed[0]
            return None, None, None, "The runtime could not identify one action to perform."

        if observed_read is None:
            one, meta, arguments, explanation = await asyncio.wait_for(asyncio.to_thread(bind), timeout=budget)
        else:
            one, meta = observed_read.name, observed_read.registration
            arguments, explanation = observed_read.arguments, observed_read.detail
        if one is None:
            return {"unbound_capability": {
                "reason": "unresolved_capability", "candidates": sorted(tools), "detail": explanation,
            }}
        if one in capabilities_run_this_turn():
            return None
        current_engine = ServiceContainer.get("capability_engine", default=None)
        if (getattr(current_engine, "skills", None) or {}).get(one) is not meta:
            arguments, explanation = None, "The capability registration changed during binding"
        needs = _tool_arguments_schema_error(tools.get(one), arguments if arguments is not None else {})
        if arguments is None or needs:
            detail = explanation or needs or "No bound inputs were established for this request"
            return {"unbound_capability": {
                "tool": one, "reason": "unresolved_capability_inputs",
                "detail": f"The runtime left {one} open. {detail}.",
            }}

        context = {
            "required_skills": list(required),
            "foreground_request": True,
            "origin": origin or "user",
            "message": text,
            "a_person_is_waiting": True,
            "requested_by_name": bool(named_referents(instruction, {one: (one,)})),
            "authorised_effect_scope": ceiling,
            "user_explicitly_authorized": observed_read is not None or ceiling in {
                _SELF_SERVICE_EFFECT_CEILING, _REQUESTED_ARTIFACT_EFFECT_CEILING,
            },
        }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("foreground capability budget ended during input binding")
        if on_execution_start is not None:
            on_execution_start(one)
        # This lane runs a bounded native call. A model's first-token wait
        # cannot establish that the adapter has made any progress.
        async with asyncio.timeout(remaining):
            return await _call_the_one(one, text, context, arguments=arguments)

    async def _tool_grounded_answer(
        self,
        client: Any,
        *,
        visible: Any,
        timeout_s: float,
        completed_capability_evidence: Any = None,
        allow_tools: bool = True,
        origin: str = "",
    ) -> str | None:
        """Run a bound capability and leave its receipt for response generation."""
        dispatch = await self.dispatch_foreground_capability(
            client, visible=visible, timeout_s=timeout_s, completed_capability_evidence=completed_capability_evidence,
            allow_tools=allow_tools, origin=origin,
        )
        return dispatch.notice

    @classmethod
    async def dispatch_foreground_capability(
        cls,
        client: Any,
        *,
        visible: Any,
        timeout_s: float,
        completed_capability_evidence: Any = None,
        allow_tools: bool = True,
        origin: str = "",
        required_skill: str = "",
        bound_reads_only: bool = False,
        allowed_skills: frozenset[str] | None = None,
    ) -> ForegroundDispatch:
        """Compile and execute one selected capability before response generation.

        Explicit action callers use bound_reads_only. Their allowlist can narrow
        authority after the whole request has been read across registrations.
        """
        from core.conversation.runtime_notice import the_runtimes_notice

        from .inference_gate import (
            _INFERENCE_RECOVERABLE_ERRORS,
            _tools_within_reach,
            _what_a_tool_returned,
            logger,
            record_degradation,
        )

        # A typed completion/continuation turn is an answer segment, not a new
        # execution request. Enforce that before capability inference so words
        # such as "code" or "build" inside a correction cannot open a tool
        # lane the caller explicitly closed.
        if not allow_tools:
            logger.info("Tool handoff: not offered, this turn does not allow tools.")
            return ForegroundDispatch()
        # Work the turn asked for has begun, or is being told of: a second way to do it would do it twice.
        from core.runtime.what_this_turn_asks import this_turn

        asked = this_turn()
        if asked is not None and asked.request_id:
            logger.info("Tool handoff: not offered, the turn belongs to request %s.", asked.request_id)
            return ForegroundDispatch()

        # The person's own words, not the assembled prompt. The scaffold runs
        # to thousands of characters around a request of a hundred, and asking
        # a question about the whole envelope answers about the envelope.
        text = str(visible or "").strip()
        if not text:
            return ForegroundDispatch()
        action_required = bool(required_skill) or bound_reads_only
        executing = ""
        if bound_reads_only:
            from core.conversation.our_shared_past import current_shared_past_scope
            from core.conversation.turn_evidence_custody import current_turn_evidence_custody

            scope = current_shared_past_scope()
            custody = current_turn_evidence_custody()
            if (scope is None or scope.principal_surface != "owner" or not scope.principal_id
                    or custody is None or custody.session_id != scope.session_id
                    or not custody.admits_current_execution() or asked is None or asked.said.strip() != text):
                return cls._foreground_not_dispatched({
                    "reason": "unowned_capability_request",
                    "detail": "The runtime needs the request from this conversation before it can run a capability.",
                })

        def mark_execution_started(name: str) -> None:
            nonlocal executing
            executing = name

        try:
            from core.brain.llm.runtime_wiring import build_agentic_tool_map
            from core.phases.response_contract import requested_effect_ceiling
            from core.runtime.executors import run_blocking_io

            deadline = time.monotonic() + timeout_s
            if bound_reads_only:
                native_reads = await asyncio.wait_for(
                    asyncio.to_thread(_native_read_bindings, text, allow_default_source=False), timeout=timeout_s,
                )
                required = [binding.name for binding in native_reads]
                if not native_reads:
                    return cls._foreground_not_dispatched({
                        "reason": "unbound_read",
                        "detail": "The runtime could not bind one read to this request.",
                    })
            else:
                required, native_reads = await asyncio.wait_for(
                    asyncio.to_thread(_foreground_capabilities, text, required_skill), timeout=timeout_s,
                )
            action_required = action_required or any(binding.has_request_evidence for binding in native_reads)
            if native_reads and not action_required:
                return cls._foreground_not_dispatched({
                    "reason": "unproven_capability_request", "candidates": sorted(required),
                    "detail": "The capability readers could not establish an action.",
                }, action_required=False)
            if len(native_reads) == 1:
                binding = native_reads[0]
                if ((required_skill and binding.name != required_skill)
                        or (allowed_skills is not None and binding.name not in allowed_skills)):
                    return cls._foreground_not_dispatched({
                        "reason": "capability_not_allowed_by_caller", "candidates": required,
                        "detail": "The bound read falls outside the caller's capability scope.",
                    })
                if held := _prior_bound_read(binding):
                    return ForegroundDispatch(calls=held)
                if (binding.name in capabilities_run_this_turn()
                        or binding.name in completed_capabilities(completed_capability_evidence)):
                    return cls._foreground_not_dispatched({
                        "reason": "prior_capability_inputs_unconfirmed", "candidates": required,
                        "detail": "An earlier action used this capability. Its receipt could not confirm the current inputs.",
                    })
            pending = required if native_reads else remaining_capabilities(required, completed_capability_evidence)
            if required and not pending:
                logger.info(
                    "Tool handoff skipped: every required capability already "
                    "has runtime-stamped evidence (%s).",
                    ",".join(sorted(required)),
                )
                return ForegroundDispatch()
            if native_reads and (gap := native_reads[0].inquiry_scope) is not None and all(
                binding.arguments is None and binding.inquiry_scope == gap for binding in native_reads
            ):
                return cls._foreground_not_dispatched({
                    "reason": "unresolved_inquiry_scope", "candidates": sorted(required),
                    "detail": gap.question, "inquiry_scope": asdict(gap),
                })
            if len(native_reads) > 1:
                return cls._foreground_not_dispatched({
                    "reason": "unresolved_capability", "candidates": sorted(required),
                    "detail": "More than one registered read contract could own this request.",
                })
            if bound_reads_only and (binding := native_reads[0]).arguments is None:
                pending = binding.pending
                return cls._foreground_not_dispatched({
                    "reason": "unresolved_capability_inputs", "candidates": required,
                    "detail": binding.detail or "The request is missing inputs for this read.",
                    **({"operation": pending.operation, "missing": sorted(pending.missing)} if pending else {}),
                })
            if not required:
                logger.debug("Tool handoff: no capability required by this request.")
                return ForegroundDispatch()
            required = pending
            # The looking was done: the sources this turn read travel beside it
            # (core/conversation/what_the_world_says.py). LIVE 2026-10-03, after
            # "Google it" had searched and read four pages, this loop offered
            # five lookup tools again and spent 45 seconds on them.
            from core.conversation.turn_evidence_custody import turn_world_evidence

            # Incidental evidence can trim speculative discovery. Completion
            # of an explicit obligation requires its own capability receipt.
            already_read = not action_required and not native_reads and bool(turn_world_evidence())

            def prepare() -> tuple[str, frozenset[str], list[str], dict[str, Any] | None]:
                # Authority reads can touch the filesystem. Keep them and
                # tool definition reads under the turn's preparation budget.
                if native_reads and native_reads[0].arguments is not None:
                    # The observed binding already validated this particular
                    # call against the registered read-only effect scope.
                    ceiling, scopes = "read_only", frozenset({"status", "pure_compute", "read_only"})
                else:
                    ceiling, scopes = requested_effect_ceiling(text)
                if time.monotonic() >= deadline:
                    raise TimeoutError("foreground capability budget ended during authority preparation")
                left = what_is_left_once_the_world_was_read(required, text) if already_read else required
                tools = build_agentic_tool_map(left, objective=text, max_tools=len(left)) if left else None
                return ceiling, scopes, left, tools

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("foreground capability budget ended before tool preparation")
            ceiling, allowed_scopes, required, tools = await run_blocking_io(
                contextvars.copy_context().run, prepare,
                timeout_s=remaining, label="foreground capability preparation",
            )
            if not required:
                logger.info("Tool handoff skipped: this turn already read the world for its answer.")
                return ForegroundDispatch()
            if not tools:
                logger.info(
                    "Tool handoff: skill=%s offered=NONE (no tool definition)",
                    ",".join(required),
                )
                return cls._foreground_not_dispatched({
                    "reason": "capability_definition_unavailable", "candidates": sorted(required),
                    "detail": "The requested capability is unavailable in the current runtime.",
                }, action_required=action_required)
            # The ceiling above was computed and then discarded, so the rule
            # the comment states was never enforced.
            #
            # LIVE, 2026-08-25: asked to diagnose a project, the turn was
            # offered diagnose_repo, code_repl and file_operation. It reached
            # for file_operation, which is state_mutation and above this
            # turn's sandboxed_compute ceiling, and the executive vetoed it;
            # then for code_repl, which the permission model refused for want
            # of a confirmation nobody could give. Two of the turn's two tool
            # calls were spent on tools that could never have run, and the
            # one that would have answered was never called.
            tools, withheld = _tools_within_reach(tools, allowed_scopes)
            if withheld:
                logger.info(
                    "Tool handoff: withheld %s — above the %s ceiling for this turn.",
                    ",".join(sorted(withheld)),
                    ceiling,
                )
            if not tools:
                logger.info(
                    "Tool handoff: skill=%s offered=NONE (all above the %s ceiling)",
                    ",".join(required),
                    ceiling,
                )
                return cls._foreground_not_dispatched({
                    "reason": "capability_effect_not_admitted", "candidates": sorted(withheld),
                    "detail": "The requested action is outside this turn's authority.",
                }, action_required=action_required)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("foreground capability budget ended during capability resolution")
            result = await cls._tool_grounded_answer_part_1(
                ceiling, client, origin, required, text, remaining, tools,
                observed_read=native_reads[0] if native_reads else None,
                on_execution_start=mark_execution_started,
            )
        except asyncio.CancelledError:
            # Stop belongs to the whole turn, including its fallback path.
            raise
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            # Named, like every other handler in this file. A bare `except
            # Exception` here also swallowed KeyboardInterrupt-adjacent and
            # programming errors — a NameError in the tool loop would have been
            # recorded as "the tool loop failed" and answered around, so the
            # defect would never surface as a defect.
            timed_out = isinstance(exc, TimeoutError)
            record_degradation(
                "inference_gate.tool_grounded_answer",
                exc,
                severity="info" if timed_out else "warning",
                action="recorded an unconfirmed capability handoff" if executing else "left the capability undispatched",
                enforce_failure_policy=False,
            )
            if executing:
                from core.runtime.turn_outcome import AlreadyFinalized, current_turn

                if (turn := current_turn()) is not None:
                    try:
                        turn.record_receipt("capability_dispatch_unconfirmed", {
                            "reason": "timeout" if timed_out else "execution_interrupted",
                            "tool": executing,
                        })
                    except AlreadyFinalized:
                        pass
                interrupted = "timed out" if timed_out else "failed to return a result"
                return ForegroundDispatch(notice=the_runtimes_notice(
                    f"The capability {interrupted}. The runtime could not confirm its outcome."
                ))
            detail = "Capability preparation timed out before dispatch." if timed_out else "Capability preparation failed before dispatch."
            return cls._foreground_not_dispatched({
                "reason": "capability_preparation_interrupted", "input_dispatched": False, "detail": detail,
            }, action_required=action_required)

        if not isinstance(result, dict):
            return ForegroundDispatch()
        unbound = result.get("unbound_capability")
        if isinstance(unbound, dict):
            return cls._foreground_not_dispatched(unbound, action_required=action_required)

        called = tuple(call for call in (result.get("tool_calls") or ()) if isinstance(call, dict))
        from core.conversation.surface_disposition import record_tool_receipt

        for call in called:
            # What it RETURNED, not only that it ran.
            #
            # A receipt saying a tool executed and not what came back cannot
            # support any answer. LIVE, 2026-08-27: file_operation read a
            # project's docs in 6ms, the turn had nothing to say afterwards,
            # and the record of the read held the arguments and no result — so
            # the fallback that reports what the tools found had nothing to
            # report.
            observed = str(call.get("observed_content") or _what_a_tool_returned(call.get("result")))
            name = str(call.get("tool") or call.get("name") or "tool")
            recorded = record_tool_receipt(
                name,
                ok=call.get("ok") is True,
                action="execute",
                object_ref=str(call.get("args") or "")[:200],
                effect_observed=call.get("effect_observed") is True,
                input_dispatched=call.get("input_dispatched"),
                verification=str(call.get("outcome") or "runtime capability returned a result for this turn"),
                observed_content=observed[:2000],
                as_made={"id": str(call.get("id") or ""), "arguments": dict(call.get("args") or {}),
                         "returned": str(call.get("result") or "")},
            )
            if recorded and call.get("ok") is True and result.get("capability_served") == name:
                from core.brain.requests_by_meaning import served
                from core.utils.task_tracker import get_task_tracker

                try:
                    get_task_tracker().bounded_track(
                        partial(asyncio.to_thread, served, text, name), name="learn_served_capability",
                    )
                except RuntimeError as exc:
                    record_degradation("capability_by_meaning", exc, action="kept the completed capability receipt")
        return ForegroundDispatch(calls=called)

    @staticmethod
    def _foreground_not_dispatched(
        unbound: dict[str, Any], *, action_required: bool = True,
    ) -> ForegroundDispatch:
        """Keep an open action's actual evidence without claiming a tool ran."""
        from core.conversation.runtime_notice import the_runtimes_notice
        from core.runtime.turn_outcome import AlreadyFinalized, current_turn

        turn = current_turn()
        if turn is not None:
            try:
                turn.record_receipt("capability_not_dispatched", unbound)
            except AlreadyFinalized:
                pass
        # Discovery can leave diagnostics without interrupting a conversation.
        # A proved obligation remains explicit until its outcome is known.
        if not action_required:
            return ForegroundDispatch()
        detail = str(unbound["detail"]).strip()
        return ForegroundDispatch(notice=the_runtimes_notice(why=detail if detail.endswith((".", "?", "!")) else detail + "."))

    @staticmethod
    async def _build_living_mind_context_memory_pressure(
        mem_monitor: Any,
        segments: Any,
        state: Any,
    ) -> None:
        from core.utils.memory_monitor import AppleSiliconMemoryMonitor

        memory_pressure = getattr(mem_monitor, "pressure", None)
        if mem_monitor is None:
            memory_pressure = await asyncio.to_thread(AppleSiliconMemoryMonitor()._get_pressure_sysctl)
        # Only render fields that were actually observed. Missing hardware
        # telemetry must appear as UNAVAILABLE — fabricating 0% CPU and a
        # "stable" thermal label would present dead sensors as calm
        # physiology.
        temperature: float | None = None
        cpu_usage: float | None = None
        if state is not None:
            hw = getattr(getattr(state, "soma", None), "hardware", {}) or {}
            if hw.get("temperature") is not None:
                temperature = float(hw.get("temperature") or 0.0)
            if hw.get("cpu_usage") is not None:
                cpu_usage = float(hw.get("cpu_usage") or 0.0)
        physiology_lines = ["## LIVE PHYSIOLOGY"]
        physiology_lines.append(
            f"- CPU usage: {cpu_usage:.1f}%"
            if cpu_usage is not None
            else "- CPU usage: unavailable (no hardware telemetry)"
        )
        if temperature is not None:
            thermal_label = (
                "critical"
                if temperature >= 85.0
                else "warm"
                if temperature >= 75.0
                else "stable"
            )
            physiology_lines.append(
                f"- Thermal state: {thermal_label} ({temperature:.1f} C)"
            )
        else:
            physiology_lines.append(
                "- Thermal state: unavailable (no hardware telemetry)"
            )
        physiology_lines.append(
            f"- Memory pressure: {float(memory_pressure):.1f}%"
            if memory_pressure is not None
            else "- Memory pressure: unavailable"
        )
        segments.add("physiology", "\n".join(physiology_lines))

    @staticmethod
    def _build_living_mind_context_pneuma_active_inference(prompt: str, segments: Any) -> None:
        from .inference_gate import (
            _INFERENCE_RECOVERABLE_ERRORS,
            _record_inference_degradation,
            logger,
        )

        # ── PNEUMA (Active Inference) ─────────────────────────────────────────
        try:
            from core.pneuma import get_pneuma

            _pneuma = get_pneuma()
            _pneuma_block = _pneuma.get_context_block()
            if _pneuma_block:
                segments.add("pneuma", _pneuma_block)
            # Push the current prompt into the belief flow as UNTRUSTED
            # observation — raw user text is not verified evidence, so it
            # gets a capped weight and an attributable provenance tag.
            _pneuma.on_evidence(
                prompt[:300], weight=0.2, source="user_prompt", trusted=False
            )
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("pneuma", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("PNEUMA injection unavailable: %s", exc)

        # ── MHAF (Mycelial Hypergraph) ────────────────────────────────────────
        try:
            from core.consciousness.mhaf_field import get_mhaf

            _mhaf = get_mhaf()
            _mhaf_block = _mhaf.get_context_block()
            if _mhaf_block:
                segments.add("mhaf", _mhaf_block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("mhaf", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("MHAF injection unavailable: %s", exc)

        # ── Private Lexicon (Neologism Engine) ───────────────────────────────
        try:
            from core.consciousness.neologism_engine import get_neologism_engine

            _neo = get_neologism_engine()
            _neo.collect_state()
            lex_block = _neo.get_lexicon_block()
            if lex_block:
                segments.add("neologisms", lex_block, priority=PRIORITY_COLOUR)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("neologisms", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("NeologismEngine injection unavailable: %s", exc)

    def _build_living_mind_context_part_3(
        self,
        _affect_observed: dict[str, bool],
        _circ: Any,
        _shared_arousal: Any,
        _shared_valence: Any,
    ) -> tuple[Any, Any]:
        # Unit valence crosses into signed valence here for every consumer of
        # the living affect snapshot, including learning after a reply.
        if _circ:
            reader = getattr(_circ, "get_coordinates", None)
            if callable(reader):
                unit, arousal = reader()
            else:
                reader = getattr(_circ, "get_llm_params", None)
                params = reader() if callable(reader) else None
                unit, arousal = (params.get("valence"), params.get("arousal")) if isinstance(params, dict) else (None, None)
                legacy_reader = getattr(_circ, "_sample_raw_axes", None)
                if (unit is None or arousal is None) and callable(legacy_reader):
                    legacy_unit, legacy_arousal = legacy_reader()
                    if unit is None:
                        unit = legacy_unit
                    if arousal is None:
                        arousal = legacy_arousal
            valence = self._bounded_affect(unit, low=0.0, high=1.0)
            arousal = self._bounded_affect(arousal, low=0.0, high=1.0)
            if valence is not None:
                _shared_valence, _affect_observed["valence"] = 2.0 * valence - 1.0, True
            if arousal is not None:
                _shared_arousal, _affect_observed["arousal"] = arousal, True
        return _shared_arousal, _shared_valence

    def _read_living_affect(self) -> tuple[dict[str, float], dict[str, bool]]:
        from core.container import ServiceContainer

        from .inference_gate import _INFERENCE_RECOVERABLE_ERRORS, _record_inference_degradation

        axes = {"valence": 0.0, "arousal": 0.5, "curiosity": 0.5, "energy": 0.7}
        observed = dict.fromkeys(axes, False)
        try:
            circumplex = ServiceContainer.get("affective_circumplex", default=None)
            axes["arousal"], axes["valence"] = self._build_living_mind_context_part_3(
                observed, circumplex, axes["arousal"], axes["valence"],
            )
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            _record_inference_degradation(exc, action="could not observe the circumplex axes")
        try:
            liquid = ServiceContainer.get("liquid_state", default=None)
            status = liquid.get_status() if liquid is not None else None
            if isinstance(status, dict):
                for name in ("curiosity", "energy"):
                    value = self._bounded_affect(status.get(name), low=0.0, high=100.0)
                    if value is not None:
                        axes[name], observed[name] = value / 100.0, True
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            _record_inference_degradation(exc, action="could not observe curiosity or energy")
        return axes, observed

    @staticmethod
    def _build_living_mind_context_part_4(
        _affect_observed: dict[str, bool],
        _shared_arousal: Any,
        _shared_curiosity: Any,
        _shared_energy: Any,
        _shared_valence: Any,
        advance_state: bool,
        segments: Any,
    ) -> float | None:
        from .inference_gate import (
            _INFERENCE_RECOVERABLE_ERRORS,
            _record_inference_degradation,
            logger,
        )

        if not all(_affect_observed.values()):
            # Which axes are real and which are the constructor's defaults.
            # Without this, "valence 0.0" means either "measured neutral" or
            # "nothing answered", and three subsystems consume it as the first.
            segments.omit(
                "affect_axes",
                "defaults used for: "
                + ", ".join(
                    name for name, seen in _affect_observed.items() if not seen
                ),
            )

        try:
            from core.consciousness.crsm import peek_crsm

            model = peek_crsm()
            if model is not None and model.current_snapshot is not None:
                segments.add("crsm", model.get_context_block())
            else:
                segments.omit("crsm", "awaiting a recurrent state observation")
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("crsm", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("CRSM injection unavailable: %s", exc)

        # ── Higher-Order Thought Engine (HOT) ────────────────────────────────
        try:
            from core.consciousness.hot_engine import get_hot_engine

            _hot = get_hot_engine()
            _hot.generate_fast(
                {
                    "valence": _shared_valence,
                    "arousal": _shared_arousal,
                    "curiosity": _shared_curiosity,
                    "energy": _shared_energy,
                    "surprise": 0.0,
                }
            )
            _hot_block = _hot.get_context_block()
            if _hot_block:
                segments.add("higher_order_thought", _hot_block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("higher_order_thought", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("HOT Engine injection unavailable: %s", exc)

        # ── Hedonic Gradient ──────────────────────────────────────────────────
        hedonic_before = None
        try:
            from core.consciousness.hedonic_gradient import get_hedonic_gradient

            _hg = get_hedonic_gradient()
            # Update with current affect state before reading context block
            if advance_state and all(_affect_observed.values()):
                allocation = _hg.update(
                    valence=_shared_valence,
                    arousal=_shared_arousal,
                    curiosity=_shared_curiosity,
                    energy=_shared_energy,
                )
                hedonic_before = allocation.hedonic_score
                segments.advanced("hedonic_gradient")
            _hg_block = _hg.get_context_block()
            if _hg_block:
                segments.add("hedonic_gradient", _hg_block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("hedonic_gradient", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("HedoniGradient injection unavailable: %s", exc)
        return hedonic_before

    @staticmethod
    def _build_living_mind_context_temporal_state(
        advance_state: bool,
        segments: Any,
        hedonic_before: float | None,
    ) -> None:
        from .inference_gate import (
            _INFERENCE_RECOVERABLE_ERRORS,
            _record_inference_degradation,
            logger,
        )

        # ── Circadian Rhythm ──────────────────────────────────────────────────
        try:
            from core.senses.circadian import get_circadian

            _circ_eng = get_circadian()
            if advance_state:
                _circ_eng.update()
                segments.advanced("circadian")
            _circ_block = _circ_eng.get_context_block()
            if _circ_block:
                segments.add("circadian", _circ_block, priority=PRIORITY_COLOUR)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("circadian", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("CircadianEngine injection unavailable: %s", exc)

        # ── Identity Narrative (Experience Consolidator) ──────────────────────
        try:
            from core.consciousness.experience_consolidator import get_experience_consolidator

            _ec = get_experience_consolidator()
            _ec_block = _ec.get_context_block()
            if _ec_block:
                segments.add("experience_consolidation", _ec_block, priority=PRIORITY_COLOUR)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("experience_consolidation", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("ExperienceConsolidator injection unavailable: %s", exc)

        # Observe affect on the same turn without adding any training claim
        # or content from an older turn to the prompt.
        try:
            from core.consciousness.crsm import get_crsm
            from core.consciousness.crsm_lora_bridge import get_crsm_lora_bridge
            from core.runtime.turn_outcome import current_turn

            if hedonic_before is not None and (turn := current_turn()) is not None:
                crsm = get_crsm()
                get_crsm_lora_bridge().pre_inference_capture(
                    turn_id=turn.turn_id,
                    surprise_magnitude=crsm.surprise_signal,
                    hedonic_score=hedonic_before,
                    crsm_hidden_norm=float(sum(value**2 for value in crsm.hidden_state) ** 0.5),
                )
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            _record_inference_degradation(exc, action="continued without the before-inference affect observation")

    async def _build_living_mind_context(
        self,
        prompt: str,
        origin: str,
        *,
        token_budget: int | None = None,
        advance_state: bool = True,
    ) -> str:
        """Inject live self-model state so speech is driven by current mind.

        The assembled text is bounded and receipted — see
        :meth:`living_mind_context_receipt` for what reached the prompt and
        what did not.
        """
        from .inference_gate import (
            _INFERENCE_RECOVERABLE_ERRORS,
            PRIORITY_GATING,
            LivingMindContext,
            _grounded_state_signal_text,
            _record_inference_degradation,
            inspect,
            logger,
        )


        async def _resolve(value: Any) -> Any:
            if inspect.isawaitable(value):
                return await value
            return value

        try:
            from core.container import ServiceContainer
        except _INFERENCE_RECOVERABLE_ERRORS:
            return ""

        segments = LivingMindContext(
            token_budget=self._living_mind_token_budget(prompt, token_budget)
        )

        try:
            repo = ServiceContainer.get("state_repository", default=None)
            state = getattr(repo, "_current", None) if repo is not None else None
            mem_monitor = ServiceContainer.get("memory_monitor", default=None)
            await self._build_living_mind_context_memory_pressure(mem_monitor, segments, state)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("physiology", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Physiology injection unavailable: %s", exc)

        # Unity is assessed BEFORE the grounded self-report so that an unsafe
        # fragmentation verdict actually suppresses self-report material —
        # printing "Safe to self-report: False" under an already-appended
        # report would gate nothing.
        safe_to_self_report = True
        try:
            unity_state = ServiceContainer.get("unity_state", default=None)
            unity_repair = ServiceContainer.get("unity_repair_plan", default=None)
            if unity_state:
                unity_report = unity_state.fragmentation_report()
                lines = [
                    "## UNITY",
                    f"- Level: {getattr(unity_state, 'level', 'unknown')}",
                    f"- Unity score: {float(getattr(unity_state, 'unity_score', 0.0) or 0.0):.3f}",
                    f"- Fragmentation: {float(getattr(unity_state, 'fragmentation_score', 0.0) or 0.0):.3f}",
                ]
                if unity_report is not None:
                    # The verdict used to be read only when top_causes was
                    # non-empty, so an unsafe report that listed no causes left
                    # the default True standing and gated nothing.
                    safe_to_self_report = bool(
                        getattr(unity_report, "safe_to_self_report", True)
                    )
                    lines.append(f"- Safe to self-report: {safe_to_self_report}")
                if unity_report and (signals := unity_report.signal_reading(limit=3)):
                    lines.append(f"- {signals}")
                if unity_repair and getattr(unity_repair, "steps", None):
                    lines.append(f"- Repair bias: {str(unity_repair.steps[0])[:180]}")
                segments.add("unity", "\n".join(lines), priority=PRIORITY_GATING)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("unity", exc)
            # The unity check was ATTEMPTED and failed. That is not the same as
            # a runtime with no unity service — the assessment that decides
            # whether she may describe her own state broke, and leaving the
            # default True is the absence of a check counted as a pass.
            safe_to_self_report = False
            _record_inference_degradation(
                exc,
                action="suppressed the grounded self-report because unity could not be assessed",
                severity="warning",
            )
            logger.debug("Unity injection unavailable: %s", exc)

        try:
            if not safe_to_self_report:
                logger.info(
                    "Grounded self-report suppressed: unity assessment marked "
                    "self-report unsafe this turn, or could not be made."
                )
                segments.omit("self_report", "unity_verdict_unsafe_or_unavailable")
            else:
                self_report = ServiceContainer.get("self_report_engine", default=None)
                if self_report and hasattr(self_report, "generate_state_report"):
                    report = await _resolve(self_report.generate_state_report())
                    if report:
                        segments.add("self_report", f"## GROUNDED SELF-REPORT\n{report}", priority=PRIORITY_GATING)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("self_report", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Self-report injection unavailable: %s", exc)

        try:
            personality = ServiceContainer.get("personality_engine", default=None)
            if personality:
                if advance_state and hasattr(personality, "update"):
                    await _resolve(personality.update())
                    segments.advanced("personality")
                emo = await _resolve(personality.get_emotional_context_for_response())
                segments.add("personality", render_affect_observation(emo))
                sovereign = await _resolve(
                    getattr(personality, "get_sovereign_context", lambda: "")()
                )
                if sovereign:
                    segments.add("personality", str(sovereign).strip()[:400])
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("personality", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Personality injection unavailable: %s", exc)

        try:
            experiencer = ServiceContainer.get("phenomenological_experiencer", default=None)
            if experiencer:
                fragment = ""
                if hasattr(experiencer, "get_phenomenal_context_fragment"):
                    fragment = await _resolve(experiencer.get_phenomenal_context_fragment())
                elif hasattr(experiencer, "phenomenal_context_string"):
                    fragment = getattr(experiencer, "phenomenal_context_string", "")
                if fragment:
                    grounded_fragment = _grounded_state_signal_text(fragment, limit=500)
                    segments.add("phenomenology", f"## FUNCTIONAL STATE SIGNALS\n{grounded_fragment}")
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("phenomenology", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Phenomenology injection unavailable: %s", exc)

        # What she holds on the subject, as her record has it: weighed against what was just said, or formed now from
        # what she believes where the turn asks for her view (OpinionEngine.as_held_now). Readings, and nothing on
        # whether a view is hers to give: that was said to her model every turn until 10 December 2026.
        held_position = ""
        try:
            topic_hint = self._topic_hint_from_prompt(prompt)
            opinion_engine = ServiceContainer.get("opinion_engine", default=None)
            if opinion_engine and topic_hint and self._origin_is_user_facing(origin) and hasattr(opinion_engine, "as_held_now"):
                from core.language.her_view import asks_for_her_view

                opinion_context = await opinion_engine.as_held_now(
                    topic_hint, prompt, view_asked_for=bool(asks_for_her_view(prompt)),
                )
                held_position = str(opinion_context or "").strip()[:400]
            elif opinion_engine and topic_hint and hasattr(opinion_engine, "get_context_injection"):
                opinion_context = await _resolve(opinion_engine.get_context_injection(topic_hint))
                held_position = str(opinion_context or "").strip()[:400]
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("opinion", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Opinion injection unavailable: %s", exc)
        if held_position:
            segments.add("opinion", f"## HELD POSITIONS\n{held_position}")

        try:
            if self._origin_is_user_facing(origin):
                spine = ServiceContainer.get("spine", default=None)
                if spine and hasattr(spine, "pre_response_check"):
                    check = await spine.pre_response_check(
                        prompt,
                        topic=self._topic_hint_from_prompt(prompt),
                    )
                    if check and getattr(check, "injection", ""):
                        segments.add("spine", f"## SPIRITUAL SPINE\n{check.injection}", priority=PRIORITY_GATING)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("spine", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Spine injection unavailable: %s", exc)

        # ── Heartstone Values: evolved drive weights in every prompt ──────────
        try:
            from core.affect.heartstone_values import get_heartstone_values

            _hsv = get_heartstone_values()
            _hsv_block = _hsv.to_context_block()
            if _hsv_block:
                segments.add("heartstone_values", _hsv_block, priority=PRIORITY_GATING)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("heartstone_values", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("HeartstoneValues injection unavailable: %s", exc)

        # ── Architecture self-awareness ─────────────────────────────────────
        try:
            arch_idx = ServiceContainer.get("architecture_index", default=None)
            if arch_idx is None:
                from core.self.architecture_index import get_architecture_index

                arch_idx = get_architecture_index()
            if arch_idx and arch_idx._index:
                overview = arch_idx.get_overview()
                if overview:
                    segments.add("architecture_overview", overview[:800])
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("architecture_overview", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Architecture overview injection unavailable: %s", exc)

        self._build_living_mind_context_pneuma_active_inference(prompt, segments)

        affect_axes, affect_observed = self._read_living_affect()
        hedonic_before = self._build_living_mind_context_part_4(
            affect_observed, affect_axes["arousal"], affect_axes["curiosity"], affect_axes["energy"],
            affect_axes["valence"], advance_state, segments,
        )

        self._build_living_mind_context_temporal_state(advance_state, segments, hedonic_before)

        # ══════════════════════════════════════════════════════════════════
        # DEEPENED CONSCIOUSNESS CONTEXT BLOCKS
        # These modules now provide real computation that influences behavior
        # ══════════════════════════════════════════════════════════════════

        # ── Homeostasis (Adaptive Drive State) ────────────────────────────────
        try:
            homeostasis = ServiceContainer.get("homeostasis", default=None)
            if homeostasis and hasattr(homeostasis, "get_context_block"):
                _block = homeostasis.get_context_block()
                if _block:
                    segments.add("homeostasis", _block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("homeostasis", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("Homeostasis injection unavailable: %s", exc)

        # ── Free Energy (Active Inference State) ──────────────────────────────
        try:
            fe_engine = ServiceContainer.get("free_energy_engine", default=None)
            if fe_engine and hasattr(fe_engine, "get_context_block"):
                _block = fe_engine.get_context_block()
                if _block:
                    segments.add("free_energy", _block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("free_energy", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("FreeEnergy injection unavailable: %s", exc)

        # ── Attention Schema (Current Focus + Coherence) ──────────────────────
        try:
            attention = ServiceContainer.get("attention_schema", default=None)
            if attention and hasattr(attention, "get_context_block"):
                _block = attention.get_context_block()
                if _block:
                    segments.add("attention_schema", _block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("attention_schema", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("AttentionSchema injection unavailable: %s", exc)

        # ── Cognitive Credit (Domain Performance Landscape) ───────────────────
        try:
            credit = ServiceContainer.get("credit_assignment", default=None)
            if credit and hasattr(credit, "get_context_block"):
                _block = credit.get_context_block()
                if _block:
                    segments.add("credit_assignment", _block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("credit_assignment", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("CreditAssignment injection unavailable: %s", exc)

        # ── Theory of Mind (User Model) ───────────────────────────────────────
        try:
            tom = ServiceContainer.get("theory_of_mind", default=None)
            if tom and hasattr(tom, "get_context_block"):
                _block = tom.get_context_block()
                if _block:
                    segments.add("theory_of_mind", _block, trust=TRUST_LEARNED)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("theory_of_mind", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("TheoryOfMind injection unavailable: %s", exc)

        # ── World Model (Active Beliefs) ──────────────────────────────────────
        try:
            world_model = ServiceContainer.get("epistemic_state", default=None)
            if world_model and hasattr(world_model, "get_context_block"):
                topic = self._topic_hint_from_prompt(prompt)
                _block = world_model.get_context_block(topic_hint=topic)
                if _block:
                    segments.add("world_model", _block, trust=TRUST_LEARNED)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("world_model", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("WorldModel injection unavailable: %s", exc)

        # ── Temporal Binding (Autobiographical Continuity) ────────────────────
        try:
            temporal = ServiceContainer.get("temporal_binding", default=None)
            if temporal:
                narrative = await _resolve(temporal.get_narrative())
                if narrative and len(str(narrative)) > 30:
                    segments.add("temporal_continuity", f"## TEMPORAL CONTINUITY\n{str(narrative)[:200]}", priority=PRIORITY_COLOUR)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("temporal_continuity", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("TemporalBinding injection unavailable: %s", exc)

        # ── Predictive Engine (Surprise & Precision) ──────────────────────────
        try:
            predictive = ServiceContainer.get("predictive_engine", default=None)
            if predictive and hasattr(predictive, "get_context_block"):
                _block = predictive.get_context_block()
                if _block:
                    segments.add("predictive_engine", _block)
        except _INFERENCE_RECOVERABLE_ERRORS as exc:
            segments.omit("predictive_engine", exc)
            _record_inference_degradation(
                exc,
                action="omitted unavailable living-mind context signal and continued prompt assembly",
            )
            logger.debug("PredictiveEngine injection unavailable: %s", exc)

        rendered, receipt = segments.render()
        self._living_mind_receipt = receipt
        return rendered
