"""Deliver exact computations as ordinary chat turns."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from typing import TYPE_CHECKING

from core.cognition.floor_execution import FLOOR_INPUT_DEFERRED, FloorAnswer, FloorInputDeferred
from core.cognition.floor_execution import read_floor_input as read_floor_input
from core.cognition.floor_execution import work_out_floor_problem as work_out_floor_problem
from core.cognition.floor_source import FloorTurnInput
from core.cognition.floor_source import floor_problem_from_message as floor_problem_from_message
from core.language.the_place_for_the_answer import in_its_place

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from typing import Any

    from fastapi.responses import JSONResponse

    from core.agency.task_result_bindings import ObservedFileText
    from core.cognition.operation_requests import OperationReading
    from interface.routes.chat_http_shapes import OperationOutput


@dataclass(frozen=True, slots=True)
class SourceComputationRequest:
    source_clause: str
    source: OperationReading
    procedure: Callable[[ObservedFileText], Awaitable[dict[str, Any]]] | None = None

    @property
    def computation_name(self) -> str:
        return self.procedure.__name__ if self.procedure is not None else "solve_observed_problem"


async def read_explicit_floor_problem(message: str, admitted: FloorTurnInput | None = None) -> tuple[str, str] | None:
    """Work out the admitted problem and keep the turn's checked result."""
    try:
        admitted = admitted if admitted is not None else await read_floor_input(message)
    except FloorInputDeferred as exc:
        return str(exc), FLOOR_INPUT_DEFERRED
    if admitted is None:
        return None
    answer = await work_out_floor_problem(message, admitted, task="conversation", origin="operator-floor-request")
    if answer is None:
        return None
    return _render_floor_answer(answer, admitted), answer.status


def _render_floor_answer(answer: FloorAnswer, admitted: FloorTurnInput) -> str:
    from core.conversation.session_scope import record_solved_answer
    from core.conversation.turn_evidence_custody import record_turn_grounding

    receipt = answer.receipt
    text = answer.text
    if admitted.choices and answer.complete:
        text += "\n\n" + admitted.choices.explain_order()
    if receipt is not None:
        record_turn_grounding(
            f"Floor {receipt['kind']} request finished with {answer.status} under receipt {receipt['receipt_sha256']}."
        )
        if answer.status in {"floor_proved", "floor_refuted"}:
            record_solved_answer(f"Floor {receipt['kind']} proof", text)
        if admitted.show_receipt and answer.status != "invalid_floor_request":
            return f"{answer.text}\n\n```json\n{json.dumps(receipt, sort_keys=True, indent=2)}\n```"
    return text


async def _work_observed_native_problem(
    message: str, *, medium: str, digest: str, budget_s: float, reference: str = "",
) -> OperationOutput | None:
    from core.brain.tool_augmented_reasoning import read_observed_equation
    from core.cognition.invoking_herself import Concern, record_closed_invocation
    from core.cognition.native_problem import (
        OBSERVED_PROBLEM_CHARS,
        work_out_directed_equation,
        work_out_native_problem,
    )
    from core.runtime.errors import record_degradation
    from core.runtime.the_turn_clock import time_for_supporting_read
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_http_shapes import OperationOutput

    budget = time_for_supporting_read(budget_s)
    loop = asyncio.get_running_loop()
    began = loop.time()
    roots = (f"{medium}-reading:{digest}",)
    if reference:
        roots += (f"observation-history:{reference}",)
    if (equation := read_observed_equation(message)) is not None:
        answer = await work_out_directed_equation(message, equation, within_s=budget, source_roots=roots)
    else:
        if medium != "operator" and not message.lstrip().startswith("{"):
            # The operator already selected pure computation. The observed
            # text can supply a prediction problem, never another operation.
            from core.cognition.observation_prediction import read_observation_prediction

            if inputs := read_observation_prediction(message):
                message = json.dumps({"schema": "aura.native_problem.v1",
                                      "backend": "prediction from observations", "inputs": inputs})
        answer = await work_out_native_problem(
            message, within_s=budget, source_roots=roots,
            max_chars=OBSERVED_PROBLEM_CHARS,
        )
    if answer is None:
        return None
    if (turn := current_turn()) is not None:
        turn.record_receipt("observed_native_problem", {
            "medium": medium, "observation_sha256": digest, "backend": answer.backend,
            **({"observation_history_sha256": reference} if reference else {}),
            "complete": answer.complete, "receipt_sha256": answer.receipt["receipt_sha256"],
        }, once=True)
    way = answer.receipt["way"]
    concern = Concern(message, way, task="conversation", private=True, has_s=budget, no_more_than="pure_compute")
    try:
        await record_closed_invocation(concern, way, answer.receipt, loop.time() - began, verified=answer.complete)
    except (OSError, ValueError, RuntimeError) as exc:
        record_degradation("chat.observed_native_problem", exc, enforce_failure_policy=False,
                           action="kept the checked result after its activity record failed")
    status = f"native_problem_{answer.receipt['status']}"
    evidence = (digest, answer.receipt["receipt_sha256"]) if answer.complete else ()
    if evidence and answer.backend in {"prediction from observations", "finite transition account", "whole question reasoning"}:
        evidence += ("sha256:" + answer.receipt["source_sha256"],)
    measurement = ""
    worker = answer.receipt.get("worker_evidence") or {}
    proposal = worker.get("proposed_observation")
    if (medium == "operator" and answer.backend == "prediction from observations"
            and status == "native_problem_unresolved"
            and ((isinstance(proposal, dict) and proposal.get("selected_trial")) or worker.get("proposed_layout"))):
        measurement = answer.receipt["source_sha256"]
    if (medium == "operator" and answer.backend == "finite transition account"
            and status == "native_problem_unresolved" and worker.get("next_observation")):
        measurement = answer.receipt["source_sha256"]
    return OperationOutput(answer.text, answer.complete, status=status,
                           computation_deferred=answer.receipt["status"] == "deferred",
                           measurement_problem_sha256=measurement,
                           computation_evidence=evidence,
                           value=answer.receipt["answer"] if answer.complete else "")


async def _work_observed_problem(
    message: str, *, medium: str, digest: str, budget_s: float, show_receipt: bool,
) -> OperationOutput | None:
    """Run the solver whose complete input is established by this reading."""
    from core.runtime.the_turn_clock import time_for_supporting_read
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_http_shapes import OperationOutput

    try:
        async with asyncio.timeout(time_for_supporting_read(budget_s)):
            native = await _work_observed_native_problem(message, medium=medium, digest=digest, budget_s=budget_s)
            if native is not None:
                return native
            admitted = await read_floor_input(message)
            if admitted is None:
                return None
            answer = await work_out_floor_problem(
                message, admitted, task="conversation", origin=f"operator-floor-{medium}",
                source_roots=frozenset({f"{medium}-reading:{digest}"}),
            )
    except FloorInputDeferred as exc:
        return OperationOutput(str(exc), status=FLOOR_INPUT_DEFERRED, computation_deferred=True)
    except TimeoutError:
        return OperationOutput("The computation exceeded this turn's time budget.",
                               status="timeout", computation_deferred=True)
    if answer is None:
        return OperationOutput("The proof worker did not return a checked result.", status="floor_unresolved")
    if (turn := current_turn()) is not None:
        turn.record_receipt(f"{medium}_floor_proof", {
            f"{medium}_observation_sha256": digest, "problem_sha256": admitted.source_sha256,
            "proof_sha256": answer.receipt["receipt_sha256"] if answer.receipt else None,
            "complete": answer.complete,
        }, once=True)
    return OperationOutput(
        _render_floor_answer(answer, admitted) if show_receipt else answer.text,
        answer.complete, status=answer.status,
        computation_deferred=answer.deferred,
        computation_evidence=(digest, answer.receipt["receipt_sha256"]) if answer.complete and answer.receipt else (),
    )


async def run_scale_diagram(said: str) -> JSONResponse | None:
    from core.cognition.scale_diagram import (
        earth_moon_diagram,
        earth_moon_view,
        might_continue_scale_diagram,
    )
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_http_shapes import OperationOutput
    from interface.routes.chat_inquiry_clarification import _active_owner
    from interface.routes.chat_memory_state import _recent_completed_conversation_exchanges

    scope = current_shared_past_scope()
    if scope is None or not _active_owner(said):
        return None
    view = earth_moon_view(said)
    if view is None and might_continue_scale_diagram(said):
        exchanges = await _recent_completed_conversation_exchanges(
            current_user_message=said, session_id=scope.session_id, limit=2, allow_cross_session=False,
        )
        view = earth_moon_view(said, [(str(row.get("user") or ""), str(row.get("aura") or "")) for row in exchanges])
    if view is None:
        from core.cognition.scale_reading import requested_scale_views

        # A request for a measured view cannot be satisfied by an image
        # generator. The supplied-data reader handles longer descriptions.
        request = requested_scale_views(said)
        if not request:
            return None
        first, second = request.pair
        missing = f"What dimensions and units should I use for {first} and {second}?"
        if request.show_separation:
            missing += " What average center-to-center distance should the second view use?"
        output = OperationOutput(missing, False, status="scale_dimensions_needed", computation_deferred=True)
        return await _deliver_source_computation(said, output, "missing dimensions", scope.session_id)
    reply, plot = earth_moon_diagram(view)
    utterance_digest = sha256(said.encode()).hexdigest()
    plot_digest = canonical_request_hash(plot)
    if (turn := current_turn()) is not None:
        turn.record_receipt("checked_scale_diagram", {
            "utterance_digest": utterance_digest, "plot_sha256": plot_digest, "view": view,
        }, once=True)
    output = OperationOutput(reply, True, status="checked_scale_diagram",
                             computation_evidence=(utterance_digest, plot_digest))
    return await _deliver_source_computation(said, output, "the NASA reference dimensions", scope.session_id)


def _checked_observation_source(item: dict[str, Any], *, notation: str | None = None) -> bool:
    """Tie admission of a new measurement frame to an earlier delivered native proof."""
    from core.conversation.answer_provenance import AnswerProvenance
    from core.runtime.chat_delivery_journal import canonical_request_hash

    user, answer = item.get("user"), item.get("aura")
    if not isinstance(user, str) or not isinstance(answer, str):
        return False
    if notation is not None and (item.get("said_after") or item.get("identified_dialogue")
                                 or item.get("answer_incomplete")):
        return False
    request_digest = sha256(user.encode()).hexdigest()
    reply_digest = sha256(answer.encode()).hexdigest()
    provenance = AnswerProvenance.from_value(item.get("answer_provenance"))
    if (provenance is None or provenance.response_path != "native_problem_checked" or provenance.model_native_inference
            or provenance.session_id != item.get("session_id") or provenance.turn_id != item.get("delivery_turn_id")
            or provenance.answer_sha256 != reply_digest or item.get("delivered_response_sha256") != reply_digest):
        return False
    for row in provenance.specialist_findings:
        roots = row.get("evidence_roots", ())
        if (row["producer"] != "native computation" or row["source_sha256"] != request_digest
                or row.get("request_sha256") != request_digest or request_digest not in roots or len(roots) < 2):
            continue
        if notation is not None and "sha256:" + sha256(notation.encode()).hexdigest() not in roots:
            continue
        payload = {
            "request_sha256": request_digest, "source_sha256": request_digest, "producer": row["producer"],
            "observation": answer, "scope": row["scope"], "evidence_roots": roots,
        }
        if row["observation_sha256"] == canonical_request_hash(payload):
            return True
    return False


# Include a boundary beyond the maximum series to detect a truncated source.
_OBSERVATION_HISTORY = 13


def _continued_prediction(
    exchanges: list[dict[str, Any]], said: str, session: str, *, answering_turn: str = "",
) -> tuple[str, str] | None:
    from core.cognition.native_problem import read_native_request
    from core.cognition.observation_prediction import (
        continue_observations,
        is_observation_note,
        prediction_from_notes,
        read_prediction_or_inquiry,
    )
    from core.learning.ordered_observations import complete_layout, layout_gap
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.utils.injected_blocks import is_stamped_runtime_payload

    def notation_of(text: str) -> str | None:
        notation = read_native_request(text)
        return notation if notation and json.loads(notation)["backend"] == "prediction from observations" else None

    # Find the nearest source going backwards. A contiguous block of
    # measurement notes can anchor either this question or a prior one.
    # Never cross a gap, borrow an assistant reply or omit an older
    # measurement from a block cut off at the read limit.
    latest: list[dict[str, Any]] = []
    notes: list[str] = []
    seen = set()
    combined = None
    for item in reversed(exchanges):
        if (not isinstance(item, dict) or not is_stamped_runtime_payload(item) or item.get("session_id") != session
                or not isinstance(exchange_id := item.get("exchange_id"), str) or not exchange_id
                or exchange_id in seen or not isinstance(item.get("user"), str)):
            return None
        seen.add(exchange_id)
        text = item["user"]
        if is_observation_note(text):
            notes.append(text)
        elif read_prediction_or_inquiry(text) is not None and len(notes) < 2:
            # A single measurement can answer an earlier request for
            # the observation that separates two possible laws.
            combined = text
            notes.clear()
        elif notes:
            break
        elif not text.strip() or len(text) > 4096:
            return None
        latest.append(item)
        if combined is not None:
            break
    if not latest:
        return None
    sources = [(entry["exchange_id"], entry["user"]) for entry in reversed(latest)]
    reference = canonical_request_hash({"session": session, "sources": sources})
    if notes:
        if len(latest) >= _OBSERVATION_HISTORY:
            return None
        del latest[-len(notes):]
        question = latest[-1]["user"] if latest else said
        inputs = prediction_from_notes(tuple(reversed(notes)), question)
        if inputs is None:
            return None
        combined = inputs["text"]
        if not latest:
            notation = notation_of(combined)
            return (notation, reference) if notation else None
    if combined is None:
        return None
    from core.learning.prose_observations import reported_value

    anchor = latest.pop()
    # A short answer carries no information about *which* experiment was
    # performed. Reconstruct each input from the exact prior request.
    chain = [anchor, *reversed(latest)]
    responses = [item["user"] for item in chain[1:]] + [said]
    values = [reported_value(words) for words in responses]
    needs_example = layout_gap(combined) is not None
    requested = [value is not None for value in values]
    requested[0] |= needs_example
    if any(requested):
        if not _admit_measurements(exchanges, chain, requested, session, answering_turn):
            return None
        reference = canonical_request_hash({"readings": reference, "questions": [
            item["dialogue_binding"] for item, required in zip(chain, requested, strict=True) if required
        ]})

    for prior, words, value in zip(chain, responses, values, strict=True):
        notation = notation_of(combined)
        if notation is None:
            return None
        if needs_example:
            if prior.get("measurement_problem_sha256") != sha256(notation.encode()).hexdigest():
                return None
            combined = complete_layout(combined, prior["aura"], words)
            needs_example = False
        elif value is not None:
            from core.cognition.observation_prediction import measurement_reply, read_input_revision

            if prior.get("measurement_problem_sha256") != sha256(notation.encode()).hexdigest():
                return None
            delivered = prior["aura"]
            if revision := read_input_revision(prior["user"]):
                delivered = delivered.removeprefix(_revision_note(revision))
            combined = measurement_reply(combined, delivered, value)
        else:
            checked = _checked_observation_source(prior, notation=notation)
            if notes and not checked:
                return None
            combined = continue_observations(
                combined, words, allow_new_frame=checked, allow_input_revision=checked,
            )
        if combined is None:
            return None
    notation = notation_of(combined)
    return (notation, reference) if notation else None


def _admit_measurements(
    exchanges: list[dict[str, Any]], chain: list[dict[str, Any]], requested: list[bool], session: str, turn: str,
) -> bool:
    from core.conversation.answer_provenance import AnswerProvenance
    from core.conversation.rolling_dialogue import MAX_PAIRS, admitted_dialogue
    from core.conversation.transcript_scope import recorded_time
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    if not turn and (custody := current_turn_evidence_custody()) is not None:
        turn = custody.turn_id
    if not turn or len(chain) > MAX_PAIRS or any(item.get("work_notices") for item in chain):
        return False
    window = admitted_dialogue(chain, session, turn)
    if window is None or window.partial_answers or len(window.messages) != 2 * len(chain):
        return False
    if len(exchanges) > len(chain):
        boundary = exchanges[-len(chain) - 1]
        closed = recorded_time(boundary.get("timestamp")) if isinstance(boundary, dict) else None
        if closed is not None and closed > window.messages[0][2]:
            return False
    for item, required in zip(chain, requested, strict=True):
        if not required:
            continue
        origin = AnswerProvenance.from_value(item.get("answer_provenance"))
        if (origin is None or origin.model_native_inference or origin.response_path != "native_problem_unresolved"
                or origin.session_id != session or origin.turn_id != item["delivery_turn_id"]
                or origin.answer_sha256 != item["delivered_response_sha256"]):
            return False
    return True


def _continued_trials(
    exchanges: list[dict[str, Any]], said: str, session: str, *, answering_turn: str = "",
) -> tuple[str, str] | None:
    """Rebuild the exact account through every delivered request for an observation."""
    from core.cognition.transition_account import (
        possible_trial_reply,
        possible_trial_shorthand,
        possible_trial_transfer,
        transition_account_source,
    )
    from core.conversation.rolling_dialogue import MAX_PAIRS
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from interface.routes.chat_observed_procedure import read_procedure_request
    from interface.routes.chat_trial_transfer import (
        checked_trial_wording_source,
        clarified_trial_source,
        replay_kept_trial_input,
        replay_trial_input,
        trial_wording_reference,
    )

    if not answering_turn and (custody := current_turn_evidence_custody()) is not None:
        answering_turn = custody.turn_id
    chain = []
    wording_source = None
    for prior in reversed(exchanges[-MAX_PAIRS:]):
        if not isinstance(prior, dict) or not isinstance(text := prior.get("user"), str) or len(text) > 4096:
            return None
        chain.append(prior)
        if (application := read_procedure_request(text)) is not None:
            # An explicit selection cannot borrow a different report from the previous turn.
            break
        if transition_account_source(text) is not None:
            break
        if possible_trial_transfer(text):
            if len(exchanges) <= len(chain):
                return None
            source_chain = exchanges[-len(chain) - 1:]
            wording_source = checked_trial_wording_source(source_chain, session, answering_turn)
            if wording_source is None:
                joined = clarified_trial_source(exchanges, len(chain), session, answering_turn)
                if joined is None:
                    return None
                wording_source, source_chain = joined
            break
        if not possible_trial_reply(text) and not possible_trial_shorthand(text):
            return None
    else:
        return None
    chain.reverse()
    if not _admit_measurements(exchanges, chain, [True] * len(chain), session, answering_turn):
        return None

    if application is not None:
        return replay_kept_trial_input(chain, said, session, application)
    result = replay_trial_input(chain, said, wording_source)
    if result is None:
        return None
    return result, trial_wording_reference(chain if wording_source is None else source_chain, session)


def _answered_measurement(
    exchanges: list[dict[str, Any]], value: int | tuple[int, ...], session: str, turn: str,
) -> tuple[str, str] | None:
    """Only the owner can supply the missing output of a replayed question."""
    from core.learning.semantic_program_ir import semantic_value_to_json

    return _continued_prediction(exchanges, str(semantic_value_to_json(value)), session, answering_turn=turn)


def _revision_note(revision: dict[str, int]) -> str:
    pairs = ", ".join(f"{value} for “{role}”" for role, value in revision.items())
    return f"I used {pairs} in the previous question and kept the same observations. "


async def run_explicit_native_problem(said: str, *, allow_named: bool = True) -> JSONResponse | None:
    """Deliver a whole typed problem through the same checked path as a source read."""
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, read_native_request
    from core.cognition.plot_integer_function import read_written_plot
    from core.conversation.our_shared_past import current_shared_past_scope
    from interface.routes.chat_inquiry_clarification import _active_owner

    if allow_named:
        from interface.routes.chat_observed_procedure import run_chat_procedure

        if (procedure := await run_chat_procedure(said)) is not None:
            return procedure
    if said.lstrip().startswith("{"):
        if not _active_owner(said, max_chars=OBSERVED_PROBLEM_CHARS):
            return None
        notation = said
    else:
        if not _active_owner(said):
            return None
        # A specialist's reader may parse the request twice, and one of her parsers may not run on the loop.
        notation = (await asyncio.to_thread(read_native_request, said) if allow_named else None) or read_written_plot(said)
    scope = current_shared_past_scope()
    if scope is None:
        return None
    reference = ""
    revision = None
    resumed_question = False
    recent = []
    if notation is None and allow_named:
        from core.cognition.observation_prediction import (
            potential_observation_followup,
            read_input_revision,
        )
        from core.cognition.predicate_reading import clarified_predicate, possible_clarification
        from core.cognition.transition_account import (
            possible_trial_reply,
            possible_trial_shorthand,
            possible_trial_transfer,
        )
        from core.conversation.turn_evidence_custody import current_turn_evidence_custody
        from core.learning.prose_observations import reported_value
        from interface.routes.chat_memory_state import _recent_completed_conversation_exchanges

        reading = reported_value(said)
        trial = possible_trial_reply(said)
        shorthand = not trial and possible_trial_shorthand(said)
        clarification = possible_clarification(said)
        other = reading is not None or clarification or potential_observation_followup(said)
        if possible_trial_transfer(said) and (custody := current_turn_evidence_custody()) is not None:
            from core.conversation.rolling_dialogue import MAX_PAIRS
            from interface.routes.chat_trial_transfer import transfer_from_recent

            prior_trials = await _recent_completed_conversation_exchanges(
                current_user_message=said, session_id=scope.session_id, limit=MAX_PAIRS, allow_cross_session=False,
            )
            if prior_trials and (transfer := await asyncio.to_thread(
                transfer_from_recent, prior_trials, said, scope.session_id, custody.turn_id,
            )) is not None:
                notation, reference = transfer
        if shorthand and not other:
            # A shorthand learned from the speaker need not contain quotes or
            # numbers. Only reopen the longer chain after a measured question.
            last = await _recent_completed_conversation_exchanges(
                current_user_message=said, session_id=scope.session_id, limit=1, allow_cross_session=False,
            )
            trial = bool(last and last[-1].get("measurement_problem_sha256"))
        if notation is None and (trial or other):
            recent = await _recent_completed_conversation_exchanges(
                current_user_message=said, session_id=scope.session_id,
                limit=4 if not trial and reading is None and clarification else _OBSERVATION_HISTORY,
                allow_cross_session=False,
            )
            trial = trial or bool(shorthand and recent and recent[-1].get("measurement_problem_sha256"))
            carry = clarified_predicate if clarification else _continued_prediction
            continuation = await asyncio.to_thread(_continued_trials, recent, said, scope.session_id) if trial else None
            if continuation is None and reading is not None and (custody := current_turn_evidence_custody()) is not None:
                continuation = await asyncio.to_thread(
                    _answered_measurement, recent, reading, scope.session_id, custody.turn_id,
                )
            if continuation is None and (reading is None or carry is clarified_predicate):
                # A bare number answers whichever question she asked: a measurement, or what was left out of a count.
                continuation = await asyncio.to_thread(carry, recent, said, scope.session_id)
            if continuation is not None:
                notation, reference = continuation
                if carry is _continued_prediction:
                    revision = read_input_revision(said)
        if (notation is None and said.rstrip().endswith("?") and len(said) <= 2048
                and (custody := current_turn_evidence_custody()) is not None):
            from interface.routes.chat_question_continuation import HISTORY_LIMIT, continue_from_exchanges

            history = recent or await _recent_completed_conversation_exchanges(
                current_user_message=said, session_id=scope.session_id, limit=HISTORY_LIMIT, allow_cross_session=False,
            )
            if history and (followup := await asyncio.to_thread(
                continue_from_exchanges, history, said, scope.session_id, custody.turn_id,
            )) is not None:
                notation, reference = followup
                resumed_question = True
    if notation is None and allow_named:
        from interface.routes.chat_joint_measurements import recall_joint_measurements
        from interface.routes.chat_rule_recall import recall_measurement_rule

        result = await recall_measurement_rule(said, recent)
        return result if result is not None else await recall_joint_measurements(said, recent)
    if notation is None:
        return None
    result = await _work_observed_native_problem(
        notation, medium="operator", digest=sha256(said.encode()).hexdigest(), budget_s=6.0, reference=reference,
    )
    if result is None or (placed := in_its_place(said, result.value)) is None:
        return None
    if placed:
        result = replace(result, text=f"{result.text}\n\n{placed}")
    source = "the new question and the earlier stated premises" if resumed_question else "the supplied problem"
    if revision is not None:
        result = replace(result, text=_revision_note(revision) + result.text)
        source = "the supplied revision and the earlier measured question"
    return await _deliver_source_computation(said, result, source, scope.session_id)


async def run_attached_native_problem(said: str, supplied: list[str]) -> JSONResponse | None:
    """Bind a directed request to the whole text of its sole supplied attachment."""
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS
    from core.cognition.operation_requests import question_boundary_after_operation, result_consumer
    from core.conversation.attachments import attachment_ids, attachment_note, attachments_dir
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.language.english_grammar import held as grammar_is_warm
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.runtime.executors import run_blocking_io, run_interactive_cpu
    from core.runtime.the_turn_clock import time_for_supporting_read
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_http_shapes import OperationOutput
    from interface.routes.chat_inquiry_clarification import _active_owner

    if len(supplied) != 1 or not (identities := attachment_ids(supplied)) or not _active_owner(said):
        return None
    identity, = identities
    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if scope is None or custody is None or turn is None:
        return None

    def read_attached_text() -> tuple[str, str] | None:
        from pathlib import Path

        note = attachment_note(identity)
        if (note is None or note.get("kind") != "text" or not isinstance(name := note.get("name"), str)
                or type(size := note.get("size")) is not int or not 0 < size <= OBSERVED_PROBLEM_CHARS):
            return None
        try:
            with (attachments_dir() / identity / f"original{Path(name).suffix.lower()}").open("rb") as file:
                data = file.read(size + 1)
            if len(data) != size:
                return None
            content = data.decode("utf-8")
        except (OSError, UnicodeError):
            return None
        content_sha256 = sha256(data).hexdigest()
        if "content_sha256" in note and content_sha256 != note["content_sha256"]:
            return None
        digest = canonical_request_hash({"attachment": identity, "name": name, "content_sha256": content_sha256})
        return content, digest

    try:
        # The file is evidence for the calculation. Its prose cannot select
        # the operation or supply authority to perform other actions.
        def requested_source() -> tuple[str, int | None] | None:
            if result_consumer(said, predicate="solve") is not None:
                return said, None
            boundary = question_boundary_after_operation(said)
            if boundary is not None and result_consumer(producer := said[:boundary].strip(), predicate="solve") is not None:
                return producer, boundary
            return None

        # A first turn may precede the shared grammar warmup, including when
        # conversation generation is unavailable. Its load is single-flight.
        budget = time_for_supporting_read(1.5 if grammar_is_warm() else 6.0)
        requested = await run_interactive_cpu(requested_source, timeout_s=budget)
    except TimeoutError:
        return None
    if requested is None:
        return None
    producer, question_at = requested
    try:
        reading = await run_blocking_io(read_attached_text, timeout_s=time_for_supporting_read(1.5),
                                       label="attached_native_problem")
    except TimeoutError:
        result = OperationOutput("Reading the attachment exceeded this turn's time budget.",
                                 status="timeout", computation_deferred=True)
    else:
        if reading is None:
            return None
        content, digest = reading
        result = await _work_observed_problem(
            content, medium="attachment", digest=digest, budget_s=6.0, show_receipt=question_at is None,
        )
    if result is None:
        return None
    if question_at is not None:
        record_source_computation_for_question(said, producer, "attachment", question_at, result)
        return None
    return await _deliver_source_computation(said, result, "the attached file", scope.session_id)


async def execute_source_computation(
    request: SourceComputationRequest, *, budget_s: float, show_receipt: bool,
) -> OperationOutput:
    """Read and solve one source within an already-claimed foreground dispatch."""
    from core.cognition.invoking_herself import discoverable_skills
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.runtime.turn_outcome import current_turn
    from core.skills.http_request import HttpRequestSkill
    from interface.routes.chat_bound_operation import execute_bound_operation
    from interface.routes.chat_file_binding import execute_bound_file_operation
    from interface.routes.chat_http_shapes import OperationOutput

    if (turn := current_turn()) is None:
        raise RuntimeError("A source computation needs an owning turn.")
    source = request.source
    procedure = request.procedure
    compute = request.computation_name
    is_http = source.name == HttpRequestSkill.name
    medium = "http" if is_http else "file"
    source_open = f"{medium}_proof_source_open" if procedure is None else "file_procedure_source_open"

    args = source.arguments
    if args is None or source.pending is not None:
        reason = source.pending.question if source.pending else (
            "Which address should I read?" if is_http else "Which file should I use?"
        )
        return OperationOutput(reason, status=source_open)
    if discoverable_skills().get(source.name) is not source.registration:
        return OperationOutput("The reader changed before it could run. Please send the request again.",
                               status="operation_registration_changed")
    if is_http:
        output = await execute_bound_operation(request.source_clause, source, observe_http_text=True)
        if (reading := output.http_text) is None:
            return output
        digest = canonical_request_hash({"arguments": args, "response": asdict(reading)})
        message = reading.text
        content_digest = reading.content_sha256
    else:
        output = await execute_bound_file_operation(request.source_clause, source.name, args,
                                                    effect_scope="read_only", observe_text=True)
        if output.status != "bound_file_observed":
            return output
        if output.file_text is None:
            return OperationOutput("The file reader could not supply the whole text for the computation.",
                                   status=source_open)
        digest = canonical_request_hash(output.file_text.model_dump())
        message = output.file_text.text
        content_digest = sha256(message.encode()).hexdigest()
    turn.record_receipt("computation_source_observed", {
        "capability": source.name, "observation_sha256": digest,
        "content_sha256": content_digest, "computation": compute,
    }, once=True)
    if procedure is not None:
        if output.file_text is None:
            raise ValueError("procedure learning requires a file observation")
        result = await procedure(output.file_text)
        if result.get("ok") is not True or result.get("verified") is not True:
            reason = result.get("reason") or result["error"]
            deferred = result.get("status") == "deferred"
            status = "procedure_deferred" if deferred else "procedure_open"
            return OperationOutput(reason, status=status, computation_deferred=deferred)
        artifact = result["procedure_evidence"]
        turn.record_receipt("file_procedure_computation", {
            "file_observation_sha256": digest, "computation": compute,
            "procedure_receipt_sha256": artifact["receipt_sha256"],
        }, once=True)
        return OperationOutput(result["summary"], True, status="procedure_checked",
                               computation_evidence=(digest, artifact["receipt_sha256"]))
    checked = await _work_observed_problem(
        message, medium=medium, digest=digest, budget_s=budget_s, show_receipt=show_receipt,
    )
    return checked or OperationOutput(
        "The text was read. It did not supply a complete problem the solvers could use.",
        status=f"{medium}_proof_problem_open",
    )


async def run_bound_source_computation(
    said: str, request: SourceComputationRequest, *, budget_s: float, question_at: int | None = None,
) -> JSONResponse | None:
    """Bind a governed text observation to a pure computation on the entire input."""
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.errors import record_degradation
    from core.runtime.the_turn_clock import time_for_supporting_read
    from core.runtime.turn_outcome import current_turn
    from core.skills.http_request import HttpRequestSkill
    from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS
    from interface.routes.chat_http_shapes import OperationOutput
    from interface.routes.chat_inquiry_clarification import _active_owner

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    source = request.source
    if scope is None or custody is None or turn is None or not _active_owner(said):
        return None
    procedure = request.procedure
    is_http = source.name == HttpRequestSkill.name
    medium = "http" if is_http else "file"

    try:
        async with asyncio.timeout(time_for_supporting_read(budget_s)):
            if source.arguments is not None and source.pending is None and not custody.claim_capability_dispatches(
                frozenset({source.name, request.computation_name}), f"{turn.turn_id}:bound-source-computation",
            ):
                output = OperationOutput("This turn already attempted the read or computation.", status="operation_attempt_exists")
            else:
                output = await execute_source_computation(
                    request, budget_s=budget_s, show_receipt=question_at is None,
                )
    except FloorInputDeferred as exc:
        output = OperationOutput(str(exc), status=FLOOR_INPUT_DEFERRED, computation_deferred=True)
    except TimeoutError:
        output = OperationOutput("The read and computation exceeded this turn's time budget.",
                                 status="timeout", computation_deferred=True)
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.bound_source_computation", exc, enforce_failure_policy=False)
        output = OperationOutput("The read or computation did not return checked evidence.",
                                 status="floor_unresolved" if procedure is None else "procedure_open")
    if question_at is not None:
        record_source_computation_for_question(said, said[:question_at].strip(), medium, question_at, output)
        return None
    source = "the observed HTTP response" if is_http else "the file that was read"
    return await _deliver_source_computation(said, output, source, scope.session_id)


async def _deliver_source_computation(
    said: str, output: OperationOutput, source: str, session_id: str, *, partial_evidence: bool = False,
) -> JSONResponse:
    """Keep the observed input and checked result with the exact delivered answer."""
    from core.conversation.answer_provenance import answer_provenance_from_turn
    from core.conversation.supporting_evidence import record_supporting_reply_evidence
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_preflight
    from interface.routes.chat_http_shapes import observed_capability_response

    if output.computation_evidence and (output.complete or partial_evidence):
        calculation_scope = f"The calculation uses {source} as its input."
        if not output.complete:
            calculation_scope += " Other requested outcomes are unresolved."
        record_supporting_reply_evidence(
            said, producer="native computation", source=said, observed=output.text,
            scope=calculation_scope, evidence_roots=output.computation_evidence,
        )
    provenance = answer_provenance_from_turn(output.text, response_path=output.status, model_native_inference=False)
    metadata = {"answer_provenance": provenance.to_dict()}
    if output.measurement_problem_sha256:
        metadata["measurement_problem_sha256"] = output.measurement_problem_sha256
    await chat_preflight._log_exchange(
        said, output.text, session_id=session_id, record_experience=False, exchange_metadata=metadata,
    )
    record_response_path(output.status, model_generation=False)
    return observed_capability_response(said, output.text, status=output.status,
                                        complete=output.complete, approval=output.approval)


def record_source_computation_for_question(
    said: str, supporting_source: str, medium: str, question_at: int, output: OperationOutput, *, ordinal: int | None = None,
) -> None:
    """Leave the following conversational question open with its actual source result."""
    from core.conversation.supporting_evidence import (
        record_supporting_computation_disposition,
        record_supporting_reply_evidence,
    )
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.runtime.turn_outcome import current_turn

    if (turn := current_turn()) is None:
        return
    roots = output.computation_evidence
    complete = output.complete and bool(roots)
    record = {
        "request_sha256": sha256(said.encode()).hexdigest(),
        "source_sha256": sha256(supporting_source.encode()).hexdigest(), "question_at": question_at,
        "status": output.status, "complete": complete, "evidence_roots": roots,
        **({"ordinal": ordinal} if ordinal is not None else {}),
    }
    turn.record_receipt("source_computation_for_question", record, once=True)
    if complete:
        prefix = f"Calculation {ordinal}. " if ordinal is not None else ""
        record_supporting_reply_evidence(
            said, producer="source_computation", source=supporting_source, observed=prefix + output.text,
            scope="Any application to the remaining question needs its own evidence.",
            evidence_roots=roots,
        )
    else:
        budget_exhausted = output.computation_deferred
        producer = f"{medium} source" if ordinal is None else f"{medium} source {ordinal}"
        record_supporting_computation_disposition(
            said, producer=producer, source=supporting_source,
            status="deferred" if output.computation_deferred else "unresolved",
            evidence_roots=(canonical_request_hash(record),),
            detail=output.text if budget_exhausted else "",
            gap="source_budget_exhausted" if budget_exhausted else None,
        )
