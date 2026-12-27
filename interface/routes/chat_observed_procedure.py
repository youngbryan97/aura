"""Learn and reuse a checked procedure from the owner's stated observations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from sqlite3 import Error as SqliteError
from typing import TYPE_CHECKING, Any

from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.learning.passage_procedure import PASSAGE_SCHEMA, passage_index_form, passage_inputs, passage_key
from core.learning.prose_observations import valid_label
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.executors import run_blocking_io, run_interactive_cpu
from core.runtime.state_ownership import state_root
from core.runtime.the_turn_clock import time_for_supporting_read
from interface.routes.chat_http_shapes import OperationOutput

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse

_COMMAND = re.compile(
    r"(?:(?:learn and keep|derive and keep) a procedure from(?: these observations)?\s*:)"
    r"\s*(?P<observations>\S[\s\S]*)|"
    r"apply (?:the )?(?:kept )?procedure "
    r"(?:(?P<mark>`?)(?P<reference>[0-9a-f]{64})(?P=mark)|"
    r'for (?:"(?P<result>[^"\r\n]{1,96})"|“(?P<curly_result>[^”\r\n]{1,96})”))'
    r" to\s+(?P<inputs>\S[\s\S]*)",
    re.IGNORECASE,
)
_KEEP_PREVIOUS = re.compile(
    r"(?:(?:please )?|(?:can|could|would) you )"
    r"(?:keep|remember) (?:that|this|the (?:last|previous)) (?:procedure|rule)[.!?]?", re.IGNORECASE,
)
_LEARN_FILE = re.compile(
    r"(?:(?:please\s+)|(?:(?:can|could|would) you\s+))?"
    r"(?:learn and keep|derive and keep) a procedure from (?:the measurements in )?"
    r"(?P<source>`[^`\r\n]+`)[.!?]?",
    re.IGNORECASE,
)
_LEARN_BROWSER = re.compile(
    r"(?:learn and keep|derive and keep) a procedure from this browser trial:\s*"
    r"(?P<trial>\{[\s\S]*\}|(?:find|read)\s+[^\r\n]+\r?\n\s*<[\s\S]+>)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ProcedureRequest:
    source: str
    reference: str | None
    result_name: str | None = None


def read_procedure_request(said: str) -> ProcedureRequest | None:
    """The complete turn must select learning or one previously kept procedure."""
    match = _COMMAND.fullmatch(said.strip())
    if match is None:
        return None
    reference = match["reference"]
    result_name = match["result"] or match["curly_result"]
    if result_name is not None:
        result_name = " ".join(result_name.casefold().split())
        if not valid_label(result_name):
            return None
    return ProcedureRequest(
        match["inputs"] if reference or result_name else match["observations"],
        reference.casefold() if reference else None, result_name,
    )


def _key(scope: str, receipt_id: str) -> str:
    return canonical_request_hash({"owner": scope, "observed_procedure": receipt_id})


def _result_key(owner: str, result: str) -> str:
    return canonical_request_hash({"owner": owner, "procedure_result": result})


def _belongs_to(owner: str, family: str, recipe: dict[str, Any]) -> bool:
    reference = recipe.get("receipt_sha256")
    examples = recipe.get("examples")
    # This index supplies named connections only. Positions in an unnamed
    # passage cannot stand in for roles in another saved computation.
    return (isinstance(reference, str) and family == _key(owner, reference)
            and isinstance(examples, dict) and examples.get("schema") != PASSAGE_SCHEMA)


def _candidate_procedures(owner: str, source: str) -> tuple[dict[str, Any], ...]:
    from core.learning.composed_procedure import candidate_records

    records = _memory().recent(lambda family, recipe: _belongs_to(owner, family, recipe), limit=128)
    return candidate_records(source, records)


def _named_procedures(
    owner: str, result: str, source: str, *, exact_inputs: bool = False,
) -> tuple[dict[str, Any], ...]:
    from core.learning.observed_procedure import matches_application_inputs, read_application_inputs

    def same_result(recipe: dict[str, Any]) -> bool:
        examples = recipe.get("examples")
        return isinstance(examples, dict) and examples.get("outcome") == result

    def owned_legacy(family: str, recipe: dict[str, Any]) -> bool:
        return _belongs_to(owner, family, recipe)

    memory = _memory()
    structure = _result_key(owner, result)
    try:
        named_inputs = read_application_inputs(source)
    except ValueError:
        named_inputs = {}

    def compatible(recipe: dict[str, Any]) -> bool:
        if not same_result(recipe):
            return False
        try:
            values = named_inputs or read_application_inputs(source, examples=recipe["examples"])
        except (TypeError, ValueError, KeyError):
            return False
        return matches_application_inputs(recipe, values)

    if named_inputs or source.lstrip().startswith("("):
        matching = memory.analogues(
            "", structure, limit=2, accepts_unindexed=owned_legacy,
            compatible=compatible,
        )
        if matching:
            return matching
    if exact_inputs:
        return ()
    # A unique result can still ask for missing inputs. When several
    # results remain, the caller requests an exact procedure reference.
    return memory.analogues("", structure, limit=2, compatible=same_result, accepts_unindexed=owned_legacy)


def _memory() -> FloorPolicyMemory:
    return FloorPolicyMemory(state_root() / "data" / "owner_observed_procedures.sqlite3")


def _open(text: str, *, deferred: bool = False) -> OperationOutput:
    status = "native_problem_deferred" if deferred else "native_problem_unresolved"
    return OperationOutput(text, status=status, computation_deferred=deferred)


def _passage_index(owner: str, form: str) -> str:
    return canonical_request_hash({"owner": owner, "question_form": form})


def _matching_passages(owner: str, form: str, question: str) -> tuple[dict[str, Any], ...]:
    def compatible(recipe: dict[str, Any]) -> bool:
        examples = recipe.get("examples")
        if not isinstance(examples, dict) or examples.get("schema") != PASSAGE_SCHEMA:
            return False
        try:
            passage_inputs(question, examples)
        except (TypeError, ValueError, KeyError):
            return False
        return True

    # Older recipes were indexed in the original sentence order. A
    # second valid rule in either index still needs an explicit choice.
    memory = _memory()
    matches = []
    for key in dict.fromkeys((form, passage_index_form(form))):
        matches.extend(memory.analogues("", _passage_index(owner, key), limit=2, compatible=compatible))
        if len(matches) >= 2:
            break
    return tuple(matches)


async def _keep_checked_rule(owner: str, artifact: dict[str, Any]) -> bool:
    examples = artifact["examples"]
    if examples["schema"] == PASSAGE_SCHEMA:
        if not (form := passage_key(examples["example"])):
            return False
        structure = _passage_index(owner, passage_index_form(form))
    else:
        structure = _result_key(owner, examples["outcome"])
    try:
        return await run_blocking_io(
            lambda: _memory().keep(_key(owner, artifact["receipt_sha256"]), artifact, structure=structure),
            timeout_s=0.75,
        )
    except (OSError, SqliteError, TimeoutError):
        return False


async def _compute(
    asked: ProcedureRequest, owner: str, request_digest: str, *, observation_source: str = "",
    for_calculation: bool = False,
) -> OperationOutput:
    from core.cognition.worked_apart import DeferredWork, Worked, worked_apart
    from core.learning.observed_procedure import verifies_observed_procedure_source

    origin = "owner-chat:" + request_digest
    if observation_source:
        origin += ":observation:" + observation_source
    reference = asked.reference
    retained = None
    prior = ()
    try:
        if reference:
            retained = await run_blocking_io(lambda: _memory().get(_key(owner, reference)), timeout_s=0.75)
            if not retained or retained.get("receipt_sha256") != reference:
                return _open("I couldn't find that kept procedure in your account.")
            if retained.get("schema") == "aura.trial_report.v1":
                if for_calculation:
                    return _open("A trial account does not supply a numeric measurement.")
                from interface.routes.chat_trial_transfer import apply_trial_report

                return await apply_trial_report(retained, owner, reference, asked.source, request_digest)
            if asked.result_name:
                examples = retained.get("examples")
                if not isinstance(examples, dict) or examples.get("outcome") != asked.result_name:
                    return _open("The saved reference describes a different result.")
        elif asked.result_name:
            matches = await run_blocking_io(_named_procedures, owner, asked.result_name, asked.source, timeout_s=0.75)
            if not matches:
                return _open("I couldn't find a procedure for that result in your account.")
            if len(matches) != 1:
                return _open("More than one kept procedure supplies that result. Use the reference for the one you want.")
            retained, = matches
            reference = retained.get("receipt_sha256")
            if not isinstance(reference, str) or not re.fullmatch(r"[0-9a-f]{64}", reference):
                return _open("The kept procedure's reference could not be checked.")
            # The index selects a candidate. Read it back through its
            # owner and reference before allowing execution.
            exact = await run_blocking_io(lambda: _memory().get(_key(owner, reference)), timeout_s=0.75)
            examples = retained.get("examples")
            if exact != retained or not isinstance(examples, dict) or examples.get("outcome") != asked.result_name:
                return _open("The result name did not lead to a checked reference.")
        else:
            prior = await run_blocking_io(_candidate_procedures, owner, asked.source, timeout_s=0.75)
    except (OSError, SqliteError, TimeoutError):
        return _open("The kept procedures are temporarily unavailable.", deferred=True)

    arguments: dict[str, Any] = {"text": asked.source, "path": origin, "apply": reference is not None}
    if retained is not None:
        arguments["retained_artifact"] = retained
    if prior:
        arguments["prior_artifacts"] = prior
    result = await worked_apart("observed_procedure", arguments, within_s=time_for_supporting_read(6.0))
    if isinstance(result, DeferredWork):
        return _open(result.explanation, deferred=True)
    if not isinstance(result, Worked) or result.engine != "observed_procedure":
        return _open("The procedure engine did not return a checked result.")
    if not result.established:
        return _open(result.how)

    artifact = result.evidence
    try:
        checked = await run_interactive_cpu(
            verifies_observed_procedure_source, asked.source, origin, artifact,
            apply=reference is not None, retained_artifact=retained, prior_artifacts=prior, timeout_s=1.5,
        )
    except TimeoutError:
        return _open("The independent procedure check reached its time limit.", deferred=True)
    if not checked or artifact is None:
        return _open("The procedure did not replay against the supplied observations.")

    receipt_id = artifact["receipt_sha256"]
    parents = ()
    if reference:
        value = dumps(artifact["result"], ensure_ascii=False)
        subject = "The kept procedure"
        if asked.result_name and asked.reference:
            subject += f" for **{asked.result_name}**"
        text = f"{subject} computes {value} for these inputs."
        if not artifact["input_previously_checked"]:
            text += " This case is a prediction from the procedure. Its outcome hasn't been observed."
    elif artifact["examples"]["schema"] == PASSAGE_SCHEMA:
        if not await _keep_checked_rule(owner, artifact):
            return _open("The procedure passed its checks, but I couldn't confirm it was kept.")
        count = len(artifact["check_receipts"])
        example = artifact["examples"]["example"]
        text = (f"I kept the calculation and its wording. It reproduced the training cases and all "
                f"{count} distinct check cases. Keep the same setting and change the inputs in a question "
                f"like this one.\n\n{example}\n\nThe precise reference is `{receipt_id}`.")
    else:
        if not (names := artifact["examples"].get("fields")):
            return _open("Name each input and the outcome in the observations so the procedure can be applied.")
        result_name = artifact["examples"]["outcome"]
        if not await _keep_checked_rule(owner, artifact):
            return _open("The procedure passed its checks, but I couldn't confirm it was kept.")
        checks = len(artifact["check_receipts"])
        fields = ", ".join(names)
        reused = ""
        if chain := artifact.get("composition"):
            from core.learning.composed_procedure import composition_steps

            steps = composition_steps(chain, tuple(names), result_name)
            parents = tuple(reference for _, reference in steps)
            intermediate = ", ".join(f"**{role}**" for role, _ in steps[:-1])
            count = "two" if len(steps) == 2 else str(len(steps))
            reused = f"I connected {count} kept procedures through the measured {intermediate}. "
        elif transfer := artifact.get("transfer"):
            parent = next(p for p in prior if p["receipt_sha256"] == transfer["parent"])
            reused = f"I reused the computation for **{parent['examples']['outcome']}**. "
            if mapping := transfer["mapping"]:
                reused += "I matched " + ", ".join(f"{a} to {b}" for a, b in mapping.items()) + ". "
            else:
                reused += "Several input pairings gave the same computation. "
        example = "…"
        if "notation" in artifact["examples"]:
            from core.learning.learned_layout import restore_layout

            layout = restore_layout(artifact["examples"])
            reused += layout.describe()
            example = layout.blank_result(artifact["examples"])
        text = (
            f"{reused}I kept a procedure with inputs **{fields}**. It reproduced the training cases "
            f"and all {checks} distinct check cases.\n\n"
            f"Use `Apply the kept procedure for “{result_name}” to {example}` with the new inputs. "
            f"The precise reference is `{receipt_id}`."
        )
    evidence = (request_digest, receipt_id)
    if observation_source:
        evidence += (observation_source,)
    if reference:
        evidence += (reference,)
    elif parents:
        evidence += parents
    elif artifact.get("transfer"):
        evidence += (artifact["transfer"]["parent"],)
    # A list of object names can be empty. Its type is still nominal.
    numeric = reference and for_calculation and artifact.get("result_kind", "integer") == "integer"
    return OperationOutput(text, complete=True, status="native_problem_checked",
                           computation_evidence=evidence,
                           calculation_outputs={"value": artifact["result"]} if numeric else None)


async def _learn_from_file(said: str, source: str, owner: str) -> OperationOutput:
    from core.cognition.invoking_herself import discoverable_skills
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.turn_outcome import current_turn
    from core.skills.action_scope import declared_action_scopes, resolve_skill_target
    from core.skills.file_operation import FileOperationSkill
    from interface.routes.chat_file_binding import execute_bound_file_operation, read_file_operation

    name = FileOperationSkill.name
    custody, turn = current_turn_evidence_custody(), current_turn()
    registration = discoverable_skills().get(name)
    if registration is None or custody is None or turn is None:
        return _open("The current turn has no governed file reader.")
    try:
        reading = await run_interactive_cpu(
            read_file_operation, f"Read {source}.", registration,
            timeout_s=time_for_supporting_read(6.0),
        )
    except TimeoutError:
        return _open("Checking the measurement file request reached its time limit.", deferred=True)
    args = reading.arguments if reading is not None else None
    if args is None or args.get("action") != "read":
        return _open("I couldn't bind the named measurement file to a read.")
    if (discoverable_skills().get(name) is not registration
            or declared_action_scopes(resolve_skill_target(registration)).get("read") != "read_only"):
        return _open("The registered reader could not authorize this read-only operation.")
    if not custody.claim_capability_dispatch(name, f"{turn.turn_id}:procedure-source"):
        return _open("This turn already attempted a file read.")
    output = await execute_bound_file_operation(said, name, args, effect_scope="read_only", observe_text=True)
    if output.status != "bound_file_observed":
        return output
    if output.file_text is None:
        return _open("Learning needs the whole measurement file. The reader returned only a preview.")
    observation = canonical_request_hash(output.file_text.model_dump())
    turn.record_receipt("computation_source_observed", {
        "capability": name, "observation_sha256": observation,
        "content_sha256": sha256(output.file_text.text.encode()).hexdigest(),
        "computation": "keep_observed_procedure",
    }, once=True)
    return await _compute(ProcedureRequest(output.file_text.text, None), owner, sha256(said.encode()).hexdigest(),
                          observation_source=observation)


async def _learn_from_browser(said: str, source: str, owner: str) -> OperationOutput:
    from core.cognition.invoking_herself import discoverable_skills
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.turn_outcome import current_turn
    from core.skills.action_scope import resolve_skill_target
    from core.skills.browser_measurement_receipt import verified_browser_rule
    from core.skills.browser_workflow import BrowserMeasurementSpec, BrowserWorkflowSkill
    from core.skills.catalog_policy import effect_scope_of
    from interface.routes.chat_capability_inventory import _execute_governed_live_skill

    try:
        request = BrowserMeasurementSpec.from_trial(source)
    except ValueError:
        return _open("Keeping a browser procedure needs the offline document, table caption and outcome column.")
    name = BrowserWorkflowSkill.name
    registration = discoverable_skills().get(name)
    custody, turn = current_turn_evidence_custody(), current_turn()
    if (registration is None or resolve_skill_target(registration) is not BrowserWorkflowSkill
            or effect_scope_of(name, registration) != "sandboxed_compute" or custody is None or turn is None):
        return _open("The current turn has no governed browser trial.")
    if not custody.claim_capability_dispatch(name, f"{turn.turn_id}:browser-procedure-source"):
        return _open("This turn already attempted a browser trial.")
    arguments = {"trial": source}
    digest = sha256(said.encode()).hexdigest()
    turn.record_receipt("operation_arguments_bound", {
        "utterance_digest": digest, "capability": name, "operation": "learn",
        "argument_digest": canonical_request_hash(arguments), "arguments": ["trial"],
    }, once=True)
    result = await _execute_governed_live_skill(name, arguments, objective=said, extra_context={
        "route": "chat.bound_operation", "origin": "desktop_ui", "source": "desktop_ui",
        "authorised_effect_scope": "sandboxed_compute", "required_skills": (name,),
    })
    if result.get("ok") is not True or result.get("effect_verified") is not True:
        return _open(str(result.get("error") or "The browser trial supplied no checked procedure."))
    try:
        artifact = await run_interactive_cpu(
            verified_browser_rule, result.get("receipt"), request.document, request.caption, request.outcome,
            discover=request.observation == "find_table", timeout_s=2.0,
        )
    except TimeoutError:
        return _open("Checking the browser procedure reached its time limit.", deferred=True)
    if artifact is None:
        return _open("The learned procedure could not be matched to the confirmed table.")
    if not await _keep_checked_rule(owner, artifact):
        return _open("The browser procedure passed its checks, but I couldn't confirm it was kept.")
    ref, checks = artifact["receipt_sha256"], len(artifact["check_receipts"])
    fields = ", ".join(artifact["examples"]["fields"])
    route = result["receipt"].get("discovery")
    path = ""
    if route:
        steps = len(route["replay"]["actions"])
        unit = "control step" if steps == 1 else "control steps"
        path = f"I reached the table again by repeating {steps} {unit}. "
    text = (f"{path}I kept a procedure for **{request.outcome}** with inputs **{fields}**. "
            f"It reproduced the training cases and all {checks} distinct check cases. "
            f"The precise reference is `{ref}`.")
    evidence = (digest, result["receipt"]["receipt_sha256"], ref)
    return OperationOutput(text, complete=True, status="native_problem_checked", computation_evidence=evidence)


def _previous_observations(
    exchanges: list[dict[str, Any]], session: str,
) -> tuple[ProcedureRequest, str] | None:
    from json import loads

    from core.cognition.native_problem import read_native_request
    from core.cognition.observation_prediction import procedure_examples_from_prediction
    from core.utils.injected_blocks import is_stamped_runtime_payload
    from interface.routes.chat_floor_analysis import (
        _checked_observation_source,
        _continued_prediction,
    )

    if not exchanges:
        return None
    last = exchanges[-1]
    if (not is_stamped_runtime_payload(last) or last.get("session_id") != session
            or not last.get("exchange_id") or not _checked_observation_source(last)):
        return None
    notation = read_native_request(last["user"])
    history = ""
    if notation is None and (carried := _continued_prediction(exchanges[:-1], last["user"], session)):
        notation, history = carried
    if notation is None or not _checked_observation_source(last, notation=notation):
        return None
    source = loads(notation)
    if source["backend"] != "prediction from observations":
        return None
    try:
        examples = procedure_examples_from_prediction(source["inputs"]["text"])
    except (ValueError, KeyError):
        return None
    receipt = canonical_request_hash({
        "session": session, "exchange": last["exchange_id"], "turn": last["delivery_turn_id"],
        "notation_sha256": sha256(notation.encode()).hexdigest(),
        "delivered_sha256": last["delivered_response_sha256"], "conversation_sources": history,
    })
    return ProcedureRequest(dumps(examples, ensure_ascii=False), None), receipt



async def run_chat_procedure(said: str) -> JSONResponse | None:
    from core.conversation.our_shared_past import current_shared_past_scope
    from interface.routes.chat_floor_analysis import _deliver_source_computation
    from interface.routes.chat_inquiry_clarification import _active_owner

    if not _active_owner(said):
        return None
    file_request = _LEARN_FILE.fullmatch(said.strip())
    browser_request = _LEARN_BROWSER.fullmatch(said.strip())
    asked = read_procedure_request(said)
    previous = asked is None and _KEEP_PREVIOUS.fullmatch(" ".join(said.split())) is not None
    if (scope := current_shared_past_scope()) is None:
        return None
    owner = canonical_request_hash({"principal": scope.principal_id, "surface": scope.principal_surface})
    if asked and (asked.reference or asked.result_name):
        from interface.routes.chat_procedure_calculation import apply_then_calculate

        if (response := await apply_then_calculate(said, owner, scope.session_id)) is not None:
            return response
    if re.fullmatch(r"(?:please )?keep (?:this|that) trial account[.!]?", " ".join(said.casefold().split())):
        from interface.routes.chat_trial_transfer import keep_previous_account

        result = await keep_previous_account(owner, scope.session_id, said)
        return await _deliver_source_computation(said, result, "the preceding checked trial account", scope.session_id)
    if asked is None and not previous and file_request is None and browser_request is None:
        if not (form := passage_key(said)):
            return None
        try:
            matches = await run_blocking_io(_matching_passages, owner, form, said, timeout_s=0.75)
        except (OSError, SqliteError, TimeoutError):
            return None
        if not matches:
            return None
        if len(matches) != 1:
            result = _open("Several kept calculations fit this question. Which reference should I use?")
            return await _deliver_source_computation(said, result, "the saved calculations", scope.session_id)
        reference = matches[0].get("receipt_sha256")
        if not isinstance(reference, str) or not re.fullmatch(r"[0-9a-f]{64}", reference):
            return None
        # The index can nominate a reference only. Reopen it under this
        # owner's key in _compute, and recheck the entire new case there.
        asked = ProcedureRequest(said, reference)
    if file_request is not None:
        result = await _learn_from_file(said, file_request["source"], owner)
        return await _deliver_source_computation(said, result, "the measured examples read from the file", scope.session_id)
    if browser_request is not None:
        result = await _learn_from_browser(said, browser_request["trial"], owner)
        return await _deliver_source_computation(said, result, "the confirmed measurements in the browser", scope.session_id)
    observation_source = ""
    if previous:
        from interface.routes.chat_floor_analysis import _OBSERVATION_HISTORY
        from interface.routes.chat_memory_state import _recent_completed_conversation_exchanges

        exchanges = await _recent_completed_conversation_exchanges(
            current_user_message=said, session_id=scope.session_id,
            limit=_OBSERVATION_HISTORY, allow_cross_session=False,
        )
        try:
            recovered = await run_interactive_cpu(_previous_observations, exchanges, scope.session_id, timeout_s=1.5)
        except TimeoutError:
            result = _open("I couldn't finish checking the earlier measurements in this turn.", deferred=True)
            return await _deliver_source_computation(said, result, "the preceding exchange", scope.session_id)
        if recovered is None:
            result = _open("I couldn't find a checked measurement procedure in the preceding exchange.")
            return await _deliver_source_computation(said, result, "the preceding exchange", scope.session_id)
        asked, observation_source = recovered
    result = await _compute(asked, owner, sha256(said.encode()).hexdigest(),
                            observation_source=observation_source)
    source = ("the referenced procedure and the supplied inputs" if asked.reference or asked.result_name
              else "the supplied observations and the separate check cases")
    return await _deliver_source_computation(said, result, source, scope.session_id)
