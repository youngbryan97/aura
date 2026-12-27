"""Typed data flow, observation capture and evidence replay for the task engine."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from core.agency.calculation_values import calculation_input, calculation_output_names, calculation_port, checked_value
from core.agency.task_result_bindings import (
    ObservedFileText,
    ResultBinding,
    ResultPort,
    ResultTransform,
    output_digest,
    port_among,
    registered_result_input,
    registered_result_port,
)
from core.runtime.tool_result_contracts import tool_requires_reconciliation
from core.skills.action_scope import within_scope

if TYPE_CHECKING:
    from core.agency.autonomous_task_engine import TaskPlan, TaskStep


class _TaskObservations:
    """Check each step against the observations admitted for this task."""

    @staticmethod
    def _step_result_text(step: TaskStep | None) -> str:
        if step is None:
            return ""
        for value in (step.raw_result, step.result_summary):
            if value not in (None, ""):
                if isinstance(value, str):
                    return value
                try:
                    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
                except (TypeError, ValueError):
                    return str(value)
        return ""

    def _resolve_step_args(
        self, args: dict[str, Any], plan: TaskPlan, step: TaskStep, *, preflight: bool = False,
        input_digests: dict[str, str] | None = None, allow_partial_outputs: bool = False,
    ) -> dict[str, Any]:
        """Validate declared data flow and bind results once the sources are verified."""
        from .autonomous_task_engine import StepStatus

        references = re.compile(r"\{\{\s*(?:step_result:(?P<step_id>[A-Za-z0-9_.:-]+)|previous_result)\s*\}\}")
        steps = {candidate.step_id: candidate for candidate in plan.steps}
        dependencies = {key: steps[key] for key in step.depends_on if key in steps and key != step.step_id}

        def resolve(value: Any, field: str) -> Any:
            if isinstance(value, dict):
                return {key: resolve(item, field) for key, item in value.items()}
            if isinstance(value, list):
                return [resolve(item, field) for item in value]
            if isinstance(value, tuple):
                return tuple(resolve(item, field) for item in value)
            if not isinstance(value, str):
                return value

            def bind(match: re.Match[str]) -> str:
                tool = getattr(self, "_tool_registry", {}).get(step.tool)
                if field not in getattr(tool, "step_output_fields", ()):
                    raise ValueError(f"Step input {field!r} cannot receive another step's output")
                source_id = match.group("step_id")
                if source_id is None and len(dependencies) == 1:
                    source_id = next(iter(dependencies))
                source = dependencies.get(source_id)
                if source is None:
                    raise ValueError(f"Step input {field!r} needs an explicit dependency")
                if source.tool in self.NON_EXECUTING_TOOLS:
                    raise ValueError(f"Step input {field!r} needs an observed result")
                if preflight:
                    return match[0]
                if source.status != StepStatus.SUCCEEDED or not source.verified:
                    raise ValueError(f"Step input {field!r} needs a verified dependency")
                observed = self._step_result_text(source)
                if not observed:
                    raise ValueError(f"Step input {field!r} needs a result from its dependency")
                return observed

            return references.sub(bind, value)

        # A proved literal can contain the same spelling as a legacy template.
        resolved = deepcopy(args) if step.bound_operation_digest else {key: resolve(value, key) for key, value in args.items()}
        registry = getattr(self, "_tool_registry", {})
        self._verify_bound_transform(step, registry)
        checked: set[str] = set()
        visiting: set[str] = set()
        catalog: Mapping[str, Any] | None = None

        def registration_for(owner: TaskStep | None) -> Any:
            nonlocal catalog
            if owner is None or not owner.bound_operation_digest:
                return None
            if catalog is None:
                from core.cognition.invoking_herself import discoverable_skills

                catalog = discoverable_skills()
            return catalog.get(owner.tool)

        def declared_port(owner: TaskStep, field: str, binding: ResultBinding) -> tuple[TaskStep, ResultPort]:
            source = steps.get(binding.source_step) if binding.source_step in owner.depends_on else None
            if owner.calculation_output:
                if (source is None or source is owner or binding.output not in calculation_output_names(source.calculation_output)
                        or binding.put_in or source.tool in registry or owner.tool in registry
                        or source.tool in self.NON_EXECUTING_TOOLS):
                    raise ValueError("A calculation needs a direct result of an admitted earlier calculation.")
                port = calculation_port(registration_for(source), binding.output)
                if calculation_input(registration_for(owner), field) != port.annotation:
                    raise ValueError("The calculations no longer agree on the type of this result.")
                return source, port
            producer = registry.get(source.tool) if source is not None else None
            port = (port_among(getattr(producer, "result_ports", {}), binding.output) if producer is not None or source is None
                    else registered_result_port(registration_for(source), binding.output))
            if owner.tool in registry:
                accepts = getattr(registry[owner.tool], "result_input_types", {}).get(field)
            elif owner.bound_operation_digest:
                accepts = registered_result_input(registration_for(owner), field)
            else:
                accepts = None
            if (source is None or source is owner or source.tool in self.NON_EXECUTING_TOOLS or not isinstance(port, ResultPort)
                    or accepts != port.annotation or (binding.put_in and port.annotation in (int, bool, float))):
                raise ValueError(f"Step input {field!r} needs a compatible declared output from a dependency")
            return source, port

        def check_output(source: TaskStep, port: ResultPort, field: str, output: str) -> None:
            if source.status != StepStatus.SUCCEEDED or not source.verified or output not in source.observed_outputs:
                raise ValueError(f"Step input {field!r} has no verified output from its dependency")
            if source.observed_output_ports.get(output) != port.identity():
                raise ValueError(f"Step input {field!r} no longer has its admitted output contract")
            if source.step_id in checked:
                return
            if source.step_id in visiting:
                raise ValueError("retained task evidence contains a dependency cycle")
            visiting.add(source.step_id)
            digest = output_digest(
                plan.plan_id, source.step_id, source.tool, source.attempts,
                arguments=source.args, inputs=source.result_bindings, parents=source.observed_input_digests,
                outputs=source.observed_outputs, ports=source.observed_output_ports,
            )
            if digest != source.observed_output_digest:
                raise ValueError(f"Step input {field!r} has a different result from the one recorded")
            for input_field, prior_binding in source.result_bindings.items():
                prior, prior_port = declared_port(source, input_field, prior_binding)
                check_output(prior, prior_port, input_field, prior_binding.output)
                if source.observed_input_digests.get(input_field) != prior.observed_output_digest:
                    raise ValueError(f"Step input {field!r} depends on an earlier result that changed")
            visiting.remove(source.step_id)
            checked.add(source.step_id)

        for field, binding in step.result_bindings.items():
            if field in resolved:
                raise ValueError(f"Step input {field!r} has more than one source")
            source, port = declared_port(step, field, binding)
            if preflight and (
                source.status != StepStatus.SUCCEEDED
                or (allow_partial_outputs and source.observed_outputs
                    and binding.output not in source.observed_outputs)
            ):
                continue
            check_output(source, port, field, binding.output)
            observed = source.observed_outputs[binding.output]
            if step.calculation_output:
                observed = checked_value(port.annotation, observed)
            resolved[field] = binding.said_with(port.restore(observed))
            if input_digests is not None:
                input_digests[field] = source.observed_output_digest
        return resolved

    @staticmethod
    def _verify_bound_transform(step: TaskStep, registry: Mapping[str, Callable]) -> None:
        if not step.bound_transform_digest:
            return
        adapter = registry.get(step.tool)
        transform = getattr(adapter, "result_transform", None)
        if (getattr(adapter, "effect_scope", None) != "pure_compute" or not isinstance(transform, ResultTransform)
                or set(transform.input_fields) != step.result_bindings.keys()
                or not step.result_bindings.keys() <= getattr(adapter, "result_input_types", {}).keys()
                or transform.identity(adapter) != step.bound_transform_digest):
            raise ValueError("The admitted calculation changed after this task was planned.")
        if transform.peer_field and (
            step.result_bindings[transform.input_field].source_step
            == step.result_bindings[transform.peer_field].source_step
        ):
            raise ValueError("The admitted calculation needs two distinct observed results.")

    def _verify_bound_operation(self, plan: TaskPlan, step: TaskStep, arguments: dict[str, Any]) -> str | None:
        """Check the exact operation and return its admitted per-invocation effect scope."""
        from core.cognition.invoking_herself import discoverable_skills
        from core.cognition.operation_requests import registered_operation_contract

        if step.tool in self._tool_registry and not step.inquiry_source:
            raise ValueError("A local executor replaced the registered operation")
        registration = discoverable_skills().get(step.tool)
        try:
            if step.calculation_output:
                from core.agency.task_documented_computation import check_calculation

                check_calculation(plan, step, registration, arguments)
                return "pure_compute"
            # What an earlier step is to give was not there to be admitted. It is held to its own contract, and the rest
            # to what was admitted with the plan.
            admitted = {name: value for name, value in arguments.items() if name not in step.result_bindings}
            contract = registered_operation_contract(step.tool, registration, admitted, plan.goal, inquiry_source=step.inquiry_source)
            if contract.digest != step.bound_operation_digest:
                raise ValueError("The registered operation or its admitted inputs changed")
            if step.result_bindings:
                if len(admitted) != len(arguments):
                    contract = registered_operation_contract(step.tool, registration, arguments, plan.goal, inquiry_source=step.inquiry_source)
                if not within_scope(contract.effect_scope, "read_only"):
                    raise ValueError("What an earlier step gave can be read or looked up, and cannot be acted on")
        except TypeError as exc:
            raise ValueError("The registered operation could not be validated") from exc
        return contract.effect_scope

    def _check_retained_step_inputs(self, plan: TaskPlan, step: TaskStep) -> None:
        """A recovered success needs its original observation and any bound inputs."""
        result = step.raw_result
        # The persisted display string can contain ordinary fault descriptions from a verified read.
        if not result or (isinstance(result, dict) and self._tool_result_is_failure(result)) or tool_requires_reconciliation(result):
            raise ValueError(f"Retained step {step.step_id!r} lacks a successful observation")
        resolved = step.args
        if step.result_bindings or step.observed_input_digests:
            current: dict[str, str] = {}
            resolved = self._resolve_step_args(step.args, plan, step, input_digests=current)
            if current != step.observed_input_digests:
                raise ValueError(f"Step {step.step_id!r} depended on an earlier result that changed")
        if step.calculation_output or isinstance(result, Mapping) and "calculation_receipt" in result:
            from core.agency.task_documented_computation import replay_calculation
            from core.cognition.invoking_herself import discoverable_skills

            self._verify_bound_operation(plan, step, resolved)
            replay_calculation(plan, step, discoverable_skills().get(step.tool))
            return
        if step.tool == "compare_observed_text":
            from core.agency.task_procedure_transforms import checked_file_text_comparison

            # Earlier builds stored the whole small receipt as a display string.
            if isinstance(result, str) and result.startswith("[dict keys=5] "):
                try:
                    result = json.loads(result.removeprefix("[dict keys=5] "))
                except (ValueError, RecursionError):
                    result = None
            if not checked_file_text_comparison(resolved, result) or step.result_summary != result["summary"]:
                raise ValueError("The retained comparison did not match its observed texts.")
        if step.inquiry_source:
            from core.agency.task_inquiry import check_inquiry
            from core.cognition.invoking_herself import discoverable_skills

            self._verify_bound_operation(plan, step, resolved)
            if not isinstance(result, Mapping):
                raise ValueError("The retained inquiry lacks its source observations.")
            try:
                complete, summary = check_inquiry(discoverable_skills().get(step.tool), step.inquiry_source,
                                                  resolved, result, step.bound_operation_digest)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("The retained source receipt could not be checked.") from exc
            if not complete or summary != step.result_summary:
                raise ValueError("The retained inquiry does not establish its reported result.")
        from core.cognition.floor_execution import FLOOR_TASK_TOOL

        problem = resolved.get("problem")
        if isinstance(result, dict) and "computation_receipt" in result:
            if not self._checked_computation_receipt(result, problem):
                raise ValueError(f"Retained step {step.step_id!r} has a different computation receipt")
            summary = result.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError(f"Retained step {step.step_id!r} lacks its computation summary")
            expected = self._compact_tool_result(summary)
            if put := [str(resolved[field]) for field, binding in step.result_bindings.items() if binding.put_in]:
                expected = self._compact_tool_result(f"{'; '.join(put)}: {expected}")
            if step.result_summary != expected:
                raise ValueError(f"Retained step {step.step_id!r} has a different computation summary")
        elif step.tool == FLOOR_TASK_TOOL:
            from core.cognition.native_problem import (
                OBSERVED_PROBLEM_CHARS,
                native_directive_input,
                read_native_problem,
            )

            if isinstance(problem, ObservedFileText):
                native = read_native_problem(problem.text, max_chars=OBSERVED_PROBLEM_CHARS) is not None
            else:
                native = isinstance(problem, str) and native_directive_input(problem) is not None
            if native:
                raise ValueError(f"Retained step {step.step_id!r} lacks its computation receipt")

    def _capture_bound_outputs(self, step: TaskStep, plan: TaskPlan, result: Any) -> None:
        from .autonomous_task_engine import StepStatus

        uses = {
            binding.output for follower in plan.steps if follower.status == StepStatus.PENDING
            for binding in follower.result_bindings.values()
            if binding.source_step == step.step_id
        }
        if step.calculation_output:
            self._verify_bound_operation(plan, step, step.args)
            admitted = set(calculation_output_names(step.calculation_output))
            if uses - admitted:
                raise ValueError("A dependent requested an unadmitted output.")
            uses = admitted
        if not uses:
            return
        declared = getattr(self._tool_registry[step.tool], "result_ports", {}) if step.tool in self._tool_registry else None
        registration = None
        if declared is None and step.bound_operation_digest:
            from core.cognition.invoking_herself import discoverable_skills

            catalog = discoverable_skills()
            registration = catalog.get(step.tool)
        if step.calculation_output:
            ports = {key: calculation_port(registration, key) for key in uses}
        else:
            ports = {
                key: port for key in uses
                if (port := registered_result_port(registration, key) if declared is None else port_among(declared, key)) is not None
            }
        values, contracts = {}, {}
        first_failure = None
        for key in sorted(uses):
            try:
                port = ports[key]
                value = port.capture(result, max_bytes=self.MAX_BOUND_RESULT_BYTES)
                contract = port.identity()
            except (KeyError, TypeError, ValueError) as exc:
                if first_failure is None:
                    first_failure = exc
                continue
            values[key], contracts[key] = value, contract
        if first_failure is not None and (step.calculation_output or not values or step.read_only_at_dispatch is not True):
            raise first_failure
        step.observed_output_digest = output_digest(
            plan.plan_id, step.step_id, step.tool, step.attempts,
            arguments=step.args, inputs=step.result_bindings, parents=step.observed_input_digests,
            outputs=values, ports=contracts,
        )
        step.observed_outputs = values
        step.observed_output_ports = contracts
        if step.calculation_output:
            from core.agency.task_documented_computation import retain_calculation

            retain_calculation(plan, step, registration, result, self.MAX_BOUND_RESULT_BYTES)

    @staticmethod
    def _checked_computation_receipt(result: Mapping[str, Any], problem: Any) -> bool:
        from hashlib import sha256

        from core.cognition.native_problem import (
            OBSERVED_PROBLEM_CHARS,
            directive_notation_limit,
            native_directive_input,
            read_native_problem,
        )
        from core.runtime.chat_delivery_journal import canonical_request_hash

        receipt = result.get("computation_receipt")
        if not isinstance(receipt, dict):
            return False
        if receipt.get("schema") == "aura.floor_analysis.v1":
            from core.cognition.floor_execution import check_floor_result

            if isinstance(problem, ObservedFileText):
                root = "file-reading:" + canonical_request_hash(problem.model_dump())
                return check_floor_result(result, problem.text, source_root=root)
            return isinstance(problem, str) and check_floor_result(result, problem, source_root="task-floor-request")
        if receipt.get("schema") != "aura.native_problem_result.v1":
            return False
        body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
        try:
            if receipt.get("receipt_sha256") != canonical_request_hash(body):
                return False
        except (TypeError, ValueError, RecursionError):
            return False
        complete = receipt.get("complete") is True and (
            receipt.get("status") == "checked"
            or (receipt.get("status") == "supported" and receipt.get("backend") == "stochastic choice acquisition")
        )
        if not complete:
            return False
        if isinstance(problem, ObservedFileText):
            source = problem.text
            roots = ("file-reading:" + canonical_request_hash(problem.model_dump()),)
            admitted = read_native_problem(source, max_chars=OBSERVED_PROBLEM_CHARS)
        elif isinstance(problem, str):
            source = native_directive_input(problem)
            if source is None:
                return False
            roots = (sha256(problem.encode()).hexdigest(),) if source != problem else ()
            admitted = read_native_problem(source, max_chars=directive_notation_limit(problem, source))
        else:
            return False
        if not (
            isinstance(receipt.get("source_roots"), (list, tuple))
            and tuple(receipt["source_roots"]) == roots
            and receipt.get("source_sha256") == sha256(source.encode()).hexdigest()
            and admitted is not None
            and admitted == (receipt.get("backend"), receipt.get("way"), receipt.get("inputs"))
        ):
            return False
        from core.cognition.worked_apart import passes_required_replay

        if not passes_required_replay(
            admitted[0], admitted[2],
            tuple(receipt.get(name) for name in ("asked", "answer", "method", "worker_evidence")),
        ):
            return False
        if admitted[0] == "observed task evaluation":
            from core.cognition.observed_task_learning import (
                ObservedTaskEvaluation,
                describe_observed_task_evaluation,
                evaluate_observed_task,
            )

            try:
                replayed = evaluate_observed_task(ObservedTaskEvaluation.model_validate(admitted[2]))
                evidence = receipt.get("worker_evidence")
                if not isinstance(evidence, dict) or canonical_request_hash(evidence) != canonical_request_hash(replayed):
                    return False
            except (TypeError, ValueError, RecursionError):
                return False
            asked, answer, method = describe_observed_task_evaluation(replayed)
            summary = f"{asked[:1].upper()}{asked[1:]} yielded {answer}. {method}"
            return (
                (receipt.get("asked"), receipt.get("answer"), receipt.get("method")) == (asked, answer, method)
                and result.get("summary", summary) == summary
            )
        if admitted[0] == "stochastic choice acquisition":
            from core.cognition.stochastic_choice_acquisition import (
                StochasticChoiceWorld,
                describe_stochastic_comparison,
                recheck_stochastic_snapshot,
            )

            spec = StochasticChoiceWorld.model_validate(admitted[2])
            evidence = receipt.get("worker_evidence")
            if (receipt.get("status") != "supported" or not isinstance(evidence, dict)
                    or evidence.get("status") != "supported"
                    or not recheck_stochastic_snapshot(
                        spec, evidence.get("statistical_comparison"),
                    )):
                return False
            if tuple(receipt.get(field) for field in ("asked", "answer", "method")) != describe_stochastic_comparison(
                spec, evidence["statistical_comparison"],
            ):
                return False
        return True
