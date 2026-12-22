"""Universal typed observe -> model -> gate -> act -> learn kernel."""
from __future__ import annotations

import asyncio
import logging
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_async_lock
from core.runtime.task_ownership import drain_owned_awaitable

from .action_gateway import EnvironmentActionGateway, GatewayDecision
from .action_semantics import ActionSemanticDecision
from .adapter import EnvironmentAdapter, EnvironmentUnavailableError, ExecutionResult
from .belief_graph import EnvironmentBeliefGraph
from .blackbox import BlackBoxRecorder, BlackBoxRow
from .command import ActionIntent, CommandCompiler, CommandSpec
from .crisis import CrisisManager
from .episode_manager import EpisodeManager
from .governance_bridge import GovernanceDecision
from .homeostasis import Homeostasis
from .modal import ModalManager
from .observation import Observation
from .options import OptionCompiler, OptionLibrary
from .outcome_attribution import OutcomeAssessment, OutcomeAttributor
from .parsed_state import ParsedState
from .prediction_error import PredictionErrorComputer
from .receipt_chain import EnvironmentActionReceipt
from .simulation import SimulationBundle, TacticalSimulator
from .state_compiler import StateCompiler

logger = logging.getLogger(__name__)



@dataclass
class EnvironmentFrame:
    observation: Observation
    parsed_state: ParsedState
    belief_hash_before: str
    belief_hash_after: str
    selected_option: str = ""
    action_intent: ActionIntent | None = None
    gateway_decision: GatewayDecision | None = None
    receipt: EnvironmentActionReceipt | None = None
    execution_result: ExecutionResult | None = None
    post_observation: Observation | None = None
    post_parsed_state: ParsedState | None = None
    outcome_assessment: OutcomeAssessment | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _restrict_environment_effect(
    decision: ActionSemanticDecision, command: CommandSpec, receipt_id: str, *, autonomous: bool = True,
) -> ActionSemanticDecision:
    """Read the measured policy only as additional constraints on a compiled effect."""
    from core.being.runtime import current_closed_loop_policy

    if not decision.allowed or not command.is_effectful():
        return decision
    policy = current_closed_loop_policy()
    reasons = []
    if not receipt_id or command.receipt_id != receipt_id or (
        policy is not None and policy.require_receipts and command.trace_id != receipt_id
    ):
        reasons.append("command_not_bound_to_current_receipt")
    if policy is not None and autonomous:
        if not 0 <= decision.risk_score <= policy.tool_risk_budget:
            reasons.append("closed_loop_risk_budget_exceeded")
        if not policy.allow_high_risk_tools and command.intent.risk in {"risky", "irreversible", "forbidden"}:
            reasons.append("closed_loop_high_risk_disabled")
    if not reasons:
        return decision
    return replace(decision, allowed=False, reasons=[*decision.reasons, *reasons])


class EnvironmentKernel:
    """Small environment OS kernel.

    It does not replace Aura's older embodied runtime; it supplies the typed
    contract and evidence trail that adapters and existing systems can share.
    """

    def __init__(
        self,
        *,
        adapter: EnvironmentAdapter,
        state_compiler: StateCompiler | None = None,
        command_compiler: CommandCompiler | None = None,
        trace_path: str | Path | None = None,
    ) -> None:
        self.adapter = adapter
        self.environment_id = adapter.environment_id
        self._run_lock = checked_async_lock("environment_kernel.run")
        if state_compiler is None:
            from .registry import get_environment_registry

            registered = get_environment_registry().get_state_compiler(adapter.environment_id)
            self.state_compiler = registered or getattr(adapter, "state_compiler", None) or StateCompiler()
        else:
            self.state_compiler = state_compiler
        self.command_compiler = command_compiler or CommandCompiler(self.environment_id)
        from .generic_command_handlers import register_generic_handlers
        register_generic_handlers(self.command_compiler)
        self.belief = EnvironmentBeliefGraph()
        from .policy.policy_orchestrator import PolicyOrchestrator
        self.policy = PolicyOrchestrator()
        from .governance_bridge import EnvironmentGovernanceBridge
        self.governance_bridge = EnvironmentGovernanceBridge()
        self.modal_manager = ModalManager()
        self.gateway = EnvironmentActionGateway(modal_manager=self.modal_manager)
        self.homeostasis = Homeostasis()
        self.options = OptionLibrary()
        self.option_compiler = OptionCompiler()
        self.simulator = TacticalSimulator()
        self.prediction_error = PredictionErrorComputer()
        self.outcomes = OutcomeAttributor()
        self.crisis = CrisisManager()
        from .outcome.semantic_diff import SemanticDiffLearner
        self.semantic_diff = SemanticDiffLearner()
        from .action_semantics import ActionSemanticsValidator
        self.action_semantics = ActionSemanticsValidator()
        from .experience_replay import HindsightReplayBuffer
        self.replay_buffer = HindsightReplayBuffer()
        from .abstraction_discovery import AbstractionDiscoveryEngine
        self.abstraction_discovery = AbstractionDiscoveryEngine()
        from .cognition_router import CognitionRouter
        self.cognition_router = CognitionRouter()
        from .action_budget import ActionBudget
        self.action_budget = ActionBudget(
            max_total_steps=100000,
            max_irreversible_actions=25,
            max_unknown_actions=250,
            max_repeated_failures=12,
            max_modal_steps=500,
            max_resource_cost=100000.0,
        )
        from .curriculum import CurriculumEngine
        self.curriculum = CurriculumEngine()
        from .external_validation import ExternalTaskProofGate
        self.external_proof_gate = ExternalTaskProofGate()
        self.last_external_evidence = None
        from .boundary_guard import BoundaryGuard
        self.boundary_guard = BoundaryGuard()
        from .run_manager import RunManager
        self.run_manager = RunManager()
        self.htn_planner = self.policy.strategic_policy.planner
        self.blackbox = BlackBoxRecorder(trace_path)
        self.episode: EpisodeManager | None = None
        self.run_id = ""
        self.frames: list[EnvironmentFrame] = []
        # Cross-episode learning stores
        from core.environment.outcome.ledger import OutcomeLedger
        from core.memory.procedural.store import ProceduralMemoryStore

        from .runtime_workspace import environment_runtime_dir
        aura_data_dir = environment_runtime_dir(self.environment_id, purpose="learning")
        self.causal_model = None       # set externally to CausalWorldModel if available
        self.outcome_ledger = OutcomeLedger(aura_data_dir / "outcome_ledger.json")
        self.procedural_store = ProceduralMemoryStore(aura_data_dir / "procedural_store.json")
        self.episodic_memory = None    # set externally to EpisodicMemory if available
        self.macro_inducer = None      # set externally to MacroInducer if available
        self.competence_tracker: dict[str, dict] = {}  # action_name -> {attempts, successes, last_score}
        self.world_state = None
        self.advanced_cognition = None
        self._bind_aura_services()

    async def start(self, *, run_id: str, seed: int | None = None) -> None:
        async with self._run_lock:
            if self.run_manager.current_record is not None:
                raise EnvironmentUnavailableError("close the current environment run before opening another")
            await self._start(run_id=run_id, seed=seed)

    async def _start(self, *, run_id: str, seed: int | None) -> None:
        self.run_id = run_id
        self.episode = EpisodeManager(run_id, self.environment_id)
        
        # Seed Aura's goals
        from core.environment.strategy.goal_seeder import seed_aura_goals
        seed_aura_goals(self.htn_planner, self.environment_id)
        await self.adapter.start(run_id=run_id, seed=seed)
        self.run_manager.mode = self._infer_run_mode()
        capabilities = getattr(self.adapter, "capabilities", None)
        capabilities_payload = asdict(capabilities) if is_dataclass(capabilities) else {}
        self.run_manager.start_run(
            run_id=run_id,
            environment_id=self.environment_id,
            adapter_config={
                "adapter": self.adapter.__class__.__name__,
                "capabilities": capabilities_payload,
            },
        )

    async def observe(self) -> EnvironmentFrame:
        async with self._run_lock:
            return await self._observe()

    async def _observe(self) -> EnvironmentFrame:
        observation = await self.adapter.observe()
        if (observation.environment_id, observation.run_id) != (self.environment_id, self.run_id):
            raise EnvironmentUnavailableError("observation belongs to a different environment run")
        belief_before = self.belief.stable_hash()
        parsed = self.state_compiler.compile(observation)
        self.belief.update_from_parsed_state(parsed)
        belief_after = self.belief.stable_hash()
        resources = self.homeostasis.extract(parsed)
        homeostasis = self.homeostasis.assess(resources)
        if self.episode:
            self.episode.transition(
                valid_state=True,
                stable=not homeostasis.critical_resources and parsed.modal_state is None,
                critical_risk=bool(homeostasis.critical_resources),
            )
        frame = EnvironmentFrame(
            observation=observation,
            parsed_state=parsed,
            belief_hash_before=belief_before,
            belief_hash_after=belief_after,
            metadata={"homeostasis": asdict(homeostasis)},
        )
        self.frames.append(frame)
        self._publish_observation(frame.observation, parsed)
        self._trace(frame)
        return frame

    async def step(self, intent: ActionIntent | None = None) -> EnvironmentFrame:
        requested = deepcopy(intent)
        async with self._run_lock:
            if self.run_manager.current_record is None:
                raise EnvironmentUnavailableError("environment action requires an active run")
            return await self._step(requested)

    async def _step(self, intent: ActionIntent | None) -> EnvironmentFrame:
        autonomous = intent is None
        started = time.time()
        frame = await self._observe()
        parsed = frame.parsed_state
        if parsed.modal_state and parsed.modal_state.requires_resolution:
            safe_response = self.modal_manager.resolve(
                parsed.modal_state, 
                intent_name=intent.name if intent else None, 
                intent_parameters=intent.parameters if intent else None
            )
            intent = ActionIntent(
                name="resolve_modal",
                parameters={"response": safe_response},
                expected_effect="modal_cleared",
                risk="safe",
                tags={"modal"},
            )
            frame.selected_option = "RESOLVE_MODAL"
        elif intent is None:
            intent = self.policy.select_action(
                parsed_state=parsed,
                belief=self.belief,
                homeostasis=self.homeostasis,
                episode=self.episode,
                recent_frames=self.frames,
            )
            frame.selected_option = intent.name

        advanced_gate = self._advanced_pre_action_gate(frame, intent)
        if advanced_gate:
            frame.metadata["advanced_cognition_gate"] = self._jsonish_advanced_gate(advanced_gate)
            if not advanced_gate.get("allowed"):
                decision = GatewayDecision(
                    approved=False,
                    action_intent=None,
                    reason="advanced_cognition_gate_refused",
                    vetoes=["advanced_cognition_gate_refused"],
                    decision_id=advanced_gate.get("receipt", {}).get("receipt_id", "advanced_gate_veto"),
                )
                frame.action_intent = intent
                frame.gateway_decision = decision
                receipt = EnvironmentActionReceipt(
                    receipt_id=f"envrcpt_{self.run_id}_{parsed.sequence_id}_{len(self.frames)}",
                    run_id=self.run_id,
                    sequence_id=parsed.sequence_id,
                    environment_id=self.environment_id,
                    observation_id=frame.observation.stable_hash(),
                    belief_hash_before=frame.belief_hash_after,
                    action_intent_id=intent.intent_id(),
                    gateway_decision_id=decision.decision_id,
                    will_receipt_id=None,
                    authority_receipt_id=advanced_gate.get("receipt", {}).get("receipt_id"),
                )
                frame.receipt = receipt
                receipt.finalize(status="blocked", belief_hash_after=frame.belief_hash_after)
                self._record_action_budget(
                    frame,
                    intent,
                    irreversible=intent.risk == "irreversible",
                    unknown="unknown" in intent.tags,
                    modal=bool(parsed.modal_state),
                    failed=True,
                )
                self._trace(frame, latency_ms=(time.time() - started) * 1000)
                return frame
            selected_payload = advanced_gate.get("selected")
            replacement = self._intent_from_advanced_selection(frame, intent, selected_payload)
            if replacement.intent_id() != intent.intent_id():
                frame.metadata["advanced_cognition_replaced_intent"] = {
                    "from": intent.name,
                    "to": replacement.name,
                    "reason": "safer_transfer_or_reflex_selection",
                }
                intent = replacement
                frame.selected_option = f"ADVANCED_COGNITION:{intent.name}"

        sim = self.simulator.simulate(self.belief, intent)
        
        gov_decision = await self.governance_bridge.decide_action(intent)
        will_id = gov_decision.will_receipt_id if gov_decision.approved else None
        auth_id = gov_decision.authority_receipt_id if gov_decision.approved else None
        if not gov_decision.approved or not (will_id or auth_id):
            reason = "governance_receipt_missing" if gov_decision.approved else gov_decision.reason or "governance_veto"
            decision = GatewayDecision(
                approved=False,
                action_intent=None,
                reason=reason,
                vetoes=[reason],
                decision_id="gov_veto",
            )
            decision_id = decision.decision_id
        else:
            decision = self.gateway.approve(
                intent,
                modal_state=parsed.modal_state,
                simulation=sim,
                uncertainty=max(parsed.uncertainty.values()) if parsed.uncertainty else 0.0,
                context_id=parsed.context_id or "default",
                authority_receipt_id=gov_decision.authority_receipt_id,
            )
            decision_id = decision.decision_id
            
        frame.action_intent = intent
        frame.gateway_decision = decision
        receipt = EnvironmentActionReceipt(
            receipt_id=f"envrcpt_{self.run_id}_{parsed.sequence_id}_{len(self.frames)}",
            run_id=self.run_id,
            sequence_id=parsed.sequence_id,
            environment_id=self.environment_id,
            observation_id=frame.observation.stable_hash(),
            belief_hash_before=frame.belief_hash_after,
            action_intent_id=intent.intent_id(),
            gateway_decision_id=decision_id,
            will_receipt_id=will_id,
            authority_receipt_id=auth_id,
        )
        frame.receipt = receipt
        if not decision.approved:
            receipt.finalize(status="blocked", belief_hash_after=frame.belief_hash_after)
            self.gateway.record_failure(intent.name, parsed.context_id or "default")
            self._finalize_environment_authority(gov_decision, success=False)
            self._record_action_budget(
                frame,
                intent,
                irreversible=intent.risk == "irreversible",
                unknown="unknown" in intent.tags,
                modal=bool(parsed.modal_state),
                failed=True,
            )
            self._trace(frame, latency_ms=(time.time() - started) * 1000)
            return frame
        try:
            command = self.command_compiler.compile(
                deepcopy(intent), trace_id=receipt.receipt_id, receipt_id=receipt.receipt_id,
            )
            if command.intent != intent:
                raise ValueError("compiled_command_has_different_intent")
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            result = ExecutionResult(False, receipt.receipt_id, None, error=f"action_compilation_error:{type(exc).__name__}:{exc}")
            frame.execution_result = result
            receipt.finalize(status="failed", belief_hash_after=frame.belief_hash_after)
            self.gateway.record_failure(intent.name, parsed.context_id or "default")
            self._finalize_environment_authority(gov_decision, success=False)
            self._record_action_budget(
                frame,
                intent,
                irreversible=intent.risk == "irreversible",
                unknown="unknown" in intent.tags,
                modal=bool(parsed.modal_state),
                failed=True,
            )
            self._trace(frame, latency_ms=(time.time() - started) * 1000)
            return frame
        semantic_decision = self.action_semantics.validate(
            intent=intent,
            command=command,
            parsed_state=parsed,
            simulation=sim,
        )
        semantic_decision = _restrict_environment_effect(
            semantic_decision, command, receipt.receipt_id, autonomous=autonomous,
        )
        frame.metadata["action_semantics"] = semantic_decision.to_dict()
        if not semantic_decision.allowed:
            receipt.finalize(status="blocked", belief_hash_after=frame.belief_hash_after)
            frame.execution_result = ExecutionResult(False, command.command_id, None, error=";".join(semantic_decision.reasons))
            self.gateway.record_failure(intent.name, parsed.context_id or "default")
            self._finalize_environment_authority(gov_decision, success=False)
            self._record_action_budget(
                frame,
                intent,
                irreversible=semantic_decision.irreversible,
                unknown=semantic_decision.requires_observation,
                modal=bool(parsed.modal_state),
                failed=True,
            )
            self._trace(frame, latency_ms=(time.time() - started) * 1000)
            return frame
        receipt.command_id = command.command_id
        completion = await drain_owned_awaitable(
            self._execute_and_observe(frame, gov_decision, command, semantic_decision, sim, intent, started),
            name=f"EnvironmentOutcome:{receipt.receipt_id}", owner="environment_kernel",
        )
        outcome = completion.task.result()
        if completion.cancellation is not None:
            raise completion.cancellation
        return outcome

    async def _execute_and_observe(
        self, frame: EnvironmentFrame, gov_decision: GovernanceDecision, command: CommandSpec,
        semantic_decision: ActionSemanticDecision, sim: SimulationBundle, intent: ActionIntent, started: float,
    ) -> EnvironmentFrame:
        receipt = frame.receipt
        parsed = frame.parsed_state
        assert receipt is not None
        try:
            result = await self.adapter.execute(command)
        except (EnvironmentUnavailableError, OSError, RuntimeError) as exc:
            record_degradation("environment_kernel", exc, severity="warning",
                               action="retained the attempt without attributing a world outcome")
            result = ExecutionResult(False, command.command_id, None, error=str(exc) or type(exc).__name__)
        frame.execution_result = result
        matches_command = result.command_id == command.command_id
        self._finalize_environment_authority(gov_decision, success=matches_command and bool(result.ok))
        receipt.execution_result_id = result.command_id if matches_command else None
        obs_after = result.observation_after
        if matches_command and result.ok and obs_after is None:
            try:
                obs_after = await self.adapter.observe()
            except (EnvironmentUnavailableError, OSError, RuntimeError) as exc:
                record_degradation("environment_kernel", exc, severity="warning",
                                   action="recorded the transport without a world outcome")

        if not matches_command:
            receipt.observation_gap = "execution_command_mismatch"
        elif obs_after is None:
            receipt.observation_gap = "observation_missing"
        elif (obs_after.environment_id, obs_after.run_id) != (self.environment_id, self.run_id):
            receipt.observation_gap = "observation_run_mismatch"
        elif obs_after.sequence_id <= frame.observation.sequence_id:
            receipt.observation_gap = "observation_not_newer_than_action"

        if receipt.observation_gap:
            # The actuator may already have acted. A mismatched result can
            # neither update beliefs nor authorize replaying the command.
            frame.execution_result = ExecutionResult(
                matches_command and result.ok, command.command_id, None,
                error=(result.error if matches_command else None) or receipt.observation_gap,
            )
            receipt.finalize(status="outcome_unverified", belief_hash_after=frame.belief_hash_after)
            self._record_action_budget(
                frame, intent, irreversible=semantic_decision.irreversible, unknown=True,
                modal=bool(parsed.modal_state), failed=matches_command and not result.ok,
            )
            self.run_manager.record_step(frame)
            if receipt.observation_gap in {"execution_command_mismatch", "observation_run_mismatch"}:
                self.run_manager.mark_contaminated(receipt.observation_gap)
                self._end_terminal_run("contamination", final_score=0.0)
            elif not self.adapter.is_alive():
                self._end_terminal_run("crash", final_score=0.0)
            self._trace(frame, latency_ms=(time.time() - started) * 1000)
            return frame

        assert obs_after is not None
        receipt.observation_after_id = obs_after.stable_hash()
        parsed_after = self.state_compiler.compile(obs_after)
        self.belief.update_from_parsed_state(parsed_after)
        frame.post_observation = obs_after
        frame.post_parsed_state = parsed_after
        frame.belief_hash_after = self.belief.stable_hash()

        if not result.ok:
            # A fresh sample can update perception even when transport did
            # not establish that this command caused the observed change.
            receipt.finalize(status="failed", belief_hash_after=frame.belief_hash_after)
            self._publish_observation(obs_after, parsed_after)
            self._record_action_budget(
                frame, intent, irreversible=semantic_decision.irreversible, unknown=True,
                modal=bool(parsed.modal_state), failed=True,
            )
            self.run_manager.record_step(frame)
            if not self.adapter.is_alive():
                self._end_terminal_run("crash", final_score=0.0)
            self._trace(frame, latency_ms=(time.time() - started) * 1000)
            return frame

        # Semantic diff
        resource_delta = self.semantic_diff.resource_changes(parsed, parsed_after)
        semantic_events = self.semantic_diff.compute_diff(parsed, parsed_after, resource_changes=resource_delta)
        observed_events = list(dict.fromkeys(event.name for event in semantic_events))
        self.semantic_diff.learn_from_transition(parsed, intent, parsed_after, events=semantic_events)
        
        expected = sim.hypotheses[0].predicted_events if sim.hypotheses else []
        pe = self.prediction_error.compute(action_id=intent.intent_id(), expected_events=expected, observed_events=observed_events)
        new_ids = parsed_after.observed_ids - parsed.observed_ids
        novelty = len(new_ids) / len(parsed_after.observed_ids) if new_ids else 0.0
        observation_only = not command.is_effectful() and any(step.kind == "observe" for step in command.steps)
        outcome = self.outcomes.assess(
            action=intent.name,
            expected_effect=intent.expected_effect,
            observed_events=observed_events,
            prediction_error=pe,
            resource_delta=resource_delta,
            information_gain=novelty,
            observation_action=observation_only,
        )
        frame.outcome_assessment = outcome
        receipt.finalize(status="executed", belief_hash_after=frame.belief_hash_after)

        # --- Cross-system wiring: outcome -> learning stores ---
        # 1. Causal model: ground with empirical observations
        if self.causal_model and observed_events:
            causal_model, weight = self.causal_model, 1.0 if outcome.success_score > 0.5 else -0.5

            def observed() -> None:
                for event_name in observed_events:
                    causal_model.add_observation(intent.name, event_name, weight)

            # Each observation saves the graph to disk: off the event loop.
            await asyncio.to_thread(observed)

        # 2. Outcome ledger: record structured outcome for cross-episode transfer
        if self.outcome_ledger:
            try:
                self.outcome_ledger.record_outcome(
                    action=intent.name,
                    env_id=self.environment_id,
                    ctx_id=parsed.context_id or "default",
                    success=outcome.success_score > 0.5,
                    score=outcome.success_score,
                    consequences=observed_events,
                )
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("environment_kernel", exc, severity="warning", action="continued after outcome ledger write failed")

        # 3. Procedural memory: record both wins and failures so future
        # retrieval can avoid compounding an attractive but brittle tactic.
        if self.procedural_store:
            try:
                self.procedural_store.record_outcome(
                    environment_family=self.environment_id.split(":")[0],
                    context_signature=parsed.context_id or "default",
                    action=intent.name,
                    parameters=intent.parameters,
                    observed_events=observed_events,
                    success=outcome.success_score > 0.5,
                    outcome_score=outcome.success_score,
                    risk_score=max(outcome.harm_score, outcome.surprise if outcome.surprise >= 0.5 else 0.0),
                    failure_conditions=[] if outcome.success_score > 0.5 else [outcome.lesson or "low_outcome_score"],
                )
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("environment_kernel", exc, severity="warning", action="continued after procedural memory write failed")

        # 4. Episodic memory: record notable events (deaths, surprises, milestones)
        if self.episodic_memory and (outcome.is_death or outcome.surprise > 0.5):
            try:
                episode_id = await self.episodic_memory.record_episode_async(
                    context=f"{self.environment_id}: {parsed.context_id or 'default'}",
                    action=intent.name,
                    outcome=", ".join(observed_events) or "The expected effect was not observed.",
                    success=outcome.success_score > 0.5,
                    lessons=[outcome.lesson] if outcome.lesson else None,
                    importance=1.0 if outcome.is_death else outcome.surprise,
                    source="environment_kernel",
                    metadata={
                        "environment_id": self.environment_id,
                        "run_id": receipt.run_id,
                        "transition_receipt_id": receipt.receipt_id,
                        "observation_before_id": receipt.observation_id,
                        "observation_after_id": receipt.observation_after_id,
                    },
                    idempotency_key=f"{self.environment_id}:{receipt.receipt_id}",
                )
                if episode_id:
                    frame.metadata["outcome_episode_id"] = episode_id
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("environment_kernel", exc, severity="warning", action="continued after episodic memory write failed")

        # 5. HTN planner: feed semantic events as completion signals
        self.htn_planner.update(parsed_after, self.belief)

        # 6. Competence tracker: structured capability measurement
        ct = self.competence_tracker.setdefault(intent.name, {"attempts": 0, "successes": 0, "last_score": 0.0})
        ct["attempts"] += 1
        if outcome.success_score > 0.5:
            ct["successes"] += 1
        ct["last_score"] = outcome.success_score
        self.curriculum.record_result(
            environment_family=self.environment_id.split(":")[0],
            objective=intent.name,
            outcome_score=outcome.success_score,
            bottleneck="surprise" if outcome.surprise > 0.5 else ("resource" if resource_delta else "policy"),
        )
        next_curriculum = self.curriculum.propose_next_task(environment_family=self.environment_id.split(":")[0])
        if next_curriculum is not None:
            frame.metadata["curriculum_next"] = next_curriculum.to_dict()

        # GLaDOS: adapt a self-test difficulty toward this capability's frontier, so
        # Aura is continually challenged just past its current ability as it improves.
        try:
            from core.container import ServiceContainer as _SC

            _chamber = _SC.get("glados", default=None)
            if _chamber is not None:
                _chamber.record_result(intent.name, passed=outcome.success_score > 0.5)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "GLaDOS did not record the result, so self-test difficulty does not adapt (%s: %s)",
                type(exc).__name__,
                exc,
            )
        self._record_action_budget(
            frame,
            intent,
            irreversible=semantic_decision.irreversible,
            unknown=semantic_decision.requires_observation or "unknown" in intent.tags,
            modal=bool(parsed.modal_state),
            cost=float(result.metadata.get("resource_cost", 0.0) or 0.0),
            failed=outcome.success_score <= 0.5,
        )

        # 7. Macro inducer: collect action traces for N-gram mining
        if self.macro_inducer:
            try:
                self.macro_inducer.record_step(intent.name)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("environment_kernel", exc, severity="debug", action="skipped macro induction for this step")

        self.replay_buffer.add_transition(
            environment_id=self.environment_id,
            context_id=parsed.context_id or "default",
            action=intent,
            before=parsed,
            after=parsed_after,
            outcome=outcome,
            observed_events=observed_events,
        )
        for abstraction in self.abstraction_discovery.observe_transition(
            environment_id=self.environment_id,
            context_id=parsed.context_id or "default",
            action=intent,
            outcome=outcome,
            observed_events=observed_events,
            parsed_after=parsed_after,
        ):
            frame.metadata.setdefault("emergent_abstractions", []).append(abstraction.to_dict())
        self._publish_experience_outcome(frame, intent, outcome, observed_events)
        self._advanced_after_action(frame, intent, outcome, resource_delta)

        # 8. RunManager: record step
        self.run_manager.record_step(frame)
        self._publish_outcome(frame, semantic_events, resource_delta)

        terminal_reason = self._terminal_reason(outcome)
        if terminal_reason:
            self._end_terminal_run(terminal_reason, final_score=outcome.success_score)

        self._trace(frame, latency_ms=(time.time() - started) * 1000)
        return frame

    def _end_terminal_run(self, terminal_reason: str, *, final_score: float) -> None:
        if self.episode:
            self.episode.transition(terminal=True)
        if self.run_manager.current_record is not None:
            self.run_manager.end_run(terminal_reason=terminal_reason, frames=self.frames, final_score=final_score)
            self._refresh_external_evidence()

    async def close(self) -> None:
        async with self._run_lock:
            await self._close()

    async def _close(self) -> None:
        if self.run_manager.current_record is not None:
            self.run_manager.end_run(
                terminal_reason="closed",
                frames=self.frames,
                final_score=self.frames[-1].outcome_assessment.success_score
                if self.frames and self.frames[-1].outcome_assessment
                else 0.0,
            )
            self._refresh_external_evidence()
        if self.episode:
            self.episode.transition(terminal=True)
            self.episode.transition()
        await asyncio.to_thread(self.save_learning_stores)
        await self.adapter.close()

    def save_learning_stores(self) -> None:
        from core.governance_context import local_internal_governed_scope
        try:
            with local_internal_governed_scope("save_learning_stores", domain="file_write"):
                if self.outcome_ledger:
                    try:
                        self.outcome_ledger.save()
                    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                        record_degradation("environment_kernel", exc, severity="warning", action="continued after outcome ledger save failed")
                if self.procedural_store:
                    try:
                        self.procedural_store.save()
                    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                        record_degradation("environment_kernel", exc, severity="warning", action="continued after procedural store save failed")
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("environment_kernel", exc, severity="warning", action="continued after save learning stores governance block")

    def _trace(self, frame: EnvironmentFrame, *, latency_ms: float = 0.0) -> None:
        parsed = frame.post_parsed_state or frame.parsed_state
        self.blackbox.record(
            BlackBoxRow(
                run_id=self.run_id or frame.observation.run_id,
                sequence_id=frame.observation.sequence_id,
                environment_id=self.environment_id,
                context_id=parsed.context_id,
                raw_observation_hash=frame.observation.stable_hash(),
                parsed_state_ref=parsed.stable_hash(),
                belief_hash_before=frame.belief_hash_before,
                selected_option=frame.selected_option,
                action_intent=asdict(frame.action_intent) if frame.action_intent else {},
                gateway_decision=asdict(frame.gateway_decision) if frame.gateway_decision else {},
                will_receipt_id=frame.receipt.will_receipt_id if frame.receipt else None,
                command_spec={"command_id": frame.receipt.command_id} if frame.receipt and frame.receipt.command_id else {},
                execution_result=asdict(frame.execution_result) if frame.execution_result else {},
                semantic_events=[event.to_dict() for event in parsed.semantic_events],
                outcome_assessment=asdict(frame.outcome_assessment) if frame.outcome_assessment else {},
                transition_receipt=asdict(frame.receipt) if frame.receipt else {},
                belief_hash_after=frame.belief_hash_after,
                latency_ms=latency_ms,
            )
        )

    def _bind_aura_services(self) -> None:
        """Connect kernel learning to Aura's existing organs when present."""
        try:
            from core.container import ServiceContainer
        # not a failure: the module is optional here, and its absence is the answer.
        except ImportError:
            return
        self.world_state = ServiceContainer.get("world_state", default=None)
        self.causal_model = ServiceContainer.get("causal_world_model", default=self.causal_model)
        self.episodic_memory = ServiceContainer.get("episodic_memory", default=self.episodic_memory)
        self.macro_inducer = ServiceContainer.get("macro_inducer", default=self.macro_inducer)
        try:
            # One organism-wide runtime with an organism-wide state home. The
            # accessor resolves the container instance or constructs it in the
            # shared learning workspace — never in this environment's own
            # directory, which used to capture every domain's learning for
            # whichever environment booted first.
            from core.advanced_cognition import get_advanced_cognition_runtime

            self.advanced_cognition = get_advanced_cognition_runtime()
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            self.advanced_cognition = None
            record_degradation(
                "environment_kernel",
                exc,
                severity="warning",
                action="continued without advanced cognition runtime",
            )
        try:
            ServiceContainer.register_instance(f"environment_kernel:{self.environment_id}", self, required=False)
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("environment_kernel", exc, severity="debug", action="continued without environment kernel service registration")

    def _advanced_observation(self, frame: EnvironmentFrame) -> dict[str, Any]:
        parsed_payload = frame.parsed_state.to_json_safe()
        raw_payload = frame.observation.to_json_safe() if hasattr(frame.observation, "to_json_safe") else {}
        return {
            "domain": self.environment_id,
            "state": {
                "parsed": parsed_payload,
                "raw": raw_payload,
                "belief_hash": frame.receipt.belief_hash_before if frame.receipt else frame.belief_hash_after,
            },
            "timestamp": frame.observation.timestamp,
            "source": "environment_kernel",
            "confidence": max(0.1, 1.0 - max(frame.parsed_state.uncertainty.values()) if frame.parsed_state.uncertainty else 0.75),
        }

    def _advanced_action_candidates(self, intent: ActionIntent) -> list[dict[str, Any]]:
        risk_tier = {"safe": 1, "caution": 2, "risky": 3, "irreversible": 4, "forbidden": 5}
        reversible = intent.risk not in {"irreversible", "forbidden"}
        candidates = [
            {
                "action_id": intent.intent_id(),
                "kind": intent.name,
                "params": dict(intent.parameters or {}),
                "reversible": reversible,
                "authority_tier": risk_tier.get(intent.risk, 2),
                "expected_cost": 0.15 if intent.risk == "safe" else 0.35,
                "tags": tuple(sorted(intent.tags or set())),
            },
            {
                "action_id": "adv_observe",
                "kind": "observe",
                "params": {},
                "reversible": True,
                "authority_tier": 0,
                "expected_cost": 0.05,
                "tags": ("probe", "safe"),
            },
            {
                "action_id": "adv_wait",
                "kind": "wait",
                "params": {},
                "reversible": True,
                "authority_tier": 0,
                "expected_cost": 0.03,
                "tags": ("safe",),
            },
            {
                "action_id": "adv_retreat",
                "kind": "retreat_to_safety",
                "params": {},
                "reversible": True,
                "authority_tier": 1,
                "expected_cost": 0.12,
                "tags": ("movement", "safety"),
            },
        ]

        # Cognitive informational/passive loop suppression
        recent_passive = 0
        informational_names = {"observe", "wait", "search", "inventory", "inspect", "diagnose", "far_look"}
        for frame in self.frames[-8:]:
            act_name = frame.action_intent.name if frame.action_intent else None
            if act_name in informational_names:
                recent_passive += 1

        if recent_passive >= 4:
            # Strip observe and wait to force active options / prevent deadlock
            candidates = [c for c in candidates if c["kind"] not in {"observe", "wait"}]

        return candidates

    def _advanced_pre_action_gate(self, frame: EnvironmentFrame, intent: ActionIntent) -> dict[str, Any] | None:
        if self.advanced_cognition is None:
            return None
        try:
            observation = self._advanced_observation(frame)
            risk_tolerance = {
                "safe": 0.7,
                "caution": 0.55,
                "risky": 0.4,
                "irreversible": 0.25,
                "forbidden": 0.0,
            }.get(intent.risk, 0.5)
            return self.advanced_cognition.pre_action_gate(
                observation,
                self._advanced_action_candidates(intent),
                risk_tolerance=risk_tolerance,
            )
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "environment_kernel",
                exc,
                severity="warning",
                action="advanced cognition gate unavailable; continued to canonical governance",
            )
            return None

    def _intent_from_advanced_selection(
        self,
        frame: EnvironmentFrame,
        original: ActionIntent,
        selected: dict[str, Any] | None,
    ) -> ActionIntent:
        if not selected or selected.get("action_id") == original.intent_id():
            return original
        if original.risk == "safe" and not frame.parsed_state.hazards and "unknown" not in original.tags:
            return original
        kind = str(selected.get("kind") or "observe")
        if kind not in {"observe", "wait", "retreat_to_safety", "stabilize_resource"}:
            return original
        return ActionIntent(
            name=kind,
            parameters=dict(selected.get("params") or {}),
            expected_effect="observation_updated" if kind == "observe" else "risk_reduced",
            risk="safe",
            tags=set(selected.get("tags") or ("safe",)),
            requires_authority=False,
        )

    def _finalize_environment_authority(self, decision: Any, *, success: bool) -> None:
        if not decision:
            return
        token_id = getattr(decision, "capability_token_id", None)
        intent_id = getattr(decision, "executive_intent_id", None)
        if not (token_id or intent_id):
            return
        try:
            from core.executive.authority_gateway import get_authority_gateway

            get_authority_gateway().finalize_tool_execution(
                executive_intent_id=intent_id,
                capability_token_id=token_id,
                success=success,
            )
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "environment_kernel",
                exc,
                severity="warning",
                action="continued after environment authority finalization failed",
            )

    def _jsonish_advanced_gate(self, gate: dict[str, Any]) -> dict[str, Any]:
        payload = dict(gate)
        physical = dict(payload.get("physical") or {})
        grounded = physical.get("grounded_state")
        if grounded is not None:
            physical["grounded_state"] = {
                "state_id": getattr(grounded, "state_id", ""),
                "hazards": list(getattr(grounded, "hazards", []) or []),
                "resources": dict(getattr(grounded, "resources", {}) or {}),
                "confidence": getattr(grounded, "confidence", 0.0),
            }
        payload["physical"] = physical
        return payload

    def _advanced_after_action(
        self,
        frame: EnvironmentFrame,
        intent: ActionIntent,
        outcome: OutcomeAssessment,
        resource_delta: dict[str, float],
    ) -> None:
        if self.advanced_cognition is None:
            return
        try:
            action_id = intent.intent_id()
            gate = frame.metadata.get("advanced_cognition_gate") or {}
            forecast = gate.get("selected_prediction") or {}
            forecast_action = forecast.get("action") or {}
            same_action = (
                forecast_action.get("action_id") == action_id
                and forecast_action.get("kind") == intent.name
                and forecast_action.get("params") == intent.parameters
            )
            assert frame.receipt is not None and frame.receipt.observation_after_id is not None
            payload = self.advanced_cognition.after_action(
                self._advanced_observation(frame),
                {
                    "action_id": action_id,
                    "kind": intent.name,
                    "params": dict(intent.parameters or {}),
                    "reversible": intent.risk not in {"irreversible", "forbidden"},
                    "authority_tier": {"safe": 1, "caution": 2, "risky": 3, "irreversible": 4, "forbidden": 5}.get(intent.risk, 2),
                    "expected_cost": 0.2,
                    "tags": tuple(sorted(intent.tags or set())),
                },
                {
                    "success": outcome.success_score > 0.5,
                    "reward": outcome.success_score,
                    "harm": outcome.harm_score,
                    "surprise": outcome.surprise,
                    "resources_delta": {str(k): float(v) for k, v in resource_delta.items()},
                    "terminal": outcome.is_death,
                    "notes": outcome.lesson or "",
                    "facts": {
                        "transition_receipt_id": frame.receipt.receipt_id,
                        "command_id": frame.receipt.command_id,
                        "observation_before_id": frame.receipt.observation_id,
                        "observation_after_id": frame.receipt.observation_after_id,
                        "belief_hash_after": frame.belief_hash_after,
                    },
                },
                predicted=forecast if same_action else {},
            )
            frame.metadata["advanced_cognition_after"] = payload
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation(
                "environment_kernel",
                exc,
                severity="warning",
                action="continued after advanced cognition outcome write failed",
            )

    def _publish_observation(self, observation: Observation, parsed: ParsedState) -> None:
        if self.world_state is None:
            return
        try:
            self.world_state.record_event(
                f"{self.environment_id} observation context={parsed.context_id}",
                source=f"environment:{self.environment_id}",
                salience=0.5 + min(0.4, max(parsed.uncertainty.values()) if parsed.uncertainty else 0.0),
                ttl=900.0,
                observation_id=observation.stable_hash(),
                parsed_state=parsed.stable_hash(),
                context_id=parsed.context_id,
            )
            self.world_state.set_belief(
                f"environment.{self.environment_id}.context",
                parsed.context_id,
                confidence=0.85,
                source="environment_kernel",
                ttl=900.0,
            )
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("environment_kernel", exc, severity="warning", action="continued after observation publish failed")

    def _publish_outcome(self, frame: EnvironmentFrame, semantic_events: list, resource_delta: dict[str, float]) -> None:
        if self.world_state is None or frame.action_intent is None or frame.outcome_assessment is None:
            return
        try:
            self.world_state.record_event(
                f"{self.environment_id} action {frame.action_intent.name} score={frame.outcome_assessment.success_score:.2f}",
                source=f"environment:{self.environment_id}",
                salience=0.65 if frame.outcome_assessment.success_score >= 0.5 else 0.85,
                ttl=1800.0,
                action=frame.action_intent.name,
                observed_events=[event.name for event in semantic_events],
                resource_delta=resource_delta,
                receipt_id=frame.receipt.receipt_id if frame.receipt else None,
            )
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("environment_kernel", exc, severity="warning", action="continued after outcome publish failed")

    def _publish_experience_outcome(
        self,
        frame: EnvironmentFrame,
        intent: ActionIntent,
        outcome: OutcomeAssessment,
        observed_events: list[str],
    ) -> None:
        try:
            from core.consciousness.continuous_experience import (
                ExperienceFrame,
                get_continuous_experience_stream,
            )

            stream = get_continuous_experience_stream()
            transfer_tags = {
                self.environment_id.split(":", 1)[0],
                f"environment:{self.environment_id}",
                f"action:{intent.name}",
                *intent.tags,
                *observed_events[:6],
            }
            if outcome.surprise >= 0.5:
                transfer_tags.add("prediction_mismatch")
            if outcome.harm_score > 0.0:
                transfer_tags.add("harm")
            stream.append_frame(
                ExperienceFrame(
                    frame_id="",
                    sequence=0,
                    timestamp=time.time(),
                    scene_id="",
                    summary=(
                        f"{self.environment_id} {intent.name} "
                        f"score={outcome.success_score:.2f} events={','.join(observed_events[:4])}"
                    ),
                    focus=f"{intent.name} in {frame.parsed_state.context_id or 'default'}",
                    objective=intent.expected_effect,
                    source="environment_kernel",
                    outcome_score=outcome.success_score,
                    harm_score=outcome.harm_score,
                    surprise=outcome.surprise,
                    lesson=outcome.lesson or "",
                    transfer_tags=tuple(sorted(str(tag) for tag in transfer_tags if str(tag))),
                    repair_needed=outcome.success_score < 0.35 or outcome.harm_score > 0.0,
                    repair_reasons=tuple(
                        reason for reason in (outcome.lesson, "low_outcome_score" if outcome.success_score < 0.35 else "")
                        if reason
                    ),
                    source_refs=(frame.receipt.receipt_id if frame.receipt else frame.observation.stable_hash(),),
                )
            )
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "environment_kernel",
                exc,
                severity="warning",
                action="continued after continuous experience outcome publish failed",
            )

    def _record_action_budget(
        self,
        frame: EnvironmentFrame,
        intent: ActionIntent,
        *,
        irreversible: bool = False,
        unknown: bool = False,
        modal: bool = False,
        cost: float = 0.0,
        failed: bool = False,
    ) -> None:
        self.action_budget.record(
            action_name=intent.name,
            irreversible=irreversible,
            unknown=unknown,
            modal=modal,
            cost=cost,
            failed=failed,
        )
        exhausted = self.action_budget.exhausted_reasons()
        frame.metadata["action_budget"] = {
            "used_total_steps": self.action_budget.used_total_steps,
            "used_irreversible_actions": self.action_budget.used_irreversible_actions,
            "used_unknown_actions": self.action_budget.used_unknown_actions,
            "used_modal_steps": self.action_budget.used_modal_steps,
            "failure_counts": dict(self.action_budget.failure_counts),
            "exhausted_reasons": exhausted,
        }
        if exhausted and self.run_manager.current_record is not None:
            self.run_manager.current_record.metadata["action_budget_exhausted"] = exhausted

    def _refresh_external_evidence(self) -> None:
        self.last_external_evidence = self.external_proof_gate.evaluate_kernel(self)
        if self.run_manager.records:
            record = self.run_manager.records[-1]
            record.metadata["external_task_evidence"] = self.last_external_evidence.to_dict()
            self.blackbox.record_event(
                "run_record",
                {
                    "run_record": asdict(record),
                    "external_task_evidence": self.last_external_evidence.to_dict(),
                },
            )

    def _terminal_reason(self, outcome: OutcomeAssessment) -> str:
        if outcome.is_death:
            return "death"
        if any(event in {"victory", "task_completed", "ascended", "success"} for event in outcome.observed_events):
            return "success"
        return ""

    def _infer_run_mode(self):
        mode = getattr(self.adapter, "mode", None)
        value = getattr(mode, "value", None)
        if value == "simulated" or getattr(self.adapter, "_simulated", False):
            return "simulated_canary"
        if getattr(self.adapter, "mode", "") == "fixture_replay":
            return "fixture_replay"
        return "strict_real"


__all__ = ["EnvironmentFrame", "EnvironmentKernel"]
