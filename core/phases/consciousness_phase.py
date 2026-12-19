"""Operationally: this measures nothing about consciousness. It runs the phase that computes integrated-information and selfhood readings for a turn and writes them onto the state, so 'consciousness' here names the group of measurements, not a claim that any of them is one.
"""

import logging
from typing import Any

from core.consciousness.integration import get_consciousness_integration
from core.runtime.cognitive_contract import (
    BranchSpec,
    CognitiveTransformContract,
    register_contract,
)
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service

from ..state.aura_state import AuraState
from . import BasePhase

logger = logging.getLogger(__name__)

_CONSCIOUSNESS_PHASE_ERRORS = (
    AttributeError, ImportError, LookupError, RuntimeError, TypeError, ValueError,
)

async def form_concepts(state: Any, world_model: Any, engine: Any = None) -> dict | None:
    """Show concept formation this turn's surprise. Returns what it made of it.

    Nothing is shown when there is no world model to rank a surprise or no cue
    to name the situation by. The engine is the process singleton unless one
    is given.
    """
    rank = world_model.surprise_rank() if world_model is not None else None
    if rank is None:
        return None
    import asyncio

    from core.memory.hippocampus import HippocampalIndex
    from core.state.percepts import read_percept

    cognition = getattr(state, "cognition", None)
    objective = str(getattr(cognition, "current_objective", "") or "")
    attending = str(getattr(cognition, "attention_focus", "") or "")
    stream = getattr(getattr(state, "world", None), "recent_percepts", None) or []
    salient = max((read_percept(item) for item in stream), key=lambda p: p.salience, default=None)
    cues = HippocampalIndex.extract_cues(
        context=objective,
        action=attending,
        outcome=salient.content if salient is not None else "",
    )
    if not cues:
        return None
    if engine is None:
        from core.cognition.concept_formation import get_concept_formation_engine

        engine = get_concept_formation_engine()
    result = await asyncio.to_thread(
        engine.observe_prediction_error, cues, float(rank), context=objective[:200]
    )
    reading = result.to_dict()
    state.response_modifiers["concept_formation"] = reading
    return reading


class ConsciousnessPhase(BasePhase):
    """
    Phase 8: Phenomenological Awareness.
    Constructs the first-person experiential claim for this cognitive cycle.
    """
    
    def __init__(self, container: Any = None):
        self.container = container

    async def execute(self, state: AuraState, objective: str | None = None, **kwargs) -> AuraState:
        """
        Pull the latest phenomenal context from the integration layer.
        """
        new_state = state.derive("consciousness_phase")
        
        # Pull from singleton integration
        integration = get_consciousness_integration()
        
        # Layer 8 Injection
        if integration:
            phenomenal_claim = integration.get_phenomenal_context()
            new_state.cognition.phenomenal_state = phenomenal_claim
            logger.debug("ConsciousnessPhase: Layer 8 phenomenal context injected.")
        
        # Causal Simulation
        causal_model = get_runtime_service("causal_world_model", default=None)
        if causal_model:
            causal_context = causal_model.get_prompt_context()
            if causal_context:
                if not hasattr(new_state.cognition, 'causal_reasoning'):
                    # Just in case the state model is lagging
                    new_state.cognition.causal_reasoning = causal_context
                else:
                    new_state.cognition.causal_reasoning = causal_context
                logger.debug("ConsciousnessPhase: Causal world cascades injected.")

        # Show the world model what just happened.
        #
        # Its running surprise is read by affect grounding as prediction error
        # and by the free-energy engine as a signal, and nothing fed it: the
        # only caller of `observe` in the tree was the ontogeny organ, on its
        # own separate model. A predictive model that is never shown the world
        # does not have a low prediction error, it has no prediction error, and
        # those are the same number.
        surprise = None
        new_state.response_modifiers.pop("world_model_surprise", None)
        try:
            from core.world_model.observe_cycle import observe_cycle

            surprise = observe_cycle(new_state)
            if surprise is not None:
                new_state.response_modifiers["world_model_surprise"] = round(surprise, 4)
        except _CONSCIOUSNESS_PHASE_ERRORS as exc:
            record_degradation(
                "consciousness_phase", exc, severity="warning",
                action="the world model did not see this cycle",
            )

        # A surprise she keeps meeting becomes a concept.
        #
        # Concept formation clusters repeated, similar prediction errors into a
        # named primitive and publishes it as a belief, and nothing ever showed
        # it an error. The error is this turn's surprise ranked against the
        # model's own recent surprises, so a routine turn is not scored as a
        # startling one. The signature is the cues recall itself would hook on
        # in what she was working on, attending to and perceiving. It runs off
        # the loop because the engine saves as it learns.
        try:
            if surprise is not None:
                await form_concepts(
                    new_state, get_runtime_service("unified_world_model", default=None)
                )
        except _CONSCIOUSNESS_PHASE_ERRORS as exc:
            record_degradation(
                "consciousness_phase", exc, severity="warning",
                action="concept formation did not see this cycle's surprise",
            )

        # Give the workspace something to compete over.
        #
        # The competition ran on every tick with an empty candidate list, so
        # the winner was None and nothing was ever broadcast. Two places in the
        # tree submit anything at all and both are rare branches of the soul's
        # drive handling. This is the cognitive cycle's own contents entering
        # the competition, which is what a global workspace is for.
        try:
            from core.consciousness.workspace_feed import feed_workspace

            workspace = get_runtime_service("global_workspace", default=None)
            if workspace is not None:
                await feed_workspace(new_state, workspace)
        except _CONSCIOUSNESS_PHASE_ERRORS as exc:
            record_degradation(
                "consciousness_phase", exc, severity="warning",
                action="the workspace was not fed this cycle",
            )

        # Advance the selfhood layers.
        #
        # MinimalSelfhood.update() had no caller anywhere in the tree, so its
        # state was None for the life of the process while get_priority_bias()
        # returned a zero vector that read like a measurement. The second-order
        # kernels had no writer either. This is the caller, and it refuses to
        # tick on inputs it could not read.
        try:
            from core.consciousness.selfhood_tick import drive_selfhood

            reading = drive_selfhood(new_state)
            new_state.cognition.selfhood_reading = reading.as_dict()
            if reading.skipped:
                logger.debug("ConsciousnessPhase: selfhood not advanced — %s", reading.skipped)
            else:
                logger.debug(
                    "ConsciousnessPhase: selfhood advanced on %d readings (%s).",
                    len(reading.readings),
                    reading.selfhood.get("dominant_deficit", "?"),
                )
        except _CONSCIOUSNESS_PHASE_ERRORS as exc:
            record_degradation("consciousness_phase", exc, action="selfhood layers not advanced")

        self._every_domain_into_the_shared_block(new_state)
        self._bind_where_domains_meet(new_state)
        return new_state

    @staticmethod
    def _bind_where_domains_meet(state: AuraState) -> None:
        """The four conjunctive codes, bound from where each domain ended this cycle.

        Last in the turn, after the relay, because every domain has written by
        then; each code is the context its domain runs the next cycle in, and
        all sixteen go into their band of the substrate. Attention and the
        world model no longer take a gain from them: feeling and self meet in a
        bid of their own (core/consciousness/self_conscious.py), and the world
        model's step is set by what arrived meeting what she recalled
        (core/world_model/associative_novelty.py).
        See core/consciousness/conjunctive_codes.py.
        """
        try:
            from core.consciousness.conjunctive_codes import bind, into_substrate, standing_of
            from core.consciousness.rehearsal import rehearsing

            substrate = get_runtime_service("liquid_substrate", default=None) or (
                get_runtime_service("conscious_substrate", default=None)
            )
            # What she has newly set herself to do, rehearsed as far as her
            # self is in question. See core/consciousness/rehearsal.py.
            if substrate is not None:
                workspace = get_runtime_service("global_workspace", default=None)
                substrate.rehearsal = rehearsing(state, getattr(workspace, "self_usual", None))
            codes = bind(state)
            if codes is None:
                return
            if substrate is not None:
                state.response_modifiers["conjunction_band"] = round(into_substrate(substrate, codes), 8)
                substrate.conjunction_drive = standing_of(codes, "recurrent")
            # And the mesh's executive tier, the part of recurrent cognition
            # the core's change is mostly read through (core/neural_mesh.py).
            mesh = get_runtime_service("neural_mesh", default=None)
            if mesh is not None:
                mesh.conjunction_drive = standing_of(codes, "recurrent")
        except _CONSCIOUSNESS_PHASE_ERRORS as exc:
            record_degradation(
                "consciousness_phase",
                exc,
                action="her domains were not bound where they meet this turn",
            )

    _RELAY: Any = None

    @classmethod
    def _every_domain_into_the_shared_block(cls, state: AuraState) -> None:
        """All ten domains drive one block of the substrate, the last phase of a turn.

        Her domains reach each other through named channels a few numbers wide,
        so a cut that takes one away loses three or four numbers and is cheap,
        and two channels that never meet cannot carry anything jointly. A
        thalamus is what biology reached for: overlapping projections into one
        high-dimensional space that everything reads back out of. The readback is
        already built — `substrate_gates` scales recall's affect gain, both
        initiative urges and every drive's growth by what the substrate holds,
        and `steering_channel` carries it into her cortex.

        Last in the turn, because every domain has written by then.
        See core/consciousness/domain_relay.py.
        """
        try:
            from core.consciousness.domain_relay import (
                DomainRelay,
                RelayScope,
                relay_strength,
                summarise,
            )

            strength = relay_strength()
            if strength <= 0.0:
                return
            substrate = get_runtime_service("liquid_substrate", default=None) or (
                get_runtime_service("conscious_substrate", default=None)
            )
            if substrate is None or not hasattr(substrate, "x"):
                return
            if cls._RELAY is None or cls._RELAY.base + cls._RELAY.width != len(substrate.x):
                cls._RELAY = DomainRelay(len(substrate.x))
            # Each field in units of its own spread, clocks left out; on her
            # state, so a fork carries what the relay has seen.
            scope = getattr(state, "relay_scope", None)
            if not isinstance(scope, RelayScope):
                scope = RelayScope()
                state.relay_scope = scope
            size = cls._RELAY.into(substrate, scope.standardise(summarise(state)), strength)
            state.response_modifiers["domain_relay"] = round(size, 8)
        except _CONSCIOUSNESS_PHASE_ERRORS as exc:
            record_degradation(
                "consciousness_phase",
                exc,
                action="her domains did not reach the shared block this turn",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Declared semantics. See core/runtime/cognitive_contract.py.
#
# `writes` is MEASURED — tools/observe_phase_writes.py ran this phase against a
# real AuraState and recorded which fields moved. It is not a reading of the
# code, which is how a declaration ends up describing what the author believed.

register_contract(
    CognitiveTransformContract(
        name="ConsciousnessPhase",
        version="1.1",
        module=__name__,
        purpose=(
            "Assemble the phenomenal state for this tick — what it is like to "
            "be in it — from affect, soma and the current objective."
        ),
        # Nothing. This phase reads no AuraState field: it pulls the
        # phenomenal claim from the consciousness integration singleton and
        # the causal context from the causal_world_model service. The first
        # version of this contract declared affect and soma reads because
        # that is what a phase called "consciousness" ought to consult —
        # which is precisely the failure the contract layer exists to stop.
        reads=(),
        # And what `feed_workspace` writes through this phase.
        #
        # A contract names what the phase DOES, not what it types out. This
        # phase calls `feed_workspace`, and when a broadcast ignites that sets
        # `cognition.attention_focus` and appends the winning content to
        # `cognition.long_term_memory` — writes that reach the context
        # assembler and the unity monitor, made on this phase's behalf and
        # declared by nobody.
        #
        # LIVE, 2026-09-09, every boot: `ConsciousnessPhase wrote undeclared
        # state fields: cognition.long_term_memory → recorded contract
        # violation and continued the tick`. The contract was right and the
        # declaration was short.
        #
        # And what the rehearsal writes. `rehearsing` fades the mark each open
        # initiative carries (`anticipated`, core/consciousness/rehearsal.py),
        # kept on the intention so it forks with her state. That is this
        # phase's own write of `cognition.pending_initiatives`, every turn she
        # has one open. Undeclared since 24 October, it is what fired as
        # "ConsciousnessPhase wrote undeclared state fields:
        # cognition.pending_initiatives" on both day runs: on 1 November her list
        # held at 7 and never shrank, so the compaction trim blamed on
        # 3 November never ran. On 3 November it fired once a turn, every five
        # minutes, and the failures took her depletion from 0.08 at 13:42 to
        # 1.00 at 15:42. The rehearsal marks her goals too, but no
        # contract watches `cognition.active_goals`, and declaring it here
        # would start charging every phase that sets a goal.
        writes=(
            "cognition.phenomenal_state",
            "cognition.attention_focus",
            "cognition.long_term_memory",
            "cognition.pending_initiatives",
            # Self-focus under arousal: feed_workspace calls
            # self_conscious.monitoring on her modifiers when her stability is in
            # question. Undeclared; it fired once on the third day run
            # (6 November 2026, 22:03).
            "cognition.modifiers",
            "transition_cause",
        ),
        preconditions=("state carries a cognition block",),
        branches=(
            BranchSpec(
                "assembled",
                "affect and soma are both readable",
                "write a phenomenal state derived from them",
            ),
            BranchSpec(
                "degraded",
                "an input subsystem is unavailable",
                "write a reduced phenomenal state naming what was missing",
            ),
        ),
        side_effects=(
            "reads the consciousness integration singleton",
            "reads the causal_world_model runtime service",
        ),
        calibration_source=(
            "writes measured by tools/observe_phase_writes.py; reads are empty "
            "because this phase consults services, not state"
        ),
    )
)
