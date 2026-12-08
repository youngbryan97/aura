"""core/consciousness/consciousness_bridge.py — The Consciousness Bridge

Wires the nine bridge layers into Aura's existing consciousness stack.

This module:
  1. Instantiates and starts all bridge components
  2. Cross-wires references between components
  3. Registers everything into ServiceContainer
  4. Hooks into the CognitiveHeartbeat tick cycle to drive continuous updates
  5. Provides graceful degradation (any component can fail independently)
  6. Exposes a unified status API

Boot order (respects dependencies):
  1. NeuralMesh           (foundation — everything else builds on this)
  2. NeurochemicalSystem  (modulates mesh + everything downstream)
  3. EmbodiedInteroception (feeds mesh + chemicals)
  4. OscillatoryBinding   (temporal binding, needs mesh for phase reports)
  5. SomaticMarkerGate    (needs mesh + interoception + chemicals)
  6. UnifiedField         (needs all of the above)
  7. SubstrateEvolution   (needs mesh + binding + workspace + substrate)
  8. SubstrateAuthority   (mandatory action gate)
  9. UnifiedWill          (single decision authority)

After boot, a continuous integration loop runs at 10 Hz that:
  - Reads the NeuralMesh executive projection and pushes it into the LiquidSubstrate
  - Reads the LiquidSubstrate state and pushes it into the UnifiedField
  - Reads neurochemical state and pushes it into the UnifiedField
  - Reads interoceptive state and pushes it into the UnifiedField
  - Reads binding state and pushes it into the UnifiedField
  - Reports phases to OscillatoryBinding from each subsystem
  - Applies somatic marker evaluation to GWT candidates
  - Enforces SubstrateAuthority before GWT competition
  - Applies unified field back-pressure to input subsystems
  - Pushes neurochemical mood into the substrate's VAD indices

Operationally: this measures whether the consciousness-named subsystems are
connected to the live processing path — whether their outputs reach prompt
assembly, state updates and action selection rather than only a dashboard.
Connectivity is the measurement. It is worth measuring because it was once
false: components reported themselves online while their callbacks were never
passed to the token sentinel.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import Any

import numpy as np

from core.container import ServiceContainer
from core.runtime.errors import record_degradation
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Consciousness.Bridge")

_RECOVERABLE_BRIDGE_ERRORS = (
    AttributeError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


class ConsciousnessBridge:
    """Wires the consciousness bridge into the existing stack.

    Usage in ConsciousnessSystem.start():
        self.bridge = ConsciousnessBridge(self)
        await self.bridge.start()

    The bridge runs autonomously after start() — no external tick needed.
    """

    _INTEGRATION_HZ = 10.0  # 10 Hz integration loop
    _BRIDGE_LAYER_COUNT = 9

    def __init__(self, consciousness_system: Any):
        self._cs = consciousness_system  # ConsciousnessSystem reference
        self._orch = consciousness_system.orch  # RobustOrchestrator

        # Components (initialized during start)
        self.neural_mesh = None
        self.neurochemical = None
        self.interoception = None
        self.oscillatory_binding = None
        self.somatic_gate = None
        self.unified_field = None
        self.substrate_evolution = None
        self.substrate_authority = None
        self.unified_will = None

        # Integration loop
        self._running = False
        self._task: asyncio.Task | None = None
        self._tick_count: int = 0
        self._start_time: float = 0.0
        self._boot_errors: list[tuple[str, str]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_compute_budget_reason: str = "boot"
        #: The chemical tick this bridge last pulled the substrate towards. The
        #: pull happens once per new mood, not once per frame (step 8).
        self._chemistry_tick_seen: int | None = None
        self._last_effective_hz: float = self._INTEGRATION_HZ
        self._last_compute_budget_memory_percent: float | None = None

        logger.info("ConsciousnessBridge created")

    async def _call_component_method(
        self,
        component: Any,
        method_name: str,
    ) -> bool:
        method = getattr(component, method_name, None)
        if not callable(method):
            return False
        result = method()
        if inspect.isawaitable(result):
            await result
        return True

    def _record_boot_error(self, name: str, error: BaseException) -> None:
        record_degradation("consciousness_bridge", error)
        self._boot_errors.append((name, str(error)))

    def _layers_active(self) -> int:
        return sum(
            1
            for ref in [
                self.neural_mesh,
                self.neurochemical,
                self.interoception,
                self.oscillatory_binding,
                self.somatic_gate,
                self.unified_field,
                self.substrate_evolution,
                self.substrate_authority,
                self.unified_will,
            ]
            if ref is not None
        )

    # ── Boot ─────────────────────────────────────────────────────────────

    async def start(self):
        """Boot all bridge components in dependency order."""
        if self._running:
            return
        self._loop = asyncio.get_running_loop()
        self._start_time = time.time()

        # ── 1. Neural Mesh ───────────────────────────────────────────
        try:
            from .neural_mesh import NeuralMesh
            self.neural_mesh = NeuralMesh()
            await self._call_component_method(self.neural_mesh, "start")
            ServiceContainer.register_instance("neural_mesh", self.neural_mesh)
            logger.info("Bridge Layer 1: NeuralMesh ONLINE (4096 neurons)")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("neural_mesh", e)
            logger.error("Failed to boot NeuralMesh: %s", e, exc_info=True)

        # ── 2. Neurochemical System ──────────────────────────────────
        try:
            from .neurochemical_system import NeurochemicalSystem
            self.neurochemical = NeurochemicalSystem()
            # Wire to mesh
            if self.neural_mesh:
                self.neurochemical._mesh_ref = self.neural_mesh
            # Wire to GWT
            gw = ServiceContainer.get("global_workspace", default=None) or \
                 getattr(self._cs, "global_workspace", None)
            if gw:
                self.neurochemical._workspace_ref = gw
            await self._call_component_method(self.neurochemical, "start")
            ServiceContainer.register_instance("neurochemical_system", self.neurochemical)
            logger.info("Bridge Layer 2: NeurochemicalSystem ONLINE (8 modulators)")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("neurochemical", e)
            logger.error("Failed to boot NeurochemicalSystem: %s", e, exc_info=True)

        # ── 3. Embodied Interoception ────────────────────────────────
        try:
            from .embodied_interoception import EmbodiedInteroception
            self.interoception = EmbodiedInteroception()
            # Wire to mesh and chemicals
            if self.neural_mesh:
                self.interoception._mesh_ref = self.neural_mesh
            if self.neurochemical:
                self.interoception._neurochemical_ref = self.neurochemical
            await self._call_component_method(self.interoception, "start")
            ServiceContainer.register_instance("embodied_interoception", self.interoception)
            logger.info("Bridge Layer 3: EmbodiedInteroception ONLINE (8 channels)")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("interoception", e)
            logger.error("Failed to boot EmbodiedInteroception: %s", e, exc_info=True)

        # ── 4. Oscillatory Binding ───────────────────────────────────
        try:
            from .oscillatory_binding import OscillatoryBinding
            self.oscillatory_binding = OscillatoryBinding()
            await self._call_component_method(self.oscillatory_binding, "start")
            ServiceContainer.register_instance("oscillatory_binding", self.oscillatory_binding)
            logger.info("Bridge Layer 4: OscillatoryBinding ONLINE (γ=40Hz, θ=8Hz)")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("oscillatory_binding", e)
            logger.error("Failed to boot OscillatoryBinding: %s", e, exc_info=True)

        # ── 5. Somatic Marker Gate ───────────────────────────────────
        try:
            from .somatic_marker_gate import SomaticMarkerGate
            self.somatic_gate = SomaticMarkerGate()
            if self.neural_mesh:
                self.somatic_gate._mesh_ref = self.neural_mesh
            if self.interoception:
                self.somatic_gate._interoception_ref = self.interoception
            if self.neurochemical:
                self.somatic_gate._neurochemical_ref = self.neurochemical
            ServiceContainer.register_instance("somatic_marker_gate", self.somatic_gate)
            logger.info("Bridge Layer 5: SomaticMarkerGate ONLINE")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("somatic_gate", e)
            logger.error("Failed to boot SomaticMarkerGate: %s", e, exc_info=True)

        # ── 6. Unified Field ─────────────────────────────────────────
        try:
            from .unified_field import UnifiedField
            self.unified_field = UnifiedField()
            if self.oscillatory_binding:
                self.unified_field._binding_ref = self.oscillatory_binding
            await self._call_component_method(self.unified_field, "start")
            ServiceContainer.register_instance("unified_field", self.unified_field)
            logger.info("Bridge Layer 6: UnifiedField ONLINE (256-d experiential field)")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("unified_field", e)
            logger.error("Failed to boot UnifiedField: %s", e, exc_info=True)

        # ── 7. Substrate Evolution ───────────────────────────────────
        try:
            from .substrate_evolution import SubstrateEvolution
            self.substrate_evolution = SubstrateEvolution()
            if self.neural_mesh:
                self.substrate_evolution._mesh_ref = self.neural_mesh
            if self.oscillatory_binding:
                self.substrate_evolution._binding_ref = self.oscillatory_binding
            gw = ServiceContainer.get("global_workspace", default=None) or \
                 getattr(self._cs, "global_workspace", None)
            if gw:
                self.substrate_evolution._workspace_ref = gw
            substrate = ServiceContainer.get("liquid_substrate", default=None) or \
                        ServiceContainer.get("conscious_substrate", default=None) or \
                        getattr(self._cs, "liquid_substrate", None)
            if substrate:
                self.substrate_evolution._substrate_ref = substrate
            await self._call_component_method(self.substrate_evolution, "start")
            ServiceContainer.register_instance("substrate_evolution", self.substrate_evolution)
            logger.info("Bridge Layer 7: SubstrateEvolution ONLINE (pop=%d)",
                        self.substrate_evolution.cfg.population_size)
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("substrate_evolution", e)
            logger.error("Failed to boot SubstrateEvolution: %s", e, exc_info=True)

        # ── 8. Substrate Authority (THE SINGLE NARROW WAIST) ────────
        try:
            from .substrate_authority import SubstrateAuthority
            # Reuse existing instance if available (Accelerated Boot)
            self.substrate_authority = ServiceContainer.get("substrate_authority", default=None)
            if not self.substrate_authority:
                self.substrate_authority = SubstrateAuthority()
                ServiceContainer.register_instance("substrate_authority", self.substrate_authority)
            
            # Re-wire references to the (potentially existing) instance
            if self.unified_field:
                self.substrate_authority._field_ref = self.unified_field
            if self.somatic_gate:
                self.substrate_authority._somatic_ref = self.somatic_gate
            if self.neurochemical:
                self.substrate_authority._neurochemical_ref = self.neurochemical
            if self.interoception:
                self.substrate_authority._interoception_ref = self.interoception
                
            logger.info("Bridge Layer 8: SubstrateAuthority ONLINE (mandatory gate)")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("substrate_authority", e)
            logger.error("Failed to boot SubstrateAuthority: %s", e, exc_info=True)
            # Do NOT nullify if we have an instance, just log the wiring failure
            if not self.substrate_authority:
                self.substrate_authority = None

        # ── 9. Unified Will (THE SINGLE LOCUS OF DECISION AUTHORITY) ─
        try:
            from core.will import get_will
            self.unified_will = get_will()
            await self._call_component_method(self.unified_will, "start")
            logger.info("Bridge Layer 9: UnifiedWill ONLINE (single locus of authority)")
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            self._record_boot_error("unified_will", e)
            logger.error("Failed to boot UnifiedWill: %s", e, exc_info=True)
            self.unified_will = None

        # ── Start integration loop ───────────────────────────────────
        self._running = True
        self._task = get_task_tracker().create_task(self._integration_loop(), name="ConsciousnessBridge")

        # ── Hook into GWT for somatic gating ─────────────────────────
        self._hook_somatic_into_gwt()

        # ── Hook neurochemical events into existing systems ──────────
        self._hook_neurochemical_events()

        boot_count = self._layers_active()
        logger.info(
            "ConsciousnessBridge ONLINE — %d/%d layers active, %d errors (Will: single locus)",
            boot_count,
            self._BRIDGE_LAYER_COUNT,
            len(self._boot_errors),
        )
        if self._boot_errors:
            for name, err in self._boot_errors:
                logger.warning("  %s failed: %s", name, err)

    async def stop(self):
        """Gracefully stop all bridge components."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                logger.debug("ConsciousnessBridge integration task cancelled during shutdown")
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation("consciousness_bridge", e)
                logger.debug("ConsciousnessBridge integration task shutdown failed: %s", e)
            finally:
                self._task = None

        # Stop in reverse order
        for component, name in [
            (self.unified_will, "UnifiedWill"),
            (self.substrate_evolution, "SubstrateEvolution"),
            (self.unified_field, "UnifiedField"),
            (self.oscillatory_binding, "OscillatoryBinding"),
            (self.interoception, "EmbodiedInteroception"),
            (self.neurochemical, "NeurochemicalSystem"),
            (self.neural_mesh, "NeuralMesh"),
        ]:
            if component and hasattr(component, "stop"):
                try:
                    await self._call_component_method(component, "stop")
                except _RECOVERABLE_BRIDGE_ERRORS as e:
                    record_degradation('consciousness_bridge', e)
                    logger.debug("Error stopping %s: %s", name, e)

        logger.info("ConsciousnessBridge OFFLINE")

    # ── Integration loop ─────────────────────────────────────────────────

    async def _integration_loop(self):
        """The continuous cross-wiring loop.

        This is the heartbeat of the bridge — it moves data between
        all subsystems every tick. The coupling is only as tight as this loop.
        """
        interval = 1.0 / self._INTEGRATION_HZ

        try:
            while self._running:
                t0 = time.time()
                try:
                    from core.runtime.background_policy import (
                        constitutive_compute_budget_async,
                    )

                    budget = await constitutive_compute_budget_async(
                        "consciousness_bridge",
                        self._INTEGRATION_HZ,
                        min_hz=0.5,
                        foreground_hz=2.0,
                        memory_high_hz=2.0,
                        memory_critical_hz=0.5,
                    )
                    interval = budget.interval_s
                    self._last_effective_hz = budget.effective_hz
                    self._last_compute_budget_reason = budget.reason
                    self._last_compute_budget_memory_percent = budget.memory_percent
                except _RECOVERABLE_BRIDGE_ERRORS as e:
                    record_degradation("consciousness_bridge", e)
                    logger.error("Bridge compute budget probe failed; throttling loop: %s", e)
                    interval = max(interval, 2.0)
                    self._last_effective_hz = min(self._last_effective_hz, 0.5)
                    self._last_compute_budget_reason = "budget_probe_unavailable"
                try:
                    await asyncio.to_thread(self._integration_tick)
                except _RECOVERABLE_BRIDGE_ERRORS as e:
                    record_degradation('consciousness_bridge', e)
                    logger.error("Bridge integration error: %s", e, exc_info=True)

                self._tick_count += 1
                elapsed = time.time() - t0
                await asyncio.sleep(max(0.0, interval - elapsed))
        except asyncio.CancelledError:
            logger.debug("ConsciousnessBridge integration loop cancelled")

    def _integration_tick(self):
        """One integration step — cross-wires all subsystems."""

        # ── 1. Mesh → Substrate (executive projection IS the core) ────
        # The mesh doesn't "inform" the substrate — the mesh projection
        # IS the substrate's primary drive. Coupling is strong (0.35),
        # not advisory (was 0.15). The 64-neuron substrate is now the
        # executive summary of the 4096-neuron cortical mesh.
        substrate = self._get_substrate()
        if self.neural_mesh and substrate:
            try:
                width = len(substrate.x)
                if width == len(self.neural_mesh.get_executive_projection()):
                    projection = self.neural_mesh.get_executive_projection()
                else:
                    # Her own projection of the whole mesh at the substrate's width. Tiling the
                    # 64-wide executive projection across 512 units gave unit i and unit i + 64
                    # the same drive at 0.35 a tick: her recorded state over 9,334 turns of the
                    # 27B (17 October) held eight copies of 64 numbers, and a cut between copies
                    # loses nothing, so no integration measure could find her irreducible.
                    projection = np.tanh(self._projected(self.neural_mesh.get_field_state(), width))
                with substrate.sync_lock:
                    projection = np.asarray(projection, dtype=np.float64)
                    substrate.x = np.clip(
                        substrate.x * 0.65 + projection * 0.35,
                        -1.0, 1.0
                    ).astype(np.float64)
                    marker = getattr(substrate, "mark_state_mutated_locked", None)
                    if callable(marker):
                        marker("consciousness_bridge.mesh_projection")
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Mesh→Substrate integration failed: %s", e)

        # ── 2. Substrate → UnifiedField ──────────────────────────────
        if substrate and self.unified_field:
            try:
                state = substrate.x.copy()
                state64 = self._fit_vector(state, 64, mode="truncate", dtype=np.float32)
                self.unified_field.receive_substrate(state64)
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Substrate→Field failed: %s", e)

        # ── 3. Mesh → UnifiedField ───────────────────────────────────
        if self.neural_mesh and self.unified_field:
            try:
                proj = self.neural_mesh.get_executive_projection()
                proj64 = self._fit_vector(proj, 64, mode="truncate", dtype=np.float32)
                self.unified_field.receive_mesh(proj64)
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Mesh→Field failed: %s", e)

        # ── 4. Chemicals → UnifiedField ──────────────────────────────
        if self.neurochemical and self.unified_field:
            try:
                chem_vec = np.array([
                    self.neurochemical.chemicals[name].effective
                    for name in [
                        "dopamine", "serotonin", "norepinephrine", "acetylcholine",
                        "gaba", "endorphin", "oxytocin", "cortisol"
                    ]
                ], dtype=np.float32)
                self.unified_field.receive_chemicals(chem_vec)
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Chemicals→Field failed: %s", e)

        # ── 5. Binding → UnifiedField ────────────────────────────────
        if self.oscillatory_binding and self.unified_field:
            try:
                bind_vec = np.array([
                    self.oscillatory_binding.get_psi(),
                    self.oscillatory_binding.get_gamma_amplitude(),
                    self.oscillatory_binding.get_theta_phase() / (2 * np.pi),  # normalize
                    self.oscillatory_binding.get_coupling_strength(),
                ], dtype=np.float32)
                self.unified_field.receive_binding(bind_vec)
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Binding→Field failed: %s", e)

        # ── 6. Interoception → UnifiedField ──────────────────────────
        if self.interoception and self.unified_field:
            try:
                intero = self.interoception.get_interoceptive_state()
                intero_vec = np.array(list(intero.values()), dtype=np.float32)
                self.unified_field.receive_interoception(intero_vec)
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Interoception→Field failed: %s", e)

        # ── 7. Phase reports to OscillatoryBinding ───────────────────
        if self.oscillatory_binding:
            try:
                # Mesh tier energies → oscillator modulation (BIDIRECTIONAL COUPLING)
                # This closes the loop: mesh activity drives oscillator dynamics,
                # oscillators drive binding, binding feeds unified field,
                # unified field back-pressures mesh. Genuine emergent coupling.
                if self.neural_mesh:
                    from .neural_mesh import CorticalTier
                    tier_energy = {
                        "sensory": self.neural_mesh.get_tier_energy(CorticalTier.SENSORY),
                        "association": self.neural_mesh.get_tier_energy(CorticalTier.ASSOCIATION),
                        "executive": self.neural_mesh.get_tier_energy(CorticalTier.EXECUTIVE),
                    }
                    if hasattr(self.oscillatory_binding, "receive_mesh_energy"):
                        self.oscillatory_binding.receive_mesh_energy(tier_energy)

                # Mesh reports phase based on executive energy
                if self.neural_mesh:
                    exec_energy = self.neural_mesh.get_tier_energy(CorticalTier.EXECUTIVE)
                    self.oscillatory_binding.compute_subsystem_phase(exec_energy, "neural_mesh")

                # Substrate reports phase based on current phi
                if substrate:
                    phi = getattr(substrate, '_current_phi', 0.0)
                    self.oscillatory_binding.compute_subsystem_phase(
                        min(1.0, phi / 10.0), "liquid_substrate"
                    )

                # Chemicals report phase based on arousal
                if self.neurochemical:
                    mood = self.neurochemical.get_mood_vector()
                    self.oscillatory_binding.compute_subsystem_phase(
                        mood.get("arousal", 0.5), "neurochemical"
                    )

                # Interoception reports phase based on metabolic load
                if self.interoception:
                    ml = self.interoception.channels["metabolic_load"].smoothed
                    self.oscillatory_binding.compute_subsystem_phase(ml, "interoception")

                # GWT reports phase based on ignition
                gw = self._get_workspace()
                if gw:
                    self.oscillatory_binding.compute_subsystem_phase(
                        gw.ignition_level, "global_workspace"
                    )

                # Unified field reports its own coherence as phase
                if self.unified_field:
                    self.oscillatory_binding.compute_subsystem_phase(
                        self.unified_field.get_coherence(), "unified_field"
                    )
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Phase reporting failed: %s", e)

        # ── 8. Chemicals → Substrate VAD (strong coupling) ────────────
        # Neurochemical mood IS the substrate's affective state.
        # The chemistry doesn't suggest — it determines. 0.30 coupling.
        #
        # Once per chemical update, not once per frame. Her chemistry produces a
        # new mood at its own 2 Hz metabolic tick; this loop runs many times as
        # often, and applying a 0.30 pull on every frame made the coupling
        # 0.30 per FRAME towards a number that had not changed. Measured on the
        # stub organism, 28 September: 33 frames per turn against 3 chemical
        # ticks, so what the affect phase pushed into the valence neuron
        # survived to the reply phase at 0.70 ** 33 = 6e-6 of its size, and the
        # state that steers her cortex read 0.593, 0.593 and 0.593 across arms
        # whose computed valence was +0.325, -0.081 and +0.214. The authority of
        # the two writers was set by how often each is called.
        if self.neurochemical and substrate and self._chemistry_moved():
            try:
                mood = self.neurochemical.get_mood_vector()
                valence = mood.get("valence", 0.0)
                arousal = mood.get("arousal", 0.0)
                stress = mood.get("stress", 0.0)
                with substrate.sync_lock:
                    substrate.x[substrate.idx_valence] = (
                        substrate.x[substrate.idx_valence] * 0.70 + valence * 0.30
                    )
                    substrate.x[substrate.idx_arousal] = (
                        substrate.x[substrate.idx_arousal] * 0.70 + arousal * 0.30
                    )
                    # Stress directly drives frustration
                    substrate.x[substrate.idx_frustration] = (
                        substrate.x[substrate.idx_frustration] * 0.75 + stress * 0.25
                    )
                    marker = getattr(substrate, "mark_state_mutated_locked", None)
                    if callable(marker):
                        marker("consciousness_bridge.neurochemical_vad")
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Chemicals→Substrate VAD failed: %s", e)

        # ── 9. Field back-pressure (ENFORCEABLE) ─────────────────────
        # The unified field's state directly modulates all input subsystems.
        # Not advisory — these are hard-coupled dynamics.
        if self.unified_field:
            try:
                bp = self.unified_field.get_back_pressure()
                coherence = self.unified_field.get_coherence()

                # Mesh gain: field coherence directly scales mesh responsiveness
                # Low coherence → damped mesh (prevent further fragmentation)
                # High coherence → normal mesh operation
                if self.neural_mesh:
                    if coherence < 0.30:
                        # Crisis: strongly dampen mesh to allow recovery
                        self.neural_mesh._modulatory_gain = max(0.3, self.neural_mesh._modulatory_gain * 0.85)
                        self.neural_mesh._modulatory_noise = max(0.1, self.neural_mesh._modulatory_noise * 0.8)
                    else:
                        mod = bp.get("mesh_gain_mod", 1.0)
                        self.neural_mesh._modulatory_gain = max(0.3, min(2.5,
                            self.neural_mesh._modulatory_gain * 0.8 + mod * 0.2))

                # GWT ignition threshold: incoherent field raises threshold
                # (harder to ignite = fewer competing broadcasts = less fragmentation)
                gw = self._get_workspace()
                if gw and coherence < 0.40:
                    # Raise threshold to reduce competition during incoherence
                    gw._IGNITION_THRESHOLD = min(0.85, gw._IGNITION_THRESHOLD + 0.01)
                elif gw and coherence > 0.60:
                    # Lower threshold back toward baseline during coherence
                    gw._IGNITION_THRESHOLD = max(0.50, gw._IGNITION_THRESHOLD - 0.005)

                # Substrate damping: incoherent field dampens substrate volatility
                if substrate and coherence < 0.35:
                    with substrate.sync_lock:
                        substrate.x *= 0.995  # gentle damping each tick
                        substrate.v *= 0.99   # reduce velocity
                        marker = getattr(substrate, "mark_state_mutated_locked", None)
                        if callable(marker):
                            marker("consciousness_bridge.field_damping")

            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Back-pressure application failed: %s", e)

        # ── 10. Mesh LLM output injection ────────────────────────────
        # When the LLM generates a response, its semantic content should flow
        # into the association tier of the mesh (not just the 64-neuron substrate)
        if self.neural_mesh and substrate:
            try:
                # Use substrate velocity as a proxy for recent LLM stimulus impact
                substrate_dim = len(substrate.x) if hasattr(substrate, "x") else 64
                velocity = (
                    substrate.v.copy()
                    if substrate.v is not None
                    else np.zeros(substrate_dim, dtype=np.float32)
                )
                # Expand to association tier dimensionality (2048)
                assoc_dim = (self.neural_mesh.cfg.association_end - self.neural_mesh.cfg.sensory_end) * self.neural_mesh.cfg.neurons_per_column
                # Projected, not tiled: four tiled copies drove four blocks of the
                # association tier identically (see the mesh-to-substrate step).
                expanded = self._projected(np.asarray(velocity, dtype=np.float32), assoc_dim)
                self.neural_mesh.inject_association(expanded * 0.3)
            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("LLM→Mesh association injection failed: %s", e)

        # ── 11. Online micro-evolution triggers ─────────────────────
        # Significant substrate events trigger immediate micro-evolution
        # of the mesh topology. The mesh adapts to what's happening NOW.
        if self.substrate_evolution:
            try:
                uf_coherence = self.unified_field.get_coherence() if self.unified_field else 0.7

                # Coherence collapse → stabilize
                if uf_coherence < 0.25:
                    self._dispatch_micro_evolve("coherence_collapse", 1.0 - uf_coherence)

                # Phi drop → try to recover integration
                if substrate and hasattr(substrate, "_current_phi"):
                    current_phi = float(getattr(substrate, "_current_phi", 0.0))
                    prev_phi = getattr(self, "_prev_phi_for_evolution", current_phi)
                    if current_phi < prev_phi * 0.5 and prev_phi > 0.1:
                        self._dispatch_micro_evolve("phi_drop", 0.7)
                    self._prev_phi_for_evolution = current_phi

            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Micro-evolution trigger failed: %s", e)

    # ── Somatic gating hook ──────────────────────────────────────────────

    def _hook_somatic_into_gwt(self):
        """Wire SubstrateAuthority as MANDATORY pre-competition gate on GWT submit.

        This replaces the old advisory post-competition processor.
        Candidates are now checked by SubstrateAuthority BEFORE they can
        enter the competition.  BLOCKED candidates are dropped entirely.
        CONSTRAINED candidates have their priority reduced.
        """
        gw = self._get_workspace()
        if not gw:
            return

        authority = self.substrate_authority
        if not authority:
            logger.warning("SubstrateAuthority not available — GWT runs ungated")
            return

        # Monkey-patch GWT.submit to enforce mandatory gate
        original_submit = getattr(gw, "submit", None)
        if getattr(original_submit, "_aura_bridge_gated", False):
            logger.debug("SubstrateAuthority GWT gate already installed")
            return
        if not callable(original_submit):
            error = AttributeError("global workspace has no callable submit")
            record_degradation("consciousness_bridge", error)
            logger.warning("SubstrateAuthority gate not installed: %s", error)
            return

        async def gated_submit(candidate) -> bool:
            """Mandatory substrate gate before GWT competition entry."""
            try:
                from .substrate_authority import ActionCategory, AuthorizationDecision

                # Determine action category from candidate source
                source = candidate.source.lower()
                if "curiosity" in source:
                    category = ActionCategory.EXPLORATION
                elif "drive_growth" in source or "baseline" in source:
                    # Growth-depleted internal drives are usually recovery work,
                    # not novelty-seeking exploration, so don't let dopamine
                    # crash rules silence them entirely.
                    category = ActionCategory.STABILIZATION
                elif "drive" in source:
                    category = ActionCategory.INITIATIVE
                elif "affect" in source or "emotion" in source:
                    category = ActionCategory.EXPRESSION
                elif "embodiment" in source:
                    category = ActionCategory.STABILIZATION
                elif "free_energy" in source:
                    category = ActionCategory.INITIATIVE
                else:
                    category = ActionCategory.RESPONSE

                verdict = authority.authorize(
                    content=candidate.content,
                    source=candidate.source,
                    category=category,
                    priority=candidate.effective_priority,
                    is_critical=False,
                )

                if verdict.decision == AuthorizationDecision.BLOCK:
                    # HARD VETO — candidate does not enter competition
                    logger.debug("GWT BLOCKED by substrate: %s (%s)",
                                 candidate.source, verdict.reason)
                    return False

                if verdict.decision == AuthorizationDecision.CONSTRAIN:
                    # Reduce priority — candidate still competes but disadvantaged
                    candidate.priority = max(0.05, candidate.priority * 0.5)

            except _RECOVERABLE_BRIDGE_ERRORS as e:
                record_degradation('consciousness_bridge', e)
                logger.debug("Substrate gate error (allowing through): %s", e)

            result = original_submit(candidate)
            if inspect.isawaitable(result):
                return await result
            return bool(result)

        gated_submit._aura_bridge_gated = True
        gated_submit._aura_original_submit = original_submit
        try:
            gw.submit = gated_submit
        except _RECOVERABLE_BRIDGE_ERRORS as e:
            record_degradation("consciousness_bridge", e)
            logger.warning("SubstrateAuthority gate install failed: %s", e)
            return
        logger.info("SubstrateAuthority wired as MANDATORY GWT pre-competition gate")

    def _hook_neurochemical_events(self):
        """Wire neurochemical events to existing system events."""
        from .self_prediction import PredictionError

        if not self.neurochemical:
            return

        # Wire prediction errors from self_prediction
        predictor = getattr(self._cs, "self_prediction", None)
        if predictor:
            try:
                original_tick = getattr(predictor, "tick", None)
            except _RECOVERABLE_BRIDGE_ERRORS as exc:
                record_degradation("consciousness_bridge", exc)
                logger.debug("Prediction tick hook lookup failed: %s", exc)
                return
            ncs = self.neurochemical

            if original_tick and callable(original_tick):
                if getattr(original_tick, "_aura_bridge_neurochemical_hook", False):
                    logger.debug("Neurochemical prediction hook already installed")
                    return

                async def enhanced_tick(**kwargs):
                    result = original_tick(**kwargs)
                    if inspect.isawaitable(result):
                        result = await result
                    try:
                        # The running surprise is useful as state. Each acute
                        # dose belongs to one freshly settled prediction.
                        if isinstance(result, PredictionError) and result.was_surprising:
                            ncs.on_prediction_error(result.composite_error)
                    except _RECOVERABLE_BRIDGE_ERRORS as exc:
                        record_degradation("consciousness_bridge", exc)
                        logger.debug("Prediction surprise neurochemical hook failed: %s", exc)
                    return result

                enhanced_tick._aura_bridge_neurochemical_hook = True
                enhanced_tick._aura_original_tick = original_tick
                try:
                    predictor.tick = enhanced_tick
                except _RECOVERABLE_BRIDGE_ERRORS as exc:
                    record_degradation("consciousness_bridge", exc)
                    logger.debug("Prediction tick hook install failed: %s", exc)
                    return
                logger.info("Neurochemical system wired to prediction surprise")

    def _dispatch_micro_evolve(self, reason: str, intensity: float):
        """Thread-safe dispatch of micro-evolution tasks."""
        if not self.substrate_evolution or not self._loop:
            return
        try:
            from core.runtime.proof_policy import proof_run_active

            if proof_run_active():
                if not getattr(self, "_micro_evolve_proof_skip_logged", False):
                    logger.info("Micro-evolution deferred during proof_run_active.")
                    self._micro_evolve_proof_skip_logged = True
                return
        except _RECOVERABLE_BRIDGE_ERRORS as exc:
            record_degradation("consciousness_bridge", exc)
            logger.debug("Proof-run micro-evolution check failed: %s", exc)
            return

        try:
            from core.runtime.background_policy import (
                MAINTENANCE_BACKGROUND_POLICY,
                background_activity_reason,
            )

            reason_blocked = background_activity_reason(
                getattr(self, "_orch", None),
                profile=MAINTENANCE_BACKGROUND_POLICY,
                allow_no_user_anchor=False,
            )
            if reason_blocked:
                if not getattr(self, "_micro_evolve_policy_skip_logged", False):
                    logger.info("Micro-evolution deferred by background policy: %s", reason_blocked)
                    self._micro_evolve_policy_skip_logged = True
                return
            self._micro_evolve_policy_skip_logged = False
        except _RECOVERABLE_BRIDGE_ERRORS as exc:
            record_degradation("consciousness_bridge", exc)
            logger.debug("Micro-evolution background policy check failed: %s", exc)
            return

        def _submit():
            try:
                if self._loop and self._loop.is_running():
                    get_task_tracker().create_task(
                        self.substrate_evolution.micro_evolve(reason, intensity),
                        name=f"MicroEvolve:{reason}",
                    )
            except _RECOVERABLE_BRIDGE_ERRORS as exc:
                record_degradation("consciousness_bridge", exc)
                logger.debug("Micro-evolution dispatch failed: %s", exc)

        if self._loop:
            try:
                self._loop.call_soon_threadsafe(_submit)
            except _RECOVERABLE_BRIDGE_ERRORS as exc:
                record_degradation("consciousness_bridge", exc)
                logger.debug("Micro-evolution loop dispatch failed: %s", exc)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _get_substrate(self):
        """Get the LiquidSubstrate reference."""
        try:
            return (
                ServiceContainer.get("liquid_substrate", default=None) or
                ServiceContainer.get("conscious_substrate", default=None) or
                getattr(self._cs, "liquid_substrate", None)
            )
        except _RECOVERABLE_BRIDGE_ERRORS as exc:
            record_degradation("consciousness_bridge", exc)
            logger.debug("LiquidSubstrate lookup failed: %s", exc)
            return getattr(self._cs, "liquid_substrate", None)

    def _chemistry_moved(self) -> bool:
        """Whether her chemistry has produced a new mood since it was last read.

        The metabolic tick counter is the chemistry's own clock. With no
        readable counter this returns True, which is what the bridge did
        before the clock was consulted at all.
        """
        ticks = getattr(self.neurochemical, "_tick_count", None)
        if not isinstance(ticks, int):
            return True
        if ticks == getattr(self, "_chemistry_tick_seen", None):
            return False
        self._chemistry_tick_seen = ticks
        return True

    def _get_workspace(self):
        try:
            return (
                ServiceContainer.get("global_workspace", default=None) or
                getattr(self._cs, "global_workspace", None)
            )
        except _RECOVERABLE_BRIDGE_ERRORS as exc:
            record_degradation("consciousness_bridge", exc)
            logger.debug("GlobalWorkspace lookup failed: %s", exc)
            return getattr(self._cs, "global_workspace", None)

    def _projected(self, vector: Any, width: int) -> np.ndarray:
        """``vector`` carried to ``width`` dimensions by a fixed Gaussian map, one per pair of widths.

        Each output is a different mix of every input, at the input's own scale
        (entries drawn with variance one over the input width), so no two outputs
        are copies. Seeded by the two widths, so a restart drives the same units
        the same way.
        """
        arr = np.asarray(vector if vector is not None else [], dtype=np.float32).ravel()
        width = max(0, int(width or 0))
        if width == 0 or arr.size == 0:
            return np.zeros(width, dtype=np.float32)
        maps = self.__dict__.setdefault("_width_maps", {})
        key = (arr.size, width)
        matrix = maps.get(key)
        if matrix is None:
            rng = np.random.default_rng(arr.size * 1_000_003 + width)
            matrix = (rng.standard_normal((width, arr.size)) / np.sqrt(arr.size)).astype(np.float32)
            maps[key] = matrix
        return np.nan_to_num(matrix @ arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    @staticmethod
    def _fit_vector(
        vector: Any,
        target_dim: int,
        *,
        mode: str = "tile",
        dtype: Any = np.float32,
    ) -> np.ndarray:
        """Return a stable one-dimensional vector with exactly target_dim entries.

        The bridge intentionally couples components with different native
        resolutions: the mesh executive projection is 64-wide, the production
        substrate can be 64/128/512-wide, and the association tier is much wider.
        Resizing here is explicit so dimension upgrades do not turn into runtime
        degradation storms.
        """
        target_dim = max(0, int(target_dim or 0))
        arr = np.asarray(vector if vector is not None else [], dtype=dtype).ravel()

        if target_dim == 0:
            return np.zeros(0, dtype=dtype)
        if arr.size == target_dim:
            return arr.astype(dtype, copy=False)
        if arr.size == 0:
            return np.zeros(target_dim, dtype=dtype)
        if arr.size > target_dim:
            return arr[:target_dim].astype(dtype, copy=False)

        if mode == "tile":
            repeats = int(np.ceil(target_dim / arr.size))
            return np.tile(arr, repeats)[:target_dim].astype(dtype, copy=False)

        out = np.zeros(target_dim, dtype=dtype)
        out[:arr.size] = arr
        return out

    # ── Status ───────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        components = {}
        for name, ref in [
            ("neural_mesh", self.neural_mesh),
            ("neurochemical", self.neurochemical),
            ("interoception", self.interoception),
            ("oscillatory_binding", self.oscillatory_binding),
            ("somatic_gate", self.somatic_gate),
            ("unified_field", self.unified_field),
            ("substrate_evolution", self.substrate_evolution),
            ("substrate_authority", self.substrate_authority),
            ("unified_will", self.unified_will),
        ]:
            if ref and hasattr(ref, "get_status"):
                try:
                    components[name] = ref.get_status()
                except _RECOVERABLE_BRIDGE_ERRORS as exc:
                    record_degradation("consciousness_bridge", exc)
                    logger.debug("%s status read failed: %s", name, exc)
                    components[name] = {"error": "status failed"}
            else:
                components[name] = {"status": "not_booted"}

        return {
            "running": bool(getattr(self, "_running", False)),
            "tick_count": int(getattr(self, "_tick_count", 0) or 0),
            "uptime_s": round(time.time() - getattr(self, "_start_time", 0.0), 1) if getattr(self, "_start_time", 0.0) else 0,
            "boot_errors": list(getattr(self, "_boot_errors", []) or []),
            "layers_active": self._layers_active(),
            "layers_total": self._BRIDGE_LAYER_COUNT,
            "effective_integration_hz": round(
                float(getattr(self, "_last_effective_hz", self._INTEGRATION_HZ)), 4
            ),
            "compute_budget_reason": getattr(self, "_last_compute_budget_reason", "unknown"),
            "compute_budget_memory_percent": getattr(
                self, "_last_compute_budget_memory_percent", None
            ),
            "components": components,
        }
