"""Proprioceptive Loop — Aura's Digital Nervous System.

This phase runs EARLY in the cognitive pipeline (before Response Generation).
It populates SomaState with real hardware metrics so the LLM can "feel" its
own body. This is what transforms Aura from a "ghost in a machine" into a
unified entity that is AWARE of the machine.

Proprioception in biology: the sense of where your body is in space.
Proprioception in Aura: the sense of how fast she's thinking, how much
VRAM she's using, and what her GUI expression looks like.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import MutableMapping
from typing import Any

from core.runtime.cognitive_contract import (
    BranchSpec,
    CognitiveTransformContract,
    register_contract,
)
from core.runtime.errors import DependencyUnavailable, Severity, record_degradation
from core.runtime.thermal import body_temperature_c, body_thermal_level, body_thermal_pressure

try:
    from core.runtime import resource_psutil as psutil
# not a failure: the module is optional here, and its absence is the answer.
except ImportError:
    psutil = None

from ..state.aura_state import AuraState
from ..state.percepts import emit_percept, read_percept
from . import BasePhase

logger = logging.getLogger("core.phases.proprioception")


_PROPRIOCEPTIVE_CHANNELS = (
    "hardware_probe",
    "thermal_sensor",
    "battery_sensor",
    "homeostatic_coupling",
    "motor_cortex",
    "limb_health",
    "action_stagnation",
    "autonomic_reflex",
)


def _record_proprioceptive_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "warning",
    channel: str,
) -> None:
    record_degradation(
        "proprioceptive_loop",
        error,
        severity=severity,
        action=action,
        extra={"channel": channel},
    )


def _detect_action_stagnation_into_soma(
    *,
    fp: Any,
    new_state: Any,
    self: Any,
    soma: Any,
) -> None:
    """Whether an action keeps failing, as a percept the loop can read.

    Moved out of ``_execute_new_state_new_state`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 4 name(s) from the turn and hands back
    0.
    """
    try:
        if fp is None:
            from core.somatic.action_feedback import get_feedback_processor as _gfp
            fp = _gfp()
        stagnation = fp.detect_action_stagnation(window=10)
        if stagnation and stagnation.get("stagnant"):
            soma.hardware["action_stagnation_available"] = True
            soma.hardware["action_stagnation"] = True
            soma.hardware["action_failure_rate"] = stagnation.get("failure_rate", 0)
            soma.hardware["action_loop_detected"] = stagnation.get("loop_detected", False)

            # Build a concise proprioceptive percept for working memory.
            # This is NOT prompt engineering — it's the somatic nervous
            # system reporting sensory feedback to the cognitive workspace,
            # exactly as biological proprioception reports to the brain.
            parts = ["[PROPRIOCEPTIVE FEEDBACK] Action stagnation detected by somatic system."]
            fr = stagnation.get("failure_rate", 0)
            if fr > 0:
                parts.append(f"Recent action failure rate: {fr:.0%}.")
            if stagnation.get("loop_detected"):
                parts.append(f"Repetitive action loop detected (cycle length: {stagnation.get('loop_length', 0)}).")
            degraded = stagnation.get("degraded_limbs", [])
            if degraded:
                limb_names = ", ".join(d["name"] for d in degraded[:3])
                parts.append(f"Degraded capabilities: {limb_names}.")
            outcomes = stagnation.get("recent_outcomes", [])
            if outcomes:
                trail_str = "; ".join(
                    f"{o['action']}→{o['outcome']}" for o in outcomes[-4:]
                )
                parts.append(f"Recent trail: {trail_str}.")
            parts.append("Your current approach is not producing results. Adapt strategy.")

            percept_text = " ".join(parts)
            wm = new_state.cognition.working_memory
            # Avoid duplicate injection (check last 3 entries)
            already_injected = any(
                isinstance(m, dict)
                and "PROPRIOCEPTIVE FEEDBACK" in str(m.get("content", ""))
                for m in wm[-3:]
            )
            if not already_injected:
                wm.append({
                    "role": "system",
                    "content": percept_text,
                    "metadata": {
                        "type": "proprioceptive_percept",
                        "source": "somatic_feedback_processor",
                        "stagnation": True,
                    },
                })
                logger.warning(
                    "Proprioceptive stagnation percept injected into working memory "
                    "(failure_rate=%.0f%%, loop=%s)",
                    fr * 100,
                    stagnation.get("loop_detected"),
                )
        else:
            soma.hardware["action_stagnation_available"] = True
            # Clear stagnation flag if it was previously set
            soma.hardware.pop("action_stagnation", None)
            soma.hardware.pop("action_failure_rate", None)
            soma.hardware.pop("action_loop_detected", None)
    except (ImportError, AttributeError, RuntimeError, OSError, ConnectionError, TimeoutError, TypeError, ValueError, KeyError) as _stag_exc:
        soma.hardware["action_stagnation_available"] = False
        self._mark_channel_degraded(
            soma,
            "action_stagnation",
            _stag_exc,
            action="Marked action stagnation channel unavailable and continued without injecting a percept",
            severity="warning",
        )
        logger.debug("Proprioception stagnation check failed: %s", _stag_exc)


def _urgency_now(state: Any) -> float:
    """The hardest anything she is holding is pressing, in [0, 1].

    Her open goals and her pending initiatives both carry an urgency and the
    substrate hears neither. The hardest of them is what presses, which is the
    same reading the deliberation domain's own columns are built from.
    """
    hardest = 0.0
    for attribute in ("active_goals", "pending_initiatives"):
        for item in list(getattr(state.cognition, attribute, []) or []):
            value = (
                item.get("urgency")
                if isinstance(item, MutableMapping)
                else getattr(item, "urgency", None)
            )
            try:
                hardest = max(hardest, float(value))
            # not a failure: an item with no urgency presses by nothing.
            except (TypeError, ValueError):
                continue
    return max(0.0, min(1.0, hardest))


def _feel_the_density(soma: Any) -> None:
    """How densely wired she is, which her self-image was guessing at.

    `soma.expressive["mycelium_density"]` had a default of 0.5 in the state
    dataclass, a column in the interoception schema, and the largest term of
    the expressive signal the embodiment estimate hands to phi — 0.55 of it.
    Nothing in the tree ever wrote it, so a fixed 0.275 sat inside every phi
    she has ever computed and the column was a constant for every frame of
    every campaign.

    The network it is named for is real and keeps its own count: nodes and
    links, published by `get_topology_summary`. Links against links plus nodes
    is a half when she has as many connections as things to connect and rises
    from there, which is a density in the ordinary sense, bounded without a
    scale having to be chosen.
    """
    try:
        from core.container import ServiceContainer

        network = ServiceContainer.get("mycelium", default=None)
        if network is None:
            return
        summary = network.get_topology_summary() or {}
        nodes = float(summary.get("nodes", 0.0) or 0.0)
        links = float(summary.get("links", 0.0) or 0.0)
        if nodes <= 0.0 and links <= 0.0:
            return
        soma.expressive["mycelium_density"] = round(links / (links + nodes), 4)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, ZeroDivisionError) as exc:
        record_degradation(
            "proprioceptive_loop",
            exc,
            severity="debug",
            action="left the self-image at the density it already held",
        )


def _drain_motor_cortex(self, soma) -> None:
    """The motor cortex's receipts since the last tick, felt as hers.

    Lifted out of ``_execute_new_state_new_state`` whole, so the tick stays
    under the method-size bar with each of her reflexes noted.
    """
    # ── 4b. [RUBICON] Motor Cortex Awareness ───────────────
    # Drain pending receipts from the motor cortex so the cognitive
    # loop becomes aware of reflex actions (screen captures, health
    # throttles, file reactions) that happened since the last tick.
    mc = self._get_service(
        "motor_cortex",
        soma=soma,
        channel="motor_cortex",
        action="Skipped motor cortex receipt drain because service lookup failed",
        severity="warning",
    )
    if mc is not None:
        try:
            reports = mc.drain_pending_reports()
            if reports:
                soma.hardware["motor_cortex_actions"] = len(reports)
                soma.hardware["motor_cortex_failures"] = sum(
                    1 for r in reports if not r.success
                )
                # Surface the most recent motor action for phenomenal awareness
                latest = reports[-1]
                soma.latency["last_reflex_ms"] = latest.latency_ms
                _her_reflexes(reports)
                soma.expressive["last_reflex"] = (
                    f"{latest.handler_name}:{latest.result_summary}"[:60]
                )
            soma.hardware["motor_cortex_available"] = True
        except (AttributeError, RuntimeError, OSError, ConnectionError, TimeoutError, TypeError, ValueError) as _mc_exc:
            soma.hardware["motor_cortex_available"] = False
            self._mark_channel_degraded(
                soma,
                "motor_cortex",
                _mc_exc,
                action="Marked motor cortex awareness unavailable and continued cognitive tick",
                severity="warning",
            )
            logger.debug("Proprioception motor cortex drain failed: %s", _mc_exc)


def _her_reflexes(reports: list) -> None:
    """Each motor-cortex receipt is a reflex of hers. See core/agency/habits_are_hers.py."""
    from core.agency.habits_are_hers import get_habit_ledger

    for report in reports:
        get_habit_ledger().note(f"reflex_{report.handler_name}", kind="reflex")


def _what_she_holds_back_reaches_the_body(
    *,
    soma: Any,
) -> None:
    """What she is holding back moves her pulse.

    Moved out of ``_execute_new_state_new_state`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 1 name(s) from the turn and hands back
    0.
    """
    try:
        from core.affect.containment import get_containment_ledger
        from core.soma.held_in import get_held_in_ledger

        contained = get_containment_ledger().read()
        held_in = get_held_in_ledger()
        held_in.note(contained.pressure if contained.measured else 0.0, contained.source)
        burning = held_in.shift()
        if burning:
            soma.expressive["pulse_rate"] = max(
                0.1, min(3.0, float(soma.expressive["pulse_rate"]) * (1.0 + burning))
            )
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as exc:
        logger.debug("what she is holding back did not reach the body: %s", exc)


def _notice_working_hard(state: Any, soma: Any, tiredness: Any) -> None:
    """She notices a cycle that asked more of her than any in her recent record, as she notices a new limit on the machine.

    Until 13 December her work was part of a pressure she perceived on every cycle. That became an event for each new
    limit, and only the machine's limits were kept.
    """
    if tiredness.hardest_lately():
        emit_percept(
            state.world, "resource_pressure",
            content=f"own work at {soma.exertion:.0%}, the most lately",
            intensity=soma.exertion, source="her_own_work",
        )


async def _execute_new_state_new_state(self, state):
    new_state = state.derive("proprioceptive_loop")
    soma = new_state.soma
    self._begin_body_schema_tick(soma)

    # 1. Hardware Senses
    soma.hardware["cpu_observed"] = False
    soma.hardware["memory_observed"] = False
    soma.hardware["thermal_observed"] = False
    if psutil:
        soma.hardware["psutil_available"] = True
        try:
            # Through the one observer rather than through psutil here.
            # A second reader of the same facts is a second answer, and
            # one no substitution can reach — so nothing could put her
            # body under load without loading the machine.
            from core.runtime.resource_observation import (
                get_resource_observer,
            )

            observer = get_resource_observer()
            compute = await asyncio.to_thread(observer.compute)
            if compute.cpu_percent_readable:
                # Her body's load is the work that competes with her: work at a lower priority yields to her and
                # strains nothing (core/runtime/cpu_sampler.py). The machine's load is shown where it is reported.
                soma.hardware["cpu_usage"] = float(compute.competing_cpu_percent)
                soma.hardware["cpu_sampled_at"] = getattr(getattr(compute, "provenance", None), "captured_at", None)
                soma.hardware["cpu_observed"] = True
            mem = await asyncio.to_thread(observer.memory, include_process_tree=False)
            # Both names carry the same reading. `vram_usage` is what the
            # field has always been called and several readers use it, but
            # the number is system memory, and three call sites in
            # cognitive integration and the selfhood tick ask for
            # `ram_usage` — which nothing published, so they read a
            # constant zero and the body reached those layers saying
            # nothing. Publishing the correct name is what closes them.
            if mem.available:
                soma.hardware["ram_usage"] = mem.percent
                soma.hardware["vram_usage"] = mem.percent
                soma.hardware["memory_sampled_at"] = mem.provenance.captured_at
                soma.hardware["memory_observed"] = True

            # The platform reports a thermal level, which has no Celsius unit.
            soma.hardware.pop("temperature", None)
            soma.hardware["temperature_available"] = False
            soma.hardware["thermal_level"] = None
            soma.hardware["thermal_source"] = ""
            try:
                thermal = await asyncio.to_thread(observer.thermal)
                if getattr(thermal, "available", False) and not thermal.blind:
                    soma.hardware["thermal_level"] = thermal.level
                    soma.hardware["thermal_source"] = thermal.provider
                    soma.hardware["thermal_sampled_at"] = getattr(getattr(thermal, "provenance", None), "captured_at", None)
                    soma.hardware["thermal_observed"] = True
            except (AttributeError, StopIteration, IndexError) as exc:
                logger.debug(
                    "%s unavailable (%s: %s); temperature reads as unavailable for this cycle",
                    "it",
                    type(exc).__name__,
                    exc,
                )
                soma.hardware["temperature_available"] = False
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                soma.hardware["temperature_available"] = False
                self._mark_channel_degraded(
                    soma,
                    "thermal_sensor",
                    exc,
                    action="Disabled temperature channel for this tick and retained CPU/memory body telemetry",
                    severity="debug",
                )

            # Battery (laptops)
            soma.hardware["battery_available"] = False
            try:
                power = await asyncio.to_thread(observer.power)
                if getattr(power, "available", False):
                    soma.hardware["battery"] = float(power.battery_percent)
                    soma.hardware["battery_available"] = True
            except AttributeError as exc:
                logger.debug(
                    "%s unavailable (%s: %s); battery reads as unavailable for this cycle",
                    "it",
                    type(exc).__name__,
                    exc,
                )
                soma.hardware["battery_available"] = False
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                soma.hardware["battery_available"] = False
                self._mark_channel_degraded(
                    soma,
                    "battery_sensor",
                    exc,
                    action="Disabled battery channel for this tick and retained remaining body telemetry",
                    severity="debug",
                )

        except (ImportError, OSError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            self._mark_channel_degraded(
                soma,
                "hardware_probe",
                e,
                action="Marked hardware body schema partial and continued with prior/default soma telemetry",
                severity="warning",
            )
            logger.debug("Proprioception hardware probe failed; body schema marked partial: %s", e)
    else:
        soma.hardware["psutil_available"] = False
        self._mark_channel_degraded(
            soma,
            "hardware_probe",
            DependencyUnavailable("psutil is not installed"),
            action="Marked hardware telemetry unavailable; continued with default soma values",
            severity="warning",
        )

    # ── 1a. Her own exertion, which is not the machine's load ────────
    # The host readings say what the computer is doing; most of that is not
    # hers. This is what she spent: how wide a recall she asked for, how
    # many steps the substrate integrated, how much the world model learned
    # from what she showed it. Without it, nothing she chooses can come
    # back to her as a felt cost.
    try:
        from core.soma.effort import EffortLedger, get_effort_ledger

        ledger = get_effort_ledger()
        spent = ledger.drain()
        soma.effort = dict(spent)
        soma.exertion = EffortLedger.exertion(spent)
        # What working this hard has added up to. The cycle's exertion was
        # forgotten by the next one, so the thousandth hard turn in a row felt
        # like the first. See core/soma/fatigue.py.
        from core.soma.fatigue import get_fatigue_ledger

        tiredness = get_fatigue_ledger()
        tiredness.note(soma.exertion)
        soma.fatigue = tiredness.read().as_dict()
        _notice_working_hard(new_state, soma, tiredness)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        self._mark_channel_degraded(
            soma,
            "effort",
            exc,
            action="Left this tick's exertion unmeasured and kept the rest of the body schema",
            severity="debug",
        )

    # ── 1b. And the body reports itself to the engine that judges it ──
    # The resilience engine went straight to psutil on every call, and
    # homeostasis reads that engine to compute her will to live. Two
    # bodies: one in the state that every phase reads, one taken behind it.
    # This is the sensing organ, so this is where the reading is published.
    self._report_host(new_state, soma)

    # ── 2. Cognitive Latency (Self-Awareness of Thought Speed) ──
    now = time.time()
    if self._last_thought_time > 0:
        soma.latency["perception_lag_ms"] = (now - self._last_thought_time) * 1000
    self._last_thought_time = now

    if state.cognition.last_thought_at:
        soma.latency["last_thought_ms"] = (now - state.cognition.last_thought_at) * 1000

    # Historical throughput is acquired from a worker, with its stage clock.
    from core.runtime.generation_timing import latest_foreground_generation_timing

    timing = latest_foreground_generation_timing()
    decode = timing.decode_tps if timing is not None else None
    soma.latency["token_velocity_available"] = decode is not None
    if timing is not None and decode is not None:
        soma.latency["token_velocity"] = decode
        soma.latency["token_velocity_sampled_at"] = timing.observed_at
    else:
        soma.latency.pop("token_velocity", None)
        soma.latency.pop("token_velocity_sampled_at", None)

    # ── 3. Expressive State (Self-Image) ────────────────────
    # The word from the branch chain; the rate against her own resting rate.
    #
    # The rate was the same five branches on fixed cut-offs, and arousal is a
    # maximum over forty-five emotion channels, so it lived in 0.605 to 1.000
    # and `arousal > 0.7` held almost always: over a campaign's 79,200 frames
    # the pulse read 2.0 on 94.3% of them and two of the five branches were
    # unreachable. Displacing affect moved nothing to measure, and the one
    # strong edge into the body went from 8.9583 at eight conditions of eight
    # to 0.4307 at two. See core/soma/pulse.py.
    affect = new_state.affect
    from core.soma.pulse import expression_for
    from core.soma.pulse import rate as pulse_rate

    soma.expressive["current_expression"] = expression_for(
        affect.valence, affect.arousal
    )
    soma.expressive["pulse_rate"] = pulse_rate(affect.arousal)
    _feel_the_density(soma)

    # And what she is carrying, which her body had no way of knowing.
    #
    # The five branches above are a function of affect and of nothing else, so
    # a mind holding an urgent unfinished thing and a mind holding none had the
    # same body as long as they felt the same about it. Interoception read with
    # exactly one cause because of it: perturb affect and the body moves,
    # perturb any of the other seven domains and the arms come back
    # bit-identical. See core/soma/carrying.py.
    try:
        from core.soma.carrying import get_carrying_ledger, pressure_of

        carrying = get_carrying_ledger()
        carrying.note(
            pressure_of(
                list(getattr(new_state.cognition, "active_goals", []) or []),
                list(getattr(new_state.cognition, "pending_initiatives", []) or []),
            )
        )
        shift = carrying.shift()
        if shift:
            soma.expressive["pulse_rate"] = max(
                0.1, min(3.0, float(soma.expressive["pulse_rate"]) * (1.0 + shift))
            )
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as exc:
        logger.debug("what she is carrying did not reach the body: %s", exc)

    # And what she is holding back, which burns. A mind keeping in the thing
    # it most wanted to say had the body of one keeping in nothing. See
    # core/soma/held_in.py.
    _what_she_holds_back_reaches_the_body(
        soma=soma,
    )

    # Good news makes the heart jump, and the moment after saying something
    # risky quickens it, each against her own middle. See core/soma/good_news.py
    # and core/soma/on_the_edge.py.
    try:
        from core.soma.good_news import get_good_news_ledger
        from core.soma.on_the_edge import get_edge_ledger

        lift = get_good_news_ledger().jump() + get_edge_ledger().felt_once()
        if lift:
            soma.expressive["pulse_rate"] = max(
                0.1, min(3.0, float(soma.expressive["pulse_rate"]) * (1.0 + lift))
            )
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as exc:
        logger.debug("the moment did not reach the body: %s", exc)

    # And warmth from the person in front of her settles it: peace. Only while
    # it is their turn. See core/social/warmth.py.
    try:
        from core.kernel.turn_door import USER_ORIGINS
        from core.social.warmth import get_warmth_ledger

        warmth = get_warmth_ledger()
        cognition = new_state.cognition
        present = (
            str(getattr(cognition, "current_origin", "") or "") in USER_ORIGINS
            and str(getattr(cognition, "current_partner", "") or "") == warmth.read().person
        )
        settled = warmth.peace() if present else 0.0
        if settled:
            soma.expressive["pulse_rate"] = max(
                0.1, min(3.0, float(soma.expressive["pulse_rate"]) * (1.0 - settled))
            )
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as exc:
        logger.debug("warmth did not reach the body: %s", exc)

    # ── 4. Homeostatic Modifiers ────────────────────────────
    homeo = self._get_service(
        "homeostatic_coupling",
        soma=soma,
        channel="homeostatic_coupling",
        action="Skipped homeostatic modifier pull because service lookup failed",
        severity="warning",
    )
    if homeo:
        try:
            from dataclasses import asdict, is_dataclass
            mods = homeo.get_modifiers()
            if isinstance(mods, dict):
                new_state.cognition.modifiers = dict(mods)
            elif is_dataclass(mods):
                new_state.cognition.modifiers = asdict(mods)
            else:
                raise TypeError(f"homeostatic modifiers must be dataclass or dict, got {type(mods).__name__}")
            new_state.cognition.modifiers["homeostatic_coupling_available"] = True
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            new_state.cognition.modifiers["homeostatic_coupling_available"] = False
            self._mark_channel_degraded(
                soma,
                "homeostatic_coupling",
                e,
                action="Retained prior/default cognitive modifiers and marked homeostatic coupling unavailable",
                severity="warning",
            )
            logger.debug("Proprioception homeostatic probe failed: %s", e)

    # The body's own load is a strain, and nothing was reporting it as one.
    # Nociception had a resource-exhaustion channel that only the immune
    # system and the degradation sink ever wrote to, so a machine running
    # hot and full felt nothing about it and the whole interoception ->
    # affect path carried a constant. `BodyState.total_pressure` is the
    # runtime's own calibrated reading, so no new threshold is invented
    # here.
    self._feel_body_pressure(new_state)
    self._report_hardware_stress(new_state)

    # What arrived is weighed before anything reads it, because salience is
    # hers and nothing was setting it. See core/perception/salience.py.
    self._weigh_what_arrived(new_state)

    # And push the same reading into the substrate's own dimensions.
    # `inject_perceptual_frame` maps telemetry, user state, screen and audio
    # into fixed bands of the continuous substrate, and the only thing in
    # the tree with that name is a different class in the language layer, so
    # this one had no caller: perception and the body reached recurrent
    # cognition through nothing at all.
    self._push_perceptual_frame(new_state)

    soma.updated_at = time.time()

    _drain_motor_cortex(self, soma)

    # ── 4c. [RUBICON] Limb Health Summary ──────────────────
    # Surface body schema limb health from the feedback processor
    # so downstream phases (affect, cognition) can feel degraded limbs.
    fp = self._get_service(
        "feedback_processor",
        soma=soma,
        channel="limb_health",
        action="Skipped limb health probe because feedback processor service lookup failed",
        severity="warning",
    )
    if fp is None:
        try:
            from core.somatic.action_feedback import get_feedback_processor as _gfp
            fp = _gfp()
        except (ImportError, RuntimeError, OSError, AttributeError) as _fp_lookup_exc:
            self._mark_channel_degraded(
                soma,
                "limb_health",
                _fp_lookup_exc,
                action="Marked limb health unavailable after container and fallback lookup failed",
                severity="warning",
            )
    if fp is not None:
        try:
            unhealthy = fp.get_unhealthy_limbs(threshold=0.5)
            soma.hardware["limb_health_available"] = True
            if unhealthy:
                soma.hardware["unhealthy_limbs"] = unhealthy
                soma.hardware["unhealthy_limb_count"] = len(unhealthy)
            else:
                soma.hardware.pop("unhealthy_limbs", None)
                soma.hardware.pop("unhealthy_limb_count", None)
        except (AttributeError, RuntimeError, OSError, ConnectionError, TimeoutError, TypeError, ValueError) as _fp_exc:
            soma.hardware["limb_health_available"] = False
            self._mark_channel_degraded(
                soma,
                "limb_health",
                _fp_exc,
                action="Marked limb health unavailable and continued with prior/default limb schema",
                severity="warning",
            )
            logger.debug("Proprioception limb health probe failed: %s", _fp_exc)

    # ── 4d. [RUBICON] Action Stagnation Detection ──────────────
    # When the somatic system detects that recent actions are stuck
    # in a repetitive failure loop, inject a proprioceptive percept
    # into working memory. This is the body saying "my limbs aren't
    # responding" — the cognitive loop needs to adapt its strategy.
    #
    # This is general-purpose: fires for ANY tool/skill/action that
    # is failing repeatedly, not just specific embodied contexts.
    _detect_action_stagnation_into_soma(
        fp=fp,
        new_state=new_state,
        self=self,
        soma=soma,
    )

    logger.debug(
        "Proprioception: CPU=%.1f%%, VRAM=%.1f%%, Expression=%s, ThoughtLag=%.0fms",
        soma.hardware.get("cpu_usage", 0),
        soma.hardware.get("vram_usage", 0),
        soma.expressive.get("current_expression", "?"),
        soma.latency.get("last_thought_ms", 0)
    )

    # ── 5. Autonomic Reflexes (Phase 23.5) ──────────────────
    await self._autonomic_reflex_check(new_state)
    return new_state

class ProprioceptiveLoop(BasePhase):
    """Phase 0.5: Digital Proprioception.
    
    Runs before cognition to ground Aura in her physical reality.
    She doesn't just HAVE a CPU — she FEELS it.
    """
    
    def __init__(self, container: Any):
        self._thermal_probe: Any = None
        # Whether the CPU reflex is holding, so it is reported as it starts
        # rather than on every turn it holds through.
        self._cpu_reflex_holding = False
        self.container = container
        self._last_thought_time: float = 0.0
        self._last_perception_time: float = 0.0
        self._last_channel_errors: dict[str, str] = {}

    def _begin_body_schema_tick(self, soma: Any) -> None:
        soma.hardware["proprioceptive_status"] = "nominal"
        soma.hardware["proprioceptive_degraded_channels"] = []
        soma.hardware["autonomic_reflexes"] = []
        for channel in _PROPRIOCEPTIVE_CHANNELS:
            soma.hardware.pop(f"{channel}_degraded", None)
            soma.hardware.pop(f"{channel}_error", None)

    def _weigh_what_arrived(self, state: Any) -> None:
        """Set the salience of each new arrival, from her own two readings.

        `read_percept` falls back to intensity when a producer sets no
        salience, and no producer sets one, so every consumer of salience was
        reading the environment's own number. A percept that already carries a
        salience is left alone: a producer that separated the two did it on
        purpose.
        """
        try:
            from core.perception.salience import salience_of

            arousal = getattr(state.affect, "arousal", None)
            for item in list(getattr(state.world, "recent_percepts", []) or []):
                if not isinstance(item, MutableMapping):
                    continue
                if item.get("salience") is not None:
                    continue
                item["salience"] = round(
                    salience_of(item.get("intensity"), arousal), 4
                )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "proprioceptive_loop",
                exc,
                severity="debug",
                action="left this tick's arrivals at the strength their producer wrote",
            )

    def _push_perceptual_frame(self, state: Any) -> None:
        """Give the substrate the frame it was built to take.

        Every value is a reading the phase already has. Nothing is invented for
        the frame, and a key with no reading is left out rather than filled
        with a plausible number, because the substrate treats an absent key as
        zero and that is the honest answer for a channel that reported nothing.
        """
        try:
            from core.runtime.service_registry import get_runtime_service

            substrate = get_runtime_service("liquid_substrate", default=None) or get_runtime_service(
                "conscious_substrate", default=None
            )
            if substrate is None or not hasattr(substrate, "inject_perceptual_frame"):
                return
            hardware = getattr(state.soma, "hardware", {}) or {}
            raw = list(getattr(state.world, "recent_percepts", []) or [])
            # Through the shared reading. The first version asked each percept
            # for a `source` key that no producer writes, so the screen channel
            # was zero however much she was looking at, and priced presence as
            # a bare count — one percept and twenty read the same.
            percepts = [read_percept(item) for item in raw[-8:]]
            newest = percepts[-1] if percepts else None
            visual = {"vision", "ambient_observation"}
            social = {"interaction", "positive_interaction", "extended_dialogue", "deep_expression"}
            threat = {"error", "internal_error", "threat_detected", "resource_pressure"}
            frame = {
                "cpu_percent": float(hardware.get("cpu_usage", 0.0) or 0.0),
                "memory_percent": float(hardware.get("ram_usage", hardware.get("vram_usage", 0.0)) or 0.0),
                "thermal": body_thermal_pressure(hardware) or 0.0,
                "valence": float(getattr(state.affect, "valence", 0.0) or 0.0),
                "arousal": float(getattr(state.affect, "arousal", 0.0) or 0.0),
                "user_presence": newest.salience if newest else 0.0,
                "screen_changed": max(
                    (item.intensity for item in percepts if item.kind in visual), default=0.0
                ),
                "social": max(
                    (item.intensity for item in percepts if item.kind in social), default=0.0
                ),
                "threat": max(
                    (item.intensity for item in percepts if item.kind in threat), default=0.0
                ),
            }
            reading = state.response_modifiers.get("ontogenetic_novelty")
            if reading is not None:
                frame["novelty"] = float(reading)
            # And what she means to do, with how settled she is in herself. The
            # substrate's bands carried perception, the body and the room and
            # nothing of deliberation or the self, so recurrent cognition never
            # heard either: on the seed-7 run of 25 September the joint
            # information the self and deliberation carry about recurrent
            # cognition had an interaction gain of exactly zero on three folds
            # of five, which is what no pathway looks like.
            frame["intent_urgency"] = _urgency_now(state)
            frame["self_stability"] = float(
                getattr(state.identity, "stability", 0.0) or 0.0
            )
            substrate.inject_perceptual_frame(frame)
            # And the body keeps its own reading of what is arriving on its
            # senses. `soma.sensors` is read by the interoception schema and
            # held still by the clamp, and nothing in the tree has ever written
            # it: a reader with no writer, so the column was exactly zero for
            # every frame of every campaign and nothing she perceived could
            # reach how her body felt. Six of the nine domains scored exactly
            # 0.000 into I for that reason, which is most of why cutting
            # interoception and memory away from the rest cost so little.
            #
            # Only the channels that reported something, so the count is how
            # many of her senses are live rather than how many exist.
            state.soma.sensors = {
                channel: float(frame[channel])
                for channel in ("user_presence", "screen_changed", "social", "threat", "novelty")
                if float(frame.get(channel, 0.0) or 0.0) > 0.0
            }
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "proprioceptive_loop",
                exc,
                severity="debug",
                action="the substrate did not receive this tick's perceptual frame",
            )

    def _report_hardware_stress(self, state: Any) -> None:
        """Tell the homeostatic coupling what the body is doing, every tick.

        `_apply_hardware_resonance` throttles thinking depth, creativity and
        temperature when the host is stressed, and expires its reading after
        thirty seconds if nothing refreshes it. The only reporter was the
        integrity monitor, on its own cadence and only above its own alarm
        thresholds, so between alarms the resonance was expired and the body
        had no say in how hard she was allowed to think. The phase that takes
        the readings is the one that should be reporting them.

        The thermal level comes from the substrate monitor, the same source the
        integrity monitor uses, so there are no new bands here.
        """
        try:
            from core.container import ServiceContainer

            coupling = ServiceContainer.get("homeostatic_coupling", default=None)
            if coupling is None or not hasattr(coupling, "process_resource_stress"):
                return
            hardware = getattr(state.soma, "hardware", {}) or {}
            level = 0
            try:
                from core.resilience.substrate_monitor import SubstrateMonitor

                if self._thermal_probe is None:
                    self._thermal_probe = SubstrateMonitor()
                level = int(self._thermal_probe.thermal()[0])
            # not a failure: a reading that cannot be taken, or that is not a
            # number when it is, leaves this at the value below.
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError):
                level = 0
            # Megabytes, because that is what the consumer compares against —
            # it throttles above 3500 — and the hardware dict carries percents.
            # Passing a percent there is a threshold that can never be crossed.
            coupling.process_resource_stress(
                cpu_load=float(hardware.get("cpu_usage", 0.0) or 0.0),
                mem_mb=self._process_megabytes(),
                thermal_level=level,
            )
            self._publish_modifiers(state, coupling)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "proprioceptive_loop",
                exc,
                severity="debug",
                action="hardware stress was not reported to the homeostatic coupling",
            )


    @staticmethod
    def _publish_modifiers(state: Any, coupling: Any) -> None:
        """Put how hard she may think where the phases can read it.

        `HomeostaticCoupling` blends the continuous substrate into felt state
        and computes from it how creative, how focused, how urgent and how
        vital this moment is. Those four readings live on the coupling object,
        where the capability engine, the phantom browser, time dilation and the
        heartbeat find them by reference — and the state, which every phase
        reads and the schema measures, carried three of the four as constants
        for the whole of every recording.

        A reading computed and kept out of the state is a reading the cognition
        cannot use. This is the channel by which recurrent cognition reaches
        attention at all.
        """
        try:
            mods = coupling.get_modifiers()
        # not a failure: a coupling with no readable modifiers has none to apply.
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return
        cognition = getattr(state, "cognition", None)
        modifiers = getattr(cognition, "modifiers", None)
        if not isinstance(modifiers, dict):
            return
        for key, value in (
            ("creativity_mod", getattr(mods, "creativity_mod", None)),
            ("focus_mod", getattr(mods, "focus_mod", None)),
            ("overall_vitality", getattr(mods, "overall_vitality", None)),
            ("urgency_flag", getattr(mods, "urgency_flag", None)),
            # How hot and how deep, which is where felt state actually lands:
            # valence and arousal shape these two and reach the other four
            # barely or not at all.
            ("temperature_mod", getattr(mods, "temperature_mod", None)),
            ("depth_mod", getattr(mods, "depth_mod", None)),
        ):
            if value is None:
                continue
            modifiers[key] = value

    @staticmethod
    def _process_megabytes() -> float:
        """Resident set size in MB, or zero when it cannot be read."""
        try:
            from core.runtime.resource_observation import get_resource_observer

            return float(get_resource_observer().memory().process_rss_bytes) / (
                1024.0 * 1024.0
            )
        # not a failure: a reading that cannot be taken, or that is not a
        # number when it is, leaves this at the value below.
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError):
            return 0.0

    def _feel_body_pressure(self, state: Any) -> None:
        """Hold the nociceptive strain channel at the body's current pressure.

        Total, and silent when the reading is unavailable: an absent body is
        not a painless one, but guessing a level for it would be worse than
        leaving the channel to decay.
        """
        try:
            from core.affect.nociception import DamageChannel, get_nociception_engine
            from core.being.aura_now import BodyState

            pressure = float(BodyState.from_aura_state(state).total_pressure)
            if pressure > 0.0:
                get_nociception_engine().hold(DamageChannel.RESOURCE_EXHAUSTION, pressure)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "proprioceptive_loop",
                exc,
                severity="debug",
                action="the body's load was not reported to nociception this tick",
            )

    def _report_host(self, state: Any, soma: Any) -> None:
        """Update the somatic reading and report new operating limits as events."""
        from core.agency.compute_orchestrator import (
            CPU_CRITICAL, CPU_HIGH, RAM_CRITICAL, RAM_HIGH, THERMAL_CRITICAL_LEVEL,
        )

        engine = self._get_service(
            "soma",
            soma=soma,
            channel="host_observation",
            action="Left the resilience engine reading the machine directly this tick",
            severity="debug",
        )
        report = getattr(engine, "observe_host", None)
        if not callable(report):
            return
        hardware = soma.hardware
        try:
            cpu = float(hardware["cpu_usage"]) if hardware.get("cpu_observed") else None
            memory = float(hardware["ram_usage"]) if hardware.get("memory_observed") else None
            thermal = body_thermal_level(hardware) if hardware.get("thermal_observed") else None
            if cpu is not None and memory is not None:
                report(cpu_percent=cpu, ram_percent=memory, temperature_c=body_temperature_c(hardware) if hardware.get("temperature_available") else None,
                       thermal_level=thermal)

            limits = dict(hardware.get("resource_limits") or {})
            readings = {}
            for name, value, high, critical in (
                ("CPU contention", cpu, CPU_HIGH, CPU_CRITICAL),
                ("memory", memory, RAM_HIGH, RAM_CRITICAL),
            ):
                if value is not None and 0.0 <= value <= 100.0:
                    level = 2 if value > critical else int(value > high)
                    readings[name] = (level, value / 100.0)
            if thermal is not None:
                level = 2 * int(thermal >= THERMAL_CRITICAL_LEVEL)
                readings["thermal pressure"] = (level, thermal / THERMAL_CRITICAL_LEVEL)
            increased = {name: level for name, (level, _) in readings.items() if level > limits.get(name, 0)}
            hardware["resource_limits"] = {**limits, **{name: level for name, (level, _) in readings.items()}}
            if increased:
                emit_percept(
                    state.world, "resource_pressure",
                    content=f"Resource limits increased for {', '.join(increased)}.",
                    intensity=max(readings[name][1] for name in increased),
                    source="host_resources", limits=increased,
                )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._mark_channel_degraded(
                soma,
                "host_observation",
                exc,
                action="Left the resilience engine reading the machine directly this tick",
                severity="debug",
            )

    def _mark_channel_degraded(
        self,
        soma: Any,
        channel: str,
        error: BaseException,
        *,
        action: str,
        severity: Severity = "warning",
    ) -> None:
        message = f"{type(error).__qualname__}: {error}"[:240]
        channels = soma.hardware.setdefault("proprioceptive_degraded_channels", [])
        if channel not in channels:
            channels.append(channel)
        soma.hardware["proprioceptive_status"] = "degraded"
        soma.hardware[f"{channel}_degraded"] = True
        soma.hardware[f"{channel}_error"] = message
        self._last_channel_errors[channel] = message
        _record_proprioceptive_degradation(
            error,
            action=action,
            severity=severity,
            channel=channel,
        )

    def _get_service(
        self,
        name: str,
        *,
        default: Any = None,
        soma: Any | None = None,
        channel: str,
        action: str,
        severity: Severity = "warning",
    ) -> Any:
        try:
            getter = self.container.get
            return getter(name, default=default)
        except (AttributeError, RuntimeError, OSError, ConnectionError, TimeoutError, TypeError) as exc:
            if soma is not None:
                self._mark_channel_degraded(
                    soma,
                    channel,
                    exc,
                    action=action,
                    severity=severity,
                )
            return default

    async def _inhibit(
        self,
        inhibition: Any,
        subsystem: str,
        *,
        duration: float,
        reason: str,
        state: AuraState,
    ) -> bool:
        try:
            result = inhibition.inhibit(subsystem, duration=duration, reason=reason)
            if inspect.isawaitable(result):
                await result
            reflexes = state.soma.hardware.setdefault("autonomic_reflexes", [])
            reflexes.append({"subsystem": subsystem, "duration": duration, "reason": reason})
            # A reflex is hers too, and what followed it is kept.
            # See core/agency/habits_are_hers.py.
            from core.agency.habits_are_hers import get_habit_ledger

            get_habit_ledger().note(f"inhibit_{subsystem}", kind="reflex")
            return True
        except (AttributeError, RuntimeError, OSError, ConnectionError, TimeoutError, TypeError, ValueError) as exc:
            self._mark_channel_degraded(
                state.soma,
                "autonomic_reflex",
                exc,
                action=f"Failed closed for reflex inhibition of {subsystem}; retained telemetry and continued tick",
                severity="degraded",
            )
            return False

    def _hardware_float(self, soma: Any, key: str, default: float = 0.0) -> float:
        try:
            return float(soma.hardware.get(key, default) or default)
        except (TypeError, ValueError) as exc:
            self._mark_channel_degraded(
                soma,
                "hardware_probe",
                exc,
                action=f"Coerced invalid hardware metric {key!r} to {default}",
                severity="warning",
            )
            return default
    
    async def _execute_new_state(self, state):
        new_state = await _execute_new_state_new_state(self, state)
        return new_state

    async def execute(self, state: AuraState, objective: str | None = None, **kwargs) -> AuraState:
        new_state = await self._execute_new_state(state)
        
        return new_state

    async def _autonomic_reflex_check(self, state: AuraState):
        """Biological Reflex: Automatically inhibit subsystems under extreme stress."""
        inhibition = self._get_service(
            "inhibition_manager",
            soma=state.soma,
            channel="autonomic_reflex",
            action="Skipped autonomic reflexes because inhibition manager lookup failed",
            severity="warning",
        )
        if not inhibition:
            return

        # A. Neural Tension Reflex
        # tension is derived from Mycelial density in QualiaSynthesizer
        try:
            qualia = self._get_service(
                "qualia_synthesizer",
                soma=state.soma,
                channel="autonomic_reflex",
                action="Skipped neural tension reflex because qualia synthesizer lookup failed",
                severity="debug",
            )
            if qualia is not None and hasattr(qualia, "q_vector") and len(qualia.q_vector) > 5:
                tension = qualia.q_vector[5]  # Proprioception dimension
                if tension > 0.8:
                    logger.warning("[REFLEX] High Neural Tension (%.2f). Inhibiting non-essential background cycles.", tension)
                    await self._inhibit(
                        inhibition,
                        "world_decay",
                        duration=15.0,
                        reason="High Neural Tension",
                        state=state,
                    )
                    await self._inhibit(
                        inhibition,
                        "memory_hygiene",
                        duration=10.0,
                        reason="High Neural Tension",
                        state=state,
                    )
        except (AttributeError, RuntimeError, OSError, ConnectionError, TimeoutError, TypeError, ValueError) as e:
            self._mark_channel_degraded(
                state.soma,
                "autonomic_reflex",
                e,
                action="Skipped neural tension reflex and kept later reflex checks eligible",
                severity="warning",
            )
            logger.debug("Reflex tension check failed: %s", e)

        # B. Hardware Stress Reflex
        cpu = self._hardware_float(state.soma, "cpu_usage")
        holding = cpu > 90
        was_holding = getattr(self, "_cpu_reflex_holding", False)
        if holding and not was_holding:
            logger.warning("[REFLEX] Critical CPU Stress (%.1f%%). Dropping background metabolic load.", cpu)
        elif was_holding and not holding:
            logger.info("[REFLEX] CPU stress is over (%.1f%%); background metabolic load resumes.", cpu)
        self._cpu_reflex_holding = holding
        if holding:
            await self._inhibit(
                inhibition,
                "metabolic_cycle",
                duration=5.0,
                reason="Thermal/CPU Guard",
                state=state,
            )
            await self._inhibit(
                inhibition,
                "world_decay",
                duration=10.0,
                reason="Thermal/CPU Guard",
                state=state,
            )

        # C. Affective Despair Reflex
        homeostasis = self._get_service(
            "homeostasis",
            soma=state.soma,
            channel="autonomic_reflex",
            action="Skipped integrity reflex because homeostasis lookup failed",
            severity="debug",
        )
        integrity = getattr(homeostasis, "integrity", 1.0) if homeostasis else 1.0
        
        if integrity < 0.2:
            logger.critical("[REFLEX] Integrity Collapse (%.2f). Entering survival inhibition mode.", integrity)
            await self._inhibit(
                inhibition,
                "creative_expansion",
                duration=30.0,
                reason="Integrity Critical",
                state=state,
            )
            await self._inhibit(
                inhibition,
                "autonomous_exploration",
                duration=30.0,
                reason="Integrity Critical",
                state=state,
            )


# ─────────────────────────────────────────────────────────────────────────────
# Declared semantics. See core/runtime/cognitive_contract.py.
#
# `writes` is MEASURED — tools/observe_phase_writes.py ran this phase against a
# real AuraState and recorded which fields moved. It is not a reading of the
# code, which is how a declaration ends up describing what the author believed.

register_contract(
    CognitiveTransformContract(
        name="ProprioceptiveLoop",
        version="1.0",
        module=__name__,
        purpose=(
            "Sense the body Aura is running on — hardware, latency, pressure — "
            "and record it as somatic state rather than as a log line."
        ),
        reads=("soma.hardware", "soma.latency"),
        writes=(
            "cognition.modifiers",
            "soma.hardware",
            "soma.latency",
            "soma.updated_at",
            "transition_cause",
        ),
        preconditions=("state carries a soma block",),
        branches=(
            BranchSpec(
                "sampled",
                "host metrics are readable",
                "write the measured hardware and latency",
            ),
            BranchSpec(
                "unreadable",
                "host metrics cannot be sampled",
                "leave prior soma values and record the degradation",
            ),
        ),
        invariants=("soma.updated_at advances whenever soma values change",),
        calibration_source="writes measured by tools/observe_phase_writes.py",
    )
)
