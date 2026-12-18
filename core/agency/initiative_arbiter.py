"""core/agency/initiative_arbiter.py — The ONE Chooser
======================================================
Takes ALL pending initiatives from AuraState and scores each on 8
dimensions, returning the single highest-scoring initiative for
execution.

This is the decision bottleneck — every autonomous action Aura takes
flows through this arbiter. No initiative bypasses scoring.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.autonomy.research_goal_filter import (
    is_stale_or_prompt_scaffold_goal,
    normalize_goal_text,
)
from core.container import ServiceContainer
from core.goals.objective_lifecycle import is_transient_foreground_projection
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.Agency")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


#: Readings before the middle of them is a middle. Below three there is no
#: point above and below, so the shift would be about the last reading.
_ENOUGH_PRESSURES = 3

DIMENSION_NAMES = (
    "urgency",
    "novelty",
    "identity_relevance",
    "tension_resolution",
    "expected_value",
    "resource_cost",
    "social_appropriateness",
    "continuity",
)

# Default weights — each 0-1, sum used as divisor for weighted average.
# These can be overridden by CanonicalSelf / IdentityKernel values.
DEFAULT_WEIGHTS: dict[str, float] = {
    "urgency":                1.0,
    "novelty":                0.8,
    "identity_relevance":     0.9,
    "tension_resolution":     0.7,
    "expected_value":         1.0,
    "resource_cost":          0.6,   # inverted — high cost lowers score
    "social_appropriateness": 1.0,
    "continuity":             0.5,
}


@dataclass
class ScoredInitiative:
    initiative: dict
    scores: dict[str, float]          # individual dimension -> 0-1
    final_score: float                 # weighted composite
    rationale: str                     # human-readable selection reason

    def to_dict(self) -> dict:
        return {
            "initiative": self.initiative,
            "scores": self.scores,
            "final_score": round(self.final_score, 4),
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class _ArbitrationConditions:
    """Readings shared by all candidates in one scoring pass."""

    shift: float
    lightness: float
    world: Any


# ---------------------------------------------------------------------------
# Arbiter
# ---------------------------------------------------------------------------

_MAX_HISTORY = 20


def _explicit_urgency(initiative: dict) -> float | None:
    """The urgency a proposer actually declared, or None if none was.

    An absent urgency is not an urgency of zero: the arbiter infers one from
    age in that case, and preference is free to weigh in.
    """
    raw = (initiative or {}).get("urgency")
    if raw is None:
        metadata = dict((initiative or {}).get("metadata", {}) or {})
        raw = metadata.get("urgency")
    if raw is None:
        return None
    try:
        return float(raw)
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        return None


class InitiativeArbiter:
    """Scores and selects the single best pending initiative."""

    name = "initiative_arbiter"

    def __init__(self):
        self._selection_history: deque[ScoredInitiative] = deque(maxlen=_MAX_HISTORY)
        #: Measured pressures seen, so the shift below is centred on her own
        #: middle rather than on a number chosen here.
        self._pressures: deque[float] = deque(maxlen=_MAX_HISTORY)
        self._weights = dict(DEFAULT_WEIGHTS)
        self._last_log_signature: str | None = None
        self._last_log_at: float = 0.0

        # Attempt to load identity-derived weight overrides at init time.
        self._try_load_identity_weights()

    # -- Public API -----------------------------------------------------------

    async def arbitrate(
        self, state: Any, *, candidates: Sequence[dict[str, Any]] | None = None, preview: bool = False,
    ) -> ScoredInitiative | None:
        """Score a batch. A coherence preview leaves the queue and choice history untouched."""

        pending = list(
            (getattr(state.cognition, "pending_initiatives", None) or ())
            if candidates is None else candidates
        )
        filtered = [initiative for initiative in pending if not _is_quarantined_initiative(initiative)]
        if len(filtered) != len(pending):
            if candidates is None and not preview:
                try:
                    state.cognition.pending_initiatives = filtered
                except (AttributeError, TypeError) as exc:
                    logger.debug("InitiativeArbiter: unable to rewrite pending initiatives: %s", exc)
            logger.debug(
                "InitiativeArbiter: quarantined %d non-actionable initiative(s).",
                len(pending) - len(filtered),
            )
        if not filtered:
            return None

        if preview:
            filtered = [
                {**item, "metadata": dict(item.get("metadata") or {})}
                if isinstance(item.get("metadata"), dict) else dict(item)
                for item in filtered
            ]
        conditions = self._read_conditions(state, preview=preview)
        scored = [
            await self.score_initiative(initiative, state, conditions=conditions)
            for initiative in filtered
        ]

        # Let the ambient life director apply general motive buckets, pressure
        # pacing, encounter memory, and background LOD before subjective choice.
        try:
            from core.agency.ambient_life_director import get_ambient_life_director

            ambient = get_ambient_life_director()
            scored = ambient.prioritize_scored(scored, state, record_goal=not preview)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Ambient-life arbitration skipped: %s", exc)

        # What she has come to feel about what an initiative is about draws
        # her toward it or away from it. See core/affect/feelings_about.py.
        try:
            from core.affect.feelings_about import get_feelings_about

            feelings = get_feelings_about()
            for item in scored:
                drawn = feelings.pull_for_text(_goal(item.initiative))
                if drawn:
                    item.final_score *= 1.0 + drawn
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("what she feels about things did not reach arbitration: %s", exc)

        # What the world as she models it and what she feels set together for
        # each kind of initiative: a value is a belief about what will happen
        # weighed by how it would feel, and neither alone. The gain is the
        # deliberation units' for the initiative's source, bound as the last
        # cycle closed. See core/consciousness/conjunctive_codes.py.
        try:
            from core.consciousness.conjunctive_codes import gain

            for item in scored:
                kind = str(item.initiative.get("source") or item.initiative.get("type") or "initiative")
                item.final_score *= gain(state, "deliberation", kind)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("the world and her feeling did not meet in arbitration: %s", exc)

        # A habit that has done worse than her weighing does not fire on drive
        # alone: its score counts for less by the deficit, and preference below
        # can still pick it. See core/agency/habits_are_hers.py.
        # And what she has found things to be worth. An option that goes to
        # something she dislikes is worth less to her by that much and one
        # that goes to something she likes more, whoever put it on the slate.
        # Her own wants are left alone here: the choice below weighs each on
        # the same liking. See core/conation/what_she_wants.py.
        try:
            other_options = [item for item in scored
                             if not isinstance((item.initiative.get("metadata") or {}).get("want"), dict)]
            if other_options:
                goals = [_goal(item.initiative) for item in other_options]
                regards = await asyncio.to_thread(_regard_for_goals, goals)
                for item, regard in zip(other_options, regards, strict=True):
                    item.final_score *= 1.0 + regard
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("her likes and dislikes did not reach arbitration: %s", exc)

        try:
            from core.agency.habits_are_hers import act_of, discounted_by_habit, get_habit_ledger

            habits = get_habit_ledger()
            for item in scored:
                item.final_score = discounted_by_habit(item.final_score, act_of(_goal(item.initiative)), habits)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("her habits did not reach arbitration: %s", exc)

        # A tired mind cares less about what seems less important. Only the
        # initiatives at or above her fatigue's quantile of what she is holding
        # stay eligible, so the least important go first and the most important
        # never does, and preference below can only choose among what is left.
        # See core/soma/fatigue.py.
        try:
            from core.soma.fatigue import get_fatigue_ledger, important_enough

            tired = get_fatigue_ledger().read()
            if tired.measured and tired.share > 0.0 and len(scored) > 1:
                keep = important_enough([item.final_score for item in scored], tired.share)
                if not all(keep):
                    logger.debug(
                        "InitiativeArbiter: tired (%.2f), %d of %d initiative(s) left aside as less important.",
                        tired.share,
                        keep.count(False),
                        len(scored),
                    )
                    scored = [item for item, kept in zip(scored, keep, strict=True) if kept]
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("fatigue did not reach arbitration: %s", exc)

        # Sort descending by drive/utility score first, then allow the subjective
        # choice layer to select a different eligible initiative when learned
        # preference alignment is strong enough.  This is the causal point where
        # "what she wants" can matter without bypassing governance.
        scored.sort(key=lambda s: s.final_score, reverse=True)
        best = scored[0]

        if best.final_score <= 0.0:
            logger.debug("InitiativeArbiter: all initiatives scored <= 0; doing nothing.")
            return None

        subjective_receipt = None
        drive_top = best
        try:
            from core.agency.subjective_choice import get_subjective_choice_engine

            chooser = get_subjective_choice_engine()
            options: dict[str, Any] = {"context": "initiative_arbiter"}
            if preview:
                options["record"] = False
            preferred, subjective_receipt = chooser.choose_from_scored_initiatives(scored, **options)
            if preferred is not None:
                best = preferred
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Subjective-choice arbitration skipped: %s", exc)

        # Preference may choose between comparable options. It may not
        # overturn a stated urgency.
        #
        # Urgency is one of eight weighted dimensions, so proposing at 0.9
        # against 0.7 moves the blended score by about 0.03 — a gap small
        # enough for the preference layer to tip. Measured: "Stabilize thermal
        # load" (0.9) scored 0.648 and "Investigate runtime drift" (0.7)
        # scored 0.617, and curiosity took the second. A caller that declares
        # an urgency is not offering a hint; if preference can reverse it, the
        # parameter means nothing whenever she happens to fancy something else.
        #
        # Only EXPLICIT urgencies count here. Where none was declared the
        # dimension is inferred from age, and preference keeps its say.
        explicit_best = _explicit_urgency(best.initiative)
        explicit_drive = _explicit_urgency(drive_top.initiative)
        if (
            best is not drive_top
            and explicit_best is not None
            and explicit_drive is not None
            and explicit_drive > explicit_best
        ):
            logger.debug(
                "InitiativeArbiter: preference kept out of a stated-urgency "
                "ordering (%.2f > %.2f); drive selection stands.",
                explicit_drive,
                explicit_best,
            )
            best = drive_top
            subjective_receipt = None

        # Build rationale comparing the winner to runners-up
        # "Ranked first", because that is what happened here.
        #
        # Four callers arbitrate — synthesis, executive authority, the binding
        # engine, the executive kernel — and only one of them can start the
        # work. Every one of them logged "Selected", so the record showed a
        # goal chosen 190 times and started 24, which reads as an initiative
        # that keeps being dropped and is really four readers asking the same
        # question. Asked what she could measure about herself, she reported
        # the contradiction: "a goal marked 93% confident, yet the step count
        # is still zero."
        #
        # The caller that acts says so; this one says what it did.
        rationale_parts = [
            f"ranked '{_goal(best.initiative)}' first of {len(scored)} "
            f"(score={best.final_score:.3f})"
        ]
        top_dim = max(best.scores, key=best.scores.get)  # type: ignore[arg-type]
        rationale_parts.append(f"strongest dimension: {top_dim}={best.scores[top_dim]:.2f}")
        if subjective_receipt is not None:
            metadata = best.initiative.setdefault("metadata", {})
            if not preview and isinstance(metadata, dict):
                metadata["subjective_choice_id"] = subjective_receipt.choice_id
                # Whether drive alone chose it, which decides whether acting on
                # it is a habit or a weighed act. See core/agency/habits_are_hers.py.
                from core.agency.asking_the_impulse import impulse_led

                metadata["subjective_impulse_led"] = impulse_led(
                    subjective_receipt.option_features.get(subjective_receipt.chosen_id)
                )
                metadata["subjective_preference_override"] = subjective_receipt.preference_override
            if subjective_receipt.preference_override:
                rationale_parts.append(
                    "subjective preference override: "
                    f"{_goal(drive_top.initiative)} → {_goal(best.initiative)}"
                )
        if len(scored) > 1:
            runner = next((item for item in scored if item is not best), scored[1])
            rationale_parts.append(
                f"runner-up '{_goal(runner.initiative)}' scored {runner.final_score:.3f}"
            )
        best.rationale = "; ".join(rationale_parts)

        if preview:
            return best
        self._selection_history.append(best)
        self._record_choice_for_learning(best, scored, state)
        # Which harder tasks lost to this one on cost alone. Each such loss
        # moves that task's cost score toward free at the next arbitration.
        # See core/agency/easier_loss.py.
        try:
            from core.agency.easier_loss import get_avoidance_ledger

            get_avoidance_ledger().note_choice(
                best, [item for item in scored if item is not best], self._compute_weighted_score
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("could not note what this choice passed over on cost: %s", exc)
        self._log_selection(best)
        return best

    def _record_choice_for_learning(
        self, best: ScoredInitiative, scored: list[ScoredInitiative], state: Any = None
    ) -> None:
        """Register this choice with the preference learner so its outcome can later
        author her weighting. Best-effort: never let learning capture break selection."""
        try:
            from core.agency.decision_preference_learner import (
                get_decision_preference_learner,
            )

            decision_id = get_decision_preference_learner().record_choice(
                chosen_scores=best.scores,
                pool_scores=[s.scores for s in scored],
                goal=_goal(best.initiative),
                weights_used=dict(self._weights),
                expected_value=best.scores.get("expected_value", 0.5),
            )
            # Kept on the initiative, so the one caller that acts on it can
            # close the receipt with what followed. See core/agency/habits_are_hers.py.
            if isinstance(best.initiative, dict):
                best.initiative.setdefault("metadata", {})["decision_choice_id"] = decision_id
            if decision_id and state is not None:
                from core.agency.consequence import act_kind, get_consequence_model, world_of

                get_consequence_model().opened(decision_id, act_kind(_goal(best.initiative)), world_of(state))
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Decision-preference capture skipped: %s", exc)

    def _log_selection(self, best: ScoredInitiative) -> None:
        signature = _goal(best.initiative)
        now = time.time()
        if self._last_log_signature == signature and (now - self._last_log_at) < 30.0:
            logger.debug("InitiativeArbiter: %s", best.rationale)
            return
        self._last_log_signature = signature
        self._last_log_at = now
        logger.info("InitiativeArbiter: %s", best.rationale)

    def _read_conditions(self, state: Any, *, preview: bool = False) -> _ArbitrationConditions:
        shift = self._read_pressure_shift(preview=preview)
        try:
            from core.agency.consequence import world_of

            world = world_of(state)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("the world could not be read for this pass: %s", exc)
            world = None
        try:
            from core.soma.good_news import get_good_news_ledger

            lightness = get_good_news_ledger().jump()
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("good news did not reach arbitration: %s", exc)
            lightness = 0.0
        return _ArbitrationConditions(shift, lightness, world)

    async def score_initiative(
        self, initiative: dict, state: Any, *, conditions: _ArbitrationConditions | None = None,
    ) -> ScoredInitiative:
        """Score one initiative with readings from this call or its scoring pass."""
        if conditions is None:
            conditions = self._read_conditions(state)
        scores: dict[str, float] = {}

        scores["urgency"] = self._score_urgency(
            initiative, state, shift=conditions.shift, lightness=conditions.lightness,
        )
        # What actually decided, written where the recorder looks. The dict's
        # own `urgency` is the proposal and stays untouched: `_explicit_urgency`
        # reads it, so writing the decided value back would make the next pass
        # treat this pass's shift as a declaration and compound it.
        # See core/subject/state.py `_urgency_of`.
        if isinstance(initiative, dict):
            initiative["decided_urgency"] = scores["urgency"]
        scores["novelty"] = self._score_novelty(initiative)
        scores["identity_relevance"] = self._score_identity_relevance(initiative, state)
        scores["tension_resolution"] = self._score_tension_resolution(initiative)
        scores["expected_value"] = self._score_expected_value(initiative)
        # Conditioned on the world she is in: what acts of this kind have been
        # worth, times how much likelier this world makes them to go well.
        # See core/agency/consequence.py.
        try:
            from core.agency.consequence import act_kind, get_consequence_model

            world = conditions.world
            if world is not None:
                scores["expected_value"] = get_consequence_model().worth_here(
                    scores["expected_value"], act_kind(_goal(initiative)), world,
                )
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("the world did not reach what this initiative is worth: %s", exc)
        scores["resource_cost"] = self._score_resource_cost(initiative)
        # A task she keeps passing over for something cheaper and worth less
        # costs less each time. See core/agency/easier_loss.py.
        try:
            from core.agency.easier_loss import get_avoidance_ledger

            scores["resource_cost"] = get_avoidance_ledger().lift(initiative, scores["resource_cost"])
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("could not read what avoiding this task has cost: %s", exc)
        scores["social_appropriateness"] = self._score_social_appropriateness(initiative, state)
        scores["continuity"] = self._score_continuity(initiative)

        final = self._compute_weighted_score(scores)
        return ScoredInitiative(
            initiative=initiative,
            scores=scores,
            final_score=final,
            rationale="",  # filled in by arbitrate() for the winner
        )

    def get_selection_history(self) -> list[ScoredInitiative]:
        """Return the last N selections (most recent last)."""
        return list(self._selection_history)

    # -- Weighted composite ---------------------------------------------------

    def _compute_weighted_score(self, scores: dict[str, float]) -> float:
        """Weighted average across all dimensions.

        Drive cross-coupling: DriveEngine modifies weights based on
        internal economy. Low energy makes resource_cost matter more.
        Low curiosity makes novelty matter more. etc.
        """
        # Base weights
        effective_weights = dict(self._weights)

        # Cross-couple with DriveEngine
        try:
            drive = ServiceContainer.get("drive_engine", default=None)
            if drive and hasattr(drive, "get_arbiter_weight_modifiers"):
                mods = drive.get_arbiter_weight_modifiers()
                for dim, boost in mods.items():
                    if dim in effective_weights:
                        effective_weights[dim] = effective_weights[dim] + boost
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); drive modifiers are missing from the arbiter's weights",
                "it",
                type(exc).__name__,
                exc,
            )

        # Self-authored preference: apply weight multipliers learned from the outcomes of
        # her own past choices, so the dimensions that have served her are weighted up and
        # the ones that disappointed are weighted down — within a clamped band.
        try:
            from core.agency.decision_preference_learner import (
                get_decision_preference_learner,
            )

            effective_weights = get_decision_preference_learner().effective_weights(effective_weights)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); learned preferences are missing from the arbiter's weights",
                "it",
                type(exc).__name__,
                exc,
            )

        total_weight = 0.0
        weighted_sum = 0.0
        for dim, raw in scores.items():
            w = effective_weights.get(dim, 0.5)
            weighted_sum += raw * w
            total_weight += w
        if total_weight == 0.0:
            return 0.0
        return weighted_sum / total_weight

    # -- Dimension scorers ----------------------------------------------------

    def _score_urgency(
        self, initiative: dict, state: Any, *, shift: float = 0.0, lightness: float = 0.0,
    ) -> float:
        """Time-sensitive initiatives score higher; stale ones decay."""
        metadata = dict(initiative.get("metadata", {}) or {})
        continuity_restored = bool(
            initiative.get("continuity_restored", False)
            or metadata.get("continuity_restored", False)
        )
        continuity_pressure = _clamp01(
            metadata.get("continuity_pressure", initiative.get("continuity_pressure", 0.0))
        )
        ts = initiative.get("timestamp", 0)
        if not ts:
            base = 0.5  # unknown age -> neutral
        else:
            age_secs = time.time() - ts
            # Fresh (< 30s) = high urgency; old (> 10m) decays toward 0.
            if age_secs < 30:
                base = 0.9
            elif age_secs < 120:
                base = 0.7
            elif age_secs < 600:
                base = 0.4
            else:
                base = max(0.1, 0.4 - (age_secs - 600) / 3600)

        if continuity_restored:
            base = max(base, 0.45 + (0.35 * continuity_pressure))

        # Explicit urgency is authoritative when the proposer supplied it.
        # It must not be max()-ed with freshness: every fresh initiative
        # scored 0.9 regardless of its declared urgency, erasing the
        # caller's ranking and promoting whichever arrived first.
        explicit = initiative.get("urgency")
        if explicit is not None:
            try:
                value = _clamp01(float(explicit))
            except (TypeError, ValueError):
                logger.debug("Ignored non-numeric explicit urgency: %r", explicit)
            else:
                if continuity_restored:
                    value = max(value, 0.45 + (0.35 * continuity_pressure))
                return _clamp01(value + shift) * (1.0 - lightness)

        return _clamp01(min(1.0, base) + shift) * (1.0 - lightness)

    def _read_pressure_shift(self, *, preview: bool = False) -> float:
        """How far the state is pressing, against how hard it usually presses.

        Every urgency a proposer declares is a constant chosen at its branch —
        0.3, 0.5, 0.6, 0.7, 0.9 — and the only thing that moved without one
        was a step function of wall-clock age. So deliberation had one measured
        cause in the whole system: run_031 read I as the single domain with a
        replicated interventional edge into D, and removing it left nothing
        able to reach deliberation at all (vertex connectivity 1 against a bar
        of 2).

        `free_energy.get_action_urgency` is a measured quantity and was
        reaching the workspace and not this: prediction error and arousal,
        which is recurrent cognition and affect. It is added as a shift rather
        than substituted, so every initiative in one moment moves by the same
        amount and the proposer's ranking — the thing the comment above exists
        to protect — is preserved exactly.

        The shift is centred on the middle of the pressures she has actually
        seen, so it averages to nothing over a life and cannot inflate urgency
        on its own. Zero until there are enough readings for a middle.
        """
        try:
            engine = ServiceContainer.get("free_energy", default=None)
            if engine is None or not hasattr(engine, "get_action_urgency"):
                return 0.0
            pressure = float(engine.get_action_urgency())
        # not a failure: no free-energy engine means no action urgency to add.
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return 0.0
        if not math.isfinite(pressure):
            return 0.0
        cohort = self._pressures.copy() if preview else self._pressures
        cohort.append(pressure)
        if len(cohort) < _ENOUGH_PRESSURES:
            return 0.0
        ordered = sorted(cohort)
        middle = len(ordered) // 2
        centre = (
            ordered[middle] if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2.0
        )
        return pressure - centre

    def _score_novelty(self, initiative: dict) -> float:
        """Higher score if this initiative explores something not recently selected."""
        goal = _goal(initiative)
        # Check selection history for repetition
        recent_goals = [_goal(si.initiative) for si in self._selection_history]
        if goal in recent_goals:
            # Penalise — we already did something similar recently
            occurrences = recent_goals.count(goal)
            return max(0.1, 0.8 - 0.2 * occurrences)

        # No repetition -> novel
        return 0.8

    def _score_identity_relevance(self, initiative: dict, state) -> float:
        """How well does this initiative align with Aura's identity and values?"""
        goal = _goal(initiative).lower()
        core_values = getattr(getattr(state, "identity", None), "core_values", [])
        if not core_values:
            # Fallback: check belief engine self_model
            bre = ServiceContainer.get("belief_revision_engine", default=None)
            if bre:
                core_values = getattr(bre, "self_model", {}).get("core_values", [])

        if not core_values:
            return 0.5  # neutral when identity is unavailable

        # Simple keyword overlap between goal and values
        hits = sum(1 for v in core_values if v.lower() in goal or any(
            word in goal for word in v.lower().split("-")
        ))
        return min(1.0, 0.3 + 0.2 * hits)

    def _score_tension_resolution(self, initiative: dict) -> float:
        """Does this initiative address an active tension?"""
        tension_engine = ServiceContainer.get("tension_engine", default=None)
        if tension_engine is None:
            return 0.3  # can't evaluate without tension data

        active = tension_engine.get_active_tensions()
        if not active:
            return 0.2  # no tensions -> low pressure to act

        # How much of a tension the initiative speaks to: the tension's words it shares, each weighed by how
        # rare it is among the tensions held, times how severe the tension is. Counting shared words of any
        # kind let length win: on 19 October a 300-word instruction left in her goal store shared "the",
        # "and" and "for" with every tension, scored 1.0 here and was chosen 25 times in three hours.
        held = active[:10]  # cap to avoid O(n^2) on huge lists
        described = [_words(t.description) for t in held]
        rarity = _rarity(described)
        goal_words = _words(_goal(initiative))
        best_match = 0.0
        for t, words in zip(held, described, strict=True):
            whole = sum(rarity[w] for w in words)
            if whole > 0:
                shared = sum(rarity[w] for w in words & goal_words)
                best_match = max(best_match, float(t.severity) * shared / whole)

        return max(0.2, best_match)

    def _score_expected_value(self, initiative: dict) -> float:
        """What acting on it is expected to be worth to her.

        From her own record where she has one: what turns with the thing, or
        turns in which she did that act, were worth against what she expected
        (core/conation/what_she_wants.py). Scored live on 13 October, four
        unlike options all read 0.5 here, so the only number that told them
        apart was the urgency each source wrote for itself and the loudest
        source won every time. Where her record is silent, the reading the
        budgets give stands.
        """
        try:
            from core.conation.what_she_wants import get_what_she_wants

            worth = get_what_she_wants().expected_worth(
                _goal(initiative), initiative.get("metadata") or {}
            )
            if worth is not None:
                return max(0.0, min(1.0, float(worth)))
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("her record did not reach the expected value: %s", exc)
        me = ServiceContainer.get("motivation_engine", default=None)
        if me is None:
            return 0.5

        triggered_by = initiative.get("triggered_by", "")
        budgets = getattr(me, "budgets", {})

        # If the initiative was triggered by a specific drive, check its budget
        budget = budgets.get(triggered_by)
        if budget is not None:
            # A need that is met says nothing. The reading had been one minus
            # the level, so a need at 95% still asked at 0.05 on every slate
            # and the scan it asked for was her most frequent act. The
            # valuation that prices needs holds a tolerance around each set
            # point and reads nothing inside it (core/conation/homeostatic.py).
            try:
                from core.conation.engine import get_conation

                reading = get_conation().homeostatic.value(target_budget=str(triggered_by))
                if reading.available:
                    return max(0.0, min(1.0, float(reading.magnitude)))
            except (ImportError, AttributeError, TypeError, ValueError) as exc:
                logger.debug("the need was read without its tolerance: %s", exc)
            # Lower budget level -> higher expected value of satisfying it
            return min(1.0, 1.0 - (budget.level / budget.capacity))

        # Generic: average need across all budgets
        if budgets:
            avg_need = 1.0 - sum(
                b.level / b.capacity for b in budgets.values()
            ) / len(budgets)
            return min(1.0, max(0.2, avg_need))

        return 0.5

    def _score_resource_cost(self, initiative: dict) -> float:
        """Estimate metabolic/compute cost. INVERTED: high cost = low score.

        Autonomous thoughts are cheap; actions requiring tools are expensive.
        """
        itype = initiative.get("type", "")
        if itype == "autonomous_thought":
            return 0.8  # cheap
        if "tool" in itype or "action" in itype:
            return 0.3  # expensive

        # Check energy budget — low energy means even cheap things cost more
        me = ServiceContainer.get("motivation_engine", default=None)
        if me is not None:
            energy = getattr(me, "budgets", {}).get("energy")
            if energy is not None and energy.level < 20:
                return 0.2  # exhausted -> everything is costly

        return 0.6  # default moderate cost

    def _score_social_appropriateness(self, initiative: dict, state) -> float:
        """Is the user present? Is the timing right for autonomous action?"""
        wm = getattr(state.cognition, "working_memory", [])

        # If user was recently active, autonomous initiatives should be cautious
        if wm:
            last = wm[-1]
            last_role = last.get("role", "")
            if last_role == "user":
                # User just spoke -> don't interrupt with autonomous initiative
                return 0.1

            # If conversation is energetic, don't interrupt
            conv_energy = getattr(state.cognition, "conversation_energy", 0.5)
            discourse_depth = getattr(state.cognition, "discourse_depth", 0)
            if conv_energy > 0.6 and discourse_depth > 2:
                return 0.2

        # Idle state -> autonomous action is welcome
        if not wm:
            return 0.9

        # Moderate: conversation exists but not very active
        return 0.7

    def _score_continuity(self, initiative: dict) -> float:
        """Does this follow naturally from recent activity?"""
        metadata = dict(initiative.get("metadata", {}) or {})
        continuity_restored = bool(
            initiative.get("continuity_restored", False)
            or metadata.get("continuity_restored", False)
        )
        continuity_obligation = bool(
            initiative.get("continuity_obligation", False)
            or metadata.get("continuity_obligation", False)
        )
        continuity_pressure = _clamp01(
            metadata.get("continuity_pressure", initiative.get("continuity_pressure", 0.0))
        )
        if continuity_restored or continuity_obligation:
            return min(1.0, 0.72 + (0.22 * continuity_pressure))

        if not self._selection_history:
            return 0.5  # no history -> neutral

        last = self._selection_history[-1]
        last_trigger = last.initiative.get("triggered_by", "")
        this_trigger = initiative.get("triggered_by", "")

        # Same drive -> high continuity
        if last_trigger and last_trigger == this_trigger:
            return 0.8

        last_type = last.initiative.get("type", "")
        this_type = initiative.get("type", "")
        if last_type == this_type:
            return 0.6

        # Different drive/type -> lower continuity (but not zero — diversity is ok)
        return 0.3

    # -- Identity weight overrides -------------------------------------------

    def _try_load_identity_weights(self) -> None:
        """Pull weight overrides from identity values if available.

        Maps core values to weight adjustments:
          - "curiosity" boosts novelty weight
          - "truth-seeking" boosts tension_resolution weight
          - "loyalty" boosts social_appropriateness weight
          - "self-preservation" boosts resource_cost weight
        """
        try:
            bre = ServiceContainer.get("belief_revision_engine", default=None)
            if bre is None:
                return
            values = getattr(bre, "self_model", {}).get("core_values", [])
            if not values:
                return

            value_set = {v.lower().replace("-", "_") for v in values}
            if "curiosity" in value_set:
                self._weights["novelty"] = min(1.0, self._weights["novelty"] + 0.15)
            if "truth_seeking" in value_set:
                self._weights["tension_resolution"] = min(1.0, self._weights["tension_resolution"] + 0.15)
            if "loyalty" in value_set:
                self._weights["social_appropriateness"] = min(1.0, self._weights["social_appropriateness"] + 0.1)
            if "self_preservation" in value_set:
                self._weights["resource_cost"] = min(1.0, self._weights["resource_cost"] + 0.2)

            logger.debug("InitiativeArbiter: weight overrides applied from identity values: %s", values)
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('initiative_arbiter', exc)
            logger.debug("InitiativeArbiter: could not load identity weights: %s", exc)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _rarity(texts: list[set[str]]) -> dict[str, float]:
    """Each word's weight among these texts: log((1 + n) / texts holding it), so a word in all of them weighs least."""
    holding: dict[str, int] = {}
    for words in texts:
        for word in words:
            holding[word] = holding.get(word, 0) + 1
    return {word: math.log((1 + len(texts)) / count) for word, count in holding.items()}


def _regard_for_goals(goals: Sequence[str]) -> list[float]:
    from core.conation.what_she_wants import get_what_she_wants

    return get_what_she_wants().regards_for_texts(goals)


def _goal(initiative: dict) -> str:
    """Extract a readable goal string from an initiative dict."""
    return initiative.get("goal", initiative.get("description", initiative.get("type", "unknown")))


def _is_generic_reentry_goal(initiative: dict) -> bool:
    try:
        from core.continuity import _is_generic_continuity_reentry_goal

        return _is_generic_continuity_reentry_goal(_goal(initiative))
    except (ImportError, AttributeError, TypeError):
        lowered = " ".join(str(_goal(initiative) or "").strip().lower().split())
        return (
            "reconcile continuity gap" in lowered
            or "re-establish the interrupted thread" in lowered
        )


def _is_quarantined_initiative(initiative: dict) -> bool:
    if is_transient_foreground_projection(initiative):
        return True
    if _is_generic_reentry_goal(initiative):
        return True
    goal = normalize_goal_text(_goal(initiative))
    lowered = goal.casefold()
    if not goal:
        return True
    if is_stale_or_prompt_scaffold_goal(goal):
        return True
    from core.goals.standing_objective import is_valid_standing_objective

    if not is_valid_standing_objective(_goal(initiative)):
        return True
    return (
        lowered.startswith(("stalled goal:", "unresolved: stalled goal:"))
        or "desktop task receipt" in lowered
        or "canonical computer-use gateway" in lowered
    )


# -- Singleton ---------------------------------------------------------------

_instance: InitiativeArbiter | None = None


def get_initiative_arbiter() -> InitiativeArbiter:
    global _instance
    if _instance is None:
        _instance = InitiativeArbiter()
    return _instance
