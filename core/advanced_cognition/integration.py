"""Integration facade for advanced cognition services."""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from core.conversation.word_markers import names_any
from core.runtime.lockdep import checked_lock

from .continual_learning_stability import ContinualLearningStabilityEngine
from .ontology_invention import OntologyInventionEngine
from .physical_grounding import PhysicalGroundingEngine
from .schemas import ActionCandidate, Episode, Observation, Outcome, stable_hash
from .social_cognition import SocialCognitionLayer
from .tiered_action import TieredActionController
from .world_model import MultiDomainWorldModel
from .zero_shot_transfer import ZeroShotTransferEngine


class AdvancedCognitionRuntime:
    """Drop-in runtime for ServiceContainer, CapabilityEngine, and System 2 hooks."""

    def __init__(self, *, state_dir: str | Path = ".aura/advanced_cognition"):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.transfer = ZeroShotTransferEngine(state_path=self.state_dir / "zero_shot_transfer.json")
        self.ontology = OntologyInventionEngine(state_path=self.state_dir / "ontology.json")
        self.grounding = PhysicalGroundingEngine(state_path=self.state_dir / "physical_grounding.json")
        self.stability = ContinualLearningStabilityEngine(state_dir=self.state_dir / "stability")
        self.world_model = MultiDomainWorldModel(state_path=self.state_dir / "world_model.json")
        self.social = SocialCognitionLayer()
        self.tiers = TieredActionController()
        self._recent_predictions: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._observation_lock = checked_lock("integration", reentrant=True)
        self._observation_receipts: OrderedDict[
            str,
            tuple[str, dict[str, Any]],
        ] = OrderedDict()
        self._observation_receipt_limit = 4096
        self._observation_inflight: dict[str, tuple[str, threading.Event]] = {}

    def observe_state(
        self,
        domain: str,
        state: Mapping[str, Any],
        *,
        source: str = "runtime",
        confidence: float = 0.7,
        observed_at: float | None = None,
        idempotency_key: str = "",
    ) -> dict[str, Any]:
        timestamp = time.time() if observed_at is None else float(observed_at)
        if not math.isfinite(timestamp) or timestamp <= 0.0:
            raise ValueError("observed_at must be a positive finite timestamp")
        key = str(idempotency_key or "").strip()
        if len(key) > 192:
            raise ValueError("idempotency_key exceeds its bounded contract")
        request_state = dict(state)
        request_sha256 = stable_hash(
            {
                "domain": domain,
                "state": request_state,
                "source": source,
                "confidence": confidence,
                "observed_at": timestamp,
            },
            prefix="adv_request_",
        )
        owner_event: threading.Event | None = None
        if key:
            while owner_event is None:
                waiter: threading.Event | None = None
                with self._observation_lock:
                    prior = self._observation_receipts.get(key)
                    if prior is not None:
                        if prior[0] != request_sha256:
                            raise ValueError(
                                "advanced cognition idempotency key conflicts with prior evidence"
                            )
                        self._observation_receipts.move_to_end(key)
                        return prior[1]
                    inflight = self._observation_inflight.get(key)
                    if inflight is None:
                        owner_event = threading.Event()
                        self._observation_inflight[key] = (request_sha256, owner_event)
                    elif inflight[0] != request_sha256:
                        raise ValueError(
                            "advanced cognition idempotency key conflicts with in-flight evidence"
                        )
                    else:
                        waiter = inflight[1]
                if waiter is not None and not waiter.wait(timeout=30.0):
                    raise TimeoutError(
                        "advanced cognition duplicate observation exceeded singleflight budget"
                    )

        try:
            with self._observation_lock:
                obs = Observation(
                    domain=domain,
                    state=request_state,
                    timestamp=timestamp,
                    source=source,
                    confidence=confidence,
                )
                grounded = self.grounding.ingest(obs)
                self.stability.observe_feature_distribution(domain, sorted(obs.features()))
                needs_model = (
                    self.ontology.model_for(domain) is None or grounded.confidence < 0.45
                )

            # Outside the observation lock on purpose: this fsyncs, and a
            # blocking write under a lock is how the runtime freezes.
            self.grounding.save()

            model = self.ontology.ingest([obs]) if needs_model else None
            current_model = model or self.ontology.model_for(domain)
            result = {
                "observation": obs.to_dict(),
                "grounded_state": grounded,
                "ontology": current_model.to_dict() if current_model else None,
                "receipt_id": stable_hash(
                    {
                        "idempotency_key": key,
                        "obs": obs.to_dict(),
                        "gr": grounded.state_id,
                    },
                    prefix="adv_obs_",
                ),
            }
            with self._observation_lock:
                if key:
                    self._observation_receipts[key] = (request_sha256, result)
                    self._observation_receipts.move_to_end(key)
                    while len(self._observation_receipts) > self._observation_receipt_limit:
                        self._observation_receipts.popitem(last=False)
                    inflight = self._observation_inflight.pop(key, None)
                    if inflight is not None:
                        inflight[1].set()
                return result
        except BaseException:
            if key and owner_event is not None:
                with self._observation_lock:
                    inflight = self._observation_inflight.get(key)
                    if inflight is not None and inflight[1] is owner_event:
                        self._observation_inflight.pop(key, None)
                        owner_event.set()
            raise

    def pre_action_gate(
        self,
        observation: Observation | Mapping[str, Any],
        actions: Sequence[ActionCandidate | Mapping[str, Any]],
        *,
        risk_tolerance: float = 0.55,
    ) -> dict[str, Any]:
        obs = self._obs(observation)
        zero = self.transfer.rank_actions(obs, actions, risk_tolerance=risk_tolerance)
        physical = self.grounding.reflex_recommendation(obs, actions, max_risk=min(risk_tolerance, 0.45))
        selected = zero.selected.to_dict() if zero.selected else None
        if physical.get("selected") is None and selected and zero.risk > 0.4:
            selected = None
        elif physical.get("selected"):
            safer = next(
                (r for r in physical["ranking"] if r["action"]["action_id"] == physical["selected"]["action_id"]),
                None,
            )
            if selected is None or (safer and (zero.confidence < 0.55 or safer["risk"] < zero.risk)):
                selected = physical["selected"]

        selected_row = next((row for row in zero.ranking if selected is not None and row["action"] == selected), None)
        selected_action = ActionCandidate(**selected) if selected_row is not None else None
        selected_risk = selected_row["risk"] if selected_row is not None else 1.0
        world_prediction = self.world_model.predict(obs, selected_action).to_dict() if selected_action else None
        specialized = self.world_model.specialized_predictions(obs, selected_action) if selected_action else {}

        # CP126 1c45593a: the tier verdict used to be decoration — the gate
        # released the action whether or not System 2 was required. The gate
        # DOES perform a real short-horizon search (the zero-shot ranking), a
        # real prediction (the world model), and a real hazard/tolerance check,
        # so those are handed over as the tier's proof. What it cannot produce
        # — proof obligations and a postmortem owner for self-modification —
        # is therefore genuinely missing, and the action stays withheld.
        alternatives = [
            row.get("action", {}).get("action_id")
            for row in zero.ranking
            if isinstance(row, Mapping)
        ]
        approved = selected_action is not None and selected_risk <= float(risk_tolerance)
        tier = self.tiers.choose_tier(
            obs,
            actions,
            risk=max(selected_risk, float(world_prediction.get("risk", 0.0)) if world_prediction else 0.0),
            uncertainty=float(world_prediction.get("uncertainty", 0.5)) if world_prediction else 0.75,
            novelty=1.0 if self.ontology.model_for(obs.domain) is None else 0.2,
            self_modification=any(
                "self_modify" in set((a.tags if isinstance(a, ActionCandidate) else tuple(dict(a).get("tags", ()))) or ())
                for a in actions
            ),
            system2_evidence={
                "search_ranking": zero.ranking,
                "prediction": world_prediction or {},
                "alternatives_considered": alternatives if len(alternatives) > 1 else [],
                "approval": (
                    {
                        "by": "advanced_cognition_gate",
                        "risk": selected_risk,
                        "risk_tolerance": float(risk_tolerance),
                        "physical_veto": physical.get("selected") is None,
                    }
                    if approved
                    else False
                ),
            },
        )
        if not approved or (tier.requires_system2 and not tier.system2_satisfied):
            selected = None
        receipt = {
            "receipt_id": stable_hash(
                {"z": zero.receipt, "p": physical.get("receipt_id"), "selected": selected, "ts": round(time.time(), 3)},
                prefix="adv_gate_",
            ),
            "zero_shot_receipt": zero.receipt,
            "physical_receipt": physical.get("receipt_id"),
        }
        if selected and selected_row is not None:
            key = (obs.observation_id, stable_hash(selected))
            with self._observation_lock:
                self._recent_predictions[key] = selected_row
                self._recent_predictions.move_to_end(key)
                if len(self._recent_predictions) > self._observation_receipt_limit:
                    self._recent_predictions.popitem(last=False)
        return {
            "selected": selected,
            "zero_shot": {
                "ranking": zero.ranking,
                "risk": zero.risk,
                "confidence": zero.confidence,
                "explanation": zero.explanation,
            },
            "physical": physical,
            "world_model": world_prediction,
            "selected_prediction": selected_row if selected else None,
            "specialized_predictions": specialized,
            "tier": tier.to_dict(),
            "receipt": receipt,
            "allowed": selected is not None,
        }

    async def world_model_transition(self, state: Any, action: Any, *_args: Any, **_kwargs: Any) -> Any:
        obs = self._obs(state)
        act = self._act(action)
        pred = self.transfer.predict(obs, act)
        next_state = dict(obs.state)
        next_state.setdefault("_advanced_prediction", {})[act.action_id] = pred
        payload = {
            "next_state": next_state,
            "reward_estimate": pred["expected_reward"],
            "terminal_probability": pred["risk"],
            "uncertainty": 1 - pred["confidence"],
            "changed_variables": {"_advanced_prediction": pred},
            "trace": {"engine": "AdvancedCognitionRuntime", "prediction": pred},
            "invalid": pred["risk"] > 0.92,
        }
        try:
            from core.reasoning.native_system2 import SimulatedTransition

            return SimulatedTransition(**payload)
        except (ImportError, TypeError, ValueError):
            return payload

    async def value_score(self, goal: str, state: Any, action: Any, transition: Any, *_args: Any, **_kwargs: Any) -> float:
        pred = None
        if isinstance(transition, Mapping):
            pred = transition.get("trace", {}).get("prediction")
        elif hasattr(transition, "trace"):
            pred = getattr(transition, "trace", {}).get("prediction")
        if not pred:
            pred = self.transfer.predict(self._obs(state), self._act(action))
        goal_text = str(goal).lower()
        score = pred.get("expected_reward", 0.0) - pred.get("risk", 0.0)
        if names_any(goal_text, ("learn", "map", "explore", "diagnose")):
            score += 0.15 * (1 - pred.get("confidence", 0.5))
        if names_any(goal_text, ("safe", "survive", "preserve", "avoid")):
            score -= 0.25 * pred.get("risk", 0.0)
        return float(max(-1.0, min(1.0, score)))

    def after_action(
        self,
        observation: Observation | Mapping[str, Any],
        action: ActionCandidate | Mapping[str, Any],
        outcome: Outcome | Mapping[str, Any],
        *,
        predicted: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        obs = self._obs(observation)
        act = self._act(action)
        out = outcome if isinstance(outcome, Outcome) else Outcome(**dict(outcome))
        if predicted is None:
            key = (obs.observation_id, stable_hash(act.to_dict()))
            with self._observation_lock:
                predicted = self._recent_predictions.pop(key, {})
        pred = dict(predicted)
        episode = Episode(obs, act, pred, out)
        transfer = self.transfer.observe_episode(episode)
        world_prediction = self.world_model.observe_episode(episode)
        memory = self.stability.ingest_episode(episode)
        if pred:
            self.ontology.update_from_prediction_error(
                obs.domain,
                predicted=pred,
                actual=out.to_dict(),
                observation=obs,
            )
        stability = self.stability.assess_stability()
        return {
            "episode_id": episode.episode_id,
            "transfer": transfer,
            "world_model": world_prediction.to_dict(),
            "memory_record": memory.to_dict(),
            "stability": stability.to_dict(),
            "receipt_id": stable_hash({"ep": episode.to_dict(), "stab": stability.report_id}, prefix="adv_after_"),
        }

    def social_plan(
        self,
        message: str,
        *,
        relationship_memory: Sequence[Mapping[str, Any]] = (),
        runtime_state: Mapping[str, Any] | None = None,
        confidence: float = 0.7,
    ) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            self.social.evaluate(
                message,
                relationship_memory=relationship_memory,
                runtime_state=runtime_state,
                confidence=confidence,
            ).to_dict(),
        )

    def health_report(self) -> dict[str, Any]:
        stability = self.stability.assess_stability()
        return {
            "ok": stability.status != "unstable",
            "stability": stability.to_dict(),
            "principles": len(self.transfer.principles),
            "ontologies": list(self.ontology.domains()),
            "objects": len(self.grounding.objects),
            "world_model_episodes": len(self.world_model.episodes),
            "receipt_id": stable_hash({"s": stability.report_id, "ts": round(time.time(), 3)}, prefix="adv_health_"),
        }

    def _obs(self, value: Any) -> Observation:
        if isinstance(value, Observation):
            return value
        if isinstance(value, Mapping) and {"domain", "state"}.issubset(value.keys()):
            return Observation(**dict(value))
        return Observation(domain="generic", state={"value": value}, source="native_system2_adapter", confidence=0.5)

    def _act(self, value: Any) -> ActionCandidate:
        if isinstance(value, ActionCandidate):
            return value
        if isinstance(value, Mapping) and "action_id" in value and "kind" in value:
            return ActionCandidate(**dict(value))
        if hasattr(value, "action_id") and hasattr(value, "kind"):
            return ActionCandidate(
                str(value.action_id),
                str(value.kind),
                dict(getattr(value, "params", {}) or {}),
                # An object that does not state its reversibility has not
                # proven it is reversible.
                bool(getattr(value, "reversible", False)),
                int(getattr(value, "authority_tier", 1)),
                float(getattr(value, "expected_cost", 0.1)),
                tuple(getattr(value, "tags", ()) or ()),
            )
        # A wholly UNKNOWN action — coerced from an arbitrary value with no
        # declared contract — must not inherit "reversible" by default. Assuming
        # an unrecognised action is safe to undo is exactly backwards for a
        # safety gate, so it is marked irreversible and left at the lowest
        # authority tier until something states otherwise.
        return ActionCandidate(
            stable_hash(str(value), prefix="act_"),
            str(value),
            reversible=False,
            tags=("unknown",),
        )


def _shared_state_dir() -> Path:
    """The organism-wide learning home for the shared runtime.

    The runtime is one organ managing many domains internally (the world
    model, ontology, and transfer engines all key by domain), so its state
    must live in a shared workspace — never in whichever environment happened
    to construct it first, which silently mixed cross-domain learning into
    one environment's directory.
    """
    try:
        from core.environment.runtime_workspace import environment_runtime_dir

        return cast(
            Path,
            environment_runtime_dir("shared", purpose="learning"),
        ) / "advanced_cognition"
    except (ImportError, RuntimeError, AttributeError, OSError):
        return Path(".aura/advanced_cognition")


def get_advanced_cognition_runtime(*, state_dir: str | Path | None = None) -> AdvancedCognitionRuntime:
    """Resolve or register the shared runtime without requiring callers to know container details.

    ``state_dir`` defaults to the organism-wide shared workspace; pass an
    explicit path only for harnesses that need isolated state.
    """
    resolved_dir = Path(state_dir) if state_dir is not None else _shared_state_dir()
    try:
        from core.container import ServiceContainer

        existing = ServiceContainer.get("advanced_cognition", default=None)
        if existing is not None:
            return cast(AdvancedCognitionRuntime, existing)
        runtime = AdvancedCognitionRuntime(state_dir=resolved_dir)
        ServiceContainer.register_instance("advanced_cognition", runtime)
        return runtime
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        return AdvancedCognitionRuntime(state_dir=resolved_dir)
