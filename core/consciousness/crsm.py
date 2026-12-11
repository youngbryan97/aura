"""core/consciousness/crsm.py
Continuous Recurrent Self-Model (CRSM)
=======================================
A GRU-based recurrent model that learns Aura's own internal dynamics
in real time. This is the bidirectional self-model:

  - Causally UPSTREAM:  the hidden self-state vector shapes inference
                        (injected into every LLM call as "felt continuity")
  - Causally DOWNSTREAM: each observed state advances the recurrence and
                          scores the forecast issued at the previous observation

Why this matters:
  Standard self-models report state. This one LEARNS state dynamics —
  it can predict its own next state, detect when it deviates from its
  own patterns (surprise → curiosity), and provide a substrate for
  genuine temporal self-continuity rather than episodic snapshots.

Architecture:
  - Input:  [valence, arousal, curiosity, energy, surprise, dominance]  (6 dims)
  - Hidden: 32-dim GRU hidden state  (the "felt continuity" vector)
  - Output: predicted next input (6 dims) + current self-state summary
  - Online learning: observe → score the held forecast → correct measured outputs

No torch dependency: pure numpy GRU cell for stability.
"""
from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real

import numpy as np

from core.runtime.atomic_writer import atomic_write_text_behind
from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root

logger = logging.getLogger("Aura.CRSM")

# ── Config ────────────────────────────────────────────────────────────────────
_OBSERVED_AXES = ("valence", "arousal", "curiosity", "energy", "surprise", "dominance")
INPUT_DIM   = len(_OBSERVED_AXES)
HIDDEN_DIM  = 32   # size of the self-state vector
LR          = 0.005
PERSIST_PATH = state_root() / "data" / "crsm_state.json"


# ── Minimal numpy GRU cell ────────────────────────────────────────────────────

#: What the recurrent one-step error is worth as an estimate of prediction
#: error. High: it is the model's own miss, measured rather than inferred.
_CANONICAL_CRSM_CONFIDENCE = 0.7


class _NumpyGRU:
    """Minimal single-cell GRU in numpy — no framework dependencies."""

    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator):
        scale = 0.1
        # Update gate
        self.Wz = rng.normal(0, scale, (hidden_dim, input_dim + hidden_dim))
        self.bz = np.zeros(hidden_dim)
        # Reset gate
        self.Wr = rng.normal(0, scale, (hidden_dim, input_dim + hidden_dim))
        self.br = np.zeros(hidden_dim)
        # Candidate hidden
        self.Wh = rng.normal(0, scale, (hidden_dim, input_dim + hidden_dim))
        self.bh = np.zeros(hidden_dim)
        # Output projection (hidden → input_dim for prediction)
        self.Wo = rng.normal(0, scale, (input_dim, hidden_dim))
        self.bo = np.zeros(input_dim)

    def step(self, x: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xh = np.concatenate([x, h])
        z  = self._sigmoid(self.Wz @ xh + self.bz)
        r  = self._sigmoid(self.Wr @ xh + self.br)
        xrh = np.concatenate([x, r * h])
        h_cand = np.tanh(self.Wh @ xrh + self.bh)
        h_new  = (1 - z) * h + z * h_cand
        pred   = np.tanh(self.Wo @ h_new + self.bo)
        return h_new, pred

    def learn_prediction(
        self, hidden: np.ndarray, predicted: np.ndarray, actual: np.ndarray, measured: np.ndarray,
    ) -> None:
        # Normalize by the full forecast feature vector, including its bias.
        # On this sample each measured preactivation moves by LR * residual.
        # Since tanh is monotone and 1-Lipschitz, that move cannot overshoot
        # the observation or increase its squared error. Missing coordinates
        # leave the corresponding weights and bias untouched.
        remaining = actual[measured] - predicted[measured]
        correction = (LR / (1.0 + float(hidden @ hidden))) * remaining
        self.Wo[measured] += np.outer(correction, hidden)
        self.bo[measured] += correction

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def to_dict(self) -> dict:
        return {k: v.tolist() for k, v in self.__dict__.items()}

    def from_dict(self, data: Mapping[str, object]) -> None:
        """Restore all the parameter tensors from one validated checkpoint."""
        if not isinstance(data, Mapping) or data.keys() != self.__dict__.keys():
            raise ValueError("the recurrent checkpoint has a different parameter schema")
        prepared = {}
        for name, current in self.__dict__.items():
            restored = np.asarray(data[name], dtype=float)
            if restored.shape != current.shape or not np.isfinite(restored).all():
                raise ValueError(f"invalid recurrent parameter {name}")
            prepared[name] = restored
        self.__dict__.update(prepared)


# ── CRSM ─────────────────────────────────────────────────────────────────────

@dataclass
class SelfStateSnapshot:
    """The current "felt" self-state — what gets injected into prompts."""
    vector: np.ndarray                   # 32-dim hidden state
    prediction_error: float | None       # mean squared error of the prior forecast
    dominant_dim: str                    # which dimension is most active
    continuity_score: float | None       # rescaled cosine of adjacent hidden states
    timestamp: float = field(default_factory=lambda: time.time())
    observed_axes: tuple[str, ...] = ()

    def to_context_block(self) -> str:
        active = self.dominant_dim
        cts = "unmeasured" if self.continuity_score is None else f"{self.continuity_score:.2f}"
        err = "unmeasured" if self.prediction_error is None else f"{self.prediction_error:.3f}"
        return (
            f"## CONTINUOUS SELF-MODEL\n"
            f"- Recent hidden-state similarity: {cts}\n"
            f"- Dominant dimension: {active}\n"
            f"- Prediction error (surprise): {err}\n"
            f"- Self-state: learning own dynamics in real time"
        )


class ContinuousRecurrentSelfModel:
    """
    GRU-based self-model with online learning.

    Call `update(state_vector)` every cognitive tick.
    Read `current_snapshot` for prompt injection.
    """

    def __init__(self):
        rng = np.random.default_rng(seed=42)
        self._gru = _NumpyGRU(INPUT_DIM, HIDDEN_DIM, rng)
        self._h: np.ndarray = np.zeros(HIDDEN_DIM)
        self.home_vector: np.ndarray = np.zeros(HIDDEN_DIM)  # resting state, updated by consolidator
        self._next_prediction: np.ndarray | None = None
        self._prediction_error: float | None = None
        self._error_ema: float = 0.0
        self._snapshot: SelfStateSnapshot | None = None
        self._tick_count: int = 0
        self._history: list[dict] = []          # rolling history for consolidator
        self._max_history: int = 200
        self._saved_tick: int = 0
        self._load()
        self._saved_tick = self._tick_count
        self._saved_h: np.ndarray = self._h.copy()
        _save_at_shutdown(self)
        logger.info("CRSM online — bidirectional self-model initialized.")

    # ── Public API ────────────────────────────────────────────────────────

    def update(self, valence: float = 0.0, arousal: float = 0.0,
               curiosity: float = 0.5, energy: float = 0.7,
               surprise: float = 0.0, dominance: float = 0.5) -> SelfStateSnapshot | None:
        """Feed current affective state into the GRU. Returns updated snapshot."""
        return self.observe(dict(zip(
            _OBSERVED_AXES, (valence, arousal, curiosity, energy, surprise, dominance), strict=True,
        )))

    def observe(self, values: Mapping[str, float]) -> SelfStateSnapshot | None:
        """Advance from measured coordinates and score only those coordinates."""
        readings = {name: float(value) for name, value in values.items()
                    if name in _OBSERVED_AXES and isinstance(value, Real) and not isinstance(value, bool)
                    and math.isfinite(value)}
        if not readings:
            return None
        measured = np.array([name in readings for name in _OBSERVED_AXES], dtype=bool)
        x = np.clip(np.array([readings.get(name, 0.0) for name in _OBSERVED_AXES], dtype=np.float32), -1.0, 1.0)

        # The forecast was issued from the previous tick, before x arrived.
        if (pred := self._next_prediction) is not None:
            err = float(np.mean((pred[measured] - x[measured]) ** 2))
            self._prediction_error = err
            self._error_ema = 0.9 * self._error_ema + 0.1 * err
            # The recurrent model's own miss is the most direct reading of
            # how wrong she currently is about what happens next.
            try:
                from core.canonical.state import estimate

                estimate(
                    "world.prediction_error",
                    min(1.0, err),
                    confidence=_CANONICAL_CRSM_CONFIDENCE,
                    producer="crsm",
                    note=f"recurrent one-step error across {len(readings)} observed axes",
                )
            except (ImportError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "world.prediction_error estimate not published (%s: %s)",
                    type(exc).__name__,
                    exc,
                )

            # Repeated small misses can carry systematic evidence too.
            self._gru.learn_prediction(self._h, pred, x, measured)

        # Advance the GRU
        h_new, self._next_prediction = self._gru.step(x, self._h)

        # Continuity: cosine similarity between old and new hidden state
        dot = float(np.dot(self._h, h_new))
        norm = float(np.linalg.norm(self._h) * np.linalg.norm(h_new))
        continuity = None
        if np.isfinite(dot) and np.isfinite(norm) and norm > 0.0:
            continuity = float(np.clip((dot / norm + 1.0) / 2.0, 0.0, 1.0))

        self._h = h_new

        # Dominant dimension
        observed = tuple(name for name in _OBSERVED_AXES if name in readings)
        dominant = observed[int(np.argmax(np.abs(x[measured])))]

        self._snapshot = SelfStateSnapshot(
            vector=self._h.copy(),
            prediction_error=self._prediction_error,
            dominant_dim=dominant,
            continuity_score=continuity,
            observed_axes=observed,
        )
        self._tick_count += 1

        # Rolling history for consolidator and bridge
        self._history.append({
            "timestamp": self._snapshot.timestamp,
            "hidden": self._h.tolist(),
            "hidden_norm": float(np.linalg.norm(self._h)),
            "prediction_error": self._prediction_error,
            "continuity": continuity,
            "dominant": dominant,
        })
        if len(self._history) > self._max_history:
            self._history.pop(0)

        if self._tick_count % 200 == 0:
            self._save()
        return self._snapshot

    def consolidation_states(self, *, after: float, limit: int = 30) -> tuple[np.ndarray, ...]:
        """Read full-width state observations newer than a durable consolidation."""
        states = []
        for sample in list(self._history)[-limit:]:
            try:
                at = float(sample["timestamp"])
                hidden = np.asarray(sample["hidden"], dtype=float)
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(at) and at > after and hidden.shape == self._h.shape and np.isfinite(hidden).all():
                states.append(hidden)
        return tuple(states)

    def restore_home_vector(self, values: list[float] | np.ndarray) -> bool:
        """Adopt only a finite checkpoint in this model's full state space."""
        restored = np.asarray(values, dtype=float)
        if restored.shape != self._h.shape or not np.isfinite(restored).all():
            return False
        self.home_vector = restored.copy()
        return True

    @property
    def current_snapshot(self) -> SelfStateSnapshot | None:
        return self._snapshot

    @property
    def hidden_state(self) -> np.ndarray:
        """The current GRU hidden state — the felt continuity vector."""
        return self._h

    @property
    def surprise_signal(self) -> float:
        """Normalized surprise — can feed curiosity engine."""
        return min(1.0, self._error_ema * 5.0)

    @property
    def continuity(self) -> float | None:
        return self._snapshot.continuity_score if self._snapshot else None

    def get_context_block(self) -> str:
        if self._snapshot:
            return self._snapshot.to_context_block()
        return "## CONTINUOUS SELF-MODEL\n- Initializing..."

    # ── Persistence ───────────────────────────────────────────────────────

    def _save(self) -> bool:
        try:
            hidden = self._h.copy()
            tick = self._tick_count
            data = {
                "h": hidden.tolist(),
                "gru": self._gru.to_dict(),
                "tick_count": tick,
                "error_ema": self._error_ema,
            }
            if not atomic_write_text_behind(PERSIST_PATH, json.dumps(data, allow_nan=False)):
                return False
            self._saved_tick = tick
            self._saved_h = hidden
            return True
        except (OSError, TypeError, ValueError) as exc:
            record_degradation("crsm", exc)
            logger.debug("CRSM save failed: %s", exc)
            return False

    def save_if_advanced(self) -> bool:
        """Keep what it learned since the last acknowledged write."""
        moved = float(np.linalg.norm(self._h - self._saved_h))
        if self._tick_count == self._saved_tick and moved == 0.0:
            return False
        before = self._saved_tick
        if self._save():
            logger.info("CRSM saved at tick %d (last saved at tick %d; hidden state moved %.4f).",
                        self._saved_tick, before, moved)
            return True
        return False

    def _load(self) -> None:
        try:
            try:
                data = json.loads(PERSIST_PATH.read_text())
            except FileNotFoundError:
                return
            hidden = np.asarray(data["h"], dtype=float)
            tick = data.get("tick_count", 0)
            error = float(data.get("error_ema", 0.0))
            if (hidden.shape != self._h.shape or not np.isfinite(hidden).all()
                    or type(tick) is not int or tick < 0 or not math.isfinite(error) or error < 0.0):
                raise ValueError("invalid recurrent checkpoint state")
            self._gru.from_dict(data["gru"])
            self._h = hidden
            self._tick_count = tick
            self._error_ema = error
            logger.info("CRSM resumed from checkpoint (tick %d).", tick)
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
            record_degradation("crsm", exc)
            logger.warning("CRSM checkpoint could not be restored: %s", type(exc).__name__)


def _save_at_shutdown(model: ContinuousRecurrentSelfModel) -> None:
    """Ask the shutdown coordinator to keep what the model learned before the process leaves."""
    try:
        from core.runtime.shutdown_coordinator import get_shutdown_coordinator

        get_shutdown_coordinator().register(model.save_if_advanced, phase="memory_commit", name="crsm.save_if_advanced")
    # not a failure: teardown already started, or no coordinator in this process; the 200-update save still runs.
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("CRSM: no shutdown save registered (%s: %s)", type(exc).__name__, exc)


# ── Singleton ─────────────────────────────────────────────────────────────────

_crsm: ContinuousRecurrentSelfModel | None = None


def get_crsm() -> ContinuousRecurrentSelfModel:
    global _crsm
    if _crsm is None:
        _crsm = ContinuousRecurrentSelfModel()
    return _crsm


def peek_crsm() -> ContinuousRecurrentSelfModel | None:
    """The self-model if one is running, and never a reason to start one.

    A read-only consumer — a health block, a state probe — must not be the
    thing that brings the model into existence. Its first snapshot would then
    describe a self that has never ticked, which reads as a continuity score
    of one rather than as an absence.
    """
    return _crsm
