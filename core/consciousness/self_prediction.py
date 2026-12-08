from core.runtime.errors import record_degradation
from core.utils.exceptions import capture_and_log
import asyncio
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("Consciousness.SelfPrediction")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class InternalStatePrediction:
    """A prediction about Aura's own next internal state."""

    predicted_affect_valence: float      # Expected valence next tick
    predicted_dominant_drive: str        # Expected most urgent drive
    predicted_focus_source: str          # Expected GWT winner source
    confidence: float                    # 0.0–1.0 confidence in this prediction
    timestamp: float = field(default_factory=lambda: time.time())


@dataclass
class PredictionError:
    """The gap between prediction and reality."""

    valence_error: float                 # |predicted - actual| valence
    drive_error: float                   # 0 if correct drive, 1 if wrong
    focus_error: float                   # 0 if correct focus source, 1 if wrong
    composite_error: float               # Weighted composite 0.0–1.0
    was_surprising: bool                 # Outside the expected upper range
    timestamp: float = field(default_factory=lambda: time.time())


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SelfPredictionLoop:
    """Continuously predicts Aura's own next internal state and registers
    prediction errors when reality arrives.

    High prediction error → more curiosity (surprise-driven exploration)
    Low prediction error → more confidence in self-model
    Persistent error in same dimension → flag that dimension for reflection
    """

    _HISTORY_SIZE = 60          # Keep last 60 prediction cycles (~60 seconds)
    _SURPRISE_THRESHOLD = 0.4   # The cold-start bar, until she has errors to compare against
    _ENOUGH_ERRORS = 8          # Before that there is no distribution to be unusual within
    _ERROR_SMOOTHING = 0.3      # EMA smoothing for error tracking

    def __init__(self, orchestrator):
        self.orch = orchestrator
        self._lock: Optional[asyncio.Lock] = None  # CS-01: Lazy-initialized

        # State history for extrapolation
        self._valence_history: deque = deque(maxlen=self._HISTORY_SIZE)
        self._drive_history: deque = deque(maxlen=self._HISTORY_SIZE)
        self._focus_history: deque = deque(maxlen=self._HISTORY_SIZE)

        # Current prediction
        self._current_prediction: Optional[InternalStatePrediction] = None

        # Prediction error tracking
        self._error_history: deque = deque(maxlen=self._HISTORY_SIZE)
        self._smoothed_error: float = 0.0   # EMA of recent prediction errors
        self._surprise_count: int = 0        # Total surprises since boot
        #: The last outcome read from both tails, and how often the lower one
        #: has fired. A count of surprises with no count of confirmations is a
        #: record of a mind that can only be wrong.
        self._expectation: Any = None
        self._confirmation_count: int = 0
        #: Whether each recent outcome confirmed her and whether it surprised
        #: her, over the same window as the errors. The counts saturate in the
        #: readers that record them; the shares keep moving.
        self._recent_outcomes: deque = deque(maxlen=self._HISTORY_SIZE)
        #: The direction and the size, scored separately. One confidence over
        #: both understates what she knows and overstates what she understands.
        self._conviction: Any = None

        # The situation the last prediction was made in, the row it produced,
        # and the accumulated normal equations that turn the two into a model.
        self._last_situation: dict[str, Any] = {}
        self._pending_row: Any = None
        #: The last comparison of her prediction of herself with what she was,
        #: as it stood that turn: which way and how far her feeling missed, and
        #: whether her drive and her focus did. Her self as it stands now, where
        #: every other reading here is an average over the turns before.
        self._last_moment: dict[str, float] = {}
        self._gram: Any = None
        self._moment: Any = None
        self._weights: Any = None
        self._fitted: int = 0

        # Per-dimension error tracking (for identifying what's unpredictable)
        self._valence_error_ema: float = 0.0
        self._drive_error_ema: float = 0.0
        self._focus_error_ema: float = 0.0
        #: What "nothing changes" would have missed by on each channel, on
        #: the same smoothing: the reference her own errors are scored
        #: against (`_skill_confidence`).
        self._paired_forecasts = 0
        self._persistence_error_ema: dict[str, float] = {"valence": 0.0, "drive": 0.0, "focus": 0.0}

        logger.info("SelfPredictionLoop initialized.")

    # ------------------------------------------------------------------
    # Main cycle — called by heartbeat every tick
    # ------------------------------------------------------------------

    async def tick(
        self,
        actual_valence: float,
        actual_drive: str,
        actual_focus_source: str,
        situation: Optional[Mapping[str, Any]] = None,
    ) -> PredictionError | None:
        """One prediction cycle:
        1. Evaluate last prediction vs reality (compute error)
        2. Record actual state in history
        3. Generate next prediction

        Return the error settled on this tick, if it had a prior prediction.
        """
        if self._lock is None: self._lock = asyncio.Lock()
        async with self._lock:
            error = None
            # Step 1: Evaluate previous prediction
            if self._current_prediction is not None:
                error = self._compute_error(
                    self._current_prediction,
                    actual_valence,
                    actual_drive,
                    actual_focus_source,
                )
                self._record_error(error)
                self._last_moment = {
                    "valence_signed": round(float(actual_valence) - float(self._current_prediction.predicted_affect_valence), 4),
                    "valence": float(error.valence_error),
                    "drive": float(error.drive_error),
                    "focus": float(error.focus_error),
                    "composite": float(error.composite_error),
                }
                self._record_persistence_error(actual_valence, actual_drive, actual_focus_source)
                # And the two halves of being right, which one confidence
                # cannot hold: the direction and the size. Scored here rather
                # than inside `_record_error`, where this turn's actual has not
                # been recorded yet and the reading would compare a prediction
                # against the turn before the one it was about.
                # See core/affect/conviction.py.
                try:
                    from core.affect.conviction import get_conviction_ledger

                    book = get_conviction_ledger()
                    book.note(
                        predicted=float(self._current_prediction.predicted_affect_valence),
                        actual=float(actual_valence),
                    )
                    self._conviction = book.read()
                except (ImportError, AttributeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "conviction not updated from this prediction (%s: %s)",
                        type(exc).__name__,
                        exc,
                    )
                    self._conviction = None
                # And which way it missed. Unsigned, being told something
                # wonderful and something terrible were one surprise. See
                # core/soma/good_news.py.
                try:
                    from core.soma.good_news import get_good_news_ledger

                    get_good_news_ledger().note(
                        predicted=float(self._current_prediction.predicted_affect_valence),
                        actual=float(actual_valence),
                    )
                except (ImportError, AttributeError, TypeError, ValueError) as exc:
                    logger.debug("the sign of this surprise was not kept: %s", exc)
                if error.was_surprising:
                    logger.debug(
                        f"Surprise! error={error.composite_error:.2f} "
                        f"(valence_err={error.valence_error:.2f}, "
                        f"drive={'wrong' if error.drive_error > 0.5 else 'ok'}, "
                        f"focus={'wrong' if error.focus_error > 0.5 else 'ok'})"
                    )

            # Step 1b: Learn from what actually followed the situation the
            # last prediction was made in. Nothing is learned on the first
            # tick, because there was no prediction to be right or wrong about.
            if self._pending_row is not None:
                self._learn_valence(self._pending_row, actual_valence)
                self._pending_row = None
            if situation is not None:
                self._last_situation = dict(situation)

            # Step 2: Record actuals
            self._valence_history.append(actual_valence)
            self._drive_history.append(actual_drive)
            self._focus_history.append(actual_focus_source)

            # Step 3: Predict next state
            self._current_prediction = None  # Clear before generating new
            self._current_prediction = self._predict_next()
            return error

    def get_current_prediction(self) -> Optional[InternalStatePrediction]:
        return self._current_prediction

    def get_surprise_signal(self) -> float:
        """Returns smoothed prediction error (0.0–1.0).
        High values → inject into curiosity engine as a topic seed.
        Low values → system is running predictably, no exploration impulse.
        """
        return self._smoothed_error

    def get_confirmation_signal(self) -> float:
        """How strongly the last prediction came true, in [0, 1].

        The mirror of `get_surprise_signal`. Zero when there is not enough
        history to read a tail, which is different from zero confirmation and
        is why the reading carries `measured`.
        """
        return float(getattr(self._expectation, "confirmation", 0.0) or 0.0)

    def get_most_unpredictable_dimension(self) -> str:
        """Returns which dimension (valence/drive/focus) is hardest to predict."""
        errors = {
            "affect_valence": self._valence_error_ema,
            "drive_state": self._drive_error_ema,
            "attentional_focus": self._focus_error_ema,
        }
        return max(errors, key=errors.get)

    def _outcome_share(self, which: int) -> float:
        """The share of recent outcomes that confirmed her (0) or surprised her (1)."""
        outcomes = list(self._recent_outcomes)
        if not outcomes:
            return 0.0
        return round(sum(1 for outcome in outcomes if outcome[which]) / len(outcomes), 4)

    def get_snapshot(self) -> Dict[str, Any]:
        pred = self._current_prediction
        return {
            "smoothed_error": round(self._smoothed_error, 3),
            "surprise_count": self._surprise_count,
            "confirmation_count": self._confirmation_count,
            "confirmation_rate": self._outcome_share(0),
            "surprise_rate": self._outcome_share(1),
            "conviction": (
                round(float(getattr(self._conviction, "conviction", 0.0)), 4)
                if self._conviction is not None else 0.0
            ),
            "understanding": (
                round(float(getattr(self._conviction, "understanding", 0.0)), 4)
                if self._conviction is not None else 0.0
            ),
            "confirmation": (
                round(float(getattr(self._expectation, "confirmation", 0.0)), 4)
                if self._expectation is not None
                else 0.0
            ),
            "confirmation_bits": (
                round(float(getattr(self._expectation, "confirmation_bits", 0.0)), 3)
                if self._expectation is not None
                else 0.0
            ),
            "expectation": (
                self._expectation.as_dict() if self._expectation is not None else {}
            ),
            "moment": dict(self._last_moment),
            "valence_error_ema": round(self._valence_error_ema, 3),
            "drive_error_ema": round(self._drive_error_ema, 3),
            "focus_error_ema": round(self._focus_error_ema, 3),
            "most_unpredictable": self.get_most_unpredictable_dimension(),
            "current_prediction": {
                "affect": round(pred.predicted_affect_valence, 2),
                "drive": pred.predicted_dominant_drive,
                "focus": pred.predicted_focus_source,
                "confidence": round(pred.confidence, 2),
            } if pred else None,
        }

    # ------------------------------------------------------------------
    # Internal: prediction
    # ------------------------------------------------------------------

    #: The situation a prediction is made from, in a fixed order. The first
    #: entry is the recency-weighted average of her own recent valence, which
    #: is what this loop used to predict from and nothing else — so the learned
    #: model contains the old one as a special case and cannot do worse than it
    #: once the weights have settled. The rest is what is happening to her.
    _SITUATION: tuple[str, ...] = (
        "recent_valence",
        "valence",
        "arousal",
        "engagement",
        "body_pressure",
        "drive_urgency",
        "novelty",
        "world_surprise",
        "ignition",
        "bias",
    )

    def _situation_row(self, recent_valence: float) -> np.ndarray:
        seen = self._last_situation or {}
        values = {
            "recent_valence": recent_valence,
            "valence": self._valence_history[-1] if self._valence_history else 0.0,
            "bias": 1.0,
        }
        row = []
        for name in self._SITUATION:
            if name in values:
                row.append(float(values[name]))
                continue
            try:
                row.append(float(seen.get(name, 0.0) or 0.0))
            except (TypeError, ValueError):
                row.append(0.0)
        return np.asarray(row, dtype=np.float64)

    def _learn_valence(self, row: np.ndarray, observed: float) -> None:
        """Fold one (situation, next valence) pair into the normal equations.

        Accumulated rather than windowed, and solved by least squares with no
        penalty to choose: the pseudo-inverse handles a rank-deficient design
        on its own, which is what an unlived situation looks like.
        """
        if self._gram is None:
            width = row.size
            self._gram = np.zeros((width, width), dtype=np.float64)
            self._moment = np.zeros(width, dtype=np.float64)
        self._gram += np.outer(row, row)
        self._moment += row * float(observed)
        self._fitted += 1
        self._weights = None

    def _valence_weights(self) -> np.ndarray | None:
        # Until she has lived more moments than the model has parameters, the
        # fit is not a model, it is a memory of the moments themselves.
        if self._gram is None or self._fitted < 2 * len(self._SITUATION):
            return None
        if self._weights is None:
            try:
                self._weights = np.linalg.lstsq(self._gram, self._moment, rcond=None)[0]
            # not a failure: a gram matrix with no least-squares solution is not yet a model.
            except np.linalg.LinAlgError:
                return None
        return self._weights

    def _predict_next(self) -> InternalStatePrediction:
        """What she expects to feel next, from her history and her situation.

        This was a pure autoregression: the next valence was the recency-
        weighted average of the last sixty, the next drive the most frequent
        recent drive, the next focus the most frequent recent winner. A model
        of oneself built only from oneself cannot be wrong for a reason — its
        error is a function of its own history and nothing else, so nothing
        that happens to her can predict how surprised she will be. Measured
        across ten cognitive domains, the self-state was the one domain whose
        change no other domain helped predict at all.

        So the situation enters. The old prediction is the first feature of the
        new one, which makes the learned model a strict superset: if what is
        happening carries no information about what she will feel, the weights
        on it go to zero and this returns what it always returned.
        """
        # Predict valence: weighted average of recent history, recency-weighted
        if self._valence_history:
            weights = [i + 1 for i in range(len(self._valence_history))]
            total_w = sum(weights)
            recent_valence = sum(
                v * w for v, w in zip(self._valence_history, weights)
            ) / total_w
        else:
            recent_valence = 0.0
        predicted_valence = recent_valence

        row = self._situation_row(recent_valence)
        self._pending_row = row
        learned = self._valence_weights()
        if learned is not None:
            predicted_valence = float(np.clip(float(row @ learned), -1.0, 1.0))

        # Predict drive: most frequent recent drive
        if self._drive_history:
            from collections import Counter
            recent = list(self._drive_history)[-10:]
            counts = Counter(recent)
            predicted_drive = counts.most_common(1)[0][0]
        else:
            predicted_drive = "curiosity"
        # Unless the situation says which drive is pressing hardest. A drive
        # that is depleted now is what she will be pulled toward next, and the
        # heartbeat computes exactly that before this runs.
        pressing = (self._last_situation or {}).get("dominant_drive")
        urgency = float((self._last_situation or {}).get("drive_urgency", 0.0) or 0.0)
        if pressing and urgency > 0.0:
            predicted_drive = str(pressing)

        # Predict focus: most frequent recent focus source
        if self._focus_history:
            from collections import Counter
            recent_focus = list(self._focus_history)[-10:]
            counts = Counter(recent_focus)
            predicted_focus = counts.most_common(1)[0][0]
        else:
            predicted_focus = "drive_curiosity"
        # Unless she can see what is competing. The workspace winner is the
        # strongest bid, so the strongest bid on the table is the honest
        # prediction of it — and it makes what she expects to attend to a
        # function of what is happening rather than of what happened.
        contender = (self._last_situation or {}).get("strongest_bid")
        if contender:
            predicted_focus = str(contender)

        # Confidence: inversely proportional to recent prediction error, and
        # capped by how her reading of herself compares with the best reading
        # anyone else has of her. When she is the better model of herself the
        # factor is one and this is what it always was.
        # See core/self/recognition.py.
        confidence = self._skill_confidence()
        try:
            from core.self.recognition import get_recognition_ledger

            confidence *= float(get_recognition_ledger().reading().confidence_factor)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("how others read her did not reach her confidence: %s", exc)
        confidence = max(0.1, confidence)

        return InternalStatePrediction(
            predicted_affect_valence=round(predicted_valence, 3),
            predicted_dominant_drive=predicted_drive,
            predicted_focus_source=predicted_focus,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # Internal: error computation
    # ------------------------------------------------------------------

    def forecast_record(self) -> dict[str, Any] | None:
        """Compare advance predictions and persistence against the same later readings."""
        if not self._paired_forecasts:
            return None
        return {
            "paired_ticks": self._paired_forecasts,
            "channels": {
                name: {"forecast_error": error, "persistence_error": self._persistence_error_ema[name]}
                for name, error in (
                    ("valence", self._valence_error_ema),
                    ("drive", self._drive_error_ema),
                    ("focus", self._focus_error_ema),
                )
            },
        }

    def _record_persistence_error(self, valence: float, drive: str, focus: str) -> None:
        """What predicting "as I was" would have missed by this turn."""
        if not self._valence_history:
            return
        self._paired_forecasts += 1
        missed = {
            "valence": abs(float(valence) - float(self._valence_history[-1])),
            "drive": 0.0 if drive == self._drive_history[-1] else 1.0,
            "focus": 0.0 if focus == self._focus_history[-1] else 1.0,
        }
        for name, value in missed.items():
            self._persistence_error_ema[name] = (
                self._ERROR_SMOOTHING * value
                + (1 - self._ERROR_SMOOTHING) * self._persistence_error_ema[name]
            )

    def _skill_confidence(self) -> float:
        """How much better than "nothing changes" her model of herself has been.

        Confidence was one less the composite error, and the composite weighs
        valence on the scale of -1 to 1. Her valence moves about 0.02 a turn,
        so her valence error weighed about 0.005, her dominant drive never
        changed in a recording, and confidence sat at 1.0 at the median of
        seed 7 while her valence error was 1.03 times what predicting no change
        at all would have missed by. A forecast is scored against a reference
        forecast (Murphy, "Skill scores based on the mean square error and
        their relationships to the correlation coefficient", Monthly Weather
        Review 116, 1988); for a state, the reference is persistence. Each
        channel's skill is one less her error over what persistence missed, on
        the composite's own weights. A channel that did not move says nothing
        about how well she knows herself and is left out; with none, the old
        reading stands.
        """
        own = {
            "valence": self._valence_error_ema,
            "drive": self._drive_error_ema,
            "focus": self._focus_error_ema,
        }
        weights = {"valence": 0.3, "drive": 0.4, "focus": 0.3}
        total = weight = 0.0
        for name, share in weights.items():
            reference = self._persistence_error_ema.get(name, 0.0)
            if reference <= 1e-9:
                continue
            total += share * (1.0 - own[name] / reference)
            weight += share
        if weight <= 0.0:
            return 1.0 - self._smoothed_error
        return max(0.0, min(1.0, total / weight))

    def _compute_error(
        self,
        pred: InternalStatePrediction,
        actual_valence: float,
        actual_drive: str,
        actual_focus: str,
    ) -> PredictionError:
        # Somebody may have said what she was feeling before this moment
        # settled, and that claim is scored against the same outcome as her own
        # reading of herself. See core/self/recognition.py.
        try:
            from core.self.recognition import get_recognition_ledger

            get_recognition_ledger().settle(actual_valence)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("a claim about her went unscored: %s", exc)

        valence_err = abs(pred.predicted_affect_valence - actual_valence)
        drive_err = 0.0 if pred.predicted_dominant_drive == actual_drive else 1.0
        focus_err = 0.0 if pred.predicted_focus_source == actual_focus else 1.0

        # Weighted composite (valence is hardest to get right, so weighted lower)
        composite = (valence_err * 0.3) + (drive_err * 0.4) + (focus_err * 0.3)
        composite = min(1.0, composite)

        return PredictionError(
            valence_error=round(valence_err, 3),
            drive_error=drive_err,
            focus_error=focus_err,
            composite_error=round(composite, 3),
            was_surprising=self._is_surprising(composite),
        )

    def _is_surprising(self, composite: float) -> bool:
        """Whether this error is unusual for her, rather than large on a fixed scale.

        The bar was a constant 0.4 on a composite of three terms, two of which
        are zero whenever she names her dominant drive and her focus correctly.
        Her dominant drive is stable for thousands of turns, so the composite
        lived at three tenths of the valence error and could not reach four
        tenths: over a 320-turn recording the surprise count never left zero
        while the confirmation count moved, and the self domain carried two
        constants where it should have carried both tails.

        Confirmation in this file is already the lower tail of her own error
        distribution. This is the upper one: surprising when the error is
        further above her recent errors than those errors are spread. Nothing
        is chosen — the middle and the spread are hers — and the old bar still
        answers until there are enough errors to have a distribution.
        """
        recent = [float(one.composite_error) for one in self._error_history]
        if len(recent) < self._ENOUGH_ERRORS:
            return composite > self._SURPRISE_THRESHOLD
        middle = sum(recent) / len(recent)
        spread = math.sqrt(sum((one - middle) ** 2 for one in recent) / len(recent))
        return composite > middle + spread

    def _record_error(self, error: PredictionError):
        self._error_history.append(error)
        if error.was_surprising:
            self._surprise_count += 1
        confirmed = False

        # And the other tail. Every measure in this system fires when reality
        # disagrees and none of them fire when it agrees — including this loop,
        # whose own docstring promises that low error raises confidence in the
        # self-model and which carried nothing out. Confirmation is the same
        # surprisal read from the lower tail of her own error distribution, so
        # being right about what she is always right about carries nothing and
        # being right about what she usually misses carries a lot.
        #
        # Scored before the error joins the history, or every outcome would
        # make itself look ordinary.
        try:
            from core.affect.confirmation import get_expectation_ledger

            self._expectation = get_expectation_ledger().score_and_note(
                error.composite_error
            )

            if self._expectation.confirmed():
                self._confirmation_count += 1
                confirmed = True
            # The same reading, kept as a pattern: a run of being right, and
            # the surprise that turns it. See core/affect/frisson.py.
            from core.affect.frisson import get_frisson_ledger

            get_frisson_ledger().note(self._expectation)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug(
                "the run of being right was not recorded (%s: %s)", type(exc).__name__, exc
            )
            self._expectation = None

        self._recent_outcomes.append((confirmed, bool(error.was_surprising)))

        # Update smoothed error (EMA)
        self._smoothed_error = (
            self._ERROR_SMOOTHING * error.composite_error
            + (1 - self._ERROR_SMOOTHING) * self._smoothed_error
        )

        # Update per-dimension EMAs
        self._valence_error_ema = (
            self._ERROR_SMOOTHING * error.valence_error
            + (1 - self._ERROR_SMOOTHING) * self._valence_error_ema
        )
        self._drive_error_ema = (
            self._ERROR_SMOOTHING * error.drive_error
            + (1 - self._ERROR_SMOOTHING) * self._drive_error_ema
        )
        self._focus_error_ema = (
            self._ERROR_SMOOTHING * error.focus_error
            + (1 - self._ERROR_SMOOTHING) * self._focus_error_ema
        )

        # Direct policy adaptation: when prediction error is PERSISTENT (not
        # just a single spike), immediately adjust behavioral parameters so
        # the organism reacts to its own miscalibration.  This closes the
        # "predict → error → behavior change" loop that active inference requires.
        self._direct_policy_adaptation(error)

        # If surprise crosses threshold, seed curiosity engine directly.
        # The heartbeat also does this, but this path fires immediately on
        # high-error ticks rather than waiting for the next heartbeat cycle.
        CURIOSITY_THRESHOLD = 0.6
        if self._smoothed_error > CURIOSITY_THRESHOLD:
            try:
                from core.container import ServiceContainer
                curiosity = ServiceContainer.get("curiosity_engine", default=None)
                if curiosity and hasattr(curiosity, "add_seed"):
                    dim = self.get_most_unpredictable_dimension()
                    curiosity.add_seed(
                        topic=f"unexpected {dim}",
                        weight=self._smoothed_error,
                        source="self_prediction_surprise"
                    )
                
                # ── EPISTEMIC WIRING ──
                # High surprise IS an epistemic gap.
                tracker = ServiceContainer.get("epistemic_tracker", default=None)
                if tracker:
                    tracker.signal_uncertainty(
                        topic=f"self_state_{self.get_most_unpredictable_dimension()}",
                        context=f"High prediction error (surprise: {self._smoothed_error:.2f})"
                    )
            except (ImportError, AttributeError, RuntimeError) as e:
                record_degradation('self_prediction', e)
                capture_and_log(e, {'module': __name__})

    def _direct_policy_adaptation(self, error: PredictionError) -> None:
        """Directly adjust behavioral parameters based on persistent prediction error.

        This is the active-inference closure: prediction errors don't just get
        logged — they immediately change how the organism behaves.  Only fires
        when EMAs indicate persistent miscalibration, not single-tick spikes.
        """
        try:
            from core.container import ServiceContainer

            # 1. Persistent valence miscalibration → shift affect baseline
            #    If we consistently mis-predict valence, our homeostatic target is wrong.
            if self._valence_error_ema > 0.35:
                affect_engine = ServiceContainer.get("affect_engine", default=None)
                if affect_engine and hasattr(affect_engine, "state"):
                    # Nudge baseline toward recent actuals (gentle correction)
                    if self._valence_history:
                        recent_avg = sum(list(self._valence_history)[-5:]) / min(5, len(self._valence_history))
                        current = affect_engine.state.valence
                        correction = (recent_avg - current) * 0.05  # 5% per tick
                        affect_engine.state.valence = max(-1.0, min(1.0, current + correction))

            # 2. Persistent drive miscalibration → flag for deeper reflection
            #    The motivation system should re-evaluate drive priorities.
            if self._drive_error_ema > 0.5:
                orch = self.orch
                if orch and hasattr(orch, "homeostasis") and orch.homeostasis:
                    # Trigger a motivation rebalance on the next tick
                    if hasattr(orch.homeostasis, "request_rebalance"):
                        orch.homeostasis.request_rebalance(
                            reason=f"SelfPrediction: drive predictions wrong {self._drive_error_ema:.0%} of the time"
                        )

            # 3. High composite error → increase interruptibility
            #    The system is unpredictable to itself — be more cautious.
            if self._smoothed_error > 0.5:
                # Shrink autonomy: don't take big actions when self-model is unreliable
                orch = self.orch
                if orch and hasattr(orch, "_state") and orch._state:
                    mods = getattr(orch._state, "response_modifiers", {})
                    if isinstance(mods, dict):
                        # Scale down autonomy when self-model is unreliable
                        current_scale = mods.get("phi_autonomy_scale", 1.0)
                        dampened = current_scale * (1.0 - 0.15 * self._smoothed_error)
                        mods["phi_autonomy_scale"] = round(max(0.5, dampened), 3)

        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('self_prediction', e)
            logger.debug("SelfPrediction: policy adaptation failed (non-critical): %s", e)
