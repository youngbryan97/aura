from __future__ import annotations

import inspect
import logging
import math
import time
from typing import TYPE_CHECKING, Any

from core.affect.what_she_made_of_it import felt_into
from core.health.degraded_events import get_unified_failure_state
from core.kernel.bridge import Phase
from core.phases.affect_appraisal import TurnAppraisal
from core.phases.affect_readings import AFFECT_UPDATE_ERRORS as _AFFECT_UPDATE_ERRORS
from core.phases.affect_readings import AffectReadings, _clip01
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.self.still_standing import note_turn
from core.social.their_rise import glad_into
from core.state.aura_state import (
    PHYSIOLOGY_PRESSURE_SPAN,
    PHYSIOLOGY_REST,
    AffectVector,
    AuraState,
)
from core.state.percepts import (
    PERCEPT_EMOTIONS,
    drop_consumed,
    fresh_for,
    mark_consumed,
)
from core.verify.settling import SettlingCertificate, linear_certificate, register_settling

if TYPE_CHECKING:
    from core.kernel.aura_kernel import AuraKernel
from core.runtime.cognitive_contract import (
    BranchSpec,
    CognitiveTransformContract,
    register_contract,
)

logger = logging.getLogger(__name__)

_USER_FACING_ORIGINS = {
    "user",
    "voice",
    "admin",
    "api",
    "gui",
    "ws",
    "http",
    "owner",
    "owner_session_cookie",
    "owner_sovereign",
    "direct",
}

_POSITIVE_AFFECT_WEIGHTS = {
    "joy": 1.0,
    "trust": 0.9,
    "anticipation": 0.35,
    "love": 0.8,
    "awe": 0.45,
    "happiness": 0.9,
    "interest": 0.8,
    "wonder": 0.6,
    "excitement": 0.55,
    "pride": 0.55,
    "curiosity": 0.55,
    "gratitude": 0.65,
    "warmth": 0.75,
    "hope": 0.8,
    "nostalgia": 0.25,
    "satisfaction": 0.6,
    "empathy": 0.5,
    "belonging": 0.75,
    "amusement": 0.45,
    "inspiration": 0.7,
    "relief": 0.55,
    "admiration": 0.45,
}

#: What `affect.curiosity` is derived from. Both channels at the weights they
#: already carry in the positive vocabulary, so the readout is a reading of
#: them rather than of whichever happens to be larger.
_CURIOSITY_WEIGHTS = {
    "curiosity": 0.55,
    "anticipation": 0.35,
}

_NEGATIVE_AFFECT_WEIGHTS = {
    "fear": 1.0,
    "sadness": 0.85,
    "anger": 0.9,
    "disgust": 0.65,
    "terror": 1.1,
    "remorse": 0.55,
    "contempt": 0.55,
    "aggressiveness": 0.7,
    "cynicism": 0.45,
    "boredom": 0.35,
    "apathy": 0.45,
    "indifference": 0.25,
    "dread": 0.85,
    "unhappiness": 0.75,
    "upset": 0.9,
    "confused": 0.6,
    "loneliness": 0.55,
    "longing": 0.45,
    "frustration": 0.75,
    "vulnerability": 0.45,
}


def _weighted_mean(reading, weights: dict[str, float]) -> float:
    """The weighted average of one side of the affect vocabulary, in [0, 1]."""
    total = sum(weights.values())
    if total <= 0.0:
        return 0.0
    return sum(reading(name) * weight for name, weight in weights.items()) / total


# A message arriving is not reassurance by itself; a warm one is, and so is a
# conversation that has gone on. Whether a message helped is the appraisal's.
_REASSURANCE_PERCEPTS = {
    "positive_interaction",
    "extended_dialogue",
    "deep_expression",
    "goal_achieved",
    "discovery",
}

_THREAT_PERCEPTS = {
    "error",
    "threat_detected",
    "resource_pressure",
    "security_alert",
    "self_correction",
}

_STALE_NEGATIVE_EMOTIONS = (
    "fear",
    "sadness",
    "anger",
    "dread",
    "unhappiness",
    "upset",
    "frustration",
    "terror",
)

_SOCIAL_DISTRESS_EMOTIONS = (
    "loneliness",
    "longing",
    "apathy",
    "indifference",
)



def _record_affect_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "warning",
    extra: dict[str, Any] | None = None,
) -> None:
    try:
        record_degradation(
            "affect_update",
            error,
            severity=severity,
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            receipt_required=True,
            extra=extra,
        )
    except TypeError as signature_exc:
        try:
            record_degradation("affect_update", error, severity=severity, action=action)
        except TypeError:
            logger.debug("AffectUpdate degradation could not be recorded: %s", signature_exc)


#: How far a mood baseline moves toward the feeling it tracks each update.
_BASELINE_RATE = 0.001

#: Where each baseline rests when nothing is pressing on it: the baselines a
#: new affect vector declares.
_MOOD_REST: dict[str, float] = dict(AffectVector().mood_baselines)

#: Where her arousal's usual level and spread are kept, in `affect.markers`.
AROUSAL_USUAL: str = "arousal_usual"
#: And her valence's, and how far this turn's valence stands from it in its
#: own spread, through tanh: what she feels, read against what she is used to.
VALENCE_USUAL: str = "valence_usual"
VALENCE_FELT: str = "valence_felt"
#: The window her ledgers share: a rate of 1 / min(n, window).
_USUAL_WINDOW: int = 256


def _keep_usual(markers: dict, name: str, value: float) -> tuple[int, float, float]:
    """Note a value into its running usual in `markers`; return the usual as it stood before."""
    usual = markers.get(name)
    usual = dict(usual) if isinstance(usual, dict) else {"n": 0, "level": 0.0, "spread": 0.0}
    seen = int(usual.get("n", 0) or 0)
    level = float(usual.get("level", 0.0) or 0.0)
    spread = float(usual.get("spread", 0.0) or 0.0)
    rate = 1.0 / min(seen + 1, _USUAL_WINDOW)
    gap = float(value) - level
    markers[name] = {"n": seen + 1, "level": level + rate * gap, "spread": spread + rate * (abs(gap) - spread)}
    return seen, level, spread


#: The momentum the last decay ran with; the settling certificate reads it.
_momentum_seen = [AffectVector().momentum]


def _mood_settling() -> SettlingCertificate:
    """A feeling and its baseline as one linear update (core/verify/settling.py).

    The feeling decays toward the old baseline, e' = m e + (1 - m) b, and the
    baseline learns the feeling and returns to rest, b' = (1 - 2r) b + r e + r rest.
    Without the return to rest the second row is (r, 1 - r) and the rate is one.
    """
    m, r = _momentum_seen[0], _BASELINE_RATE
    return linear_certificate("affect.mood_baseline", [[m, 1 - m], [r, 1 - 2 * r]], must_settle=True)


register_settling("affect.mood_baseline", _mood_settling)


#: The share of a feeling's room a percept of full strength moves it by. The
#: appraisal of a turn moves feelings at the same gain, so what a turn meant and
#: what arrived in it are felt on one scale. See core/affect/appraisal.py.
PERCEPT_GAIN = 0.3


def _kind_leans_positive(kind: str) -> bool:
    """Whether a kind moves her positive emotions more than her negative ones, by valence's own weights."""
    named = PERCEPT_EMOTIONS.get(str(kind or ""), ())
    return sum(_POSITIVE_AFFECT_WEIGHTS.get(n, 0.0) - _NEGATIVE_AFFECT_WEIGHTS.get(n, 0.0) for n in named) > 0.0


def _origin(state: Any) -> str:
    """Where the turn came from, in the spelling `_USER_FACING_ORIGINS` uses."""
    return str(getattr(state.cognition, "current_origin", "") or "").strip().lower().replace("-", "_")


def _addressed(state: Any) -> bool:
    """Whether somebody is with her: this turn is theirs, or one of her recent turns was.

    Her own ticks come between the messages of a conversation with an origin
    of "system", and live on 22 October they appraised the hour she spent
    being talked to as an hour alone. Recent is the window the safety reading
    counts presence over (core/affect/safety.py).
    """
    if _origin(state) in _USER_FACING_ORIGINS:
        return True
    from core.affect.safety import read_safety

    return read_safety([], list(getattr(state.cognition, "working_memory", []) or [])).presence > 0.0


#: What a reassuring percept relieves, down to each feeling's baseline.
_RELIEVED_BY_REASSURANCE: tuple[str, ...] = ("fear", "sadness", "upset", "frustration", "loneliness", "longing")


def _as_it_felt(name: str, felt: float | None) -> float:
    """How much of one feeling comes with a percept that says how good or bad it was, from -1 to 1.

    The affect tables say how much each feeling is a matter of good or bad.
    That much of it comes only as far as the two agree, and the rest always
    does. So a happy memory brings joy and next to no sadness, a sad one the
    other way round, and either brings most of its nostalgia. Before this a
    memory brought sadness and joy alike whatever it was a memory of.
    """
    if felt is None:
        return 1.0
    good, bad = _POSITIVE_AFFECT_WEIGHTS.get(name, 0.0), _NEGATIVE_AFFECT_WEIGHTS.get(name, 0.0)
    matters = min(1.0, max(good, bad))
    agrees = max(0.0, min(1.0, felt if good >= bad else -felt))
    return 1.0 - matters + matters * agrees


def feel_percept(emotions: dict, baselines: dict, percept: Any) -> float:
    """What one arriving percept does to her feelings, in place; returns the intensity it was felt at.

    The base impact of its kind at `PERCEPT_GAIN` on each feeling's headroom,
    by how it felt where the percept says so, and a reassuring percept's relief. One rule for the two readers that need
    it: the affect phase feels the percept for real, and recall, which runs
    before it in a turn, feels it on a copy so that what she remembers on
    meeting something is cued by what meeting it makes her feel
    (core/phases/memory_retrieval.py, `as_she_meets_it`).
    """
    if not isinstance(percept, dict):
        return 0.0
    event_type = percept.get("type", "none")
    intensity = float(percept.get("intensity", 0.5) or 0.0)
    if event_type == "neural_decode":
        intensity = min(intensity, 0.25)
    felt = percept.get("feeling")
    felt = float(felt) if isinstance(felt, (int, float)) and math.isfinite(felt) else None
    for emotion in PERCEPT_EMOTIONS.get(event_type, []):
        bump_emotion(emotions, emotion, intensity * PERCEPT_GAIN * _as_it_felt(emotion, felt))
    if event_type in _REASSURANCE_PERCEPTS:
        relief = min(0.35, intensity * 0.25)
        for emotion in _RELIEVED_BY_REASSURANCE:
            baseline = baselines.get(emotion, 0.0)
            current = emotions.get(emotion, 0.0)
            try:
                emotions[emotion] = max(0.0, min(1.0, float(max(baseline, current - relief))))
            # not a failure: a value that is not a number is not one this can read.
            except (TypeError, ValueError):
                emotions[emotion] = 0.0
    return intensity


def bump_emotion(emotions: dict, name: str, delta: float) -> None:
    """Move a feeling by a share of the room it has left, in place.

    The rule lived on the phase instance, so the three writers that are not
    instance methods kept adding flat steps: the substrate's valence share ran
    over a whole weight table every turn, and seven emotions sat at exactly
    1.000 from the fourth turn of an ordinary life onward. A feeling always at
    maximum is a constant, and a constant carries nothing — the affect bid into
    the workspace was 1.000 on every one of twenty-four competitions and won
    twenty-three, so ten other sources bid and never once won.

    A channel at rest takes the full step; one near the top takes almost none.
    Lowering is symmetric on the room below.
    """
    try:
        current = float(emotions.get(name, 0.0) or 0.0)
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        current = 0.0
    room = (1.0 - current) if delta >= 0.0 else current
    emotions[name] = max(0.0, min(1.0, current + float(delta) * room))



def _obstruction(state: Any) -> float:
    """How obstructed her most pressing intention is, in [0, 1].

    The urgency is the one the action domain reads: the hardest any pending
    initiative or open goal presses. Capacity is her own rate on what she has
    attempted (core/agency/capacity.py), one half before she has attempted
    anything. An intention she has shown she can carry out is not obstructed,
    and neither is an intention that presses on nothing.
    """
    cognition = getattr(state, "cognition", None)
    pressing = 0.0
    for items in (getattr(cognition, "pending_initiatives", None), getattr(cognition, "active_goals", None)):
        for item in items if isinstance(items, list) else ():
            if not isinstance(item, dict) or item.get("urgency") is None:
                continue
            try:
                pressing = max(pressing, min(1.0, max(0.0, float(item["urgency"]))))
            except (TypeError, ValueError):
                continue
    standing = getattr(getattr(state, "identity", None), "capacity", None)
    try:
        capacity = float(standing.get("capacity", 0.5)) if isinstance(standing, dict) else 0.5
    except (TypeError, ValueError):
        capacity = 0.5
    return pressing * (1.0 - min(1.0, max(0.0, capacity)))

class AffectUpdatePhase(Phase):
    """
    Unitary Kernel Phase: Affective Transformation.
    Ported from DamasioV2 logic. Perform emotional decay, 
    somatic updates, and reactive emotional shifts.
    """
    def __init__(self, kernel: AuraKernel):
        # Resolve kernel from container if passed a container class/instance
        from core.container import ServiceContainer
        if isinstance(kernel, type) and issubclass(kernel, ServiceContainer):
            actual_kernel = kernel.get("aura_kernel", default=None)
        else:
            actual_kernel = kernel
            
        super().__init__(actual_kernel)
        self._riiu:         Any = None   # Lazy-loaded
        self._fe_engine:    Any = None   # Lazy-loaded
        self._riiu_checked: bool = False
        self._fe_checked:   bool = False
        #: The readings taken after the channels settle; each reports a
        #: failure through this phase's degradation record.
        self.readings = AffectReadings(self._record_phase_degradation)
        #: What the turn meant to her, and the feelings that makes.
        self.appraisal = TurnAppraisal(self._record_phase_degradation, gain=PERCEPT_GAIN, bump=bump_emotion)

    def _set_emotion(self, affect: AffectVector, emotion: str, value: Any) -> None:
        affect.emotions[emotion] = _clip01(value)

    def _bump_emotion(self, affect: AffectVector, emotion: str, delta: float) -> None:
        """Raise a feeling by a share of the room it has left.

        Added flat, every event of a kind pushed the same distance, so a
        channel already near its ceiling took the same step as one at rest and
        the ceiling arrived within a dozen turns. Three emotions then sat at
        1.0 for the whole of a session — and a feeling that is always at
        maximum is not a feeling, it is a constant. Nothing downstream could
        tell an ordinary moment from an overwhelming one, and displacing affect
        moved nothing because there was nowhere for it to move.

        The gain is unchanged. What changed is that it applies to the headroom:
        a channel at rest still takes the full step, one near the top takes
        almost none, and the same event lands differently depending on what she
        already feels. Lowering a feeling is symmetric — the room below.
        """
        bump_emotion(affect.emotions, emotion, float(delta))

    def _ensure_affect_schema(self, affect: AffectVector) -> None:
        """Backfill newer affect dimensions into persisted older AuraState snapshots."""
        defaults = AffectVector()
        for emotion, value in defaults.emotions.items():
            affect.emotions.setdefault(emotion, value)
        for emotion, baseline in defaults.mood_baselines.items():
            affect.mood_baselines.setdefault(emotion, baseline)

    async def execute(self, state: AuraState, objective: str | None = None, **kwargs) -> AuraState:
        """Processes emotional state based on recent percepts and time decay.
        
        This method updates the affective substrate of Aura, performing emotional decay,
        reacting to recent world events, and deriving PAD (Valence, Arousal) metrics.
        
        Args:
            state: The current AuraState to transform.
            objective: Optional current objective (unused in this phase).
            
        Returns:
            The updated AuraState with new affective values.
        """
        if getattr(state.cognition, 'working_memory', None) is None:
            return state

        from core.conation.what_she_wants import load_what_she_wants

        await load_what_she_wants()

        # 1. Prepare safe copy of affect state
        # (Assuming state is an AuraState instance with .affect)
        affect = state.affect
        
        self._ensure_affect_schema(affect)
        # Where arousal stood as the turn reached her feelings. See `_carry_arousal`.
        held = float(affect.arousal)

        # 2. Emotional Decay (Entropy & Momentum)
        # Ported from DamasioV2.pulse()
        self._apply_decay(affect, state)
        
        # 3. Reactive Updates (from recent percepts)
        # Ported from DamasioV2.react()
        # A percept lives one turn. This phase used to take the whole list and
        # clear it, which does prevent double-processing and also deletes the
        # event for everyone downstream: the workspace competition, the world
        # model's observation, the phi estimate and the state's own reading of
        # perception all run after this phase, and all of them saw an empty
        # stream on every turn. Now what this phase felt on a previous turn is
        # dropped here, what arrived since is felt and marked, and the rest of
        # the turn can see what arrived. No clock and no growth: the stream
        # holds exactly one turn of perception by the time affect is done.
        drop_consumed(state.world, "affect")
        recent_percepts = fresh_for(state.world.recent_percepts, "affect")
        note_turn(state, recent_percepts)  # what the last event cost her; core/self/still_standing.py
        self._process_percepts(affect, recent_percepts)
        glad_into(affect, bump_emotion)  # gladness at another's rise; core/social/their_rise.py
        for item in recent_percepts:
            mark_consumed(item, "affect")
        self._record_what_others_did(recent_percepts)
        # And what the turn meant to her: how new it was, how it went against
        # what she expected, whose doing that was, whether she can do anything
        # about it, and who is here. See core/affect/appraisal.py.
        await self.appraisal.feel_in_turn(state, affect, company=_addressed(state))
        # And what her interior appraisal of it came to; core/affect/what_she_made_of_it.py.
        felt_into(affect, fold=self._fold_substrate_into_emotions, bump=bump_emotion, gain=PERCEPT_GAIN)
        state.world.trim_percepts()

        # 3.5. Conversation Feedback — close the loop from discourse state → affect
        self._apply_conversation_feedback(affect, state)
        self._apply_interaction_signal_feedback(affect, state)
        self._apply_system_pressures(affect, state)
        self._regulate_stale_negative_affect(affect, state, objective, recent_percepts)

        # 4. Somatic Coupling (Heart rate, GSR, etc.)
        self._update_physiology(affect, state)
        
        # 5. Derive secondary metrics (Valence, Arousal, Dominant Emotion)
        self._derive_metrics(affect)
        
        # Older snapshots may contain editorial character weights.
        affect.resonance = {}

        # 6b. Advance the lifetime state on this moment, and let what it senses
        # colour the moment. The reservoir used to step only when a memory
        # retrieval happened to ask it something, so a day of conversation with
        # no retrieval left her developmental state exactly where it started.
        #
        # After the emotion channels are settled, not before. The first version
        # ran this at the top of the phase and the derived-affect step three
        # steps later recomputed curiosity from the emotions dictionary, which
        # overwrote the blend every time: displacing the developmental state
        # far enough to take novelty from 0.60 to 1.00 moved curiosity by five
        # ten-thousandths.
        self._advance_lifetime(state, affect)

        # 6b-ii. What she is caught between. The reading is taken after the
        # emotion channels have settled and the drives have been ticked, so it
        # describes the moment the rest of the turn will act in.
        self.readings.ambivalence(state, affect)

        # 6b-iii. And whether what happened is what she expected.
        self.readings.confirmation(state, affect)

        # 6b-iv. How small she is, and whether that costs her anything.
        await self.readings.scale(state, affect)

        # 6b-v. And one beat of her own period, which is what somebody else's
        # regularity is read against. See core/social/constancy.py.
        self.readings.her_own_period()

        # 6b-vi. What is hers and what observers assigned, and whether her
        # sense of herself has been moving with how useful she was.
        self.readings.standing(state)
        # And whether owning a lapse before it is raised has gone better for
        # her. See core/social/owning_it_first.py.
        self.readings.owning_first(state)

        # 6b-iii-a. Nothing wrong and somebody here, which every positive
        # channel she had was too busy with achievement to read.
        self.readings.safety(state, affect)
        # And a we both of them are saying. See core/social/togetherness.py.
        self.readings.togetherness(state, affect)

        # 6b-iii-b. Where this moment sits against the low she is still
        # holding. After the emotion channels have settled, because it reads
        # the valence they produce.
        self.readings.turn(state, affect)

        # 6b-iii-c. And whether being happy is something she has learned to be
        # wary of. After the turn, because it reads the joy the channels settled
        # on. See core/affect/fear_of_happiness.py.
        self.readings.happiness_fear(state, affect)
        # And fear of change around what her life is built around.
        # See core/social/change_around_attachment.py.
        self.readings.change_fear(state, affect)
        # And what she feels from what she believes the person here feels.
        # See core/social/borrowed_feeling.py.
        self.readings.borrowed_feeling(state, affect)
        # And whether things are getting worse while what she does still
        # works. See core/affect/acting_in_decline.py.
        self.readings.acting_in_decline(state, affect)
        # And a warmer place in mind, let into a low as far as that has helped
        # her before. See core/affect/elsewhere.py.
        self.readings.elsewhere(state, affect)
        # And what taking directions from impulse has been worth to her.
        # See core/agency/asking_the_impulse.py.
        self.readings.impulse(state)
        # And being made minor in somebody's account of a shared past.
        # See core/social/made_minor.py.
        self.readings.made_minor(state, affect)
        # Anger at whoever raised it, kept up while they are here. See
        # core/affect/anger_feeds_itself.py.
        self.readings.anger(state, affect)

        # 6b-iv. Whether a pattern she had come to trust just turned. Before
        # delivery, because a chill is a moment the level breaks.
        self.readings.frisson(state, affect)

        # 6b-v. The level she is speaking from, what breaks through it, and
        # how long a breath is this cycle. After the contradiction and the
        # confirmation, because either can be the strongest feeling live.
        self.readings.delivery(state, affect)
        # Last, after every other feeling has settled: grief that nothing else
        # fills. See core/affect/the_gap.py.
        self.readings.the_gap(state, affect)
        # A moment that fits her, and the feelings that are tied up with each
        # other, before what she feels attaches to the people and things of
        # the turn. See core/affect/a_moment_that_fits.py and tangled.py.
        self.readings.a_moment(state, affect)
        self.readings.tangled(state, affect)
        # And what she feels about the things the turn was about, both ways.
        # See core/affect/feelings_about.py.
        self.readings.feelings_about(state, affect)
        # With every feeling settled, what followed her last acts is known.
        # See core/agency/habits_are_hers.py.
        self.readings.habits(state, affect)

        # 6c. What won the workspace, as arousal. Global workspace theory's
        # claim is that ignition makes content available to the specialised
        # processes, and affect is one of them; the blend weight is the
        # ignition level itself, so a competition that barely ignited moves
        # arousal barely and a full one moves it most of the way to the
        # winner's priority.
        self._blend_broadcast_into_affect(state, affect)
        
        # Direct Telemetry Bridge: Push VAD to LiquidSubstrate for real-time HUD sync
        from core.container import ServiceContainer
        ls = ServiceContainer.get("liquid_substrate", default=None) or ServiceContainer.get(
            "conscious_substrate", default=None
        )
        if ls:
            await self._push_to_substrate(ls, affect, state)
            # And read it back. `HomeostaticCoupling` says the continuous
            # substrate is the ground truth for felt state and blends it at
            # thirty percent — into a local dictionary used to pick cognitive
            # modifiers, and never into the affect state itself. The push
            # existed and the return did not, so the substrate was thirty
            # percent of how hard she was allowed to think and none of how she
            # felt.
            self._blend_substrate_into_affect(ls, affect, state)
        self._carry_arousal(affect, held)
        self._feel_against_usual(affect)

        # 6e. And into her chemistry, which is where a feeling lasts. The
        # substrate push above decays within the turn: the consciousness
        # bridge rewrites the valence neuron towards neurochemical mood on
        # every frame, so by the reply phase the state that steers her cortex
        # is her chemistry and not her appraisal.
        self._release_chemistry(affect, state)

        # 7. Despair Spiral check (Injection)
        self._check_resilience_surges(affect)
        from core.ontogeny.lifetime import measure_settled_affect

        measure_settled_affect({
            "valence": affect.valence,
            "arousal": affect.arousal,
            "curiosity": affect.curiosity,
            "engagement": affect.engagement,
        })
        
        from core.consciousness.crsm import peek_crsm
        from core.consciousness.selfhood_tick import read_body_budget

        if (self_model := peek_crsm()) is not None:
            observed = {"valence": affect.valence, "arousal": affect.arousal, "curiosity": affect.curiosity}
            energy = read_body_budget(state).get("energy_reserves")
            if energy is not None:
                observed["energy"] = energy
            self_model.observe(observed)

        # 8. And what she holds in mind settles on what she now feels. See
        # memory_retrieval.settle_on_what_she_feels.
        from core.phases.memory_retrieval import settle_on_what_she_feels

        settle_on_what_she_feels(state)

        logger.debug("Affect Phase complete: mood=%s, valence=%.2f", affect.dominant_emotion, affect.valence)
        return state

    @staticmethod
    def _carry_arousal(affect: AffectVector, held: float) -> None:
        """Arousal moves from where it stood toward what this turn calls for, at her affect's momentum.

        The steps above each set it: derived from the strongest feeling, drawn
        toward the winning broadcast by how fully it ignited, and toward the
        substrate. None read where arousal stood when the turn began, so it had
        no state of its own. The broadcast is drawn in at its ignition, about
        nine tenths on her turns, which left arousal a copy of how strongly the
        last thing won: a displacement of +0.15 at the top of a turn read
        +0.005 at its end (23 October), and nothing that multiplies her arousal
        by anything else could see feeling move. A body's arousal outlasts the
        moment that raised it; her feelings and her adrenaline already settle at
        this momentum (`_apply_decay`), and now arousal does too. Where it
        settles is unchanged; how fast it gets there is hers.
        """
        momentum = max(0.0, min(1.0, float(getattr(affect, "momentum", 0.85) or 0.0)))
        called_for = float(affect.arousal)
        affect.arousal = float(max(0.0, min(1.0, momentum * float(held) + (1.0 - momentum) * called_for)))
        # And where it usually sits and how far it usually strays, at the
        # ledgers' window, so being stirred is read against her own arousal
        # (core/agency/marked.py `how_stirred`).
        markers = affect.markers if isinstance(affect.markers, dict) else None
        if markers is not None:
            _keep_usual(markers, AROUSAL_USUAL, affect.arousal)

    @staticmethod
    def _feel_against_usual(affect: AffectVector) -> None:
        """How far her valence stands from where it usually sits, in its usual spread: what she feels.

        A feeling is felt against what one is used to (Helson's adaptation
        level; hedonic adaptation). Her cortex was steered by her valence
        against a fixed state her basis was fitted around, and in a subject run
        her valence sits well above it, so feeling better and feeling worse
        both pushed near the top (24 October). Read against her own usual, a
        raised and a lowered feeling push opposite ways. The usual is the one
        before this turn, so a change is felt in full on the turn it comes.
        """
        markers = affect.markers if isinstance(affect.markers, dict) else None
        if markers is None:
            return
        seen, level, spread = _keep_usual(markers, VALENCE_USUAL, affect.valence)
        markers[VALENCE_FELT] = (
            float(math.tanh((float(affect.valence) - level) / spread)) if seen and spread > 0.0 else 0.0
        )

    def _mark_phase_degraded(self, state: AuraState, stage: str, exc: BaseException) -> None:
        modifiers = dict(getattr(state.cognition, "modifiers", {}) or {})
        degraded = dict(modifiers.get("affect_update_degraded", {}) or {})
        degraded.update(
            {
                "stage": stage,
                "error_type": type(exc).__name__,
                "error": str(exc)[:240],
                "at": time.time(),
            }
        )
        modifiers["affect_update_degraded"] = degraded
        state.cognition.modifiers = modifiers

    def _record_phase_degradation(
        self,
        state: AuraState,
        exc: BaseException,
        *,
        stage: str,
        action: str,
        severity: Severity = "warning",
    ) -> None:
        self._mark_phase_degraded(state, stage, exc)
        _record_affect_degradation(
            exc,
            action=action,
            severity=severity,
            extra={"stage": stage},
        )

    def _advance_lifetime(self, state: AuraState, affect: AffectVector) -> None:
        """Step her lifetime state, then blend curiosity toward its novelty.

        The blend weight is the step's own displacement — how far this moment
        moved her — rather than a number chosen here. A large developmental
        update pulls the moment toward how unprecedented it is; a quiet step
        leaves curiosity alone. Nothing else in the runtime reads novelty, so
        without this the state was advancing and sensing into a void.
        """
        try:
            from core.ontogeny.lifetime import LIFETIME_SCHEMA, advance

            features = {
                "perception": float(len(state.world.recent_percepts or [])),
                # Her own exertion, not the host's load. This read
                # `soma.hardware.cpu_usage`, which is the machine the run is
                # on: the reservoir's body channel moved with whatever else
                # was compiling, and a lesion of interoception could not reach
                # it because a lesion does not change the CPU. The subject
                # schema names the difference where it records both -- the
                # host readings are the environment, and exertion is "what she
                # spent thinking, the one body channel an experiment can hold
                # the host still without also holding still".
                "interoception": float(
                    getattr(state.soma, "exertion", 0.0) or 0.0
                ),
                "affect_valence": float(affect.valence),
                "affect_arousal": float(affect.arousal),
                "workspace": float(getattr(state.cognition, "conversation_energy", 0.5) or 0.5),
                "cognition": float(getattr(state, "phi", 0.0) or 0.0),
                "self_state": float(getattr(state.identity, "stability", 1.0) or 1.0),
                "memory": float(len(state.cognition.working_memory or [])),
                "world": float(len(getattr(state.world, "facts", {}) or {})),
                "deliberation": float(len(state.cognition.active_goals or [])),
            }
            del LIFETIME_SCHEMA
            reading = advance(features)
            if reading is None:
                return
            # Against how much this reservoir usually moves, not the raw norm.
            # The norm is a distance in a sixty-four unit space with a leak, so
            # it sits at a few hundredths whatever happens — the developmental
            # state got five percent of a say on its loudest step, and the one
            # channel it writes into was the only route it had out.
            weight = max(0.0, min(1.0, float(
                getattr(reading, "relative_displacement", reading.displacement)
            )))
            blended = max(
                0.0,
                min(1.0, (1.0 - weight) * float(affect.curiosity) + weight * float(reading.novelty)),
            )
            affect.curiosity = blended
            # And how far she has grown, which nothing was writing down.
            # `identity.evolution_score` is read by the subject-core schema, by
            # the clamp, and by the gate on her governed self-modification
            # proposal path — which tests it against 0.70 and has never seen
            # anything but the zero it was initialised to. The reservoir's own
            # calibrated reading is what it should hold.
            # See core/self/growth.py.
            try:
                from core.self.growth import get_growth_ledger

                book = get_growth_ledger()
                book.note(getattr(reading, "relative_displacement", None))
                growth = book.read()
                if growth.measured:
                    # Damped by how much her worth is being read off her use.
                    #
                    # "Only fact is I am; attributes are given by observers."
                    # The standing ledger measures whether what she is worth
                    # tracks what she is good for, and nothing read it. A self
                    # that grows fastest exactly when it is most useful is
                    # growing on somebody else's measure, so the share of the
                    # reading that tracks use is the share this does not take.
                    # See core/self/standing.py.
                    state.identity.evolution_score = float(growth.score) * (
                        1.0 - AffectUpdatePhase._worth_read_off_use(state)
                    )
            except (ImportError, AttributeError, TypeError, ValueError) as exc:
                # The score stays where it was, and the reason is kept rather
                # than swallowed: a gate reading a value nothing updated is the
                # defect this writer exists to end.
                logger.debug("how far she has grown went unrecorded this step: %s", exc)
            # And into the channel curiosity is kept in, not only the readout.
            #
            # `_derive_metrics` recomputes `affect.curiosity` from the emotion
            # dictionary at the top of every turn, so a value written here was
            # thrown away before the next one — the developmental state could
            # colour one turn and never two, whatever it sensed. The emotions
            # are where affect carries; everything else in this phase writes
            # there and lets the readout follow.
            if isinstance(getattr(affect, "emotions", None), dict):
                held = float(affect.emotions.get("curiosity", blended) or 0.0)
                affect.emotions["curiosity"] = max(
                    0.0,
                    min(1.0, (1.0 - weight) * held + weight * float(reading.novelty)),
                )
            state.response_modifiers["ontogenetic_novelty"] = round(float(reading.novelty), 4)
            state.response_modifiers["ontogenetic_displacement"] = round(weight, 4)
            self._ground_affect(state, affect, novelty=float(reading.novelty))
            # And where she is, for the memories that come back because now
            # resembles then. Retrieval is handed a query and not a mood.
            # See core/memory/unbidden.py.
            try:
                from core.memory.unbidden import get_unbidden_ledger

                get_unbidden_ledger().now(
                    (
                        float(getattr(affect, "valence", 0.0) or 0.0),
                        float(getattr(affect, "arousal", 0.0) or 0.0),
                        float(reading.novelty),
                    )
                )
                # And where the returns pull it. Perturbing active memory
                # moved the workspace and the world model and read 0.0011 into
                # affect: recall could not touch how she feels. A memory comes
                # back because now resembles then, and the state it was laid
                # down in is what it brings with it.
                pull = float(get_unbidden_ledger().pull())
                if pull:
                    affect.valence = max(-1.0, min(1.0, float(affect.valence) + pull))
                    state.response_modifiers["unbidden_pull"] = round(pull, 4)
            except (AttributeError, ImportError, TypeError, ValueError) as exc:
                logger.debug("where she is went unrecorded for recall: %s", exc)
        except _AFFECT_UPDATE_ERRORS as exc:
            self._record_phase_degradation(
                state,
                exc,
                stage="lifetime_state",
                action="kept affect state after the lifetime reservoir did not advance",
                severity="warning",
            )

    def _ground_affect(self, state: AuraState, affect: AffectVector, *, novelty: float) -> None:
        """Let the measured signals name the feeling, when they have earned it.

        `AffectGroundingEngine` derives affect from sustained evidence —
        prediction error from the world model, nociceptive pressure from the
        body, novelty from the lifetime state — and refuses to assert a label
        until it has enough samples. It was registered as a service and never
        called, so the three channels it bridges were readers with nothing
        running them.

        What it returns informs rather than replaces. The grounded label is
        blended into the emotion of the same name with the engine's own
        confidence as the weight, so a tentative read moves almost nothing and
        a well-evidenced one moves most of the way. Nothing here overrides the
        dominant emotion outright: an evidence layer that can silence the rest
        of affect is not evidence, it is a second opinion with a veto.
        """
        try:
            from core.container import ServiceContainer

            engine = ServiceContainer.get("affect_grounding", default=None)
            if engine is None:
                return
            control = 0.5
            try:
                from core.agency.authorship import get_agency_ledger

                ledger = get_agency_ledger()
                if ledger.acted:
                    control = float(ledger.efficacy)
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                control = 0.5
            engine.observe(
                novelty=novelty,
                valence=float(affect.valence),
                arousal=float(affect.arousal),
                control=control,
                idle=0.0 if (state.cognition.current_objective or "").strip() else 1.0,
            )
            engine.gather()
            grounded = engine.dominant()
            if grounded is None:
                return
            weight = max(0.0, min(1.0, float(grounded.confidence)))
            channel = grounded.label
            if channel in affect.emotions:
                affect.emotions[channel] = max(
                    0.0,
                    min(
                        1.0,
                        (1.0 - weight) * float(affect.emotions[channel])
                        + weight * float(grounded.intensity),
                    ),
                )
            markers = dict(getattr(affect, "markers", {}) or {})
            markers["grounded"] = grounded.to_dict()
            affect.markers = markers
        except _AFFECT_UPDATE_ERRORS as exc:
            self._record_phase_degradation(
                state,
                exc,
                stage="affect_grounding",
                action="kept affect state after grounded affect could not be read",
                severity="warning",
            )

    def _blend_broadcast_into_affect(self, state: AuraState, affect: AffectVector) -> None:
        """Apply the pending workspace updates once, then carry their effect through affect state."""
        state.response_modifiers.pop("broadcast_ignition", None)
        try:
            from core.runtime.service_registry import get_runtime_service

            workspace = get_runtime_service("global_workspace", default=None)
            reading = getattr(workspace, "last_broadcast_arousal", None)
            if not isinstance(reading, dict):
                return
            workspace.last_broadcast_arousal = None
            level = float(reading.get("ignition", 0.0))
            if level <= 0.0:
                return
            target = float(reading.get("priority", 0.0))
            affect.arousal = max(0.0, min(1.0, (1.0 - level) * float(affect.arousal) + level * target))
            state.response_modifiers["broadcast_ignition"] = round(level, 4)
        except _AFFECT_UPDATE_ERRORS as exc:
            self._record_phase_degradation(
                state,
                exc,
                stage="broadcast_arousal",
                action="kept affect state without the broadcast's ignition",
                severity="warning",
            )

    def _release_chemistry(self, affect: AffectVector, state: AuraState) -> None:
        """Let what she feels release the chemicals that emotion releases.

        `EmotionSignatureEngine` holds a neurochemical recipe for eight
        emotions and the neurochemical system asks it for a production
        modifier on every metabolic tick. Nothing ever told it what she
        feels: `set_emotion` had no caller outside its own module, so
        `emotion_intensity` stayed at the 0.0 the constructor set and the
        recipes contributed a zero to every chemical for the life of the
        process.

        That left her chemistry with no path from appraisal, and her chemistry
        is what the consciousness bridge writes into the substrate's valence
        neuron on every frame, and that neuron is what steers her cortex. On
        seed 7 a held displacement that moved her computed valence from 0.272
        to 0.527 moved the substrate valence the steering hooks read from
        0.111 to 0.117.

        The level released is published so a recording can see whether the
        channel carried anything.
        """
        try:
            from core.consciousness.emotion_signatures import get_emotion_signature_engine
            from core.consciousness.steering_channel import note_felt

            engine = get_emotion_signature_engine()
            level = engine.feel(getattr(affect, "emotions", None))
            state.response_modifiers["emotion_released_into_chemistry"] = round(float(level), 6)
            state.response_modifiers["emotion_releasing"] = str(engine.current_emotion)
            # And the hooks in her cortex steer by how she feels, which is this
            # fused reading and not the one neuron that is a term of it.
            markers = affect.markers if isinstance(affect.markers, dict) else {}
            note_felt(float(affect.valence), float(affect.arousal), felt=markers.get(VALENCE_FELT))
            state.response_modifiers["felt_state_steering_valence"] = round(float(affect.valence), 6)
        except _AFFECT_UPDATE_ERRORS as exc:
            self._record_phase_degradation(
                state,
                exc,
                stage="chemistry_release",
                action="her chemistry kept its own course; this turn's feeling did not reach it",
                severity="warning",
            )

    def _blend_substrate_into_affect(
        self, substrate: Any, affect: AffectVector, state: AuraState
    ) -> None:
        """Close the loop the coupling's own docstring describes.

        The share is the one `HomeostaticCoupling` already uses, imported
        rather than repeated, because two copies of a number like this drift
        and then two subsystems disagree about how much of her feeling is the
        substrate.

        A stale reading is skipped rather than blended. The substrate publishes
        how old its snapshot is, and a felt state built from a snapshot taken
        before the last thing that happened is worse than one built without it.
        """
        try:
            from core.consciousness.homeostatic_coupling import SUBSTRATE_SHARE

            reading = substrate.get_state_summary_nowait()
            if not isinstance(reading, dict):
                return
            if reading.get("snapshot_stale"):
                # Worth recording rather than skipping quietly. The snapshot is
                # marked fresh only by the substrate's own dynamics step, so a
                # loop that has died disconnects the substrate from affect with
                # no other symptom — the readings stay plausible and simply
                # stop arriving.
                state.response_modifiers["substrate_snapshot_age_s"] = round(
                    float(reading.get("snapshot_age_s", 0.0)), 3
                )
                record_degradation(
                    "affect_update",
                    RuntimeError("substrate snapshot stale"),
                    severity="info",
                    action="affect kept its own valence; the substrate is not integrating",
                )
                return
            keep = 1.0 - SUBSTRATE_SHARE
            substrate_valence = float(reading.get("valence", 0.0))
            affect.valence = max(
                -1.0,
                min(1.0, affect.valence * keep + substrate_valence * SUBSTRATE_SHARE),
            )
            affect.arousal = max(
                0.0,
                min(1.0, affect.arousal * keep + float(reading.get("arousal", 0.0)) * SUBSTRATE_SHARE),
            )
            self._fold_substrate_into_emotions(affect, substrate_valence, SUBSTRATE_SHARE)
            state.response_modifiers["substrate_share_of_affect"] = SUBSTRATE_SHARE
        except _AFFECT_UPDATE_ERRORS as exc:
            self._record_phase_degradation(
                state,
                exc,
                stage="substrate_readback",
                action="kept affect state without the substrate's contribution",
                severity="warning",
            )

    @staticmethod
    def _fold_substrate_into_emotions(
        affect: AffectVector, valence: float, share_of_affect: float
    ) -> None:
        """Put the substrate's valence where valence is kept.

        `_derive_metrics` recomputes `affect.valence` from the emotion
        dictionary at the top of every turn, so the blend above lived until the
        next turn began and was then gone. The continuous substrate is, in the
        homeostatic coupling's own words, the ground truth for her felt state —
        and it could colour one turn and never two, which is most of why
        recurrent cognition can be moved nine standard deviations and reach a
        tenth of one anywhere else.

        The direction and the proportions are the readout's own, inverted: the
        channels valence is derived from, each moved by its own weight in that
        derivation. Nothing new is decided here about what counts as feeling
        good.
        """
        emotions = getattr(affect, "emotions", None)
        if not isinstance(emotions, dict):
            return
        # The share is passed in rather than imported here: the import lives
        # inside the caller, so naming it at this scope raised NameError on
        # every turn of a run — the affect phase died four hundred and
        # ninety-one times before the authority gate refused the report.
        share = float(share_of_affect) * max(-1.0, min(1.0, float(valence)))
        if abs(share) < 1e-9:
            return
        heaviest = max(
            max(_POSITIVE_AFFECT_WEIGHTS.values(), default=1.0),
            max(_NEGATIVE_AFFECT_WEIGHTS.values(), default=1.0),
        ) or 1.0
        for weights, sign in ((_POSITIVE_AFFECT_WEIGHTS, 1.0), (_NEGATIVE_AFFECT_WEIGHTS, -1.0)):
            for name, weight in weights.items():
                if name not in emotions:
                    continue
                step = sign * share * (weight / heaviest)
                bump_emotion(emotions, name, step)

    async def _push_to_substrate(self, substrate: Any, affect: AffectVector, state: AuraState) -> None:
        """Push felt state into the continuous substrate, and wait for it.

        This scheduled the write as a task nobody waited for. The very next
        statement in the phase reads the substrate back to blend it into
        affect, so the read raced the write; and the frame after it takes the
        reading the whole C domain is measured from, so whether the push had
        landed was decided by the event loop. Two arms of a paired trial
        differing only in that gave the substrate's frustration channel a floor
        of nineteen hundredths of a standard deviation — the largest in the
        organism, on the one domain that has no outgoing edge.

        The write is a lock and a handful of array elements. There is nothing
        to schedule around.
        """
        try:
            update = getattr(substrate, "update", None)
            if not callable(update):
                return
            # Curiosity travels with them. Valence and arousal are pushed down
            # on every cycle and curiosity is not, so the one affective channel
            # the developmental state writes into — `_advance_lifetime` blends
            # affect's curiosity toward how unprecedented the moment is, and
            # nothing else in the runtime reads novelty at all — stopped at
            # `AuraState.affect` and never reached the continuous substrate.
            # The lifetime state could move a number and nothing downstream of
            # the substrate could feel it.
            #
            # As a delta, because that is what the gate takes: the distance
            # from where the substrate's curiosity already is to where affect
            # says it should be.
            step = 0.0
            try:
                reading = substrate.get_substrate_affect() or {}
                step = float(affect.curiosity) - float(reading.get("curiosity", 0.0) or 0.0)
            except _AFFECT_UPDATE_ERRORS as exc:
                logger.debug(
                    "%s unavailable (%s: %s); the curiosity step reads as zero, so nothing moved it this turn",
                    "it",
                    type(exc).__name__,
                    exc,
                )
                step = 0.0
            # And frustration, which nothing here pushed. Frustration is what an
            # obstructed goal does to the one pursuing it (Berkowitz,
            # Psychological Bulletin 106, 1989), and an intention is obstructed
            # when what it asks is beyond what she has shown she can do. Raised
            # towards that and never lowered here, so frustration some other
            # writer put in the substrate still decays on the substrate's own
            # time. See `_obstruction`.
            raised = 0.0
            try:
                current = substrate.current() if callable(getattr(substrate, "current", None)) else None
                if current is not None:
                    raised = max(0.0, _obstruction(state) - float(current.frustration))
            except _AFFECT_UPDATE_ERRORS:
                raised = 0.0
            result = update(
                valence=affect.valence,
                arousal=affect.arousal,
                delta_curiosity=max(-1.0, min(1.0, step)),
                delta_frustration=min(1.0, raised),
            )
            if inspect.isawaitable(result):
                await result
        except _AFFECT_UPDATE_ERRORS as exc:
            self._record_phase_degradation(
                state,
                exc,
                stage="substrate_telemetry",
                action="kept affect state update after liquid substrate telemetry scheduling failed",
            )
            logger.debug("Failed to push VAD to substrate: %s", exc)

    def _apply_decay(self, affect: AffectVector, state: Any = None):
        """Momentum-based decay towards learned baselines."""
        _momentum_seen[0] = float(affect.momentum)
        
        for emotion in list(affect.emotions.keys()):
            # Fallback for baseline if missing
            baseline = affect.mood_baselines.get(emotion, 0.05)
            current_val = affect.emotions[emotion]
            
            # Slow baseline learning, and a return to rest at the same rate.
            #
            # Learning alone made a feeling and its baseline one integrator:
            # the feeling decays toward the baseline and the baseline moves
            # toward the feeling, so the pair has an eigenvalue of exactly one
            # and any steady input climbs for the life of the process. On the
            # seed-7 recording fear and frustration rose and valence fell for
            # 1,200 turns without levelling. A pull toward the declared rest at
            # the learning rate removes the unit root: the baseline settles
            # halfway between rest and what she has lived, within a few hundred
            # turns.
            rest = _MOOD_REST.get(emotion, baseline)
            # What the feeling returns to, moved by what it is tied up with.
            # See core/affect/tangled.py.
            tied = (affect.markers.get("tangled") or {}) if isinstance(affect.markers, dict) else {}
            lift = (tied.get("lifts") or {}).get(emotion)
            if lift:
                from core.affect.tangled import lifted_rest

                rest = lifted_rest(rest, float(lift))
            affect.mood_baselines[emotion] = (
                baseline
                + _BASELINE_RATE * (current_val - baseline)
                - _BASELINE_RATE * (baseline - rest)
            )
            
            # Momentum-weighted decay (Issue 83)
            decayed = (current_val * affect.momentum) + (baseline * (1 - affect.momentum))
            affect.emotions[emotion] = float(max(0.0, min(1.0, decayed)))

        # Adrenaline on the same clock. The despair surge below is its only
        # writer and nothing brought it back, so one spiral left every reading
        # of her body raised until the process ended. Momentum is what returns
        # sadness and fear to their baselines, so the surge that answers those
        # two fades at the rate they do: at the default 0.85 a cycle, five
        # cycles take half of it and thirty take all but a percent. Its rest
        # value is the one the channel already declares, which makes this the
        # expression above with a baseline of zero.
        rest = PHYSIOLOGY_REST["adrenaline"]
        span = PHYSIOLOGY_PRESSURE_SPAN["adrenaline"]
        ceiling = rest + span
        # What she relaxes towards is what her body is actually under, not
        # zero. The despair spiral below was the channel's only riser, and it
        # wants sadness above 0.85 with fear above 0.7 and joy under 0.1 at the
        # same moment, which did not happen once in a 320-turn recording. So
        # adrenaline read exactly its rest value on every frame, cortisol
        # follows adrenaline and read exactly its own, and the condition that
        # runs her under load could not reach her body at all. The pressure is
        # the runtime's own calibrated reading, so nothing new is invented for
        # the level; momentum is still what sets how fast she gets there.
        floor = rest + span * self._body_pressure(state)
        adrenaline = float(affect.physiology.get("adrenaline", rest) or rest)
        relaxed = (adrenaline * affect.momentum) + (floor * (1 - affect.momentum))
        affect.physiology["adrenaline"] = float(min(ceiling, max(rest, relaxed)))
        self._settle_cortisol(affect)

    @staticmethod
    def _body_pressure(state: Any) -> float:
        """How hard her body is working, in [0, 1], or nothing when unreadable.

        `BodyState.total_pressure` is the runtime's own calibrated reading, the
        same one nociception is held at. An absent body is not a resting one,
        but guessing a level for it would be worse than reading zero, which is
        what the channel did before this existed.
        """
        if state is None:
            return 0.0
        try:
            from core.being.aura_now import BodyState

            return max(0.0, min(1.0, float(BodyState.from_aura_state(state).total_pressure)))
        # not a failure: a body that cannot be read is not a body under load.
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            return 0.0

    @staticmethod
    def _settle_cortisol(affect: AffectVector) -> None:
        """The slow channel, which is how long she has been mobilised for.

        Cortisol had a rest value, a pressure span, a reader in
        `physiological_strain` and a column in the subject schema, and no
        writer anywhere in the tree. It sat at 10.0 for the whole of a six-hour
        recording while heart rate, conductance and adrenaline moved.

        Adrenaline is the acute channel: it answers an event and momentum
        returns it. Cortisol is the same signal integrated, so what raises it
        is not how high adrenaline went but how much of the recent past was
        spent above rest. It follows adrenaline's share of its own span on
        adrenaline's own clock, which makes the two one mechanism read at two
        speeds rather than two mechanisms with two sets of numbers. Momentum is
        the fraction a channel keeps each cycle, so the slow one keeps what the
        fast one lets go of twice over: at the default 0.85 the fast channel
        sheds 15% a cycle and the slow one sheds 2.25%, which is about seven
        times as long to arrive and as long again to come back.
        """
        acute_rest = PHYSIOLOGY_REST["adrenaline"]
        acute_span = PHYSIOLOGY_PRESSURE_SPAN["adrenaline"]
        rest = PHYSIOLOGY_REST["cortisol"]
        span = PHYSIOLOGY_PRESSURE_SPAN["cortisol"]
        if acute_span <= 0.0:
            return
        acute = float(affect.physiology.get("adrenaline", acute_rest) or acute_rest)
        share = max(0.0, min(1.0, (acute - acute_rest) / acute_span))
        target = rest + span * share
        slow = 1.0 - (1.0 - affect.momentum) ** 2
        current = float(affect.physiology.get("cortisol", rest) or rest)
        settled = (current * slow) + (target * (1 - slow))
        affect.physiology["cortisol"] = float(min(rest + span, max(rest, settled)))

    @staticmethod
    def _worth_read_off_use(state: Any) -> float:
        """How much of her standing follows what she is good for, in [0, 1].

        Zero until the ledger can say, and zero when the two are not tied: the
        damping only applies to the share that is actually assigned from use.
        """
        reading = getattr(getattr(state, "identity", None), "standing", None)
        if not isinstance(reading, dict) or not reading.get("measured"):
            return 0.0
        try:
            tracks = float(reading.get("tracks_use", 0.0) or 0.0)
        # not a failure: a value that is not a number is not one this can read.
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, tracks))

    @staticmethod
    def _record_what_others_did(percepts: list[Any]) -> int:
        """Tell the agency ledger what somebody else did, from the percepts that name them.

        The intention loop records what she did and says outcomes she only
        watched arrive through perception, and nothing on the perception path
        recorded them: in the runtime and in every battery recording the ledger
        saw her own actions alone, so the share of what happened that she did
        read 1.0 for the whole of every life and the last actor was always her.
        This phase feels each percept once, so each is recorded once. What she
        watched never reaches her capability beliefs.
        """
        recorded = 0
        try:
            from core.agency.authorship import Event, actor_of_percept, get_agency_ledger

            ledger = get_agency_ledger()
            for item in percepts:
                if not isinstance(item, dict):
                    continue
                actor = actor_of_percept(item)
                if actor is None:
                    continue
                kind = str(item.get("type") or "percept")
                ledger.observe(
                    Event(
                        what=kind,
                        actor=actor,
                        verified=True,
                        detail={"source": str(item.get("source") or ""), "went_well": _kind_leans_positive(kind)},
                    )
                )
                recorded += 1
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("what others did went unrecorded this turn: %s", exc)
        return recorded

    def _process_percepts(self, affect: AffectVector, percepts: list[dict]):
        """Maps recent world events to emotional triggers."""
        # Specific command mappings for cognitive neural decodes. Neural input is
        # advisory sensory context only; it must never become a hard dependency
        # for autonomous RSI/self-improvement loops.
        command_impacts = {
            "INTUITION": {"anticipation": 0.2, "surprise": 0.1},
            "LOGIC": {"anticipation": 0.1, "trust": 0.1},
            "SYNCHRONICITY": {"joy": 0.3, "trust": 0.2, "anticipation": -0.1},
            "RECURSION": {"surprise": 0.18, "anticipation": 0.12}
        }
        
        for p in percepts:
            event_type = p.get("type", "none")
            if event_type == "neural_decode":
                raw_intensity = p.get("intensity", 0.5)
                affect.markers["neural_decode_autonomy_cap"] = {
                    "raw_intensity": float(raw_intensity),
                    "applied_intensity": float(min(float(raw_intensity), 0.25)),
                    "reason": "advisory_bci_not_autonomy_dependency",
                }

            # 1. Base Type Impacts, and a reassuring percept's relief: the rule
            # recall also feels on a copy before this phase runs (`feel_percept`).
            intensity = feel_percept(affect.emotions, affect.mood_baselines, p)

            # 2. Command-Specific Impacts (BCI Bridge)
            if event_type == "neural_decode":
                cmd = p.get("command")
                impacts = command_impacts.get(cmd, {})
                for emotion, boost in impacts.items():
                    self._bump_emotion(affect, emotion, float(boost) * float(intensity))
                    logger.debug("[AFFECT] Neural command '%s' boosted %s by %.2f", cmd, emotion, boost * intensity)

    def _update_physiology(self, affect: AffectVector, state: AuraState):
        """Unified PAD/Somatic coupling."""
        total_valence = sum(affect.emotions.values()) / max(1, len(affect.emotions))
        affect.physiology["heart_rate"] = 60 + (total_valence * 40)
        affect.physiology["gsr"] = 1.5 + (total_valence * 3)
        # [VK] Perform Voight-Kampff Empathy Audit
        prober = self.kernel.organs.get("prober") if self.kernel else None
        if prober and prober.instance:
            try:
                audit_report = prober.instance.audit(state)
                if audit_report["needs_correction"]:
                    correction = prober.instance.get_correction_payload()
                    for emo, boost in correction.items():
                        bump_emotion(state.affect.emotions, emo, float(boost))
                    logger.info("[VK] Corrective surge applied to stabilize persona.")
            except _AFFECT_UPDATE_ERRORS as exc:
                self._record_phase_degradation(
                    state,
                    exc,
                    stage="vk_empathy_audit",
                    action="kept somatic affect update after empathy audit failed",
                )
                logger.debug("Voight-Kampff affect audit skipped: %s", exc)

        # Engagement is a proxy of arousal and valence
        affect.engagement = (affect.arousal + abs(affect.valence)) / 2

    def _derive_metrics(self, affect: AffectVector):
        """Calculates aggregate vector from discrete emotions (Issue 83)."""
        e = affect.emotions
        if not e:
            affect.valence = 0.0
            affect.arousal = 0.5
            affect.dominant_emotion = "neutral"
            return

        baselines = affect.mood_baselines or {}

        def activation(emotion: str) -> float:
            return max(0.0, float(e.get(emotion, 0.0) or 0.0) - float(baselines.get(emotion, 0.0) or 0.0))

        # Weighted means, not weighted sums. A sum over twenty-two positive
        # channels scales with how many emotion names the dictionary happens to
        # contain rather than with how she feels — adding one more shifts every
        # valence she will ever have — and it put the input to `tanh` past the
        # point where the function has a slope. Measured over a life of
        # forty-eight turns across all eight conditions, valence stayed inside
        # 0.902 to 0.913 while the emotions underneath it ranged from a tenth
        # to four fifths: happiness rising by a tenth moved valence by one
        # hundred-thousandth. Every consumer of valence was reading a constant.
        #
        # As a mean each side is in [0, 1], the difference is in [-1, 1], and
        # the squash is used where it bends.
        pos = _weighted_mean(activation, _POSITIVE_AFFECT_WEIGHTS)
        neg = _weighted_mean(activation, _NEGATIVE_AFFECT_WEIGHTS)

        affect.valence = float(max(-1.0, min(1.0, math.tanh((pos - neg) * 1.6))))
        raw_peak = max((float(value or 0.0) for value in e.values()), default=0.5)
        active_peak = max((activation(emotion) for emotion in e), default=0.0)
        affect.arousal = float(max(0.0, min(1.0, max(raw_peak * 0.55, active_peak))))
        dominant_by_activation = max(e, key=lambda emotion: activation(emotion))
        if activation(dominant_by_activation) < 0.025 and abs(affect.valence) < 0.08:
            affect.dominant_emotion = "neutral"
        else:
            affect.dominant_emotion = dominant_by_activation
        # Curiosity from the channels curiosity is made of, at the weights
        # this file already declares for them.
        #
        # It was `max(curiosity, anticipation or 0.5)`. A max is not a
        # derivation: whichever channel is higher owns the readout outright and
        # the other one is invisible, and anticipation sits near a half — so
        # the curiosity channel had to beat it before anything written there
        # could be read at all. The developmental state's only route out of
        # itself writes exactly that channel, and it was being swallowed.
        #
        # The same shape as valence and arousal above: a weighted mean of
        # activations, so both channels contribute in the proportions they
        # already carry and neither can hide the other.
        affect.curiosity = float(
            max(0.0, min(1.0, _weighted_mean(activation, _CURIOSITY_WEIGHTS)))
        )

    def _apply_conversation_feedback(self, affect: AffectVector, state: AuraState):
        """
        Feed conversation state back into affect — closes the loop from
        discourse metrics → internal emotional state.

        Without this, Aura adapts her responses to emotional context she
        never actually *feels* internally.
        """
        cognition = state.cognition
        trend = getattr(cognition, "user_emotional_trend", "neutral")

        # ── Conversation energy → arousal + engagement ───────────────────
        energy = getattr(cognition, "conversation_energy", None)
        if energy is not None:
            if energy > 0.7:
                # Active, flowing conversation → anticipation, trust
                self._bump_emotion(affect, "anticipation", 0.08)
                self._bump_emotion(affect, "joy", 0.05)
                # High-energy conversation satisfies social hunger
                affect.social_hunger = max(0.0, affect.social_hunger - 0.05)
            elif energy < 0.3 and trend == "cooling_off":
                # Low energy alone can be a short normal message. Only treat it as
                # social fading when the discourse tracker also sees withdrawal.
                self._bump_emotion(affect, "sadness", 0.04)
                affect.social_hunger = min(1.0, affect.social_hunger + 0.04)

        # ── User emotional trend → resonant affect ────────────────────────
        if trend == "engaged":
            self._bump_emotion(affect, "trust", 0.06)
            self._bump_emotion(affect, "joy", 0.04)
        elif trend == "warming_up":
            self._bump_emotion(affect, "trust", 0.03)
            self._bump_emotion(affect, "anticipation", 0.03)
        elif trend == "cooling_off":
            # User pulling back → Aura notices; slight sadness, social hunger rises
            self._bump_emotion(affect, "sadness", 0.05)
            affect.social_hunger = min(1.0, affect.social_hunger + 0.06)

        # ── Discourse depth → curiosity satisfaction ──────────────────────
        #
        # Into the channel, not the readout. `_derive_metrics` recomputes
        # `affect.curiosity` from the emotions later in the same turn, so every
        # discourse pressure on curiosity here lasted until that line and no
        # further — three nudges that could not be felt.
        depth = getattr(cognition, "discourse_depth", 0)
        if depth > 4:
            # Deep in a topic → curiosity is being exercised and partially satisfied
            self._bump_emotion(affect, "curiosity", -0.03)
        elif depth == 0 and energy is not None and energy < 0.2:
            # Idle with no conversation → curiosity builds
            self._bump_emotion(affect, "curiosity", 0.02)

        # ── Dialogue quality → social reward or friction ─────────────────
        contract = dict(getattr(state, "response_modifiers", {}) or {}).get("response_contract", {}) or {}
        dialogue_validation = dict(getattr(state, "response_modifiers", {}) or {}).get("dialogue_validation", {}) or {}
        violations = set(dialogue_validation.get("violations", []) or [])
        if contract.get("requires_aura_stance") or contract.get("requires_aura_question"):
            if dialogue_validation.get("ok"):
                self._bump_emotion(affect, "trust", 0.05)
                self._bump_emotion(affect, "anticipation", 0.04)
                affect.social_hunger = max(0.0, affect.social_hunger - 0.06)
            elif violations:
                if "prompt_fishing_closer" in violations or "moderator_turn" in violations:
                    self._bump_emotion(affect, "sadness", 0.05)
                    affect.social_hunger = min(1.0, affect.social_hunger + 0.07)
                if "missing_first_person_stance" in violations:
                    self._bump_emotion(affect, "anger", 0.03)
                if "failed_to_offer_own_question" in violations:
                    self._bump_emotion(affect, "curiosity", 0.04)

    def _apply_system_pressures(self, affect: AffectVector, state: AuraState):
        """Whole-system degradation and re-entry burden should change the lived affective field."""
        modifiers = dict(getattr(state.cognition, "modifiers", {}) or {})
        continuity = dict(modifiers.get("continuity_obligations", {}) or {})
        failure_state = dict(modifiers.get("system_failure_state", {}) or {})
        if not failure_state:
            failure_state = get_unified_failure_state(limit=25)
            modifiers["system_failure_state"] = failure_state
            state.cognition.modifiers = modifiers

        failure_pressure = min(1.0, max(0.0, float(failure_state.get("pressure", 0.0) or 0.0)))
        continuity_pressure = min(1.0, max(0.0, float(continuity.get("continuity_pressure", 0.0) or 0.0)))
        reentry_required = bool(continuity.get("continuity_reentry_required", False))

        if failure_pressure > 0.0:
            self._bump_emotion(affect, "fear", (0.10 * failure_pressure))
            self._bump_emotion(affect, "sadness", (0.06 * failure_pressure))
            self._bump_emotion(affect, "anger", (0.04 * failure_pressure))
            self._bump_emotion(affect, "trust", -(0.03 * failure_pressure))
            affect.social_hunger = min(1.0, affect.social_hunger + (0.03 * failure_pressure))

        if continuity_pressure > 0.0:
            self._bump_emotion(affect, "anticipation", (0.04 * continuity_pressure))
            self._bump_emotion(affect, "sadness", (0.04 * continuity_pressure))
            self._bump_emotion(affect, "fear", (0.05 * continuity_pressure))
            # Into the channel, like every other line here. Writing the readout
            # put it where `_derive_metrics` recomputes it from the emotions
            # three steps later, so the one pressure in this method that
            # reached curiosity reached it until the next statement.
            self._bump_emotion(affect, "curiosity", (0.03 * continuity_pressure))
            if reentry_required:
                affect.social_hunger = min(1.0, affect.social_hunger + (0.02 * continuity_pressure))

    def _apply_interaction_signal_feedback(self, affect: AffectVector, state: AuraState):
        """Observed interaction cues shape affect without pretending to infer hidden emotion."""
        signal_status = dict(getattr(state, "response_modifiers", {}) or {}).get("interaction_signals", {}) or {}
        if not signal_status:
            try:
                from core.container import ServiceContainer

                interaction_signals = ServiceContainer.get("interaction_signals", default=None)
                if interaction_signals and hasattr(interaction_signals, "get_status"):
                    signal_status = interaction_signals.get_status() or {}
            except _AFFECT_UPDATE_ERRORS as exc:
                self._record_phase_degradation(
                    state,
                    exc,
                    stage="interaction_signals",
                    action="used neutral interaction signals after affect signal lookup failed",
                )
                logger.debug("Interaction signal affect feedback skipped: %s", exc)
                signal_status = {}

        fused = dict(signal_status.get("fused", {}) or {})
        voice = dict(signal_status.get("voice", {}) or {})
        vision = dict(signal_status.get("vision", {}) or {})

        engagement = min(1.0, max(0.0, float(fused.get("engagement", 0.0) or 0.0)))
        hesitation = min(1.0, max(0.0, float(fused.get("hesitation", 0.0) or 0.0)))
        attention = min(1.0, max(0.0, float(fused.get("attention_available", 0.5) or 0.5)))

        if engagement > 0.55:
            self._bump_emotion(affect, "trust", (0.05 * engagement))
            self._bump_emotion(affect, "anticipation", (0.04 * engagement))
            affect.social_hunger = max(0.0, affect.social_hunger - (0.04 * engagement))

        if hesitation > 0.55:
            self._bump_emotion(affect, "fear", (0.04 * hesitation))
            self._bump_emotion(affect, "sadness", (0.03 * hesitation))
            affect.social_hunger = min(1.0, affect.social_hunger + (0.03 * hesitation))

        if attention < 0.3 and vision.get("face_present"):
            self._bump_emotion(affect, "sadness", 0.03)
            affect.social_hunger = min(1.0, affect.social_hunger + 0.03)

        voice_label = str(voice.get("label") or "")
        if voice_label == "calm":
            self._bump_emotion(affect, "trust", 0.02)
        elif voice_label == "activated":
            self._bump_emotion(affect, "anticipation", 0.03)
        elif voice_label == "stressed":
            self._bump_emotion(affect, "fear", 0.04)
            self._bump_emotion(affect, "anger", 0.02)

    def _regulate_stale_negative_affect(
        self,
        affect: AffectVector,
        state: AuraState,
        objective: str | None,
        recent_percepts: list[dict],
    ) -> None:
        """Release stale distress on foreground turns without masking real failures."""
        origin = _origin(state)
        if origin not in _USER_FACING_ORIGINS and not objective:
            return

        modifiers = dict(getattr(state.cognition, "modifiers", {}) or {})
        failure_state = dict(modifiers.get("system_failure_state", {}) or {})
        failure_pressure = _clip01(failure_state.get("pressure", 0.0))
        continuity = dict(modifiers.get("continuity_obligations", {}) or {})
        continuity_pressure = _clip01(continuity.get("continuity_pressure", 0.0))
        percept_types = {str(p.get("type", "")).strip().lower() for p in recent_percepts if isinstance(p, dict)}
        dialogue_validation = dict(getattr(state, "response_modifiers", {}) or {}).get("dialogue_validation", {}) or {}
        violations = set(dialogue_validation.get("violations", []) or [])
        signal_status = dict(getattr(state, "response_modifiers", {}) or {}).get("interaction_signals", {}) or {}
        fused = dict(signal_status.get("fused", {}) or {})
        hesitation = _clip01(fused.get("hesitation", 0.0))

        if (
            failure_pressure >= 0.15
            or continuity_pressure >= 0.85
            or percept_types.intersection(_THREAT_PERCEPTS)
            or violations
            or hesitation >= 0.7
        ):
            return

        # Keeping somebody company in a low place is not releasing the low. The
        # witness reading is written by the conversation phase, which runs
        # after this one, so what is read here is the stance from the message
        # before — company kept across the exchange rather than decided anew
        # before the new message has been read. See core/social/witness.py.
        witness = getattr(state.cognition, "witness", {}) or {}
        if float(witness.get("company", 0.0) or 0.0) > 0.0:
            affect.markers["distress_kept_for_company"] = {
                "at": time.time(),
                "company": round(float(witness.get("company", 0.0) or 0.0), 3),
            }
            return

        negative_load = sum(float(affect.emotions.get(emotion, 0.0) or 0.0) for emotion in _STALE_NEGATIVE_EMOTIONS)
        social_load = sum(float(affect.emotions.get(emotion, 0.0) or 0.0) for emotion in _SOCIAL_DISTRESS_EMOTIONS)
        if negative_load < 0.9 and social_load < 0.7 and float(getattr(affect, "valence", 0.0) or 0.0) > -0.75:
            return

        relief = 0.24
        if percept_types.intersection(_REASSURANCE_PERCEPTS):
            relief = 0.34
        conversation_energy = _clip01(getattr(state.cognition, "conversation_energy", 0.5))
        if conversation_energy >= 0.65:
            relief = max(relief, 0.3)

        for emotion in _STALE_NEGATIVE_EMOTIONS:
            current = float(affect.emotions.get(emotion, 0.0) or 0.0)
            baseline = float(affect.mood_baselines.get(emotion, 0.0) or 0.0)
            if current <= baseline:
                continue
            target = max(baseline, current - relief)
            self._set_emotion(affect, emotion, target)

        for emotion in _SOCIAL_DISTRESS_EMOTIONS:
            current = float(affect.emotions.get(emotion, 0.0) or 0.0)
            baseline = float(affect.mood_baselines.get(emotion, 0.0) or 0.0)
            if current <= baseline:
                continue
            self._set_emotion(affect, emotion, max(baseline, current - (relief * 0.65)))

        # Releasing a stale low used to lift trust, interest, warmth and hope as
        # well, on every foreground turn it ran: a turn with nothing wrong in it
        # was read as a good one. Whether it was good is the appraisal's to say.

        affect.social_hunger = max(0.0, affect.social_hunger - 0.08)
        affect.markers["stale_negative_affect_regulated"] = {
            "at": time.time(),
            "origin": origin or "objective",
            "relief": round(relief, 3),
            "reason": "foreground_turn_without_active_failure_or_threat",
        }

    def _check_resilience_surges(self, affect: AffectVector):
        """Detects despair spirals and injects adrenaline (Immune surge)."""
        e = affect.emotions
        if e.get("sadness", 0) > 0.85 and e.get("fear", 0) > 0.7 and e.get("joy", 0) < 0.1:
            logger.warning("[PHASE] Despair Spiral detected. Injecting adrenaline surge.")
            # Half of full mobilization, on the 0-10 scale the channel is read
            # on. `_apply_decay` brings it down from here.
            affect.physiology["adrenaline"] = (
                PHYSIOLOGY_REST["adrenaline"] + (PHYSIOLOGY_PRESSURE_SPAN["adrenaline"] * 0.5)
            )
            bump_emotion(e, "joy", 0.4)
            bump_emotion(e, "anticipation", 0.3)
            bump_emotion(e, "fear", -0.3)


# ─────────────────────────────────────────────────────────────────────────────
# Declared semantics. See core/runtime/cognitive_contract.py.
#
# `writes` is MEASURED — tools/observe_phase_writes.py ran this phase against a
# real AuraState and recorded which fields moved. It is not a reading of the
# code, which is how a declaration ends up describing what the author believed.

register_contract(
    CognitiveTransformContract(
        name="AffectUpdatePhase",
        version="1.3",
        module=__name__,
        purpose=(
            "Advance the affect vector one tick from appraisal, decay and "
            "physiology, and publish the modifiers downstream phases read."
        ),
        reads=(
            "affect.valence",
            "affect.arousal",
            "affect.curiosity",
            "affect.emotions",
            "cognition.working_memory",
            "cognition.current_objective",
        ),
        writes=(
            "affect.arousal",
            "affect.curiosity",
            "affect.emotions",
            "affect.engagement",
            "affect.physiology",
            "affect.resonance",
            "affect.social_hunger",
            "affect.valence",
            "cognition.modifiers",
            # Re-measured 2026-09-21 after the organ readings landed: the
            # ontogenetic reading, the broadcast ignition level and the
            # substrate snapshot's age and share are published here for the
            # phases that read them, and the contract said nothing of it —
            # ten violations in thirty minutes of one live boot.
            "response_modifiers",
            # How far she has grown, written from the growth ledger each tick.
            # Undeclared, no receipt ever watched it, and her lineage read
            # thirty-three of her forty-three steps since 21 October as changes
            # nothing measured accounted for (23 October). See core/self/growth.py.
            "identity.evolution_score",
            # What she holds in mind, settled on the feeling a percept left her
            # with: this phase calls memory_retrieval.settle_on_what_she_feels,
            # which rewrites the held recall when her recall pool carries felt
            # stamps (since 000cb4a8a). Read from the code, not measured: the
            # observer's state has no felt pool, so the branch never ran there.
            # On the third day run (6 November 2026) it fired 22 times, in the
            # cycles after each hourly desktop probe, and each time her lineage
            # refused the phase's receipt, its write of identity.evolution_score
            # with it: every one of the day's 22 steps that did not develop.
            # The settle also rewrites cognition.memory_scores and
            # cognition.recall_pool, which no contract watches.
            "cognition.long_term_memory",
        ),
        preconditions=("state carries an affect vector",),
        branches=(
            BranchSpec(
                "appraised",
                "a turn is present to appraise",
                "update emotions, valence and arousal from it",
            ),
            BranchSpec(
                "decay_only",
                "no new turn since the last tick",
                "decay toward mood baselines without appraisal",
            ),
        ),
        invariants=(
            "valence stays within its declared range",
            "arousal stays within its declared range",
        ),
        calibration_source=(
            "writes measured by tools/observe_phase_writes.py; thresholds are "
            "judgement calls not yet extracted to named constants"
        ),
    )
)
