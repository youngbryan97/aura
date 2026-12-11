"""Presenting percepts to the organism, and reading the two geometries out.

The percept classes are not invented here. The affect phase carries the table
that says which emotions each kind of percept may move, and that table is the
vocabulary percepts actually arrive in. One class per kind, at the intensity a
producer with no opinion writes. The design coordinate of a class is the set of
emotions its kind names, as a multi-hot vector over every emotion in the table,
so the designed distance between two classes is how differently the mechanism
is built to treat them. No number in the grid was chosen by whoever wrote the
experiment.

Each class is presented the way the world ordinarily arrives: through
`Condition.prepare`, on a common calm host reading, from a common fork. So two
classes differ in the percept and in nothing else.

Two readings come back from the same turns.

The state vector at the lag is the internal reading, and the Fisher-Rao
distance between two classes' state-vector samples is the internal geometry.

Which memories came back is the behavioural reading. It is a set of items
rather than a number, it is produced by retrieval rather than by the recorder,
and no column of the state vector carries it: the vector keeps how many came
back and how well the best one matched, never which ones. So the two geometries
share the percepts and share nothing else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.state.percepts import PERCEPT_EMOTIONS, emit_percept
from core.subject.content import PerceptClass
from core.subject.intrinsic_v25 import crossfit_fisher_rao
from core.subject.perturbation import shift_reference
from core.subject.read_plan import reading_only
from core.subject.perturbation import perturb, perturb_organs

__all__ = [
    "EMOTIONS",
    "KINDS",
    "ClassSamples",
    "behavioural_floor",
    "behavioural_geometry",
    "internal_geometry",
    "grid",
    "present",
    "sample_classes",
]

#: How strongly every class is presented: the top of the scale. At the default
#: half, no class was ever the most salient thing in front of her. The fork
#: still held her own percepts from the turn before, the turn at 0.83 and the
#: host's pressure near 0.78, and the most salient percept is the one recall is
#: cued by, so every class recalled what the turn cued and the behavioural
#: geometry was flat in every run. A stimulus the stream outranks has not been
#: presented. See tests/test_a_percept_class_is_presented_not_merely_emitted.py.
PRESENTED_INTENSITY: float = 1.0

#: The kind that is capped and rewritten before it reaches the table, so it is
#: not one percept class among others and is left out of the grid.
_SPECIAL: frozenset[str] = frozenset({"neural_decode"})

#: Every emotion any percept kind can move, in a fixed order. The coordinate
#: space of the design.
EMOTIONS: tuple[str, ...] = tuple(
    sorted({emotion for names in PERCEPT_EMOTIONS.values() for emotion in names})
)

#: The percept kinds the grid is built from: every kind the mechanism names,
#: less the one it special-cases.
KINDS: tuple[str, ...] = tuple(
    sorted(k for k, v in PERCEPT_EMOTIONS.items() if v and k not in _SPECIAL)
)


def grid() -> tuple[PerceptClass, ...]:
    """One class per percept kind, with the design read off the affect table."""
    out: list[PerceptClass] = []
    for kind in KINDS:
        named = set(PERCEPT_EMOTIONS[kind])
        coordinates = tuple(1.0 if emotion in named else 0.0 for emotion in EMOTIONS)
        out.append(
            PerceptClass(
                name=kind,
                kind=kind,
                source="world",
                intensity=PRESENTED_INTENSITY,
                # The content is the kind's own name. A percept carries text and
                # the text has to be something; making it the kind keeps the two
                # from varying independently and keeps the class one thing.
                content=kind.replace("_", " "),
                coordinates=coordinates,
            )
        )
    return tuple(out)


def present(cls: PerceptClass) -> Any:
    """A `prepare` that puts exactly this class in front of her.

    The host reading is the calm one every ordinary condition uses, so the body
    is in the same place for every class and the only difference is the percept.
    """
    from core.subject.driver import _calm

    def prepare(state: Any, rng: Any) -> dict[str, float]:
        reading = _calm(state, rng)
        emit_percept(
            state.world,
            cls.kind,
            content=cls.content,
            intensity=float(cls.intensity),
            source=cls.source,
        )
        reading["percept_arrived"] = 1.0
        return reading

    return prepare


@dataclass
class ClassSamples:
    """What one percept class produced, per anchor.

    Two arms, because the floor a distance is read against has to be the same
    comparison. Splitting one class's samples by anchor gave an unpaired
    distance — every anchor differs from every other far more than two percepts
    do — and the first run of this measured a same-class floor of 3.91 against
    between-class distances of 0.16. The second arm presents the same class from
    the same anchor again, so the floor is paired exactly as the comparison is.
    """

    name: str
    futures: list[np.ndarray]
    retrieved: list[frozenset[str]]
    context: list[np.ndarray]
    futures_b: list[np.ndarray] = field(default_factory=list)
    retrieved_b: list[frozenset[str]] = field(default_factory=list)
    #: What recall weighed in the measured turn of each first-arm row, as JSON
    #: (`_watch_the_settles`): the pool, its stamps, and what she felt and what
    #: the turn was worth at each settle, so a recall rule can be replayed on
    #: the same states offline.
    pools: list[str] = field(default_factory=list)
    #: (anchor, condition) of each row, so two classes are compared on the
    #: presentations both of them have and cross-fitted by anchor.
    keys: list[tuple[int, int]] = field(default_factory=list)


#: Recall writes each recollection with the score it was kept at, and that
#: score moves with her mood while the memory stays the same one. The
#: behavioural geometry is about which memories came back, so the score is taken
#: off before two recalls are compared; the store's own label stays.
_SCORE_MARK = re.compile(r"^\[memory score=[-0-9.]+\]\s*")


#: Each settle step's reading in the turn being watched (`_watch_the_settles`).
_SETTLES: list[dict[str, Any]] = []


def memory_id(text: Any) -> str:
    """A short id for a recollection, the same for its pool entry and its recalled form."""
    import hashlib

    return hashlib.sha1(_SCORE_MARK.sub("[memory] ", str(text)).encode("utf-8")).hexdigest()[:12]


def _settle_reading(kind: str, state: Any, *, worth_reading: Any = None) -> dict[str, Any]:
    cognition = getattr(state, "cognition", None)
    pool = dict(getattr(cognition, "recall_pool", {}) or {})
    reading: dict[str, Any] = {
        "kind": kind,
        "salience": pool.get("salience"),
        "candidates": [
            {"id": memory_id(entry.get("text")), "score": entry.get("score"), "felt": entry.get("felt"),
             "worth": entry.get("worth")}
            for entry in pool.get("candidates") or ()
        ],
        "held": [memory_id(text) for text in getattr(cognition, "long_term_memory", []) or []],
    }
    if kind == "felt":
        affect = getattr(state, "affect", None)
        reading["emotions"] = {k: float(v) for k, v in (getattr(affect, "emotions", {}) or {}).items()}
        reading["baselines"] = {k: float(v) for k, v in (getattr(affect, "mood_baselines", {}) or {}).items()}
    else:
        from core.memory.worth_at_encoding import worth_now, worth_of

        now = worth_now() if worth_reading is None else worth_of(worth_reading)
        reading["worth_now"] = None if now is None else [float(v) for v in now]
    from core.consciousness.substrate_gates import get_substrate_gates

    reading["recall_multiplier"] = float(get_substrate_gates().multiplier("recall"))
    return reading


def _watch_the_settles() -> None:
    """Record each settle step's inputs as it is called, and pass every call through unchanged. Harness only."""
    import core.phases.memory_retrieval as recall

    if getattr(recall.settle_on_what_she_feels, "_watched", False):
        return
    felt, worth = recall.settle_on_what_she_feels, recall.settle_on_what_it_was_worth

    def watched_felt(state: Any) -> bool:
        _SETTLES.append(_settle_reading("felt", state))
        return felt(state)

    def watched_worth(state: Any, *, reading: Any = None) -> bool:
        _SETTLES.append(_settle_reading("worth", state, worth_reading=reading))
        return worth(state, reading=reading)

    watched_felt._watched = watched_worth._watched = True  # type: ignore[attr-defined]
    recall.settle_on_what_she_feels = watched_felt
    recall.settle_on_what_it_was_worth = watched_worth


def _retrieved(runtime: Any) -> frozenset[str]:
    cognition = getattr(getattr(runtime, "state", None), "cognition", None)
    items = list(getattr(cognition, "long_term_memory", []) or [])
    return frozenset(_SCORE_MARK.sub("[memory] ", str(item)) for item in items)


async def sample_classes(
    runtime: Any,
    anchors: Sequence[Any],
    conditions: Sequence[Any],
    classes: Sequence[PerceptClass],
    *,
    turns: int = 1,
    lag: int = 1,
    displace: tuple[str, float] | None = None,
    reference: float | None = None,
    valence: float | None = None,
) -> dict[str, ClassSamples]:
    """Present every class from every anchor, and read both geometries' inputs.

    `displace` moves one domain before the percept arrives. That is how the
    manifold is perturbed: the same classes are presented into a state that has
    been pushed, and both geometries are recomputed on what comes back.

    `reference` moves the point her feelings are measured from, towards feeling
    good by that much (`perturbation.shift_reference`). Unlike a push of the
    feelings it lasts the turn and leaves them free to answer the percept.

    `valence` moves how good she feels now by that much, before the turn. Recall
    runs before the affect phase in a turn and reads the valence she arrived
    with, so a reference shift alone never reaches this turn's recall: on seed
    7 it changed none of 72 recalled sets at twice her span, where valence moved
    by twice its span changed 69 and 66 of 72 (22 September).
    """
    from dataclasses import replace

    if not 1 <= lag <= turns:
        raise ValueError("the content lag must name a turn within the arm")

    _watch_the_settles()
    out: dict[str, ClassSamples] = {
        cls.name: ClassSamples(cls.name, [], [], []) for cls in classes
    }

    async def one_arm(anchor: Any, condition: Any, cls: PerceptClass) -> tuple[Any, frozenset[str]] | None:
        runtime.restore(anchor.snapshot)
        if displace is not None:
            domain, delta = displace
            perturb(runtime.state, domain, delta, ontogeny=runtime.ontogeny)
            await perturb_organs(runtime.organs, domain, delta, state=runtime.state)
        if reference is not None:
            shift_reference(runtime.state, reference)
        if valence is not None:
            affect = runtime.state.affect
            affect.valence = float(min(1.0, max(-1.0, float(affect.valence or 0.0) + valence)))
        shown = replace(condition, prepare=present(cls))
        measured = None
        # Only the frame the future is read at, and the roll's last
        # (core/subject/read_plan.py). Recall is read off her state below,
        # not off a frame.
        per_turn = int(getattr(runtime, "frames_per_turn", 0) or 0)
        plan = (
            frozenset({max(1, lag) * per_turn - 1, turns * per_turn - 1}) if per_turn > 0 else None
        )
        with reading_only(runtime, plan):
            for turn in range(1, turns + 1):
                if turn == lag:
                    _SETTLES.clear()
                rows = await runtime.turn_once(shown)
                if turn == lag and rows:
                    # Both channels describe this turn. Reading recall after
                    # the remaining turns paired an earlier state with later
                    # behaviour whenever lag was smaller than turns.
                    measured = (
                        np.asarray(rows[-1].vector(), dtype=np.float64).copy(),
                        _retrieved(runtime),
                        json.dumps(list(_SETTLES), default=str),
                    )
        return measured

    for anchor_index, anchor in enumerate(anchors):
        for condition_index, condition in enumerate(conditions):
            for cls in classes:
                first = await one_arm(anchor, condition, cls)
                second = await one_arm(anchor, condition, cls)
                if first is None or second is None:
                    continue
                slot = out[cls.name]
                slot.futures.append(first[0])
                slot.retrieved.append(first[1])
                slot.pools.append(first[2])
                slot.futures_b.append(second[0])
                slot.retrieved_b.append(second[1])
                slot.context.append(np.asarray(anchor.current, dtype=np.float64))
                slot.keys.append((anchor_index, condition_index))
    return out


def internal_geometry(
    samples: dict[str, ClassSamples],
    classes: Sequence[PerceptClass],
    *,
    folds: int = 5,
    seed: int = 2604,
    with_context: bool = True,
    paired: bool = False,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Fisher-Rao distance between every pair of classes, and the same-class floor.

    The context is the anchor each sample forked from, appended to both arms.
    Its marginal is identical on both sides, so discrimination can only come
    from the conditional future, which is the thing being compared.

    `paired` compares two classes on the presentations both of them have, row
    for row, and cross-fits by anchor. Unpaired, a test row's twin from the
    other class sat in the training fold with the other label, and a class read
    about 0.05 from itself (seed 7, 4e1923da1): the estimator's own floor on two
    identical samples, 0.056 at that size, not her noise.
    """
    distances: dict[tuple[int, int], float] = {}
    floor: dict[tuple[int, int], float] = {}
    names = [cls.name for cls in classes]

    def block(name: str) -> np.ndarray | None:
        rows = samples.get(name)
        if rows is None or len(rows.futures) < folds:
            return None
        future = np.vstack(rows.futures)
        if not with_context or not rows.context:
            return future
        return np.hstack([np.vstack(rows.context), future])

    def block_b(name: str) -> np.ndarray | None:
        rows = samples.get(name)
        if rows is None or len(rows.futures_b) < folds:
            return None
        future = np.vstack(rows.futures_b)
        if not with_context or not rows.context:
            return future
        return np.hstack([np.vstack(rows.context)[: len(future)], future])

    blocks = {name: block(name) for name in names}

    def anchors_of(name: str) -> np.ndarray | None:
        rows = samples.get(name)
        if not paired or rows is None or len(rows.keys) != len(rows.futures):
            return None
        return np.asarray([anchor for anchor, _condition in rows.keys])

    def aligned(left_name: str, right_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The rows both classes have, in one order, and the anchor of each."""
        a, b = samples[left_name], samples[right_name]
        where = {key: index for index, key in enumerate(b.keys)}
        pairs = [(index, where[key]) for index, key in enumerate(a.keys) if key in where]
        if len(pairs) < folds:
            return None
        left_rows = np.asarray([i for i, _ in pairs])
        right_rows = np.asarray([j for _, j in pairs])
        anchors = np.asarray([a.keys[i][0] for i, _ in pairs])
        return blocks[left_name][left_rows], blocks[right_name][right_rows], anchors

    for i, left_name in enumerate(names):
        left = blocks[left_name]
        if left is None:
            continue
        # The floor for this class: the same class presented again from the
        # same anchors, scored by the same estimator. Paired the way the
        # comparison is — splitting one arm by anchor instead measured how far
        # apart two anchors are, which is an order of magnitude larger than any
        # difference between percepts and made every distance look like noise.
        second = block_b(left_name)
        if second is not None and len(second) >= folds:
            same = crossfit_fisher_rao(
                left, second, folds=folds, seed=seed, groups=anchors_of(left_name)
            )
            floor[(i, i)] = float(same.distance_sq)
        for j in range(i + 1, len(names)):
            right = blocks[names[j]]
            if right is None:
                continue
            if anchors_of(left_name) is not None and anchors_of(names[j]) is not None:
                matched = aligned(left_name, names[j])
                if matched is None:
                    continue
                p, q, anchors = matched
                estimate = crossfit_fisher_rao(p, q, folds=folds, seed=seed, groups=anchors)
            else:
                estimate = crossfit_fisher_rao(left, right, folds=folds, seed=seed)
            distances[(i, j)] = float(estimate.distance_sq)
    return distances, floor


def _jaccard_distance(a: frozenset[str], b: frozenset[str]) -> float | None:
    union = a | b
    if not union:
        # Neither recalled anything. That is not a distance of zero and not
        # one; it is a pair the measure could not read, and it is left out
        # rather than given a number.
        return None
    return 1.0 - len(a & b) / len(union)


def behavioural_floor(
    samples: dict[str, ClassSamples],
    classes: Sequence[PerceptClass],
) -> dict[str, float]:
    """How differently the same class recalls when presented twice.

    The floor the between-class distances have to clear. A floor of zero with
    between-class distances also at zero says retrieval does not depend on the
    percept at all, which is a fact about the channel rather than about the
    geometry.
    """
    out: dict[str, float] = {}
    for cls in classes:
        rows = samples.get(cls.name)
        if rows is None:
            continue
        values = [
            value
            for a, b in zip(rows.retrieved, rows.retrieved_b, strict=True)
            if (value := _jaccard_distance(a, b)) is not None
        ]
        if values:
            out[cls.name] = float(np.mean(values))
    return out


#: How many fold assignments the internal geometry is averaged over. One
#: assignment made a run's "moves together" a draw: on the seed 31 control at
#: 24d1a0191 twelve fold seeds read 0.151 to 0.491, and on seed 73 0.110 to
#: 0.348; averaged over twelve they read 0.343 and 0.215 (27 October). Sixteen
#: is the next power of two above the twelve that settled them.
CROSS_FITS: int = 16


def repeated_internal_geometry(
    samples: dict[str, ClassSamples],
    classes: Sequence[PerceptClass],
    *,
    seed: int,
    paired: bool = False,
    with_context: bool = True,
    repeats: int = CROSS_FITS,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """The internal geometry and its floor, each distance averaged over `repeats` fold assignments.

    Repeated cross-fitting: what is estimated is unchanged, and the share of a
    distance that came from which rows happened to share a fold is averaged
    away. Every stage of one run uses the same assignments, so a change between
    stages is never a change of folds.
    """
    totals: dict[tuple[int, int], list[float]] = {}
    floors: dict[tuple[int, int], list[float]] = {}
    for repeat in range(max(1, int(repeats))):
        distances, floor = internal_geometry(
            samples, classes, seed=seed * 1000 + repeat, paired=paired, with_context=with_context
        )
        for key, value in distances.items():
            totals.setdefault(key, []).append(float(value))
        for key, value in floor.items():
            floors.setdefault(key, []).append(float(value))
    return (
        {key: float(np.mean(values)) for key, values in totals.items()},
        {key: float(np.mean(values)) for key, values in floors.items()},
    )


def behavioural_geometry(
    samples: dict[str, ClassSamples],
    classes: Sequence[PerceptClass],
) -> tuple[dict[tuple[int, int], float], dict[str, float]]:
    """One minus the overlap of what each class brought back, averaged per anchor.

    Paired by anchor rather than pooled, because pooling would let the spread
    between anchors stand in for the difference between classes, and the
    internal geometry conditions on the anchor.
    """
    names = [cls.name for cls in classes]
    distances: dict[tuple[int, int], float] = {}
    coverage: dict[str, float] = {}
    for name in names:
        rows = samples.get(name)
        sets = [] if rows is None else rows.retrieved
        coverage[name] = (
            0.0 if not sets else float(np.mean([1.0 if s else 0.0 for s in sets]))
        )
    for i, left_name in enumerate(names):
        left = samples.get(left_name)
        if left is None:
            continue
        for j in range(i + 1, len(names)):
            right = samples.get(names[j])
            if right is None:
                continue
            if left.keys or right.keys:
                # A missing presentation shifts the remaining row positions.
                # Match the recorded anchor and condition, as the internal
                # geometry does, before comparing what came back.
                for rows in (left, right):
                    if len(rows.keys) != len(rows.retrieved) or len(set(rows.keys)) != len(rows.keys):
                        raise ValueError(f"{rows.name}: recall needs one unique anchor key per row")
                where = dict(zip(right.keys, right.retrieved, strict=True))
                pairs = [(a, where[key]) for key, a in zip(left.keys, left.retrieved, strict=True) if key in where]
            else:
                # Older recordings did not carry keys. Unequal lengths cannot
                # establish which presentations they share.
                if len(left.retrieved) != len(right.retrieved):
                    continue
                pairs = list(zip(left.retrieved, right.retrieved, strict=True))
            values = [
                value
                for a, b in pairs
                if (value := _jaccard_distance(a, b)) is not None
            ]
            if values:
                distances[(i, j)] = float(np.mean(values))
    return distances, coverage
