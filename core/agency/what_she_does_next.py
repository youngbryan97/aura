"""What she does next when nothing is asked of her: chosen by her from what could be done, and judged by what came of it.

Measured 24 November 2026 over seven hours: of about 220 choices she made by herself, 205 were one string, "Acting on
curiosity: explore_knowledge". A drive had become an option. Nothing named what would be done, nothing was made by it, and
nothing that came of it was learned from, so it won again. The same was measured on 13 October (379 of 500).

Here a drive is never an option. What she chooses among are acts: each names what is done and has something that does it,
and says what it is for and what put it there. What each is worth is learned from what came of the ones before it, as a
linear model of what is known about an act before it is done, held as a distribution and not as a number: an act is chosen
by what a draw from that distribution says it would be worth (Thompson sampling, Thompson 1933; for linear models Agrawal
and Goyal 2013). So what has paid is done more, what has come to nothing is done less, and what she is unsure of is tried
because she is unsure of it. Old outcomes count for less as new ones come, because what is worth doing changes.

Doing nothing is an act too, and worth nothing: an act that is expected to come to less than nothing is not done.

Every choice is kept with its grounds: what there was to choose from, what each was expected to be worth and how unsure
that was, and what about it counted most. So is what came of it. That record is what tells whether she is choosing well.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, astuple, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.WhatSheDoesNext")

__all__ = ["CameOf", "Chosen", "Done", "OUTCOMES_KEPT", "Option", "REST", "WhatSheDoesNext", "get_what_she_does_next", "how_sure", "reset_for_test"]

#: How sure she is of an act's worth before any has been done: worth lies in [-1, 1], and this is the spread of a number
#: that could be anywhere in it. And how far one outcome is from what the act is worth, as far as is known beforehand.
UNSURE, NOISE = 1.0 / 3.0, 1.0 / 3.0
#: How unsure she is at the start of what acts of every sort have in common: a quarter of it, since what one sort of act comes
#: to says less of another sort than of its own. LIVE 25 November 2026, held as unsure of both, one search that came to nothing
#: took as much off every goal, request and telling as off looking things up, and she rested.
SHARED = UNSURE / 4.0
#: How much the outcomes before still count when a new one comes: the last two or three hundred acts are what is learned from.
KEEPS = 0.995
#: How many choices are kept with their grounds, of every sort together.
KEPT = 400
#: How many outcomes of each sort of act are kept once the grounds it was chosen on are let go. What a change to one sort
#: is judged by is up to half as many of that sort (core/agency/where_she_falls_short.py), and those among the last
#: KEPT choices of every sort can be far fewer: at the 23 choices a day of 29 November 2026, KEPT is seventeen days of all.
OUTCOMES_KEPT = 800
#: How much an outcome still counts once the way such an act is done has changed: it may have been the way that failed, and
#: what is left of it is what does not turn on the way. LIVE 25 November 2026 nine acts that came to nothing, done by what has
#: since been mended, had her expect nothing of anything, and rest.
DONE_ANOTHER_WAY = 0.25

REST = "rest"
#: How many draws of what acts are worth tell how likely each is the best of those there are: enough that the chance is within
#: a percentage point at one standard error, whatever the chance is (0.5 / sqrt(2500) = 0.01).
DRAWS = 2500


@dataclass(frozen=True)
class CameOf:
    """What came of an act."""

    #: How far it got with what it set out to do, 0 to 1, by what can be seen of it and not by what is said of it.
    got: float = 0.0
    #: What it was worth to her or to who it was for, where something measured that: [-1, 1].
    worth: float | None = None
    #: Whether something stopped it that was not its own: a person speaking, the machine short of room.
    put_down: bool = False
    what: str = ""
    seconds: float = 0.0
    #: Whether, asked, she chose to do nothing of it: worth what resting is, which is nothing, less what asking took. LIVE 28
    #: November 2026, "there was nothing she wanted to make" came to -1.00, as an act that broke does, and making was expected
    #: to come to -0.72 from then on.
    declined: bool = False
    #: A measured intermediate change while the original goal remains open.
    advanced: bool = False
    evidence: tuple[str, ...] = ()
    checked_complete: bool | None = None

    def reward(self, cost_s: float) -> float:
        """What it comes to in all: how far it got, what it was worth where that was measured, and what it took."""
        got = 0.0 if self.declined or (self.advanced and self.got == 0.0) else 2.0 * self.got - 1.0
        came = got if self.worth is None else 0.5 * got + 0.5 * self.worth
        took = 0.1 * math.tanh(max(0.0, self.seconds) / max(60.0, 4.0 * cost_s))
        return max(-1.0, min(1.0, came - took))


@dataclass(frozen=True)
class Option:
    """Something she could do."""

    id: str
    #: What sort of act it is, which what is learned of acts is learned by: ``carry_on``, ``find_out``, ``make``, ``tell``, ...
    kind: str
    #: What she would do, in a sentence.
    what: str
    #: What put it there, as it was read.
    why: str = ""
    #: What is known of it before it is done, each 0 to 1: how much it is wanted, how much is waiting on it, how new it is.
    known: Mapping[str, float] = field(default_factory=dict)
    #: The drives it would feed, and how much each is asking now.
    drives: Mapping[str, float] = field(default_factory=dict)
    #: How long it takes, in seconds, as far as is known.
    cost_s: float = 60.0
    does: Callable[[], Awaitable[CameOf]] | None = field(default=None, compare=False, repr=False)
    #: Whether it is owed to somebody and comes before what is chosen.
    owed: bool = False
    #: How such an act is done now, as a mark that is another one when that changes; "" where it is not told.
    way: str = ""
    #: What kind of thing it is for, as her own code names the kinds, and never in anybody's words; "" where there is none.
    about: str = ""
    #: Retained observations behind the proposal, independent of choice scoring.
    origin_refs: tuple[str, ...] = ()

    def features(self) -> dict[str, float]:
        """What of it what it is worth is learned from."""
        out = {"": 1.0, f"kind:{self.kind}": 1.0}
        out.update({f"known:{name}": float(value) for name, value in self.known.items()})
        out.update({f"{self.kind}/{name}": float(value) for name, value in self.known.items()})
        out.update({f"{self.kind}<{name}": float(value) for name, value in self.drives.items()})
        out["takes"] = math.log1p(max(0.0, self.cost_s) / 60.0) / 5.0
        return out


@dataclass
class Chosen:
    """A choice of hers, with its grounds, and what came of it."""

    at: float
    id: str
    kind: str
    what: str
    why: str
    #: What it was expected to be worth, how unsure that was, and what the draw said.
    expected: float
    unsure: float
    drawn: float
    #: What else there was, the likeliest first: what, its expected worth, how unsure, and the draw.
    over: list[dict[str, Any]] = field(default_factory=list)
    #: What about it counted most, and how much.
    counted: list[tuple[str, float]] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    came: dict[str, Any] = field(default_factory=dict)
    reward: float | None = None
    way: str = ""
    #: How likely it was the best of what there was to do, by what she had learned, and what choosing it was expected to lose to
    #: whichever was: the difference between a move that is right and one that is only reasonable, as far as she knows.
    likely_best: float | None = None
    loses: float | None = None
    about: str = ""
    #: What acts of its sort had come to on average when it was chosen: the simplest thing to expect of it, which what she
    #: expects is held beside. None where none had been done.
    plain: float | None = None
    #: Which outcome this was of those weighed, and how much it counted, which is what it takes to change it later.
    weighed: int | None = None
    counts: float = 1.0
    origin_refs: tuple[str, ...] = ()

    @property
    def evidence_ref(self) -> str:
        return "choice:" + canonical_request_hash({"at": self.at, "id": self.id})

    def says(self) -> str:
        """The grounds in a sentence, from what was measured."""
        second = self.over[0] if self.over else None
        best = ", ".join(f"{name.replace('kind:', '').replace('known:', '').replace('<', ' for ').replace('/', ' by how ')} {value:+.2f}" for name, value in self.counted[:3] if name)
        sure = (f", the best of them {round(100 * self.likely_best)} times in 100 and expected to lose {self.loses:.2f} to the best"
                if self.likely_best is not None and self.loses is not None else "")
        return (f"{self.what}: expected {self.expected:+.2f} (give or take {self.unsure:.2f}){sure}"
                + (f", over {second['what']} at {second['expected']:+.2f}" if second else "") + (f". What counted: {best}." if best else "."))


@dataclass
class Done:
    """What came of one act, and what was expected of it: what is kept of it for good. No words of what it was are here."""

    at: float
    kind: str
    way: str
    about: str
    got: float
    seconds: float
    reward: float
    expected: float
    plain: float | None = None
    declined: bool = False


def how_sure(acts: np.ndarray, mean: np.ndarray, spread: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """For each act (a row of ``acts``), how likely it is the best of them, and what choosing it is expected to lose to the
    best, over DRAWS draws of what acts are worth from what she has learned."""
    count = len(acts)
    if not count or not len(mean):
        return np.full(count, 1.0 / count if count else 0.0), np.zeros(count)
    worth = rng.multivariate_normal(mean, spread, size=DRAWS, method="cholesky") @ acts.T
    likely = np.bincount(worth.argmax(axis=1), minlength=count) / DRAWS
    return likely, (worth.max(axis=1)[:, None] - worth).mean(axis=0)


def _unsure_of(feature: str) -> float:
    """How unsure she is at the start of what a feature is worth: less of what every sort of act has."""
    return UNSURE if feature.startswith("kind:") or "/" in feature or "<" in feature else SHARED


def _valid_feedback(came: CameOf, cost_s: float) -> bool:
    try:
        return (math.isfinite(cost_s) and cost_s >= 0 and math.isfinite(came.seconds) and came.seconds >= 0
                and 0 <= came.got <= 1 and (came.worth is None or -1 <= came.worth <= 1))
    except (OverflowError, TypeError, ValueError):
        return False


class WhatSheDoesNext:
    """What she has learned of what acts are worth, and her choices by it. Kept, and the same after she has been closed."""

    def __init__(self, path: Path | None = None, *, seed: int | None = None) -> None:
        self._path = path
        self._lock = checked_lock("agency.what_she_does_next")
        self._write_lock = checked_lock("agency.what_she_does_next.writer")
        self._names: dict[str, int] = {}
        self._precision = np.zeros((0, 0))
        self._pulled = np.zeros(0)
        self._rng = np.random.default_rng(seed)
        #: Its own stream for how sure she is of a choice, so that measuring it changes nothing she draws to choose.
        self._sure = np.random.default_rng(None if seed is None else [seed, 1])
        self._choices: deque[Chosen] = deque(maxlen=KEPT)
        #: What came of each sort of act, the latest last.
        self._outcomes: dict[str, deque[Done]] = {}
        #: How many outcomes have been weighed, which is how far each has faded since.
        self._weighed = 0
        #: How each sort of act was done when it was last chosen among.
        self._ways: dict[str, str] = {}
        self._done = 0
        self._loaded = path is not None and not Path(path).is_file()

    # ── what is learned ──────────────────────────────────────────────

    def _vector(self, features: Mapping[str, float], *, grow: bool) -> np.ndarray:
        if grow:
            for name in features:
                if name not in self._names:
                    self._names[name] = len(self._names)
            n = len(self._names)
            if n > len(self._pulled):
                wider = self._at_the_start()
                wider[: len(self._pulled), : len(self._pulled)] = self._precision
                self._precision, self._pulled = wider, np.concatenate([self._pulled, np.zeros(n - len(self._pulled))])
        x = np.zeros(len(self._names))
        for name, value in features.items():
            at = self._names.get(name)
            if at is not None:
                x[at] = value
        return x

    def _at_the_start(self) -> np.ndarray:
        """How sure she is of each feature's worth before anything is done, as a precision."""
        return np.diag([1.0 / _unsure_of(name) for name in self._names])

    def _posterior(self) -> tuple[np.ndarray, np.ndarray]:
        spread = np.linalg.inv(self._precision) if len(self._pulled) else np.zeros((0, 0))
        return spread @ self._pulled, spread

    def expected(self, option: Option) -> tuple[float, float]:
        """What an act is expected to be worth, and how unsure that is."""
        if option.kind == REST:
            return 0.0, 0.0
        with self._lock:
            self._load()
            x = self._vector(option.features(), grow=False)
            mean, spread = self._posterior()
            unknown = sum(v * v * _unsure_of(n) for n, v in option.features().items() if n not in self._names)
            return float(x @ mean) if len(mean) else 0.0, math.sqrt(max(0.0, float(x @ spread @ x) if len(mean) else 0.0) + unknown)

    def best_expected(self, options: Iterable[Option]) -> Option | None:
        """Find an executable offer whose expected worth is at least that of resting."""
        held = [option for option in options if option.does is not None and option.kind != REST]
        if not held:
            return None
        with self._lock:
            self._load()
            if not len(self._pulled):
                return held[0]
            mean = np.linalg.solve(self._precision, self._pulled)
            scores = [(float(self._vector(option.features(), grow=False) @ mean), option) for option in held]
        value, best = max(scores, key=lambda entry: entry[0])
        return best if value >= 0.0 else None

    def learn(self, chosen: Chosen, came: CameOf, *, cost_s: float = 60.0) -> float | None:
        """What came of an act, learned from; what it came to in all. What something else put down says nothing of the act.

        It is one act however often what came of it is told. Told again, as when somebody answers what she told them a
        while before, what is known now takes the place of what was known then. Until 29 November 2026 it was weighed
        beside it as a second act, with the first one's time lost: one telling was kept as having taken no time at all.
        """
        with self._lock:
            self._load()
            if not _valid_feedback(came, cost_s):
                record_degradation("what_she_does_next", ValueError("invalid outcome measurement"),
                                   severity="info", action="left the choice awaiting a finite outcome")
                return None
            before = chosen.reward
            if came.put_down:
                if before is None:
                    chosen.came = asdict(came)
                return None
            if before is not None and not came.seconds:
                came = replace(came, seconds=float(chosen.came.get("seconds") or 0.0))
            reward = came.reward(cost_s)
            chosen.came, chosen.reward = asdict(came), reward
            if chosen.kind == REST:
                return reward
            if before is None:
                self._weigh(chosen, 1.0)
                self._done += 1
            else:
                self._weigh_again(chosen, before)
            self._keep_outcome(chosen)
        try:
            from core.cognition.cognitive_event import Phase, get_event_graph

            get_event_graph().record(
                Phase.LEARN, "what_she_does_next", "choice outcome updated",
                consumes=(chosen.evidence_ref,), outcome="observed",
                detail={"reward": reward, "revised": before is not None,
                        "checked_complete": came.checked_complete, "advanced": came.advanced, "declined": came.declined},
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("what_she_does_next", exc, severity="info",
                               action="retained the learned outcome without a live causal graph entry")
        return reward

    def _weigh(self, chosen: Chosen, counts: float) -> None:
        """One outcome, into what acts are expected to be worth, as much as it counts."""
        x = self._vector(chosen.features, grow=True)
        # What was learned before counts for a little less, and never for less than was known at the start.
        self._precision = KEEPS * self._precision + (1.0 - KEEPS) * self._at_the_start() + counts * np.outer(x, x) / NOISE
        self._pulled = KEEPS * self._pulled + counts * x * float(chosen.reward or 0.0) / NOISE
        self._weighed += 1
        chosen.weighed, chosen.counts = self._weighed, counts

    def _weigh_again(self, chosen: Chosen, before: float) -> None:
        """Put what an act is now known to have come to in the place of ``before``, what it was thought to have: what is
        learned is then what it would be had that been known at the time.

        How sure she is turns on what was done and not on what came of it, so that stays. What each outcome pulls by has
        faded once for every one weighed since, and this one's has faded as much.
        """
        since = (self._weighed - chosen.weighed if chosen.weighed is not None
                 # Weighed before that was kept: as many as are kept after it.
                 else sum(1 for other in self._choices if other.at > chosen.at and other.reward is not None and other.kind != REST))
        x = self._vector(chosen.features, grow=True)
        self._pulled = self._pulled + KEEPS ** since * chosen.counts * x * (float(chosen.reward or 0.0) - before) / NOISE

    def _keep_outcome(self, chosen: Chosen) -> None:
        """Keep what an act came to among those of its sort, in the place of what was kept of it before."""
        done = Done(chosen.at, chosen.kind, chosen.way, chosen.about, float(chosen.came.get("got") or 0.0),
                    float(chosen.came.get("seconds") or 0.0), float(chosen.reward or 0.0), chosen.expected, chosen.plain,
                    bool(chosen.came.get("declined")))
        held = self._outcomes.setdefault(chosen.kind, deque(maxlen=OUTCOMES_KEPT))
        at = next((i for i in range(len(held) - 1, -1, -1) if held[i].at == chosen.at), None)
        if at is None:
            held.append(done)
        else:
            held[at] = done

    def _plain(self, kind: str) -> float | None:
        """What acts of a sort have come to on average, as far back as is kept; None where none has been done."""
        held = self._outcomes.get(kind)
        return sum(done.reward for done in held) / len(held) if held else None

    def _as_they_are_done_now(self, options: Iterable[Option]) -> None:
        """Where the way a sort of act is done has changed, what it is expected to be worth is taken again from the outcomes kept,
        those of another way counting for less."""
        now = {option.kind: option.way for option in options if option.way}
        changed = sorted(kind for kind, way in now.items() if self._ways.get(kind) != way)
        if not changed:
            return
        self._ways.update(now)
        self._rebuild_from_choices()
        logger.info("Done another way than when she last chose: %s; what came of it before counts for less.", ", ".join(changed))

    def _rebuild_from_choices(self) -> None:
        self._names, self._precision, self._pulled = {}, np.zeros((0, 0)), np.zeros(0)
        for chosen in self._choices:
            if chosen.reward is not None and chosen.kind != REST and chosen.features:
                same = self._ways.get(chosen.kind, chosen.way) == chosen.way
                self._weigh(chosen, 1.0 if same else DONE_ANOTHER_WAY)

    # ── choosing ─────────────────────────────────────────────────────

    def choose(self, options: Iterable[Option], *, can_rest: bool = True) -> tuple[Option, Chosen] | None:
        """Choose among what could be done; what she chose, and the choice with its grounds. None where the best is to rest.
        Where she cannot rest, as in the middle of something, where going on with it is one of the acts, one is chosen.
        Where she rests, what each act was expected to be worth and how unsure that was is left in ``rest_passed_over``."""
        self.rest_passed_over: list[tuple[float, float]] = []
        held = [option for option in options if option.does is not None and option.kind != REST]
        owed = [option for option in held if option.owed]
        held = owed or held
        if not held:
            return None
        rows: list[tuple[float, float, float, Option]] = []
        with self._lock:
            self._load()
            self._as_they_are_done_now(held)
            for option in held:
                self._vector(option.features(), grow=True)
            mean, spread = self._posterior()
            theta = self._rng.multivariate_normal(mean, spread, method="cholesky") if len(mean) else mean
            for option in held:
                x = self._vector(option.features(), grow=False)
                rows.append((float(x @ theta), float(x @ mean), math.sqrt(max(0.0, float(x @ spread @ x))), option))
            rows.sort(key=lambda row: -row[0])
            drawn, expected, unsure, best = rows[0]
            x = self._vector(best.features(), grow=False)
            counted = sorted(((name, float(x[at] * mean[at])) for name, at in self._names.items() if x[at]), key=lambda one: -abs(one[1]))[:6]
            likely, loses = how_sure(np.array([self._vector(o.features(), grow=False) for *_r, o in rows]), mean, spread, self._sure)
            plain = self._plain(best.kind)
        chosen = Chosen(time.time(), best.id, best.kind, best.what, best.why, expected, unsure, drawn,
                        over=[{"id": o.id, "kind": o.kind, "what": o.what, "expected": round(e, 3), "unsure": round(u, 3), "drawn": round(d, 3),
                               "likely_best": round(float(likely[at]), 3), "loses": round(float(loses[at]), 3)}
                              for at, (d, e, u, o) in enumerate(rows[1:7], start=1)],
                        counted=[(name, round(value, 3)) for name, value in counted], features=best.features(), way=best.way,
                        likely_best=round(float(likely[0]), 3), loses=round(float(loses[0]), 3), about=best.about, plain=plain,
                        origin_refs=best.origin_refs)
        # What has never been done is expected to come to nothing in particular, and is found out by doing it.
        if can_rest and drawn <= 0.0 and expected < 0.0 and not best.owed:
            logger.info("She rests: the best of %d things to do, %s, would come to %+.2f.", len(held), best.what[:80], drawn)
            self.rest_passed_over = [(expected_of, unsure_of) for _drawn, expected_of, unsure_of, _option in rows]
            return None
        with self._lock:
            self._choices.append(chosen)
        try:
            from core.cognition.cognitive_event import Phase, ReadDependency, get_event_graph

            get_event_graph().record(
                Phase.SELECT, "what_she_does_next", "choice from available options",
                reads=(ReadDependency("choice_features", value_digest=canonical_request_hash(chosen.features),
                                      owner="what_she_does_next"),),
                consumes=tuple(f"contact:{ref}" for ref in chosen.origin_refs),
                produced=(chosen.evidence_ref,), outcome="selected",
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("what_she_does_next", exc, severity="info",
                               action="retained the choice without a live causal graph entry")
        logger.info("She chose, of %d: %s", len(held), chosen.says()[:400])
        return best, chosen

    # ── told, and kept ───────────────────────────────────────────────

    def choices(self, last: int = 40) -> list[Chosen]:
        with self._lock:
            self._load()
            return list(self._choices)[-last:]

    def outcomes(self) -> list[Done]:
        """What came of her acts, the oldest first: of each sort, the last OUTCOMES_KEPT."""
        with self._lock:
            self._load()
            return sorted((replace(done) for held in self._outcomes.values() for done in held), key=lambda done: done.at)

    def how_she_chooses(self) -> dict[str, Any]:
        """What she has learned of what is worth doing, and whether she chooses better than she did: what came of her acts
        lately beside what came of them before, how many different things she does, and what each kind is expected to be worth."""
        with self._lock:
            self._load()
            mean, spread = self._posterior()
            held = [c for c in self._choices if c.reward is not None]
            kinds = {}
            for name, at in self._names.items():
                if name.startswith("kind:"):
                    kind = name[5:]
                    done = [c.reward for c in held if c.kind == kind]
                    kinds[kind] = {"expected": round(float(mean[at]) + (float(mean[self._names[""]]) if "" in self._names else 0.0), 3),
                                   "unsure": round(math.sqrt(max(0.0, float(spread[at, at]))), 3), "done": len(done),
                                   "came_to": round(float(np.mean(done)), 3) if done else None}
        half = len(held) // 2
        rewards = [c.reward for c in held]
        return {"done": self._done, "kinds": kinds, "different": len({c.id for c in held[-100:]}), "of": len(held[-100:]),
                "before": round(float(np.mean(rewards[:half])), 3) if half else None, "lately": round(float(np.mean(rewards[half:])), 3) if rewards[half:] else None}

    def _where(self) -> Path:
        if self._path is None:
            from core.runtime.state_ownership import state_root

            self._path = state_root() / "data" / "agency" / "what_she_does_next.json"
        return Path(self._path)

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self._where()
        if not path.is_file():
            return
        try:
            kept = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(kept, dict):
                raise ValueError("the choice journal must be a record")
            ways = kept.get("ways")
            if isinstance(ways, dict):
                self._ways = {kind: way for kind, way in ways.items() if isinstance(way, str)}
            for row in kept.get("choices") or []:
                try:
                    held = dict(row)
                    held["counted"] = [tuple(one) for one in held.get("counted") or ()]
                    held["origin_refs"] = tuple(held.get("origin_refs") or ())
                    chosen = Chosen(**held)
                    if not (
                        all(isinstance(value, str) for value in (chosen.id, chosen.kind, chosen.what, chosen.way))
                        and all(math.isfinite(value) for value in (chosen.at, chosen.expected, chosen.unsure,
                                chosen.drawn, chosen.counts, *chosen.features.values()))
                        and isinstance(chosen.came, dict)
                        and _valid_feedback(CameOf(got=chosen.came.get("got", 0.0),
                                                   seconds=chosen.came.get("seconds", 0.0)), 0.0)
                        and (chosen.reward is None or -1 <= chosen.reward <= 1)
                    ):
                        raise ValueError("invalid retained choice")
                except (AttributeError, OverflowError, TypeError, ValueError) as exc:
                    record_degradation("what_she_does_next", exc, severity="info", action="skipped a damaged choice")
                    continue
                self._choices.append(chosen)
            done = kept.get("done")
            self._done = done if type(done) is int and done >= 0 else sum(
                chosen.reward is not None and chosen.kind != REST for chosen in self._choices
            )
            ages = [chosen.weighed for chosen in self._choices if type(chosen.weighed) is int]
            weighed = kept.get("weighed")
            self._weighed = max([0, *ages, weighed] if type(weighed) is int else [0, *ages])
            if isinstance(kept.get("outcomes"), list):
                for row in kept["outcomes"]:
                    try:
                        done = Done(*row)
                        if not isinstance(done.kind, str) or not all(
                            math.isfinite(value) for value in (done.at, done.got, done.seconds, done.reward, done.expected)
                        ):
                            raise ValueError("invalid outcome")
                    except (OverflowError, TypeError, ValueError) as exc:
                        record_degradation("what_she_does_next", exc, severity="info", action="skipped a damaged outcome")
                        continue
                    self._outcomes.setdefault(done.kind, deque(maxlen=OUTCOMES_KEPT)).append(done)
            else:
                # Kept before its outcomes were kept apart: begun from the choices that are, each held beside those before it.
                for chosen in self._choices:
                    if chosen.reward is not None and chosen.kind != REST:
                        chosen.plain = self._plain(chosen.kind)
                        self._keep_outcome(chosen)
            names = kept["names"]
            precision, pulled = np.asarray(kept["precision"], dtype=float), np.asarray(kept["pulled"], dtype=float)
            if names == [] and precision.shape == (0,):
                precision = precision.reshape(0, 0)
            if (not isinstance(names, list) or not all(isinstance(name, str) for name in names)
                    or len(set(names)) != len(names) or precision.shape != (len(names), len(names))
                    or pulled.shape != (len(names),) or not np.isfinite(pulled).all()
                    or not np.isfinite(precision).all() or not np.array_equal(precision, precision.T)):
                raise ValueError("invalid choice weights")
            np.linalg.cholesky(precision)
            self._names, self._precision, self._pulled = {name: i for i, name in enumerate(names)}, precision, pulled
        except (AttributeError, OSError, OverflowError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
            record_degradation("what_she_does_next", exc, severity="warning",
                               action="rebuilt choice weights from readable retained decisions")
            self._rebuild_from_choices()

    def keep(self) -> None:
        """Write what is held. Not on the event loop."""
        from core.rebuilding.her_build_writes import governed

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("choice history must be saved by a worker")

        # Snapshot acquisition and replacement must stay in the same order
        # across own-time and foreground workers. Only the writers wait for I/O.
        with self._write_lock:
            with self._lock:
                self._load()
                kept = {"names": list(self._names), "precision": np.round(self._precision, 9).tolist(),
                        "pulled": np.round(self._pulled, 9).tolist(), "done": self._done, "ways": self._ways.copy(),
                        "weighed": self._weighed,
                        "outcomes": [list(astuple(done)) for held in self._outcomes.values() for done in held],
                        "choices": [asdict(c) for c in self._choices]}
            path = self._where()
            governed("ensure_directory", path.parent, source="agency.what_she_does_next")
            governed("write_text", path, json.dumps(kept, ensure_ascii=False), source="agency.what_she_does_next")



_HELD: WhatSheDoesNext | None = None
_HELD_LOCK = checked_lock("agency.what_she_does_next.singleton")


def get_what_she_does_next() -> WhatSheDoesNext:
    global _HELD
    with _HELD_LOCK:
        if _HELD is None:
            _HELD = WhatSheDoesNext()
        return _HELD


def reset_for_test() -> None:
    global _HELD
    with _HELD_LOCK:
        _HELD = None
