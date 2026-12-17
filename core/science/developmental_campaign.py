"""core/science/developmental_campaign.py — did living through the earlier tasks help.

This is the experiment the architecture exists to pass. Two instances, same
cortex, same tools, same compute. GROWN keeps what it acquires between task
blocks; RESET loses it. Run both over many sealed heterogeneous tasks and watch
the gap.

    Delta(n) = P(GROWN, T_n) - P(RESET, T_n)

The claim is not that Delta is positive. A positive Delta on task ten proves
almost nothing: the grown instance may simply be remembering task three's
answer, and on a suite where the tasks resemble each other it will. The claim
is that **Delta grows with experience on tasks that cannot be solved by
remembering**, and that **lesioning the acquired artifacts erases it**.

So this refuses four ways of being wrong, each of which has produced a
convincing-looking developmental result somewhere:

* **Answer leakage.** A task whose answer appeared in an earlier block is
  excluded from the trend, and if too many are, the campaign is void. Growth
  that is recall is recall.
* **Context, not structure.** The grown arm must not be given more context
  than the reset arm. A wider window is a confound wearing development's
  clothes, and it is the single easiest way to fake this result.
* **Compute drift.** When budgets are declared, parity is delegated to
  ``matched_budget``. A missing budget stays unmeasured.
* **A slope that is one lucky block.** The trend is fitted across blocks with
  its own bootstrap interval, and a campaign whose interval crosses zero
  reports NO EFFECT rather than a direction.

The lesion arm is what makes it causal
--------------------------------------
A third arm, GROWN_LESIONED, keeps the history and has the acquired artifacts
removed. If its scores fall back to RESET, the advantage ran through the
artifacts. If it stays high, the advantage came from something else — and that
something else is worth finding, because it is not the thing the architecture
claims.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from core.evaluation.matched_budget import ConditionBudget, check_budget_parity
from core.runtime.lockdep import checked_lock

__all__ = [
    "Arm",
    "TaskResult",
    "Block",
    "CampaignVerdict",
    "DevelopmentalCampaign",
]


class Arm(StrEnum):
    #: Keeps acquired representations, procedures, world models, habits.
    GROWN = "grown"
    #: Loses acquired artifacts between blocks. Same cortex, same tools.
    RESET = "reset"
    #: Grown, with the acquired artifacts lesioned at evaluation time.
    GROWN_LESIONED = "grown_lesioned"


@dataclass(frozen=True, slots=True)
class TaskResult:
    """One task, one arm, one score."""

    task_id: str
    arm: Arm
    score: float
    #: Tasks whose answers appeared in an earlier block cannot support a
    #: developmental claim, whatever they score.
    answer_seen_before: bool = False
    #: Tokens of context the arm was given. Compared across arms, not summed.
    context_tokens: int = 0
    seed: int = 0
    answer_key: str = ""


@dataclass
class Block:
    """One block of tasks, run across every arm."""

    index: int
    results: list[TaskResult] = field(default_factory=list)

    def mean(self, arm: Arm, *, clean_only: bool = True) -> float | None:
        scores = [
            r.score for r in self.results
            if r.arm is arm and (not clean_only or not r.answer_seen_before)
        ]
        return sum(scores) / len(scores) if scores else None

    def context_mean(self, arm: Arm) -> float:
        rows = [r.context_tokens for r in self.results if r.arm is arm]
        return sum(rows) / len(rows) if rows else 0.0

    def delta(self) -> float | None:
        grown, reset = self.mean(Arm.GROWN), self.mean(Arm.RESET)
        return None if grown is None or reset is None else grown - reset


@dataclass(frozen=True, slots=True)
class CampaignVerdict:
    """What the campaign is entitled to say."""

    blocks: int
    deltas: tuple[float, ...]
    slope: float
    slope_ci: tuple[float, float]
    contaminated_fraction: float
    context_parity: bool
    lesion_restores_baseline: bool | None
    void_because: tuple[str, ...]
    paired_tasks: int = 0
    budget_parity: bool | None = None
    lesion_complete: bool | None = None

    @property
    def void(self) -> bool:
        return bool(self.void_because)

    @property
    def effect(self) -> str:
        if self.void:
            return "void"
        if self.slope_ci[0] <= 0.0 <= self.slope_ci[1]:
            return "no effect"
        return "compounding" if self.slope > 0 else "degrading"

    @property
    def statement(self) -> str:
        if self.void:
            return "no claim: " + "; ".join(self.void_because)
        if self.effect == "no effect":
            return (
                f"no compounding: the slope interval {self.slope_ci} crosses zero over "
                f"{self.blocks} blocks"
            )
        if self.effect == "degrading":
            return f"the grown instance is getting relatively worse (slope {self.slope:+.4g})"
        if self.lesion_complete is False:
            return f"the gap grows with experience (slope {self.slope:+.4g}); the lesion arm lacks matched trials"
        if self.lesion_restores_baseline is None:
            return (
                f"the gap grows with experience (slope {self.slope:+.4g}), and no lesion "
                "arm was run, so nothing says the acquired artifacts caused it"
            )
        if not self.lesion_restores_baseline:
            return (
                f"the gap grows with experience (slope {self.slope:+.4g}); withholding "
                "the acquired artifacts did not restore scores to the baseline margin"
            )
        return (
            f"the gap grows with experience (slope {self.slope:+.4g}); withholding the "
            "acquired artifacts brought scores within half of the measured advantage from baseline "
            "across matched blocks"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocks": self.blocks,
            "deltas": list(self.deltas),
            "slope": self.slope,
            "slope_ci": list(self.slope_ci),
            "effect": self.effect,
            "contaminated_fraction": self.contaminated_fraction,
            "context_parity": self.context_parity,
            "budget_parity": self.budget_parity,
            "paired_tasks": self.paired_tasks,
            "lesion_complete": self.lesion_complete,
            "lesion_restores_baseline": self.lesion_restores_baseline,
            "void": self.void,
            "void_because": list(self.void_because),
            "statement": self.statement,
        }


#: Above this fraction of tasks whose answers were seen before, the suite is
#: measuring recall and the campaign says nothing about development.
MAX_CONTAMINATION = 0.2

#: Context tokens may differ between arms by this fraction before the
#: comparison is a context experiment rather than a developmental one.
CONTEXT_TOLERANCE = 0.1

#: Blocks needed before a slope means anything. Three points fit any line.
MIN_BLOCKS = 5


def _slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    denominator = sum((x - mx) ** 2 for x in xs)
    return 0.0 if denominator == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / denominator


class DevelopmentalCampaign:
    """Grown against reset, over blocks, with the confounds refused."""

    def __init__(self, *, seed: int = 0, budgets: Sequence[ConditionBudget] | None = None) -> None:
        self._lock = checked_lock("core.science.developmental_campaign.DevelopmentalCampaign", reentrant=True)
        self._blocks: dict[int, Block] = {}
        self._seed = seed
        self._budgets = tuple(budgets) if budgets is not None else None
        #: answer key -> the first block it appeared in. Contamination is
        #: appearing in an EARLIER block; the three arms running the same task
        #: in the same block is the design, not a leak.
        self._first_seen: dict[str, int] = {}

    def record(
        self,
        block_index: int,
        task_id: str,
        arm: Arm,
        score: float,
        *,
        answer_key: str = "",
        context_tokens: int = 0,
        seed: int = 0,
    ) -> TaskResult:
        """Record one task result, flagging an answer that appeared before."""
        if (type(block_index) is not int or block_index < 0 or not task_id
                or not isinstance(arm, Arm) or not math.isfinite(score)
                or type(context_tokens) is not int or context_tokens < 0 or type(seed) is not int):
            raise ValueError("a developmental trial needs a valid identity, score and context count")
        with self._lock:
            first = self._first_seen.get(answer_key) if answer_key else None
            seen = first is not None and first < block_index
            if answer_key and (first is None or block_index < first):
                self._first_seen[answer_key] = block_index
            result = TaskResult(
                task_id=task_id, arm=arm, score=float(score),
                answer_seen_before=seen, context_tokens=context_tokens, seed=seed, answer_key=answer_key,
            )
            self._blocks.setdefault(block_index, Block(index=block_index)).results.append(result)
            return result

    def verdict(self, *, bootstrap: int = 2000) -> CampaignVerdict:
        if type(bootstrap) is not int or bootstrap < 40:
            raise ValueError("the 95 percent bootstrap interval requires at least 40 samples")
        with self._lock:
            blocks = {index: tuple(self._blocks[index].results) for index in sorted(self._blocks)}
            first_seen = dict(self._first_seen)

        void: list[str] = []
        observed_arms = {row.arm for rows in blocks.values() for row in rows}
        budget_parity = None
        if self._budgets is not None:
            report = check_budget_parity(self._budgets) if len(self._budgets) >= 2 else None
            budget_parity = bool(
                report is not None and report.matched and not report.declared_varied
                and set(report.conditions) == observed_arms
            )
            if not budget_parity:
                void.append("declared budgets must match across the measured developmental arms")

        paired: dict[int, list[tuple[TaskResult, TaskResult, TaskResult | None]]] = {}
        unmatched = contaminated_trials = attempted = 0
        context_parity = True
        first_task: dict[str, int] = {}
        for index, rows in blocks.items():
            trials: dict[tuple[str, int], dict[Arm, list[TaskResult]]] = {}
            for row in rows:
                trials.setdefault((row.task_id, row.seed), {}).setdefault(row.arm, []).append(row)
            for (task, _seed), arms in trials.items():
                attempted += 1
                keys = {row.answer_key for entries in arms.values() for row in entries if row.answer_key}
                repeated = first_task.setdefault(task, index) < index or any(first_seen[key] < index for key in keys)
                contaminated_trials += repeated
                if (len(keys) > 1 or any(len(entries) != 1 for entries in arms.values())
                        or not {Arm.GROWN, Arm.RESET}.issubset(arms)):
                    unmatched += 1
                    continue
                if repeated:
                    continue
                grown, reset = arms[Arm.GROWN][0], arms[Arm.RESET][0]
                lesion = arms[Arm.GROWN_LESIONED][0] if Arm.GROWN_LESIONED in arms else None
                counts = [entries[0].context_tokens for entries in arms.values()]
                context_parity &= max(counts) - min(counts) <= CONTEXT_TOLERANCE * max(max(counts), 1)
                paired.setdefault(index, []).append((grown, reset, lesion))
        if unmatched:
            void.append(f"{unmatched} task/seed comparisons have incompatible, duplicate or missing arm observations")
        if len(paired) < MIN_BLOCKS:
            void.append(f"{len(paired)} matched blocks; a slope needs at least {MIN_BLOCKS}")
        contaminated = contaminated_trials / attempted if attempted else 0.0
        if contaminated > MAX_CONTAMINATION:
            void.append(f"{contaminated:.0%} of tasks had answers seen in an earlier block; growth that is recall is recall")
        if not context_parity:
            void.append(
                "matched arms were given different amounts of context; a wider window "
                "is a confound wearing development's clothes"
            )

        indices = list(paired)
        deltas = [sum(grown.score - reset.score for grown, reset, _ in rows) / len(rows)
                  for rows in paired.values()]
        slope = _slope(indices, deltas)
        low, high = 0.0, 0.0
        if len(deltas) >= 2:
            rng = random.Random(self._seed)
            samples = []
            for _ in range(bootstrap):
                picked = [rng.randrange(len(deltas)) for _ in deltas]
                samples.append(_slope([indices[i] for i in picked], [deltas[i] for i in picked]))
            samples.sort()
            low = samples[int(0.025 * len(samples))]
            high = samples[int(0.975 * len(samples)) - 1]

        matched = sum(len(rows) for rows in paired.values())
        lesions = [
            [lesion.score - reset.score for _, reset, lesion in rows if lesion is not None]
            for rows in paired.values()
        ]
        lesion_complete = None
        lesion_restores = None
        if Arm.GROWN_LESIONED in observed_arms:
            lesion_complete = matched > 0 and sum(map(len, lesions)) == matched
            if lesion_complete and not void:
                grown_gap = sum(grown.score - reset.score for rows in paired.values() for grown, reset, _ in rows)
                # Overperformance on one block cannot erase a regression on
                # another in an equivalence comparison.
                lesion_distance = sum(abs(sum(block)) for block in lesions)
                lesion_restores = grown_gap > 0 and lesion_distance <= grown_gap * 0.5

        return CampaignVerdict(
            blocks=len(blocks),
            deltas=tuple(deltas),
            slope=slope,
            slope_ci=(low, high),
            contaminated_fraction=contaminated,
            context_parity=context_parity,
            lesion_restores_baseline=lesion_restores,
            void_because=tuple(void),
            paired_tasks=matched,
            budget_parity=budget_parity,
            lesion_complete=lesion_complete,
        )
