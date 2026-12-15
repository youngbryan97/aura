"""Learning from a better one: where her record shows other judges foretell what her situations come to better than
her quick judgement does, she asks them about situations of her own, learns her quick judgement from what each said,
and keeps what she learned from one of them only where an examiner finds the choices it leads her to better than hers,
and better than what the others taught.

Bryan, 2 December 2026: "Hey, this thing is better than me. Let me use its own judgement to teach me how to be better",
and that it should apply everywhere, with her holding the authority over it and starting it herself. A stronger
judge's scores, fitted by her own fitting, made her moves better that day: on 698,071 positions of her own games
judged by the outside judge, her quick judgement learned from them lost about a fifth less a move as the same judge
measured it (-3.22 +- 1.02 on 1,699 positions held out, at half a second a move).

Every step is hers, and none is a model's:

- Who is better is read off her record (core/cognition/who_judges_better.py): what each judge said of situations of
  her undertakings, beside what they came to. A judge teaches where its judgements foretold her endings better than
  her quick judgement did, by more than twice the standard error. Her own longer look is a judge like any other.
- Every judge that is better teaches, each on the same situations. How well a judge foretells her endings does not
  say how well it teaches: measured 3 December 2026 in 240 games against Stockfish on the same openings, her own longer
  look and the outside judge foretold her endings alike, and the judgement learned from her longer look scored 0.519
  against 0.433 for the one she kept, the one learned from the outside judge 0.583. Only what each taught tells them
  apart, so each is learned from and what each taught is put to the same test.
- What each teacher says is put on her scale by the same record: the slope of its curve over hers.
- What she learns is fitted by her own fitting from the situations she asked about; nothing here fits.
- She fits again each time the situations she was told about have doubled since the last fit. Measured on the outside
  judge's scores, 2 December 2026, the error of what she learned against situations it had not seen fell by about the
  same amount at each doubling, from 18,700 to 153,000, and did not level off. A test still under way then gives way
  to the new fit, once it has been looked at and not decided: what it tests was fitted on half of what she knows or
  less (LearningFromABetterOne.a_test_given_way).
- What she learned is kept only where an examiner finds the choices she makes with it better than those she makes
  without it, paired situation by situation: judging the situation each of her choices leads to, or, where the
  examiner can also be played, playing the same openings against her with each (see _test_by_games in
  core/agency/learning_from_a_better_one_at_a_board.py). The examiner is
  the judge outside her that her record shows best of those better than her quick judgement, whoever taught. Where
  her world keeps none, nothing is tested and nothing kept: measured 3 December 2026, every examiner made of her own
  judgement and search refused judgements that games showed better (_the_examiner in
  core/agency/learning_from_a_better_one_at_a_board.py). Each judgement is read as the chance her record shows the
  examiner's judgements worth, so that a choice counts by how much it changed what came of the undertaking. The pairs
  are looked at four times, at each doubling from 250 to 2,000 (at counts of their own where each pair is a pair of
  whole undertakings), against a bound worked out for those looks and for
  how many judgements are on test (core/cognition/looking_more_than_once.py), so that neither looking more than once
  nor testing several makes keeping something no better likelier than one time in forty. Of those that pass, the one
  whose choices the examiner judged best is kept. Her practice against herself does not decide it: LIVE 26-27
  November 2026 everything built from her own search preferred weights that a stronger player beat more easily.
- Once kept, it goes on trial where her results against the world's other player vary
  (core/agency/where_her_results_vary.py), and is put back where her games there were better before it.

A teacher is weighed and never obeyed. What it says of a situation is a label her own fitting may follow as far as
her own judgement's shape can hold, and what comes of it is kept by a test of her choices, not by agreement with the
teacher.

Nothing here knows a game, a judge or what a situation is: a judge is a name in her record, a judgement a number.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.cognition.looking_more_than_once import the_bound
from core.cognition.who_judges_better import Compared, WhoJudgesBetter

__all__ = ["CHOICES_LOOKED_AT", "KEPT_WHEN_NO_BETTER", "ChoicesJudged", "LearningFromABetterOne", "the_teachers"]

#: The numbers of situations at which the test of what she learned is looked at.
CHOICES_LOOKED_AT = (250, 500, 1000, 2000)
#: The chance, over a whole test, of keeping what is no better than the judgement she has: one in forty, as Pocock's
#: bound of 1977 holds it for one judgement looked at four times.
KEPT_WHEN_NO_BETTER = 1 / 40


def the_teachers(record: WhoJudgesBetter, hers: str, askable: Collection[str]) -> list[str]:
    """The judges to learn from: those her record shows better than ``hers`` that can be asked now, the lowest error
    first."""
    return [judge for judge, _compared in record.better_than(hers) if judge in askable]


@dataclass
class ChoicesJudged:
    """The examiner's judgement of the situation each of her choices led to, with what she learned and with the
    judgement she has, situation by situation, each from the side that chose and read as the chance it has turned out
    worth."""

    differences: list[float] = field(default_factory=list)
    #: Situations where both choices were the same: nothing to tell them apart there, counted as no difference.
    alike: int = 0
    #: The judge that examines her choices; none until the first is judged.
    by: str | None = None

    def judged(self, with_learned: float, with_hers: float) -> None:
        if with_learned == with_hers:
            self.alike += 1
        self.differences.append(float(with_learned) - float(with_hers))

    def compared(self) -> Compared:
        """The learned judgement's choices less hers as the examiner judged them; ``better`` where the learned one's
        are worse by less than nothing, past twice the standard error. The sign is turned so that a lower number is
        better, as an error is."""
        n = len(self.differences)
        if n < 2:
            return Compared(0.0, math.inf, n)
        mean = sum(self.differences) / n
        spread = math.sqrt(sum((d - mean) ** 2 for d in self.differences) / (n - 1))
        return Compared(-mean, spread / math.sqrt(n), n)

    def standing(self) -> float:
        """How many standard errors the learned judgement's choices stand above hers."""
        compared = self.compared()
        return -compared.difference / compared.error if 0 < compared.error < math.inf else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"differences": list(self.differences), "alike": self.alike, "by": self.by}

    @classmethod
    def from_dict(cls, held: Any) -> ChoicesJudged:
        held = held if isinstance(held, dict) else {}
        return cls(differences=[float(x) for x in held.get("differences") or []], alike=int(held.get("alike") or 0),
                   by=held.get("by"))


@dataclass
class LearningFromABetterOne:
    """Her learning from better judges in one undertaking's world: her record of judges, the teachers chosen from it,
    how many situations they have been asked about, and what each fit of what they said came to."""

    record: WhoJudgesBetter = field(default_factory=WhoJudgesBetter)
    #: The judges she learns from, the lowest error first.
    teachers: list[str] = field(default_factory=list)
    #: Her units for one of each teacher's, from her record, when it was chosen.
    units: dict[str, float] = field(default_factory=dict)
    asked: int = 0
    #: Situations told about when she last fitted: none before the first fit.
    fitted_at: int = 0
    #: How the last fit was made (``a_quick_judgement_from_slow_ones.how_it_fits``): empty where that was not kept.
    fitted_how: str = ""
    #: What came of each fit: its teacher, how many situations it was fitted on, and the test of her choices with it.
    tried: list[dict[str, Any]] = field(default_factory=list)
    #: The judgements fitted last, one for each teacher, while the test of her choices with them goes on, and that test.
    candidates: dict[str, Any] = field(default_factory=dict)
    testing: dict[str, ChoicesJudged] | None = None
    #: The judgement the test kept and the teacher it was learned from, until it is handed over.
    chosen: tuple[str, Any] | None = None
    #: The teacher whose teaching came to the most at the last fit; none before one.
    best_taught: str | None = None

    def choose(self, hers: str, askable: Collection[str]) -> list[str]:
        """The teachers her record shows now, each put on her scale. A judge no longer better than ``hers`` teaches no
        more, and what was learned from it leaves the test."""
        teachers = []
        for judge in the_teachers(self.record, hers, askable):
            units = self.record.on_the_scale_of(judge, hers)
            if units is not None:
                teachers.append(judge)
                self.units[judge] = units
        for gone in set(self.candidates) - set(teachers):
            del self.candidates[gone]
            if self.testing is not None:
                self.testing.pop(gone, None)
        if self.testing is not None and not self.testing:
            self.testing = None
        self.units = {judge: self.units[judge] for judge in teachers}
        self.teachers = teachers
        return list(teachers)

    def lessons_from(self) -> list[str]:
        """The teachers to ask for lessons: the one whose teaching came to the most at the last fit while it still
        teaches, every one before there is such. What the rest say of the situations she is asked about with them goes
        on being kept, and they are fitted beside it each time: one whose teaching comes to more takes its place."""
        return [self.best_taught] if self.best_taught in self.teachers else list(self.teachers)

    def told(self, situations: int) -> None:
        self.asked += int(situations)

    def a_fit_is_due(self, at_least: int, how: str = "") -> bool:
        """Whether what she has been told has doubled since the last fit, and is at least ``at_least``: as few
        situations as her own fitting needs to hold some back.

        Or the last fit was made another way than ``how`` she fits now, and nothing fitted is on test: the test of what
        that fit made goes on to its end, and then she fits again on all she has been told. MEASURED 14 December 2026, a
        pull measured for her size took 13.6% off the error of a fit on 18.5 million positions, and what she was told
        doubled every few days."""
        if not self.teachers or self.asked < at_least:
            return False
        if self.fitted_at == 0 or self.asked >= 2 * self.fitted_at:
            return True
        return bool(how) and how != self.fitted_how and self.testing is None and self.chosen is None

    def a_test_given_way(self, at_least: int, looks: Sequence[int] = CHOICES_LOOKED_AT) -> bool:
        """Whether the test of the judgements on test gives way to a fit on all she has been told: they were fitted
        on half of it or less, a fit is due, and the test has been looked at once, after the first count of ``looks``,
        without deciding. Each is recorded as it stood, given way, and none is kept.

        Not before its first look: told about five times as many positions a round once the test's own games taught
        too (8 December 2026, 868 to 4,697 on a copy of her record), the told doubled in about the rounds the test
        took to reach its first look, and a test given way before it could never decide. Given way at a look, each
        test runs about twice as long as the one before, as what it was fitted on doubles, and reaches a look more.

        MEASURED 8 December 2026 on 1,211 positions of 62 of her games against Stockfish that no fit saw: the
        judgements on test, fitted at 22,485 situations, followed Stockfish's scores with correlations of 0.28 to 0.31
        and ran 1.19 to 1.43 pawns ahead of them on her side. Fitted by a round at three seeds on the about 40,000 each
        teacher outside her had judged by then, 0.30 to 0.39 and 0.60 to 0.99; what her longer look taught stayed at
        0.27. Their test had run 166 openings, four a round, and spent 171 of a round's 213 seconds; it would have run
        to 240 or 480 before the fit could begin."""
        if not self.testing or not self.a_fit_is_due(at_least):
            return False
        if len(next(iter(self.testing.values())).differences) < min(looks, default=0):
            return False
        for judge, choices in self.testing.items():
            compared = choices.compared()
            self.tried.append({"teacher": judge, "examiner": choices.by, "situations": self.fitted_at,
                               "difference": compared.difference,
                               "error": compared.error if math.isfinite(compared.error) else None,
                               "judged": len(choices.differences), "alike": choices.alike,
                               "on_test": len(self.testing), "said": "given way"})
        self.candidates, self.testing = {}, None
        return True

    def to_be_tested(self, candidates: Mapping[str, Any], how: str = "") -> None:
        """Judgements fitted on what each teacher told her so far, ``how`` she fits, to be tested on situations they
        were not fitted on."""
        self.fitted_at = self.asked
        self.fitted_how = how
        self.candidates = dict(candidates)
        self.testing = {judge: ChoicesJudged() for judge in self.candidates} if self.candidates else None

    def bound(self, looks: Sequence[int] = CHOICES_LOOKED_AT) -> float:
        """The standard errors a judgement on test must stand above hers to be kept, for as many as are on test, where
        the test is looked at after each count of ``looks``."""
        return the_bound(looks, KEPT_WHEN_NO_BETTER / max(1, len(self.testing or {})))

    def judged(self, situation: Mapping[str, tuple[float, float]],
               looks: Sequence[int] = CHOICES_LOOKED_AT) -> str | None:
        """The examiner's judgement of one situation's choices, for each judgement on test: with it and with hers.
        "kept" or "not kept" where the test is decided, None while it goes on. Every judgement on test is judged on the
        same situations, so a situation that leaves one of them out is not counted. The test is looked at after each
        count of situations of ``looks``: an examiner whose every situation tells more is looked at sooner."""
        if self.testing is None or set(situation) != set(self.testing):
            return None
        for judge, (with_learned, with_hers) in situation.items():
            self.testing[judge].judged(with_learned, with_hers)
        n = len(next(iter(self.testing.values())).differences)
        if n not in looks:
            return None
        bound = self.bound(looks)
        standing = {judge: choices.standing() for judge, choices in self.testing.items()}
        passed = [judge for judge, z in standing.items() if z > bound]
        if passed:
            best = max(passed, key=lambda judge: -self.testing[judge].compared().difference)
        elif all(z < -bound for z in standing.values()) or n >= looks[-1]:
            best = None
        else:
            return None
        for judge, choices in self.testing.items():
            compared = choices.compared()
            self.tried.append({"teacher": judge, "examiner": choices.by, "situations": self.fitted_at,
                               "difference": compared.difference, "error": compared.error, "judged": n,
                               "alike": choices.alike, "on_test": len(self.testing), "bound": bound,
                               "said": "kept" if judge == best else "not kept"})
        self.chosen = None if best is None else (best, self.candidates[best])
        self.candidates, self.testing = {}, None
        return "not kept" if best is None else "kept"

    def kept(self) -> tuple[str, Any] | None:
        """The judgement the test kept and its teacher, handed over once."""
        chosen, self.chosen = self.chosen, None
        return chosen

    def as_dict(self) -> dict[str, Any]:
        return {"record": self.record.as_dict(), "teachers": list(self.teachers), "units": dict(self.units),
                "asked": self.asked, "fitted_at": self.fitted_at, "fitted_how": self.fitted_how, "tried": list(self.tried),
                "candidates": dict(self.candidates),
                "testing": None if self.testing is None else {j: c.as_dict() for j, c in self.testing.items()},
                "chosen": None if self.chosen is None else list(self.chosen), "best_taught": self.best_taught}

    @classmethod
    def from_dict(cls, held: Any) -> LearningFromABetterOne:
        if not isinstance(held, dict):
            return cls()
        record = WhoJudgesBetter.from_dict(held.get("record"))
        common = {"record": record, "asked": int(held.get("asked") or 0), "fitted_at": int(held.get("fitted_at") or 0),
                  "fitted_how": str(held.get("fitted_how") or ""), "tried": list(held.get("tried") or [])}
        if "teachers" not in held:
            # Kept when one teacher taught at a time: its fit and test are that teacher's.
            teacher, testing = held.get("teacher"), held.get("testing")
            units = held.get("units")
            candidate = held.get("candidate")
            return cls(**common, teachers=[teacher] if teacher else [],
                       units={teacher: float(units)} if teacher and units is not None else {},
                       candidates={teacher: candidate} if teacher and candidate is not None else {},
                       testing={teacher: ChoicesJudged.from_dict(testing)}
                       if teacher and candidate is not None and isinstance(testing, dict) else None)
        testing = held.get("testing")
        chosen = held.get("chosen")
        return cls(**common, teachers=[str(j) for j in held.get("teachers") or []],
                   units={str(j): float(u) for j, u in (held.get("units") or {}).items()},
                   candidates=dict(held.get("candidates") or {}),
                   testing=None if not isinstance(testing, dict) else {
                       str(j): ChoicesJudged.from_dict(c) for j, c in testing.items()},
                   chosen=None if not chosen else (str(chosen[0]), chosen[1]),
                   best_taught=None if held.get("best_taught") is None else str(held["best_taught"]))
