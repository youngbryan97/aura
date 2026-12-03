"""Learning from a better one: where her record shows another judge foretells what her situations come to better than
her quick judgement does, she asks it about situations of her own, learns her quick judgement from what it said, and
keeps what she learned only where a judge better than her quick judgement, one outside her where her world keeps one,
finds the choices it leads her to better.

Bryan, 2 December 2026: "Hey, this thing is better than me. Let me use its own judgement to teach me how to be better",
and that it should apply everywhere, with her holding the authority over it and starting it herself. A stronger
judge's scores, fitted by her own fitting, made her moves better that day: on 698,071 positions of her own games
judged by the outside judge, her quick judgement learned from them lost about a fifth less a move as the same judge
measured it (-3.22 +- 1.02 on 1,699 positions held out, at half a second a move).

Every step is hers, and none is a model's:

- Who is better is read off her record (core/cognition/who_judges_better.py): what each judge said of situations of
  her undertakings, beside what they came to. A judge is a teacher only where its judgements foretold her endings
  better than her quick judgement did, by more than twice the standard error, and of those the one with the lowest
  error teaches. Her own longer look is a judge like any other and can be the better one. A teacher stays until the
  record shows another better than it in the same way: two judges close to each other trade the lowest error back and
  forth as games come in, and each change of teacher begins its count again.
- What the teacher says is put on her scale by the same record: the slope of its curve over hers.
- What she learns is fitted by her own fitting from the situations she asked about; nothing here fits.
- She fits again each time the situations she was told about have doubled since the last fit. Measured on the outside
  judge's scores, 2 December 2026, the error of what she learned against situations it had not seen fell by about the
  same amount at each doubling, from 18,700 to 153,000, and did not level off.
- What she learned is kept only where an examiner, judging the situation each of her choices leads to, finds the
  choices she makes with it better than those she makes without it, paired situation by situation. The examiner is
  the judge outside her that her record shows best of those better than her quick judgement, and her own longer look
  only where her world keeps none, whoever taught. Each judgement is read as the chance her record shows the
  examiner's judgements worth, so that a choice counts by how much it changed what came of the undertaking. The pairs are looked at four times, at each doubling from 250 to 2,000, against
  Pocock's bound for four looks (1977), so that looking more than once does not make keeping something no better
  likelier than one time in forty. Her practice against herself does not decide it:
  LIVE 26-27 November 2026 everything built from her own search preferred weights that a stronger player beat more
  easily.
- Once kept, it goes on trial where her results against the world's other player vary
  (core/agency/where_her_results_vary.py), and is put back where her games there were better before it.

The teacher is weighed and never obeyed. What it says of a situation is a label her own fitting may follow as far as
her own judgement's shape can hold, and what comes of it is kept by a test of her choices, not by agreement with the
teacher.

Nothing here knows a game, a judge or what a situation is: a judge is a name in her record, a judgement a number.
"""
from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

from core.cognition.who_judges_better import Compared, WhoJudgesBetter

__all__ = ["CHOICES_LOOKED_AT", "ChoicesJudged", "LearningFromABetterOne", "the_teacher"]

#: The numbers of situations at which the test of a fit is looked at, and how many standard errors decide it at each:
#: Pocock's bound for four looks at one chance in forty of keeping what is no better.
CHOICES_LOOKED_AT = (250, 500, 1000, 2000)
DECIDES_AT = 2.361


def the_teacher(record: WhoJudgesBetter, hers: str, askable: Collection[str]) -> tuple[str, Compared] | None:
    """The judge to learn from: of the judges her record shows better than ``hers`` that can be asked now, the one with
    the lowest error. None where no judge that can be asked is better."""
    for judge, compared in record.better_than(hers):
        if judge in askable:
            return judge, compared
    return None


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
        """The learned judgement's choices less hers as the teacher judged them; ``better`` where the learned one's are
        worse by less than nothing, past twice the standard error. The sign is turned so that a lower number is
        better, as an error is."""
        n = len(self.differences)
        if n < 2:
            return Compared(0.0, math.inf, n)
        mean = sum(self.differences) / n
        spread = math.sqrt(sum((d - mean) ** 2 for d in self.differences) / (n - 1))
        return Compared(-mean, spread / math.sqrt(n), n)


@dataclass
class LearningFromABetterOne:
    """Her learning from a better judge in one undertaking's world: her record of judges, the teacher chosen from it,
    how many situations it has been asked about, and what each fit of what it said came to."""

    record: WhoJudgesBetter = field(default_factory=WhoJudgesBetter)
    teacher: str | None = None
    #: Her units for one of the teacher's, from her record, when the teacher was chosen.
    units: float | None = None
    asked: int = 0
    #: Situations told about when she last fitted: none before the first fit.
    fitted_at: int = 0
    #: What came of each fit: how many situations it was fitted on, and the test of her choices with it.
    tried: list[dict[str, Any]] = field(default_factory=list)
    #: The judgement fitted last, while the test of her choices with it goes on, and that test.
    candidate: Any = None
    testing: ChoicesJudged | None = None

    def choose(self, hers: str, askable: Collection[str]) -> str | None:
        """The teacher her record shows now, put on her scale; where it changes, what was told by the last one no
        longer counts toward a fit."""
        chosen = the_teacher(self.record, hers, askable)
        if chosen is None:
            self.teacher, self.units = None, None
            return None
        judge, _compared = chosen
        if (self.teacher is not None and judge != self.teacher and self.teacher in askable
                and any(other == self.teacher for other, _ in self.record.better_than(hers))
                and not self.record.compared(judge, self.teacher).better):
            judge = self.teacher
        units = self.record.on_the_scale_of(judge, hers)
        if units is None:
            self.teacher, self.units = None, None
            return None
        if judge != self.teacher:
            # What the last teacher told, and a test judged by it, count for nothing under another.
            self.asked, self.fitted_at, self.candidate, self.testing = 0, 0, None, None
        self.teacher, self.units = judge, units
        return judge

    def told(self, situations: int) -> None:
        self.asked += int(situations)

    def a_fit_is_due(self, at_least: int) -> bool:
        """Whether what she has been told has doubled since the last fit, and is at least ``at_least``: as few
        situations as her own fitting needs to hold some back."""
        if self.teacher is None or self.asked < at_least:
            return False
        return self.fitted_at == 0 or self.asked >= 2 * self.fitted_at

    def to_be_tested(self, candidate: Any) -> None:
        """A judgement fitted on what she has been told so far, to be tested on situations it was not fitted on."""
        self.fitted_at = self.asked
        self.candidate, self.testing = candidate, ChoicesJudged()

    def judged(self, with_learned: float, with_hers: float) -> str | None:
        """The examiner's judgement of one situation's choices, with the judgement on test and with hers. "kept" or
        "not kept" where the test is decided, None while it goes on."""
        if self.testing is None:
            return None
        self.testing.judged(with_learned, with_hers)
        n = len(self.testing.differences)
        if n not in CHOICES_LOOKED_AT:
            return None
        compared = self.testing.compared()
        z = -compared.difference / compared.error if compared.error > 0 else 0.0
        if z > DECIDES_AT:
            said = "kept"
        elif z < -DECIDES_AT or n >= CHOICES_LOOKED_AT[-1]:
            said = "not kept"
        else:
            return None
        self.tried.append({"teacher": self.teacher, "examiner": self.testing.by, "situations": self.fitted_at,
                           "difference": compared.difference, "error": compared.error, "judged": n,
                           "alike": self.testing.alike, "said": said})
        self.testing = None
        if said == "not kept":
            self.candidate = None
        return said

    def kept(self) -> Any:
        """The judgement the test kept, handed over once."""
        candidate, self.candidate = self.candidate, None
        return candidate

    def as_dict(self) -> dict[str, Any]:
        return {"record": self.record.as_dict(), "teacher": self.teacher, "units": self.units, "asked": self.asked,
                "fitted_at": self.fitted_at, "tried": list(self.tried), "candidate": self.candidate,
                "testing": None if self.testing is None else {"differences": self.testing.differences,
                                                               "alike": self.testing.alike, "by": self.testing.by}}

    @classmethod
    def from_dict(cls, held: Any) -> LearningFromABetterOne:
        if not isinstance(held, dict):
            return cls()
        units = held.get("units")
        testing = held.get("testing")
        return cls(record=WhoJudgesBetter.from_dict(held.get("record")), teacher=held.get("teacher"),
                   units=None if units is None else float(units), asked=int(held.get("asked") or 0),
                   fitted_at=int(held.get("fitted_at") or 0), tried=list(held.get("tried") or []),
                   candidate=held.get("candidate"),
                   testing=None if not isinstance(testing, dict) else ChoicesJudged(
                       differences=[float(x) for x in testing.get("differences") or []],
                       alike=int(testing.get("alike") or 0), by=testing.get("by")))
