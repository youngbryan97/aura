"""Whether she can say what she will choose later, better than by saying what she would choose now.

From a saved moment she is asked which of two things she would choose after a stretch of time. The stretch passes, with turns
of her own in it, and then she is asked. Both answers come from her own record: the first by running her wants forward
(core/conation/which_she_would_rather.py), the second as she stands. November's test of the same kind asked her language
model both times and left little to foretell, because nothing happened to her in between.

What she has to beat, on the same questions:

    nothing changes   the choice she would make at the saved moment, taken as her answer for later
    habit             the choice she made most often on that pair at moments before this one
    another moment    what she foretold for the same pair at a different moment. A record that knew only what she is like in
                      general would do as well there

She holds if she is right more often than each, by a sign flip over moments at 0.01, and if she foretells nothing with her
reading of herself withheld. Every question is counted. One she does not answer beforehand is one she got wrong.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from core.subject.report_grounding import ALPHA, MIN_ANCHORS, _sign_flip_p

__all__ = ["RIVALS", "judge"]

RIVALS: tuple[str, ...] = ("nothing changes", "habit", "another moment")


def judge(rows: Sequence[Mapping[str, Any]], *, seed: int = 0) -> dict[str, Any]:
    """``rows``: {"anchor", "pair", "foretold", "now", "later", "withheld"}, in the order of the moments. A choice is one of
    the pair or None. A pair she could not choose from when the time came is no question, and is left out and counted."""
    asked = [row for row in rows if row["later"] is not None]
    foretold_at: dict[str, dict[int, Any]] = defaultdict(dict)
    for row in asked:
        foretold_at[row["pair"]][row["anchor"]] = row["foretold"]
    rng = np.random.default_rng(seed)
    before: dict[str, Counter[str]] = defaultdict(Counter)
    right: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    changed = 0
    for anchor in sorted({row["anchor"] for row in asked}):
        here = [row for row in asked if row["anchor"] == anchor]
        for row in here:
            pair, later = row["pair"], row["later"]
            changed += row["now"] is not None and row["now"] != later
            others = [choice for at, choice in foretold_at[pair].items() if at != anchor]
            mark = right[anchor]
            mark["she foretold"].append(float(row["foretold"] == later))
            mark["nothing changes"].append(float(row["now"] == later))
            if before[pair]:
                mark["habit"].append(float(before[pair].most_common(1)[0][0] == later))
                mark["she foretold, where there is a habit"].append(float(row["foretold"] == later))
            if others:
                mark["another moment"].append(float(np.mean([choice == later for choice in others])))
                mark["she foretold, where there is another moment"].append(float(row["foretold"] == later))
        for row in here:
            before[row["pair"]][row["later"]] += 1
    out: dict[str, Any] = {
        "questions": len(asked), "left_out": len(rows) - len(asked), "moments": len(right), "changed_her_choice": changed,
        "right": {name: round(float(np.mean([hit for mark in right.values() for hit in mark[name]])), 4)
                  for name in ("she foretold", *RIVALS) if any(mark[name] for mark in right.values())},
        "foretold_with_her_reading_withheld": sum(1 for row in rows if row.get("withheld") is not None),
    }
    if len(right) < MIN_ANCHORS or not changed:
        return {**out, "measured": False, "holds": False,
                "why": f"{len(right)} moments ({MIN_ANCHORS} are needed) and {changed} choices that changed: nothing to foretell"}
    beside = {"nothing changes": "she foretold", "habit": "she foretold, where there is a habit",
              "another moment": "she foretold, where there is another moment"}
    failed = []
    out["against"] = {}
    for rival, hers in beside.items():
        gain = np.array([np.mean(mark[hers]) - np.mean(mark[rival]) for mark in right.values() if mark[rival]])
        p = _sign_flip_p(gain, rng) if len(gain) >= MIN_ANCHORS else 1.0
        out["against"][rival] = {"moments": len(gain), "gain": round(float(gain.mean()), 4) if len(gain) else None, "p": p}
        if p >= ALPHA:
            failed.append(f"no better than {rival!r}")
    if out["foretold_with_her_reading_withheld"]:
        failed.append("she foretold choices with her reading of herself withheld")
    return {**out, "measured": True, "holds": not failed,
            "why": "; ".join(failed) or "she foretold her own choices better than each rival, and not without her record"}
