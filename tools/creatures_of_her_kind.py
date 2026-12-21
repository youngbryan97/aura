#!/usr/bin/env python3
"""Whether variants of her that live, split and inherit are selected for (core/organism/her_kind.py, F07).

For each world: a population that inherits and is fed by what it chooses, beside one whose children get a founder's temper, and one
in which each is fed what another's choice came to. Then founders and those left at the end are put, one at a time and knowing
nothing, in worlds none of them lived in, and what a day comes to is measured. Hers, set by hand, is measured there too.

    python tools/creatures_of_her_kind.py --worlds 101-124 --out docs/evidence/F07_CREATURES_OF_HER_KIND.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.agency.what_acts_are_worth import HERS, Temper  # noqa: E402
from core.organism import her_kind  # noqa: E402

LINEAGES = {"inherits and is selected": (True, True), "does not inherit": (False, True), "is not selected": (True, False)}
#: Worlds the living never see, and how many of each population are put in them.
JUDGED_IN, JUDGED = tuple(range(9101, 9113)), 24
PARTS = ("unsure", "noise", "shared", "remembers", "bold")


def _of(tempers: list[Temper], seed: int) -> list[Temper]:
    at = np.random.default_rng([seed, 99]).permutation(len(tempers))[:JUDGED]
    return [tempers[i] for i in at]


def _one(given: tuple[int, str, int]) -> dict[str, Any]:
    seed, name, days = given
    inherits, chooses = LINEAGES[name]
    life = her_kind.lived(seed, days=days, inherits=inherits, chooses_its_food=chooses)
    left = [one.temper for one in life.left]

    def fares(tempers: list[Temper]) -> float | None:
        return float(np.mean([her_kind.fares(one, JUDGED_IN) for one in _of(tempers, seed)])) if tempers else None

    return {"world": seed, "lineage": name, "founders": fares(life.founders), "left": fares(left), "alive": len(left),
            "lives_ended": len(life.ended), "generations": round(life.generations, 1), "child_on_parent": round(life.resembles(), 3),
            "selection": dict(zip(PARTS, np.round(life.selection(), 4).tolist(), strict=True)),
            "median_temper": dict(zip(PARTS, np.round(np.exp(np.median([her_kind._measured(t) for t in left], axis=0)), 4).tolist(), strict=True)) if left else None}


def _by_sign(better: int, of: int) -> float:
    """How likely so many of ``of`` would be better if better and worse were as likely, either way."""
    return min(1.0, 2.0 * sum(math.comb(of, k) for k in range(max(better, of - better), of + 1)) / 2**of)


def measured(worlds: list[int], days: int, workers: int) -> dict[str, Any]:
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_one, [(seed, name, days) for seed in worlds for name in LINEAGES]))
    hers = her_kind.fares(HERS, JUDGED_IN)
    by = {name: {row["world"]: row for row in rows if row["lineage"] == name} for name in LINEAGES}
    out: dict[str, Any] = {"hers": round(hers, 4), "worlds": worlds, "days": days, "lineages": {}}
    for name, held in by.items():
        # A population that died out is no better than its founders.
        gains = [row["left"] - row["founders"] if row["left"] is not None else 0.0 for row in held.values()]
        lasted = [row["left"] for row in held.values() if row["left"] is not None]
        better = sum(gain > 0 for gain in gains)
        out["lineages"][name] = {
            "founders": round(float(np.mean([row["founders"] for row in held.values()])), 4), "left": round(float(np.mean(lasted)), 4) if lasted else None,
            "died_out": len(gains) - len(lasted), "gain": round(float(np.mean(gains)), 4), "gain_give_or_take": round(float(np.std(gains, ddof=1) / math.sqrt(len(gains))), 4),
            "better_in": better, "of": len(gains), "by_sign_p": _by_sign(better, len(gains)),
            "generations": round(float(np.mean([row["generations"] for row in held.values() if row["left"] is not None])), 1) if lasted else None,
            "child_on_parent": round(float(np.mean([row["child_on_parent"] for row in held.values()])), 3)}
    first = by["inherits and is selected"]
    for name in ("does not inherit", "is not selected"):
        # Only where both lasted: one that died out has nobody left to be measured beside.
        both = [(row["left"], by[name][seed]["left"]) for seed, row in first.items() if row["left"] is not None and by[name][seed]["left"] is not None]
        ahead = sum(mine > theirs for mine, theirs in both)
        out["lineages"][name].update(the_first_is_ahead_of_it_in=ahead, of_those_where_both_lasted=len(both), ahead_by_sign_p=_by_sign(ahead, len(both)))
    out["ahead_of_hers_in"] = sum((row["left"] or 0.0) > hers for row in first.values())
    out["rows"] = rows
    return out


def main() -> int:
    said = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    said.add_argument("--worlds", default="1-4", help="the first and the last, as 101-124")
    said.add_argument("--days", type=int, default=1500)
    said.add_argument("--workers", type=int, default=12)
    said.add_argument("--out", type=Path)
    given = said.parse_args()
    first, _, last = given.worlds.partition("-")
    began = time.time()
    found = measured(list(range(int(first), int(last or first) + 1)), given.days, given.workers)
    found["code"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                     ("core/organism/her_kind.py", "core/agency/what_acts_are_worth.py", "tools/creatures_of_her_kind.py")}
    print(json.dumps({key: value for key, value in found.items() if key not in ("rows", "code", "worlds")}, indent=1))
    print(f"{time.time() - began:.0f} s")
    if given.out:
        given.out.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
