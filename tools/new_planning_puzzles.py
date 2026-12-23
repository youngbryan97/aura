#!/usr/bin/env python3
"""Planning puzzles nobody has seen, worded exactly as PlanBench words its own.

She has met most of PlanBench's 500 Blocksworld puzzles and most of the 500 in its disguised twin, and her procedures for both were
proven on half of them. A puzzle made on the day of a run has been met by nobody. Each takes the rules and the worked example of a
PlanBench puzzle picked at random, with a start and a goal drawn at random over as many objects as that puzzle has. One that PlanBench
already has, or whose goal holds at the start, is drawn again.

The seed is the commit under test. It cannot be known before the code is settled, so nothing can be fitted to the puzzles.

Usage:
    new_planning_puzzles.py --seed COMMIT --count 100 [--output FILE]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outside_bar import planbench  # noqa: E402

KEPT = Path("~/.aura/benchmarks/new_planning/puzzles.json").expanduser()
#: What each puzzle calls one thing standing on another, on the floor, with nothing on it, and the hand being free.
SAYS = {"blocksworld": ("on", "ontable", "clear", "handempty"),
        "mystery_blocksworld": ("craves", "planet", "province", "harmony")}
Fact = tuple[str, ...]


def _piled(names: list[str], rnd: random.Random) -> list[list[str]]:
    """The objects in piles, each put in turn on the floor or on a pile, all places as likely."""
    piles: list[list[str]] = []
    for name in rnd.sample(names, len(names)):
        place = rnd.randrange(len(piles) + 1)
        if place == len(piles):
            piles.append([name])
        else:
            piles[place].append(name)
    return piles


def _facts(piles: list[list[str]], domain: str) -> frozenset[Fact]:
    on, floor, clear, free = SAYS[domain]
    return frozenset({(free,), *((floor, pile[0]) for pile in piles), *((clear, pile[-1]) for pile in piles),
                      *((on, above, below) for pile in piles for below, above in zip(pile, pile[1:], strict=False))})


def _told(facts: frozenset[Fact], domain: str) -> str:
    """The facts in PlanBench's order and words."""
    known = planbench.config(domain)
    said = [known["predicates"][name].format(*(known["encoded_objects"][one] for one in objects))
            for name, *objects in sorted(facts)]
    return said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"


def worded(rules: str, start: frozenset[Fact], goal: frozenset[Fact], domain: str) -> str:
    return (f"{rules}[STATEMENT]\nAs initial conditions I have that, {_told(start, domain)}.\nMy goal is to have that "
            f"{_told(goal, domain)}.\n\nMy plan is as follows:\n\n[PLAN]")


def made(domain: str, count: int, seed: str) -> list[dict[str, Any]]:
    """``count`` puzzles that PlanBench does not have, the same ones for the same seed."""
    rnd = random.Random(f"{domain} {seed}")  # noqa: S311 - a draw that has to be repeatable
    theirs = planbench.tasks(domain)
    taken = {planbench.instance(domain, task["truth"]["instance_id"]) for task in theirs}
    out: list[dict[str, Any]] = []
    while len(out) < count:
        like = rnd.choice(theirs)
        names = sorted(planbench.instance_objects(domain, like["truth"]["instance_id"]))
        start = _facts(_piled(names, rnd), domain)
        goal = frozenset(fact for fact in _facts(_piled(names, rnd), domain) if fact[0] == SAYS[domain][0])
        if not goal or goal <= start or (start, goal) in taken:
            continue
        taken.add((start, goal))
        out.append({"id": f"{domain}_new:{len(out)}", "group": f"{domain}_new",
                    "request": worded(like["request"].rpartition("[STATEMENT]")[0], start, goal, domain),
                    "truth": {"domain": domain, "start": sorted(start), "goal": sorted(goal)}})
    return out


def right(reply: str, truth: dict[str, Any]) -> bool:
    """Whether the plan in ``reply`` can be carried out from the start and ends at the goal, by the domain's own rules."""
    known = planbench.actions(truth["domain"])
    facts = {tuple(fact) for fact in truth["start"]}
    plan = planbench.text_to_plan(reply.split("[PLAN END]")[0], truth["domain"])
    for name, *objects in plan:
        does = dict(zip(known[name]["parameters"], objects, strict=True))

        def of(atoms: set[Fact], does: dict[str, str] = does) -> set[Fact]:
            return {tuple(does.get(term, term) for term in atom) for atom in atoms}

        if not of(known[name]["precondition"]) <= facts:
            return False
        facts = (facts - of(known[name]["delete"])) | of(known[name]["add"])
    return bool(plan) and {tuple(fact) for fact in truth["goal"]} <= facts


def kept(domain: str) -> list[dict[str, Any]]:
    return json.loads(KEPT.read_text(encoding="utf-8"))["puzzles"][domain]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=Path, default=KEPT)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} is there already: puzzles that have been asked are not new")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    puzzles = {domain: made(domain, args.count, args.seed) for domain in SAYS}
    args.output.write_text(json.dumps({"seed": args.seed, "puzzles": puzzles}, indent=1), encoding="utf-8")
    print(json.dumps({"seed": args.seed, "made": {domain: len(those) for domain, those in puzzles.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
