"""Whether what she has learned lets her learn what she could not learn before.

A ladder is a chain of steps on a list of numbers, done one after the other. Each step is drawn at random and none is drawn twice in a row. She sees six
examples of the first step, six of the second, and six of the two together with the middle left out. Then come six of the third step and six
of the first three together, and so on to the top. The names are made up, she is never told what a step does, and nothing says that one
thing is made of two others.

What she keeps is there for the next lesson, chosen the way her chat chooses it. The same six examples of every chain are also given to her
with nothing kept. A procedure she keeps is tried on five new lists, and plain Python has the right answers.

No language model is loaded and nothing goes over the network.

    check_procedures_build_on_each_other.py [--first 0] [--ladders 25] [--height 6] [--output ROWS.jsonl]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.learning.composed_procedure import candidate_records  # noqa: E402
from core.learning.observed_procedure import work_observed_procedure  # noqa: E402

STEPS: dict[str, Callable[[list[int]], Any]] = {
    "turned round": lambda v: v[::-1],
    "put in order": sorted,
    "the first left out": lambda v: v[1:],
    "the last left out": lambda v: v[:-1],
}
#: What a chain may also end on, since a number has no next step here.
ENDS: dict[str, Callable[[list[int]], Any]] = {
    "added up": sum,
    "how many": len,
    "the largest": max,
    "the smallest": min,
    "the first": lambda v: v[0],
    "the last": lambda v: v[-1],
}
_THINGS = "crate shelf batch panel ticket parcel signal locker marker basket engine lantern harbor copper timber velvet".split()
_KINDS = "labels marks codes tags counts levels numbers sizes".split()
#: The most her chat looks through, newest first.
_NEWEST = 128
EXAMPLES, TRIES = 6, 5


def _a_list(rng: random.Random, height: int) -> list[int]:
    """Long enough that something is left after every step has dropped one."""
    return [rng.randint(-9, 30) for _ in range(rng.randint(height + 2, height + 5))]


def _shown(rng: random.Random, act: Callable[[list[int]], Any], given: str, made: str, height: int) -> str:
    rows: list[list[int]] = []
    while len(rows) < EXAMPLES:
        row = _a_list(rng, height)
        if row not in rows:
            rows.append(row)
    return " ".join(f"{given}={json.dumps(row)} -> {made}={json.dumps(act(row))}." for row in rows)


def _learned(text: str, kept: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    prior = candidate_records(text, tuple(reversed(kept))[:_NEWEST])
    status, _summary, artifact = work_observed_procedure(text, "workbench", apply=False, prior_artifacts=prior)
    kept_it = status == "checked"
    return (artifact if kept_it else None), {"kept": kept_it, "joined": kept_it and "composition" in artifact}


def _right(rng: random.Random, artifact: dict[str, Any], act: Callable[[list[int]], Any], given: str, height: int) -> int:
    right = 0
    for _ in range(TRIES):
        row = _a_list(rng, height)
        status, _summary, detail = work_observed_procedure(f"{given}={json.dumps(row)}", "fresh", apply=True, retained_artifact=artifact)
        right += status == "checked" and detail["result"] == act(row)
    return right


def one_ladder(seed: int, height: int = 6) -> dict[str, Any]:
    """What she learned of one chain, at every height, with nothing kept and with everything kept."""
    if not 2 <= height < len(_KINDS):
        raise ValueError(f"a ladder is 2 to {len(_KINDS) - 1} steps high")
    rng = random.Random(f"a ladder of procedures {seed}")
    steps: list[str] = []
    while len(steps) < height:
        pool = sorted({**STEPS, **ENDS} if len(steps) == height - 1 else STEPS)
        steps.append(rng.choice([name for name in pool if not steps or name != steps[-1]]))
    names = [f"{thing} {kind}" for thing, kind in zip(rng.sample(_THINGS, height + 1), rng.sample(_KINDS, height + 1), strict=True)]
    acts = [{**STEPS, **ENDS}[step] for step in steps]

    def as_far_as(count: int) -> Callable[[list[int]], Any]:
        def act(value: Any) -> Any:
            for one in acts[:count]:
                value = one(value)
            return value
        return act

    kept: list[dict[str, Any]] = []
    row: dict[str, Any] = {"seed": seed, "steps": steps, "single": [], "ladder": [], "alone": []}
    for at in range(height):
        artifact, told = _learned(_shown(rng, acts[at], names[at], names[at + 1], height), kept)
        row["single"].append(told)
        kept += [artifact] if artifact else []
        if not at:
            continue
        text = _shown(rng, as_far_as(at + 1), names[0], names[at + 1], height)
        for how, before in (("alone", []), ("ladder", kept)):
            artifact, told = _learned(text, before)
            if artifact:
                told["right"] = _right(rng, artifact, as_far_as(at + 1), names[0], height)
            row[how].append({"height": at + 1, **told})
        kept += [artifact] if artifact else []
    return row


def counted(rows: list[dict[str, Any]]) -> list[dict[str, int]]:
    """For each height: the chains, and how many were learned right (every trial right) or wrong, each way."""
    table = []
    for height in sorted({told["height"] for row in rows for told in row["ladder"]}):
        line = {"height": height, "chains": len(rows)}
        for how in ("alone", "ladder"):
            told = [one for row in rows for one in row[how] if one["height"] == height and one["kept"]]
            line[f"{how}_right"] = sum(one["right"] == TRIES for one in told)
            line[f"{how}_wrong"] = sum(one["right"] < TRIES for one in told)
        table.append(line)
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--ladders", type=int, default=25)
    parser.add_argument("--height", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    rows = [one_ladder(seed, args.height) for seed in range(args.first, args.first + args.ladders)]
    if args.output:
        args.output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print("steps  chains  with nothing kept: right, wrong  on the ladder: right, wrong")
    for line in counted(rows):
        print(f"{line['height']:5}  {line['chains']:6}  {line['alone_right']:24}, {line['alone_wrong']:5}  {line['ladder_right']:20}, {line['ladder_wrong']:5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
