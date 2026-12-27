"""Everyday counting questions put to Aura's solver, each beside a school formula and, where it fits, a full list.   everyday_counts.py CHECKOUT
No language model is called. The question goes in as a typed problem."""
import json, math, os, sys, time
from itertools import product
W = sys.argv[1]; sys.path.insert(0, W); os.environ.setdefault("AURA_LOG_DIR", "/tmp/aura-lab-logs")
from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem


def leaves(x, key=""):
    if isinstance(x, dict):
        return [p for k, v in x.items() for p in leaves(v, k)]
    if isinstance(x, (list, tuple)):
        return [p for v in x for p in leaves(v, key)]
    return [(key, x)]


def ask(names, n, moves):
    problem = {"kind": "symmetry", "state_space": {x: {"start": 0, "stop": n} for x in names}, "generator": moves[0], "additional_generators": moves[1:]}
    q = FloorProblemRequest.model_validate({"schema": "aura.floor_problem.v1", "problem": problem})
    t = time.perf_counter(); r = solve_floor_problem(q); took = time.perf_counter() - t
    return leaves(r if isinstance(r, dict) else r.model_dump()), took


def move(names, order):
    return {a: {"source": names[j], "scale": 1, "offset": 0} for a, j in zip(names, order) if a != names[j]}


def orbits(k, n, moves):
    seen, count = set(), 0
    for s in product(range(n), repeat=k):
        if s in seen:
            continue
        count += 1; todo = [s]; seen.add(s)
        while todo:
            x = todo.pop()
            for m in moves:
                y = tuple(x[j] for j in m)
                if y not in seen:
                    seen.add(y); todo.append(y)
    return count


out = []
# A dozen donuts from a shop with 30 kinds. The order in the box doesn't matter.
names = [f"donut_{i:02d}" for i in range(12)]
swaps = [tuple(j if t not in (i, i + 1) else (i + 1 if t == i else i) for t, j in enumerate(range(12))) for i in range(11)]
got, took = ask(names, 30, [move(names, s) for s in swaps]); want = math.comb(41, 12)
out.append({"question": "a dozen donuts, 30 kinds", "one at a time": 30 ** 12, "true": want, "hers": [k for k, v in got if str(v) == str(want)][:1], "ms": took * 1000})
# The same with 3 donuts and 4 kinds, listed.
names = [f"donut_{i:02d}" for i in range(3)]; swaps = [(1, 0, 2), (0, 2, 1)]
got, took = ask(names, 4, [move(names, s) for s in swaps]); want = orbits(3, 4, swaps)
out.append({"question": "three donuts, 4 kinds", "one at a time": 64, "true": want, "formula": math.comb(6, 3), "hers": [k for k, v in got if str(v) == str(want)][:1], "ms": took * 1000})
# Painting the six sides of a block, 3 colors and 10 colors, when turning the block changes nothing.  Sides: up down left right front back.
names = ["up", "down", "left", "right", "front", "back"]; turns = [(0, 1, 5, 4, 2, 3), (4, 5, 2, 3, 1, 0)]
for c in (3, 10):
    got, took = ask(names, c, [move(names, s) for s in turns]); want = (c ** 6 + 3 * c ** 4 + 12 * c ** 3 + 8 * c ** 2) // 24
    out.append({"question": f"paint a block, {c} colors", "one at a time": c ** 6, "true": want, "listed": orbits(6, c, turns), "hers": [k for k, v in got if str(v) == str(want)][:1], "ms": took * 1000})
for r in out:
    print(r)
json.dump(out, open("everyday_counts.json", "w"), indent=1)
