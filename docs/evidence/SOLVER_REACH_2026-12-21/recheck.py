"""Her solver's largest counts, asked again of today's code and worked out a second way that shares none of her code.

Each case is stated twice: as a problem she is given, and as arithmetic here by a different method from hers. Small
versions of each are also listed one by one, so both methods are held to a count nobody can argue with.
   recheck.py WORKTREE OUT.json
"""
import json, math, sys, time
from fractions import Fraction
from itertools import permutations, product

sys.path.insert(0, sys.argv[1])
from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem  # noqa: E402


def ask(problem, **more):
    request = FloorProblemRequest.model_validate({"schema": "aura.floor_problem.v1", **more, "problem": problem})
    began = time.perf_counter(); receipt = solve_floor_problem(request)
    return receipt, time.perf_counter() - began, floor_receipt_matches(receipt, request)


def cycles(perm):
    seen, n = set(), 0
    for at in range(len(perm)):
        if at not in seen:
            n += 1
            while at not in seen:
                seen.add(at); at = perm[at]
    return n


def partitions(n, most=None):
    most = most or n
    if n == 0:
        yield ()
    for first in range(min(n, most), 0, -1):
        for rest in partitions(n - first, first):
            yield (first, *rest)


def all_orders(size, width):
    """Burnside over every permutation, gathered by the lengths of its cycles."""
    total = Fraction(0)
    for part in partitions(size):
        same = math.prod(k ** part.count(k) * math.factorial(part.count(k)) for k in set(part))
        total += Fraction(width ** len(part), same)
    assert total.denominator == 1
    return int(total)


def swaps(size, choices):
    names = [f"slot_{i:02d}" for i in range(size)]
    pairs = [{a: {"source": b, "scale": 1, "offset": 0}, b: {"source": a, "scale": 1, "offset": 0}} for a, b in zip(names, names[1:])]
    return {"kind": "symmetry", "state_space": {n: choices for n in names}, "generator": pairs[0], "additional_generators": pairs[1:]}


def turning(lengths, width):
    names = iter(f"c{i}" for i in range(sum(lengths)))
    rings = [[next(names) for _ in range(n)] for n in lengths]
    return {"kind": "symmetry", "state_space": {n: {"start": 0, "stop": width} for r in rings for n in r},
            "generator": {n: {"source": s, "scale": 1, "offset": 0} for r in rings for n, s in zip(r, (*r[1:], r[0]))}}


def ring_perm(lengths, power):
    perm, base = [], 0
    for n in lengths:
        perm += [base + (i + power) % n for i in range(n)]; base += n
    return perm


def by_listing(size, width, group):
    seen = set()
    for point in product(range(width), repeat=size):
        seen.add(min(tuple(point[i] for i in g) for g in group))
    return len(seen)


def cube(edge):
    quarter = lambda a, b, c: {a: {"source": b, "scale": -1, "offset": 0}, b: {"source": a, "scale": 1, "offset": 0}, c: {"source": c, "scale": 1, "offset": 0}}
    return {"kind": "symmetry", "state_space": {a: {"start": -edge, "stop": edge + 1} for a in "xyz"},
            "generator": quarter("x", "y", "z"), "additional_generators": [quarter("y", "z", "x")]}


def cube_count(width):
    """Burnside over the 24 rotations as signed permutation matrices of determinant one, each one's fixed points
    counted from its cycles: a cycle whose signs multiply to one is free, any other is held at the centre."""
    total = 0
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            odd = sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3)) % 2
            if (-1) ** odd * math.prod(signs) != 1:
                continue
            seen, fixed = set(), 1
            for at in range(3):
                if at in seen:
                    continue
                sign = 1
                while at not in seen:
                    seen.add(at); sign *= signs[at]; at = perm[at]
                fixed *= width if sign == 1 else 1
            total += fixed
    assert total % 24 == 0
    return total // 24


rows = []


def row(name, problem, population, count, how, **more):
    receipt, seconds, sealed = ask(problem, **more)
    rows.append({"case": name, "status": receipt["status"], "population_digits": len(str(population)),
                 "population_right": receipt.get("population") == str(population), "count_right": receipt.get("orbits") == str(count),
                 "receipt_sealed": sealed, "her_method": receipt.get("counting_method"), "group_order": receipt.get("group_order"),
                 "counting_terms": receipt.get("counting_terms"), "work": receipt.get("work"), "checked_by": how, "seconds": round(seconds, 4)})


W = 10 ** 32
row("16 interchangeable axes of 10^32", swaps(16, {"start": 0, "stop": W}), W ** 16, all_orders(16, W),
    "Burnside over the 231 cycle types of 16", space=1)
row("three rings of 3, 5 and 7 turning together, 10^32 each", turning((3, 5, 7), W), W ** 15,
    sum(W ** cycles(ring_perm((3, 5, 7), p)) for p in range(105)) // 105, "Burnside over all 105 rotations one at a time", space=8)
row("a cube of side 2*10^32+1 under its 24 rotations", cube(W), (2 * W + 1) ** 3, cube_count(2 * W + 1),
    "Burnside over 24 signed matrices", space=32)
small = [("5 interchangeable axes of 4", swaps(5, {"start": 0, "stop": 4}), 4 ** 5, by_listing(5, 4, list(permutations(range(5))))),
         ("rings of 2 and 3 over 4", turning((2, 3), 4), 4 ** 5, by_listing(5, 4, [ring_perm((2, 3), p) for p in range(6)]))]
for name, problem, population, count in small:
    row(name, problem, population, count, "every position listed", space=32)
assert all_orders(5, 4) == small[0][3]
turned = {min(tuple(s[i] * p[perm[i]] for i in range(3)) for perm in permutations(range(3)) for s in product((1, -1), repeat=3)
              if (-1) ** (sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3)) % 2) * math.prod(s) == 1)
          for p in product(range(-3, 4), repeat=3)}
row("a cube of side 7 under its 24 rotations", cube(3), 343, len(turned), "every position listed", space=32)
assert cube_count(7) == len(turned)
json.dump({"commit": sys.argv[3] if len(sys.argv) > 3 else "", "rows": rows}, open(sys.argv[2], "w"), indent=1)
for r in rows:
    print(r["case"], "|", r["status"], "| digits", r["population_digits"], "| population", r["population_right"], "| count", r["count_right"], "| sealed", r["receipt_sealed"], "|", r["her_method"], r["counting_terms"], r["seconds"], "s")
