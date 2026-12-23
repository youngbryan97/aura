"""Hidden rules that neither of her solvers was built around, given to them as plain tables of numbers.

usage: python tools/check_rules_of_other_shapes.py SEED EACH OUT.json (PYTHONPATH=checkout)

She can work out a rule that is a polynomial or a ratio of what was measured. Each problem here has 4 to 8 cases of a rule of another shape
and asks about a new case. Some of these rules bend, and when none of the cases shows the bend, a wrong answer is possible. This counts them.
"""

from __future__ import annotations

import json
import random
import sys

from core.cognition.observation_prediction import _candidates, _predict_polynomial, _Question
from core.learning.procedure_induction import TaskInstance

RULES = {
    "a squared and b": lambda a, b, k, r: a * a + b,
    "k a b and r": lambda a, b, k, r: k * a * b + r,
    "a b and a": lambda a, b, k, r: a * b + a + r,
    "the larger": lambda a, b, k, r: max(a, b),
    "k for each, b free past r": lambda a, b, k, r: k * a + max(0, b - r),
    "a b less b": lambda a, b, k, r: k * a * b - b,
    "steps of three": lambda a, b, k, r: k * (a // 3) + b,
    "a squared less b squared": lambda a, b, k, r: a * a - b * b,
}


def hers(question: _Question) -> str | None:
    """Her answer, or None where she leaves it open: the short rules first, and the polynomial where none of them fits."""
    _, viable = _candidates(question.observations, question.inputs)
    values = {value for value, _ in viable}
    if values:
        return str(values.pop()) if len(values) == 1 else None
    return _predict_polynomial(question, "x", "y")[3].get("result")


def main() -> None:
    seed, each, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = random.Random(seed)
    tally = {}
    for name, law in RULES.items():
        row = {"right": 0, "wrong": 0, "left open": 0, "wrong_by_cases": {}}
        for _ in range(each):
            many, k, r = rng.randint(4, 8), rng.randint(2, 6), rng.randint(1, 9)
            seen: set[tuple[int, int]] = set()
            while len(seen) < many + 1:
                seen.add((rng.randint(2, 12), rng.randint(2, 12)))
            cases = list(seen)
            rng.shuffle(cases)
            *told, asked = cases
            want = str(law(*asked, k, r))
            got = hers(_Question("total", ("a", "b"), tuple(TaskInstance(x, law(*x, k, r)) for x in told), asked))
            mark = "left open" if got is None else "right" if got == want else "wrong"
            row[mark] += 1
            if mark == "wrong":
                row["wrong_by_cases"][many] = row["wrong_by_cases"].get(many, 0) + 1
        tally[name] = row
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "each": each, "tally": tally}, f, indent=1)
    print(json.dumps(tally))


if __name__ == "__main__":
    main()
