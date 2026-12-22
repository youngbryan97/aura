"""Finding one place in a space nobody could list, and choosing what to measure in one: her answers beside plain division
and plain entropy, worked out here without her code.    recheck_positions.py WORKTREE OUT.json COMMIT"""
import json, sys, time
from decimal import Decimal, getcontext

sys.path.insert(0, sys.argv[1])
from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem  # noqa: E402

getcontext().prec = 60
rows = []


def ask(raw):
    request = FloorProblemRequest.model_validate({"schema": "aura.floor_problem.v1", **raw})
    began = time.perf_counter(); got = solve_floor_problem(request)
    return got, round(time.perf_counter() - began, 4), floor_receipt_matches(got, request)


def note(case, got, right, seconds, sealed, digits, how):
    rows.append({"case": case, "status": got["status"], "right": bool(right), "receipt_sealed": sealed, "population_digits": digits,
                 "work": got.get("work"), "seconds": seconds, "checked_by": how})


# 1. Six axes of 10^60 places each. The place numbered `index`, worked out by dividing.
n = 10 ** 60
space = {name: {"start": -n, "stop": n, "step": 2} for name in "abcdef"}
for index in (0, n ** 6 // 3, n ** 6 - n ** 2 + 21, n ** 6 - 1):
    left, by_hand = index, {}
    for name in reversed("abcdef"):
        left, digit = divmod(left, n); by_hand[name] = -n + 2 * digit
    got, seconds, sealed = ask({"fuel": 5000, "problem": {"kind": "position_index", "state_space": space, "ordinal": str(index)}})
    place = {k: int(v) for k, v in (got.get("position") or {}).items()}
    back, again, _ = ask({"fuel": 5000, "problem": {"kind": "position_index", "state_space": space, "position": got.get("position")}})
    note(f"place {str(index)[:6]}... of 10^360", got, place == by_hand and int(back["address"]["numerator"]) == index, seconds, sealed,
         len(str(n ** 6)), "division by 10^60, six times, and the place turned back into its number")

# 2. The same with a block of places ruled out: every place past the block moves up by what the block took away.
gone = {"a": [-n], "b": {"start": -n, "stop": n, "step": 2}, "c": [-n, -n + 2]}
taken = n * 2 * n ** 3          # a fixed, b free, c two values, d e f free
index = n ** 5 * 7 + 12345       # past the block, which lies wholly in the first slice of a
left, by_hand = index + taken, {}
for name in reversed("abcdef"):
    left, digit = divmod(left, n); by_hand[name] = -n + 2 * digit
got, seconds, sealed = ask({"fuel": 200000, "problem": {"kind": "position_index", "state_space": space, "ordinal": str(index),
                            "refutations": [{"where": gone, "because": "ruled out"}]}})
place = {k: int(v) for k, v in (got.get("position") or {}).items()}
note("a place of 10^360 with 2*10^240 ruled out", got, place == by_hand, seconds, sealed, len(str(n ** 6 - taken)), "division, moved up by the number ruled out")

# 3. One world in 10^400 differs from the rest: is it worth looking?
number = lambda v: {"head": "a number", "value": v}
given = {"head": "the one it was given", "value": 0}
for power in (32, 400):
    many = 10 ** power
    rare = {"head": "same as", "parts": [given, number(0)]}
    got, seconds, sealed = ask({"problem": {"kind": "observation", "state_space": {"world": {"start": 0, "stop": many}}, "hypothesis": rare,
                                "probes": {"rare": {"measure": rare, "cost_in_bits": 0.0}, "constant": {"measure": number(0), "cost_in_bits": 0.0}}}})
    counts = got.get("hypothesis_counts") == {"0": str(many - 1), "1": "1"}
    right = counts and got.get("best_measurement") == "rare"
    if power == 32:
        p = Decimal(1) / Decimal(many); ln2 = Decimal(2).ln()
        bits = -(p * (p.ln() / ln2)) - ((1 - p) * ((1 - p).ln() / ln2))
        right = right and abs(Decimal(got["measurements"][0]["expected_bits"]) - bits) / bits < Decimal("1e-9")
    note(f"one odd world among 10^{power}", got, right, seconds, sealed, power + 1, "the counts, and for 10^32 the entropy to nine figures")

json.dump({"commit": sys.argv[3], "rows": rows}, open(sys.argv[2], "w"), indent=1)
for r in rows:
    print(r["case"], "|", r["status"], "| right", r["right"], "| sealed", r["receipt_sealed"], "| digits", r["population_digits"], "| work", r["work"], "|", r["seconds"], "s")
