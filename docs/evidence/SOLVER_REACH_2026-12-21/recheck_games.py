"""Her largest games and policies, asked again of today's code, and worked out a second way that shares none of it.

Each case also has a small version, small enough to play out in full here, so that the second way is itself held to play.
   recheck_games.py WORKTREE OUT.json
"""
import json, random, sys, time
from functools import lru_cache, reduce

sys.path.insert(0, sys.argv[1])
from core.cognition.factored_floor_game import FloorDecision, solve_factored_floor_game  # noqa: E402
from core.cognition.floor_classes import OpenFloorProgram  # noqa: E402
from core.cognition.symbolic_strategy import SymbolicStrategy, prove_symbolic_strategy, recheck_symbolic_strategy  # noqa: E402
from core.cognition.the_floor_she_stands_on import IF, MINUS, N, PLUS, SAME, TIMES, V  # noqa: E402
from core.reasoning.finite_game import GameSpec, Move, Variable, solve_game  # noqa: E402

rows, chance = [], random.Random(20261222)


def timed(f, *a, **k):
    began = time.perf_counter(); out = f(*a, **k); return out, round(time.perf_counter() - began, 4)


def row(case, size, right, seconds, **more):
    rows.append({"case": case, "size": size, "right": bool(right), "seconds": seconds, **more})


# 1. A queue of requests and a reviewer who works against it. She always asks. Does it always end, from every start?
def queue(size):
    def says(constant, **terms): return {"terms": terms, "constant": constant} if constant else {"terms": terms}
    return {"bounds": {"pending": [0, size], "delay": [0, size]}, "initial": {"pending": [0, size], "delay": [0, size]}, "start": "submit",
            "locations": {
                "submit": {"actions": {"request": {"target": "review"}, "stall": {"target": "submit"}}},
                "review": {"owner": "against", "actions": {
                    "approve_one": {"target": "submit", "guards": [says(1, pending=-1)], "updates": {"pending": says(-1, pending=1), "delay": {"constant": size}}},
                    "approve_two": {"target": "submit", "guards": [says(2, pending=-1)], "updates": {"pending": says(-2, pending=1)}},
                    "defer": {"target": "review", "guards": [says(1, delay=-1)], "updates": {"delay": says(-1, delay=1)}},
                    "close": {"target": "done", "guards": [says(0, pending=1)]}}},
                "done": {"terminal": 1}},
            "rank": {"submit": [says(0, pending=1), {"constant": 2}, says(0, delay=1)],
                     "review": [says(0, pending=1), {"constant": 1}, says(0, delay=1)], "done": [{}, {}, {}]}}


def reviewer(place, size):
    """Every reply the reviewer has, written from the rules and not from her code."""
    where, p, d = place
    if where == "submit":
        return [("review", p, d)]
    out = []
    if p >= 1: out.append(("submit", p - 1, size))
    if p >= 2: out.append(("submit", p - 2, d))
    if d >= 1: out.append(("review", p, d - 1))
    if p <= 0: out.append(("done", p, d))
    return out


def always_ends(size):
    sys.setrecursionlimit(100000); busy = set()
    @lru_cache(None)
    def longest(place):
        if place[0] == "done": return 0
        assert place not in busy, "it can go round for ever"
        busy.add(place); after = reviewer(place, size); assert after, "it can get stuck"
        n = 1 + max(map(longest, after)); busy.discard(place); return n
    return max(longest(("submit", p, d)) for p in range(size + 1) for d in range(size + 1))


def goes_down(size, tries):
    """At random places and at the corners of a queue of any size, every reply lowers (pending, turn, delay) in dictionary order."""
    turn = {"submit": 2, "review": 1, "done": 0}
    edge = [0, 1, 2, size - 1, size]
    for n in range(tries):
        p, d = (chance.choice(edge), chance.choice(edge)) if n % 2 else (chance.randint(0, size), chance.randint(0, size))
        for where in ("submit", "review"):
            replies = reviewer((where, p, d), size)
            if not replies: return False
            for to, q, e in replies:
                if not (0 <= q <= size and 0 <= e <= size): return False
                if to != "done" and not (q, turn[to], e) < (p, turn[where], d): return False
    return True


for size in (4, 9, 10 ** 45 - 1):
    spec = SymbolicStrategy.model_validate(queue(size)); proof, seconds = timed(prove_symbolic_strategy, spec)
    second = {"longest_run_played_out": always_ends(size)} if size < 100 else {"replies_tried": 200_000}
    right = proof["status"] == "proved" and proof["policy"] == {"submit": ["request"]} and proof["initial_configurations"] == str((size + 1) ** 2)
    row("a queue and a reviewer against it", "(10^45)^2 = 10^90 starts" if size > 100 else f"{(size + 1) ** 2} starts",
        right and recheck_symbolic_strategy(spec, proof) and goes_down(size, 200_000 if size > 100 else 2000), seconds,
        obligations=proof.get("obligations"), states_visited=proof.get("explicit_states_visited"), status=proof["status"], **second)


# 2. Take away between one and nine from a pile. Whoever cannot move loses.
def loses(pile, most):
    table = []
    for n in range(pile + 1):
        table.append(not any(table[n - k] for k in range(1, min(most, n) + 1)))
    return table[pile]


for pile, most in ((21, 3), (40, 9), (10 ** 100 + 7, 9), (10 ** 120, 9)):
    spec = GameSpec("take away", (Variable("pile", pile, 0, pile),), (Move("take", {"pile": -1}, steps=(1, most)),))
    solved, seconds = timed(solve_game, spec)
    if solved is None:
        row("a pile, one to %d at a time" % most, f"{len(str(pile)) - 1} digits after the first", False, seconds, status="not settled"); continue
    left = pile % (most + 1)
    right = solved.first_player_wins == (left != 0) and (left == 0 or ("take", left) in solved.winning_moves)
    if pile < 1000: right = right and solved.first_player_wins != loses(pile, most)
    row("a pile, one to %d at a time" % most, f"about 10^{len(str(pile)) - 1} positions" if pile > 1000 else f"{pile + 1} positions", right, seconds,
        positions_examined=solved.positions_examined, first_player_wins=solved.first_player_wins, winning_moves=[list(m) for m in solved.winning_moves][:4])


# 3. A board of more than 10^120 places, where only eight can be reached.
wide, unit = 10 ** 40, 10 ** 13
start = (7 * unit, -14 * unit, 2)
def moves(at):
    a, b, c = at
    for name, k, da, db in (("slide", 1, -unit, 2 * unit), ("slide", 2, -2 * unit, 4 * unit), ("slide", 3, -3 * unit, 6 * unit), ("jump", 1, -3 * unit, 6 * unit)):
        if 0 <= a + da <= wide and -wide <= b + db <= 0: yield (name, k), (a + da, b + db, c)
@lru_cache(None)
def wins(at): return any(not wins(to) for _, to in moves(at))
reached, todo = {start}, [start]
while todo:
    for _, to in moves(todo.pop()):
        if to not in reached: reached.add(to); todo.append(to)
spec = GameSpec("composed motion", (Variable("a", start[0], 0, wide), Variable("b", start[1], -wide, 0), Variable("fixed", 2, 0, wide)),
                (Move("slide", {"a": -unit, "b": 2 * unit}, (1, 3)), Move("jump", {"a": -3 * unit, "b": 6 * unit})))
solved, seconds = timed(solve_game, spec)
row("a wide board where few places can be reached", f"more than 10^{len(str(spec.size())) - 1} places, {len(reached)} reached",
    solved.positions_examined == len(reached) and solved.first_player_wins == wins(start) and set(solved.losing_positions) == {at for at in reached if not wins(at)}
    and set(solved.winning_moves) == {m for m, to in moves(start) if not wins(to)}, seconds, positions_examined=solved.positions_examined)


# 4. Three choices in turn from long lists: most, least, most.
def three(qs, as_, cs):
    names = ("quantity", "adjustment", "incidental")
    payoff = OpenFloorProgram.from_expression(MINUS(N(13), PLUS(TIMES(V(names[0]), N(-2)), V(names[1]))), names)
    return solve_factored_floor_game((FloorDecision(names[0], "max", qs), FloorDecision(names[1], "min", as_), FloorDecision(names[2], "max", cs)), payoff,
                                     max_table_entries=3, fuel=200)
for qs, as_, cs in ((range(-7, 60, 7), range(-31, 20, 3), range(-30, 40, 13)), (range(-7, 10 ** 36, 7), range(-10 ** 32, 20, 3), range(-30, 10 ** 33, 13))):
    solved, seconds = timed(three, qs, as_, cs)
    small = qs.stop < 100
    # the payoff is 13 + 2q - a: it rises with the first choice, falls with the second, and the third is not in it
    many = lambda r: (r.stop - r.start + r.step - 1) // r.step
    last = lambda r: r.start + r.step * (many(r) - 1)
    value = max(min(max(13 + 2 * q - a for _ in cs) for a in as_) for q in qs) if small else 13 + 2 * last(qs) - last(as_)
    n = many(qs) * many(as_) * many(cs)
    row("three choices in turn", f"{n} ways to play" if small else f"about 10^{len(str(n)) - 1} ways to play", solved.value == value and solved.possible_sequences == n, seconds,
        payoff_evaluations=solved.payoff_evaluations, work=solved.work)


# 5. Seventy-five rounds of an offer and a reply.
def rounds(n):
    pairs = tuple((f"offer{i}", f"response{i}") for i in range(n)); scope = tuple(x for p in pairs for x in p)
    rewards = [IF(SAME(V(o), N(1)), MINUS(N(3), V(r)), V(r)) for o, r in pairs]
    decisions = [FloorDecision(x, "max" if x.startswith("offer") else "min", (0, 1)) for x in scope]
    return solve_factored_floor_game(decisions, OpenFloorProgram.from_expression(reduce(PLUS, rewards), scope), max_table_entries=230, fuel=10_000)
def played(n, so_far=()):
    if len(so_far) == 2 * n: return sum(3 - r if o == 1 else r for o, r in zip(so_far[::2], so_far[1::2]))
    return (max if len(so_far) % 2 == 0 else min)(played(n, (*so_far, x)) for x in (0, 1))
one = max(min(3 - r if o == 1 else r for r in (0, 1)) for o in (0, 1))
for n in (1, 4, 75):
    solved, seconds = timed(rounds, n)
    row(f"{n} rounds of offer and reply", f"4^{n} ways to play", solved.value == (played(n) if n < 6 else n * one) and solved.possible_sequences == 4 ** n, seconds,
        payoff_evaluations=solved.payoff_evaluations, value=int(solved.value))

json.dump({"date": time.strftime("%Y-%m-%d %H:%M %Z"), "rows": rows}, open(sys.argv[2], "w"), indent=1)
for r in rows: print("RIGHT" if r["right"] else "NOT  ", r["case"], "|", r["size"], "|", r["seconds"], {k: v for k, v in r.items() if k not in ("case", "size", "right", "seconds")})
