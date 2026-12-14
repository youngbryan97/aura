"""Her ways of thinking are hers to turn to in the middle of anything, and what an engine says is true.

On 29 November 2026 no way of thinking was registered for her to turn to. Bryan: "any intellectual thinking and
pursuits should also be able to invoke anything". Every problem here is made up, and run as she would run it: in a
process of its own.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from core.cognition import her_ways_of_thinking as thinking
from core.cognition import invoking_herself as invoking
from core.cognition import worked_apart as apart
from core.cognition.invoking_herself import Concern

pytestmark = pytest.mark.unit

RAIN = [{"letter": "r", "says": "it rained"}, {"letter": "w", "says": "the ground is wet"}]


def _works(engine, given, *, within_s=30.0):
    """What the engine's own process says of ``given``; None where it is none of its kind or was ended."""
    done = subprocess.run([sys.executable, "-m", apart._MODULE], cwd=apart._ROOT, capture_output=True, text=True, timeout=within_s + 20,
                          input=json.dumps({"engine": engine, "given": {**given, "within_s": within_s}}))
    line = next((line for line in done.stdout.splitlines() if line.startswith(apart._ANSWER)), "")
    return (json.loads(line[len(apart._ANSWER):]) if line else {"ended": done.returncode})


@pytest.mark.parametrize(("engine", "given", "answer"), [
    ("mathematics", {"do": "value", "expression": "17*23 + 4"}, "395"),
    ("mathematics", {"do": "solve", "expression": "x**2 - 5*x + 6 = 0", "unknown": "x"}, "[2, 3]"),
    ("mathematics", {"do": "simplify", "expression": "(x**2 - 1)/(x - 1)"}, "x + 1"),
    ("mathematics", {"do": "differentiate", "expression": "x**3", "unknown": "x"}, "3*x**2"),
    ("mathematics", {"do": "integrate", "expression": "2*x*cos(x**2)", "unknown": "x"}, "sin(x**2) + C"),
    ("inequalities", {"premises": ["x <= 3", "y <= 4"], "goal": "x + y <= 7"}, "it follows"),
    ("logic", {"letters": RAIN, "premises": ["r -> w", "r"], "goal": "w"}, "it follows"),
    ("how sure", {"expression": "a * b", "inputs": [{"name": "a", "value": 10, "plus_or_minus": 0.1},
                                                   {"name": "b", "value": 2, "plus_or_minus": 0.1}]},
     "20 ± 1.0198, most of it from b"),
    ("mathematics", {"do": "sum", "expression": "k**2", "unknown": "k", "first": 1, "last": "n"}, "n*(n + 1)*(2*n + 1)/6"),
    ("mathematics", {"do": "sum", "expression": "k", "unknown": "k", "first": 1, "last": "1000000000000"}, "500000000000500000000000"),
    ("total", {"total": 10 ** 15, "in_order": False, "pieces": [{"name": "one", "size": 1}, {"name": "two", "size": 2, "at_most": 9}]}, "10"),
    ("sequence", {"first_terms": [1, 1], "times_those_before": [1, 1], "numbered_from": 1, "wanted": 30}, "832040"),
    ("sequence", {"first_terms": [1, 1], "times_those_before": [1, 1], "numbered_from": 1, "wanted": 1500 * 10 ** 9 + 12, "remainder_by": 1000}, "144"),
    ("how many", {"name": "n", "rule": "n % 3 == 0 or n % 5 == 0", "first": 1, "last": 15 * 10 ** 12}, str(7 * 10 ** 12)),
    ("quantity", {"value": 90, "unit": "km/h", "to": "m/s"}, "25 m/s"),
    ("quantity", {"value": 100, "unit": "degC", "to": "K"}, "373.15 K"),
    ("quantity", {"value": 3, "unit": "kg", "to": "m"}, "it cannot be: they measure different things"),
])
def test_an_engine_works_out_what_is_known(engine, given, answer):
    assert _works(engine, given)["answer"] == answer


def test_that_something_does_not_follow_is_said_only_with_a_case_that_shows_it():
    short = _works("inequalities", {"premises": ["x > 2"], "goal": "x >= 3"})
    assert short["answer"] == "it does not follow" and "x = 5/2" in short["how"]
    bad = _works("logic", {"letters": RAIN, "premises": ["r -> w", "w"], "goal": "r"})
    assert bad["answer"] == "it does not follow"
    assert '"it rained" false' in bad["how"] and '"the ground is wet" true' in bad["how"]


def test_a_search_that_ran_out_of_room_is_never_told_as_an_answer():
    """This follows, and has more unknowns than the search goes through, which says the same as where nothing does."""
    from core.reasoning.linear_arithmetic import prove_linear

    limits, total = [f"x{i} <= {i}" for i in range(70)], " + ".join(f"x{i}" for i in range(70))
    assert not prove_linear(limits, f"{total} <= 2415").provable
    assert "answer" not in _works("inequalities", {"premises": limits, "goal": f"{total} <= 2415"})
    assert _works("inequalities", {"premises": limits, "goal": f"{total} <= 2414"})["answer"] == "it does not follow"


def test_claims_that_cannot_all_be_so_are_found_and_those_that_can_come_with_a_case():
    letters = [*RAIN, {"letter": "t", "says": "it is Tuesday"}]
    cannot = _works("together", {"letters": letters, "claims": ["r -> w", "r", "~w", "t"]})
    assert cannot["answer"].startswith("they cannot all be so")
    kernel = cannot["evidence"]["kernel"]
    assert kernel["verified"] and set(kernel["used_premises"]) == {"(r → w)", "r", "¬w"}
    can = _works("together", {"letters": RAIN, "claims": ["r -> w", "~r"]})
    assert can["answer"] == "they can all be so" and '"it rained" false' in can["how"]


@pytest.mark.parametrize(("engine", "given"), [
    ("logic", {"letters": RAIN, "premises": ["r"], "goal": "r"}),
    ("together", {"letters": RAIN, "claims": ["r", "~r"]}),
])
@pytest.mark.parametrize("certificate_present", (False, True))
def test_a_proof_search_cannot_settle_work_without_a_matching_certificate(monkeypatch, engine, given, certificate_present):
    from dataclasses import replace

    from core.reasoning import natural_deduction
    from core.understanding.carriers.turning_to_herself import _came_back

    prove = natural_deduction.prove
    unrelated = natural_deduction.prove_text(["w"], "w").certificate
    assert unrelated is not None
    certificate = unrelated if certificate_present else None

    def unchecked(premises, goal):
        return replace(prove(premises, goal), certificate=certificate)

    monkeypatch.setattr(natural_deduction, "prove", unchecked)
    found = apart.Worked(engine, *apart.ENGINES[engine](given))

    assert found.evidence["status"] == "unresolved"
    assert found.evidence["reason"] == ("rejected_certificate" if certificate_present else "missing_certificate")
    assert not found.established
    assert _came_back(found) == (False, str(found))


def _pile(size, *, moves=None, **changed):
    return {"numbers": [{"name": "pile", "starts": size, "least": 0, "most": size}], "stuck_loses": True,
            "moves": moves or [{"name": "take", "changes": [{"number": "pile", "by": -1}], "fewest": 1, "most": 3}], **changed}


UP_AND_DOWN = [{"name": name, "changes": [{"number": "pile", "by": by}], "fewest": 1, "most": 1} for name, by in (("up", 1), ("down", -1))]


@pytest.mark.parametrize(("given", "answer", "how"), [
    (_pile(21), "the first player wins, by take", "positions that can be reached were gone through"),
    (_pile(10 ** 15 + 2), "the first player wins, by take 2 times over", "Sprague and Grundy"),
    (_pile(10 ** 15), "the second player wins", "division by 4"),
    (_pile(5, stuck_loses=False), "the second player wins", "positions"),
    (_pile(3, moves=UP_AND_DOWN), "neither can force a win", "back from where it ends"),
])
def test_a_game_is_decided_from_its_rules_and_says_the_rules_it_used(given, answer, how):
    came = _works("game", given)
    assert came["answer"] == answer and how in came["how"]
    assert f"pile = {given['numbers'][0]['starts']}" in came["asked"] and "who cannot move" in came["asked"]


@pytest.mark.parametrize("given", [
    _pile(21, numbers=[{"name": "pile", "starts": 30, "least": 0, "most": 21}]),
    _pile(21, numbers=[{"name": "pile", "starts": 2, "least": 0, "most": 3}] * 2),
    _pile(21, moves=[{"name": "take", "changes": [{"number": "coins", "by": -1}], "fewest": 1, "most": 3}]),
    _pile(21, moves=[{"name": "take", "changes": [{"number": "pile", "by": -1}] * 2, "fewest": 1, "most": 3}]),
    _pile(21, moves=[{"name": "take", "changes": [], "fewest": 1, "most": 3}]),
])
def test_rules_that_make_no_sense_are_refused_and_never_put_right(given):
    assert set(_works("game", given)) == {"none"}


def test_what_was_asked_is_told_with_what_each_letter_stands_for():
    asked = _works("logic", {"letters": RAIN, "premises": ["r -> w"], "goal": "w"})["asked"]
    assert "r: it rained" in asked and "w: the ground is wet" in asked
    assert "answer" not in _works("logic", {"letters": RAIN[:1], "premises": ["r -> w"], "goal": "r"}), "w stands for nothing"


@pytest.mark.parametrize(("engine", "given"), [
    ("mathematics", {"do": "value", "expression": "__import__('os').getcwd()"}),
    ("mathematics", {"do": "value", "expression": "9**9**9"}),
    ("grid", {"text": "I had toast this morning."}),
    ("how many", {"name": "toast", "rule": "toast % 3", "first": 1, "last": 9}),
    ("sequence", {"first_terms": [1], "times_those_before": [1, 1], "numbered_from": 1, "wanted": 9}),
    ("total", {"total": 9, "in_order": True, "pieces": [{"name": "toast", "size": 1, "at_most": 2}]}),
    ("arrangement", {"unknowns": [{"name": "toast", "says": "toast", "values": [1]}], "rules": ["__import__('os')"]}),
])
def test_what_is_none_of_its_kind_comes_to_nothing_and_is_not_repeated(engine, given):
    came = _works(engine, given)
    assert set(came) == {"none"} and "toast" not in json.dumps(came)


def _seats(rules, *, seats=5):
    return {"unknowns": [{"name": name, "says": f"the seat {name} is in, from the left", "values": list(range(1, seats + 1))}
                         for name in ("ana", "ben", "cara", "dev", "eli")],
            "rules": rules, "all_different": [["ana", "ben", "cara", "dev", "eli"]]}


#: Each rule as it is given to her, and what it means, so that what she is held to is not read from the same words.
MEANS = {
    "ana == 1": lambda one: one["ana"] == 1,
    "ben == ana + 1": lambda one: one["ben"] == one["ana"] + 1,
    "cara == ben + 1": lambda one: one["cara"] == one["ben"] + 1,
    "dev < eli": lambda one: one["dev"] < one["eli"],
    "ana < ben": lambda one: one["ana"] < one["ben"],
    "ben < ana": lambda one: one["ben"] < one["ana"],
    "abs(ana - ben) == 1": lambda one: one["ana"] - one["ben"] in {1, -1},
    "not (cara == 3)": lambda one: one["cara"] != 3,
    "dev == 1 or dev == 5": lambda one: one["dev"] in {1, 5},
    "eli > dev": lambda one: one["dev"] < one["eli"],
}


@pytest.mark.parametrize("rules", [
    ["ana == 1", "ben == ana + 1", "cara == ben + 1", "dev < eli"], ["ana == 1", "ben == ana + 1"],
    ["ana < ben", "ben < ana"], ["abs(ana - ben) == 1", "not (cara == 3)", "dev == 1 or dev == 5", "eli > dev"],
])
def test_what_fits_every_rule_is_what_going_through_every_arrangement_finds(rules):
    names = ("ana", "ben", "cara", "dev", "eli")
    by_hand = [dict(zip(names, seats, strict=True)) for seats in itertools.permutations(range(1, 6))]
    by_hand = [one for one in by_hand if all(MEANS[rule](one) for rule in rules)]
    came = _works("arrangement", _seats(rules))
    told = [", ".join(f"{name} = {one[name]}" for name in names) for one in by_hand]
    if not told:
        assert came["answer"] == "nothing does"
    elif len(told) == 1:
        assert came["answer"] == told[0] and "the only one" in came["how"]
    else:
        assert came["answer"].startswith("more than one does") and sum(one in came["answer"] for one in told) == 2


def test_an_arrangement_says_what_each_unknown_stands_for():
    assert "ana: the seat ana is in, from the left" in _works("arrangement", _seats(["ana == 1"]))["asked"]


def _pigeons(n=9):
    """That n pigeons sit in fewer holes, one to a hole: false, and slower to show by far with each pigeon."""
    name, holes = (lambda p, h: f"{chr(97 + p)}{h}"), range(n - 1)
    claims = [" | ".join(name(p, h) for h in holes) for p in range(n)]
    claims += [f"~({name(p, h)} & {name(q, h)})" for h in holes for p, q in itertools.combinations(range(n), 2)]
    return {"letters": [{"letter": name(p, h), "says": f"{p} is in {h}"} for p in range(n) for h in holes], "claims": claims}


def test_a_problem_too_hard_for_its_time_ends_itself_though_nothing_waits_for_it():
    began = time.monotonic()
    came = _works("together", _pigeons(), within_s=2.0)
    assert came.get("ended", 0) != 0 and time.monotonic() - began < 15.0


def test_one_that_takes_more_memory_than_it_may_ends_itself():
    hungry = ("from core.cognition import worked_apart as apart\napart.MOST_BYTES = 120 << 20\napart._hold_it(60.0)\n"
              "import time\nheld = []\nwhile True:\n    held.append(bytearray(b'x') * (8 << 20))\n    time.sleep(0.01)\n")
    assert subprocess.run([sys.executable, "-c", hungry], cwd=apart._ROOT, timeout=60).returncode == 3


def test_a_problem_goes_in_by_its_input_and_never_on_its_command_line(monkeypatch):
    from core.runtime import subprocess_gateway

    seen = {}

    class Gateway:
        async def run_async(self, argv, **how):
            seen.update(argv=argv, **how)
            return SimpleNamespace(returncode=0, stdout="starting\n" + apart._ANSWER + json.dumps({"asked": "a", "answer": "b", "how": "c"}) + "\n")

    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", Gateway)
    came = asyncio.run(apart.worked_apart("grid", {"text": "the blue gate"}, within_s=5.0))
    assert str(came) == "a: b (c)" and seen["timeout"] == 5.0
    assert "blue gate" in seen["input"] and "blue gate" not in json.dumps(seen["argv"])
    # All it starts is this module in her own interpreter, with no shell and nothing of the GPU's.
    assert seen["argv"] == [sys.executable, "-m", "core.cognition.worked_apart"]
    assert seen["accelerator_capability"] == "none" and seen["source"] == "cognition.worked_apart" and "shell" not in seen
    assert asyncio.run(apart.worked_apart("no such engine", {}, within_s=5.0)) is None


def test_worked_out_as_she_would_have_it_done():
    came = asyncio.run(apart.worked_apart("quantity", {"value": 90, "unit": "km/h", "to": "m/s"}, within_s=30.0))
    assert came is not None and came.answer == "25 m/s"


@pytest.mark.asyncio
async def test_observed_body_state_defers_own_time_but_preserves_foreground_exact_work(monkeypatch, tmp_path):
    from core.runtime import service_access
    from core.runtime.control_plane import PressureSnapshot, ResourceAdmissionController
    from core.runtime.receipts import ReceiptStore
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    pressure = PressureSnapshot(memory_percent=42.0, allostatic_deferral="conserving on a measured memory trajectory")
    controller = ResourceAdmissionController(pressure_provider=lambda: pressure, receipt_store=ReceiptStore(tmp_path))
    monkeypatch.setattr(service_access, "optional_service", lambda name: controller)
    time_allowed = []

    async def compute(engine, given, *, within_s):
        time_allowed.append(within_s)
        assert len(controller.status()["active_leases"]) == 1
        return apart.Worked(engine, "6 * 7", "42", "exact")

    monkeypatch.setattr(apart, "_run_worker", compute)
    given = {"do": "value", "expression": "6 * 7"}
    own_work = await apart.worked_apart("mathematics", given, within_s=4)
    assert isinstance(own_work, apart.DeferredWork)
    assert own_work.admission["reason"] == "allostatic_conservation"
    assert own_work.admission["pressure"]["allostatic_deferral"] == pressure.allostatic_deferral
    assert time_allowed == []

    with bind_turn(TurnOutcome(origin="user_chat")):
        foreground = await apart.worked_apart("mathematics", given, within_s=4)
        assert foreground.answer == "42"
    assert 0 < time_allowed[0] < 4
    assert controller.status()["active_leases"] == []


@pytest.mark.asyncio
async def test_cancelled_exact_work_releases_specialist_capacity(monkeypatch, tmp_path):
    from core.runtime import service_access
    from core.runtime.control_plane import PressureSnapshot, ResourceAdmissionController
    from core.runtime.receipts import ReceiptStore

    controller = ResourceAdmissionController(
        pressure_provider=lambda: PressureSnapshot(memory_percent=42.0), receipt_store=ReceiptStore(tmp_path),
    )
    monkeypatch.setattr(service_access, "optional_service", lambda name: controller)
    working = asyncio.Event()

    async def compute(engine, given, *, within_s):
        working.set()
        await asyncio.Future()

    monkeypatch.setattr(apart, "_run_worker", compute)
    first = asyncio.create_task(apart.worked_apart("grid", {}, within_s=4))
    await asyncio.wait_for(working.wait(), timeout=2)
    second = await apart.worked_apart("game", {}, within_s=4)
    assert isinstance(second, apart.DeferredWork)
    assert second.admission["reason"] == "resource_busy"
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert controller.status()["active_leases"] == []


@pytest.mark.asyncio
async def test_a_resource_deferral_does_not_teach_that_a_specialist_succeeded_or_failed(monkeypatch, tmp_path):
    from core.runtime import service_access
    from core.runtime.control_plane import PressureSnapshot, ResourceAdmissionController
    from core.runtime.receipts import ReceiptStore

    controller = ResourceAdmissionController(
        pressure_provider=lambda: PressureSnapshot(allostatic_deferral="observed resource pressure"),
        receipt_store=ReceiptStore(tmp_path),
    )
    monkeypatch.setattr(service_access, "optional_service", lambda name: controller)

    async def select(concern, *args, **kwargs):
        way = next(way for way in invoking.her_ways(concern) if way.backend == "quantity")
        return way, SimpleNamespace(asked=SimpleNamespace(situation={}))

    def was_not_measured(*args, **kwargs):
        pytest.fail("a deferred invocation furnished no performance evidence")

    monkeypatch.setattr(invoking, "considered", select)
    monkeypatch.setattr(invoking, "_chance_in_time", lambda *args, **kwargs: 0.8)
    monkeypatch.setattr(invoking, "_note_timing", was_not_measured)
    monkeypatch.setattr(invoking, "_note_came", was_not_measured)
    concern = Concern("convert a physical quantity", "exact reasoning", problems={
        "quantity": {"value": 90, "unit": "km/h", "to": "m/s"},
    })

    invocation = await invoking.invoked(concern)
    assert invocation.found is None
    assert invocation.deferral["reason"] == "allostatic_conservation"
    invoking.came_of(invocation, False)


@pytest.mark.asyncio
async def test_foreground_proof_takes_capacity_after_the_background_worker_exits(monkeypatch, tmp_path):
    from core.runtime import service_access
    from core.runtime.control_plane import PressureSnapshot, ResourceAdmissionController
    from core.runtime.receipts import ReceiptStore
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    controller = ResourceAdmissionController(
        pressure_provider=PressureSnapshot, receipt_store=ReceiptStore(tmp_path),
    )
    monkeypatch.setattr(service_access, "optional_service", lambda name: controller)
    working = asyncio.Event()
    reaped = asyncio.Event()

    async def compute(engine, given, *, within_s):
        if given["foreground"]:
            assert reaped.is_set()
            return apart.Worked(engine, "6 * 7", "42", "exact")
        working.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            reaped.set()

    monkeypatch.setattr(apart, "_run_worker", compute)
    background = asyncio.create_task(apart.worked_apart("grid", {"foreground": False}, within_s=4))
    await asyncio.wait_for(working.wait(), timeout=2)
    with bind_turn(TurnOutcome(origin="user_chat")):
        foreground = await apart.worked_apart("mathematics", {"foreground": True}, within_s=4)
    assert foreground.answer == "42"
    yielded = await background
    assert isinstance(yielded, apart.DeferredWork)
    assert yielded.admission["outcome"] == "preempted"
    assert controller.status()["active_leases"] == []


def test_they_are_among_her_ways_whatever_she_is_doing(monkeypatch):
    monkeypatch.setattr(invoking, "_engine", lambda: None)
    for task in ("a conversation", "a game", "something nobody has thought of"):
        offered = {way.name: way.what_for for way in invoking.her_ways(Concern("anything", "a thought", task))}
        assert {"working out mathematics exactly", "checking whether it follows", "solving a game of moves",
                "counting the ways to make a total", "working out a far term of a sequence", "counting the numbers that fit a rule",
                "converting a quantity"} <= set(offered)
        assert {"reasoning it through and checking it", "deliberating on it"}.isdisjoint(offered)
        assert all(offered.values())


def test_unstructured_solver_prose_does_not_ask_the_model_to_fill_inputs(monkeypatch):
    from core.rebuilding import her_model

    async def unexpected(*args, **kwargs):
        pytest.fail("Unresolved prose reached a solver or the language model")

    monkeypatch.setattr(her_model, "ask_her_model", unexpected)
    monkeypatch.setattr(thinking, "worked_apart", unexpected)
    concern = Concern("how many is two and two", "a thought", "anything", has_s=7.0)
    assert asyncio.run(thinking.mathematics(concern)) is None
    assert asyncio.run(thinking.logic(concern)) is None


@pytest.mark.parametrize(("way", "engine", "put"), [
    (thinking.total, "total", {"total": 12, "pieces": [{"name": "two", "size": 2}, {"name": "five", "size": 5, "at_most": 1}]}),
    (thinking.sequence, "sequence", {"first_terms": [1, 1], "times_those_before": [1, 1], "wanted": 12}),
    (thinking.how_many, "how many", {"rule": "n % 4 == 1", "first": 1, "last": 100}),
])
def test_what_she_has_put_to_an_engine_is_what_it_takes(monkeypatch, way, engine, put):
    """Runtime-supplied problems use each solver's real input and computation."""
    from core.rebuilding import her_model

    given = {}

    async def unexpected(*args, **kwargs):
        pytest.fail("A typed problem consulted the language model")

    async def apart_(asked_of, form, *, within_s):
        given.update(engine=asked_of, form=dict(form))
        return "worked out"

    monkeypatch.setattr(her_model, "ask_her_model", unexpected)
    monkeypatch.setattr(thinking, "worked_apart", apart_)
    backed = Concern("in words", "a thought", "anything", has_s=7.0, problems={engine: put})
    assert asyncio.run(way(backed)) == "worked out"
    invalid = Concern("in words", "a thought", problems={engine: {**put, "unknown_input": True}})
    assert asyncio.run(way(invalid)) is None
    assert given["engine"] == engine and "answer" in _works(engine, given["form"])


def test_a_game_is_worked_out_only_where_it_is_given_in_form_and_her_model_never_writes_its_rules(monkeypatch):
    """LIVE 30 November 2026 a hard decision at chess was put to her model to write as a game of numbers for 45 s of
    her turn. A game she plays holds its own rules; one given in the engine's form is worked out as it is."""
    from core.rebuilding import her_model

    worked = []

    async def apart_(engine, put, *, within_s):
        worked.append((engine, dict(put)))
        return "worked out"

    async def never(*_args, **_how):
        raise AssertionError("her model was asked to write a game's rules")

    monkeypatch.setattr(thinking, "worked_apart", apart_)
    monkeypatch.setattr(her_model, "ask_her_model", never)
    hard = Concern("her look at what she is to decide is unsteady", "a hard decision", "a game on a board", has_s=9.0)
    assert asyncio.run(thinking.game(hard)) is None and worked == []
    given = Concern("a pile", "a thought", "a game", has_s=9.0, problems={"game": _pile(21)})
    assert asyncio.run(thinking.game(given)) == "worked out"
    assert worked == [("game", _pile(21))]


@pytest.mark.parametrize(("what", "problems", "given"), [
    ("anything at all", {"mathematics": {"do": "value", "expression": "6*7"}}, {"do": "value", "expression": "6*7"}),
    (" 17*23 + 4 ", {}, {"do": "value", "expression": "17*23 + 4"}),
    ("x^2 - 5*x + 6 = 0", {}, {"do": "solve", "expression": "x^2 - 5*x + 6 = 0", "unknown": "x"}),
])
def test_what_is_held_or_written_as_a_problem_goes_to_its_engine_and_no_model_is_asked(monkeypatch, what, problems, given):
    """Bryan, 29 November 2026: "the less we can put on the model the better as a general rule"."""
    from core.rebuilding import her_model

    worked = []

    async def apart_(engine, put, *, within_s):
        worked.append((engine, dict(put)))
        return "worked out"

    async def never(*_args, **_how):
        raise AssertionError("her model was asked for what was already a problem")

    monkeypatch.setattr(thinking, "worked_apart", apart_)
    monkeypatch.setattr(her_model, "ask_her_model", never)
    assert asyncio.run(thinking.mathematics(Concern(what, "a thought", "anything", problems=problems))) == "worked out"
    assert worked and len(worked) == 1 and worked[0][0] == "mathematics"
    assert {field: worked[0][1][field] for field in given} == given


@pytest.mark.parametrize("words", ["toast", "well-known", "42", "x + y", "x = y", "what is 2 + 2?", "a = b = c", "", "2 == 2"])
def test_words_and_what_leaves_open_what_is_asked_are_not_read_as_a_problem(words):
    assert thinking._written_as_mathematics(words) is None


def test_her_deliberation_gives_way_to_somebody_waiting(monkeypatch):
    from core.brain import deep_deliberation

    asked = {}

    class Deliberation:
        async def deliberate(self, question, context, **how):
            asked.update(question=question, **how)
            return SimpleNamespace(answer="  an answer ")

    monkeypatch.setattr(deep_deliberation, "get_deep_deliberation", Deliberation)
    came = asyncio.run(thinking.deliberated(Concern("a question", "a thought", "anything", has_s=9.0)))
    assert asked == {"question": "a question", "timeout_s": 9.0, "foreground_request": False}
    assert came == thinking.Advised("an answer") and str(came) == "advice from her model: an answer"


def test_what_her_reasoning_says_is_her_models_advice_and_not_something_worked_out(monkeypatch):
    """Bryan, 29 November 2026: "the model should be a consultant"."""
    from core.agency import her_reasoning

    made = {}

    def reasoning(**how):
        made.update(how)

        async def think(question, context):
            made.update(question=question, context=context)
            return "an answer"
        return think

    monkeypatch.setattr(her_reasoning, "her_reasoning", reasoning)
    came = asyncio.run(thinking.reasoned_through(Concern("a question", "a thought", "a game", has_s=9.0)))
    assert isinstance(came, thinking.Advised) and not isinstance(came, apart.Worked)
    assert str(came) == "advice from her model: an answer"
    assert made == {"time_budget_s": 9.0, "origin": "invoking_herself", "question": "a question",
                    "context": ["What she is doing: a game"]}


@pytest.mark.parametrize(("problem", "engine", "way"), [
    ({"value": 90, "unit": "km/h", "to": "m/s"}, "quantity", "converting a quantity"),
    ({"letters": RAIN, "premises": ["r -> w", "r"], "goal": "w"}, "logic", "checking whether it follows"),
    ({"first_terms": [1, 1], "times_those_before": [1, 1], "wanted": 9}, "sequence", "working out a far term of a sequence"),
])
def test_a_native_solver_can_offer_itself_without_a_semantic_router(monkeypatch, problem, engine, way):
    monkeypatch.setattr(invoking, "_engine", lambda: None)
    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda _texts: [])
    concern = Concern("Here is the problem", "exact reasoning", problems={engine: problem})
    chosen, heard = asyncio.run(invoking.considered(concern))
    assert heard.asked.options == (way,)
    assert chosen.name == way
    assert any(a.faculty == "a native solver has the problem" for a in heard.answers)


def test_a_bound_undertaking_cannot_substitute_an_unbound_way(monkeypatch):
    from core.cognition import a_decision_asked_of_her_mind as mind

    async def forbidden(*args, **kwargs):
        pytest.fail("Another faculty cannot replace a bound call.")

    alternative = invoking.AWay("alternative", "another way", forbidden)
    monkeypatch.setattr(invoking, "available_ways", lambda *_: ([alternative], {}))
    monkeypatch.setattr(mind, "ask_her_mind", forbidden)
    concern = Concern("Use the supplied capability", "specific request",
                      skill_arguments={"original": {}})

    assert asyncio.run(invoking.considered(concern)) == (None, None)


def test_one_broken_eligibility_probe_cannot_hide_a_ready_native_solver(monkeypatch):
    from core.runtime import errors

    called, faults = [], []
    monkeypatch.setattr(invoking, "_engine", lambda: None)
    monkeypatch.setattr(errors, "record_degradation", lambda *a, **kw: faults.append(kw["extra"]["way"]))
    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda _texts: [])

    def unread(_concern):
        raise OSError("missing input provider")

    async def should_not_run(_concern):
        pytest.fail("A way with unreadable availability was invoked")

    async def evaluate(engine, given, **kwargs):
        called.append((engine, given["wanted"]))
        return {"value": 34}

    monkeypatch.setattr(thinking, "worked_apart", evaluate)
    broken = invoking.AWay("unavailable way", "read a missing file", should_not_run, available=unread)
    concern = Concern("Here is a typed sequence problem", "exact reasoning",
                      problems={"sequence": {"first_terms": [1, 1], "times_those_before": [1, 1], "wanted": 9}})

    result = asyncio.run(invoking.invoked(concern, offered=(broken,)))
    assert result is not None and result.way == "working out a far term of a sequence"
    assert result.found == {"value": 34}
    assert called == [("sequence", 9)] and faults == ["unavailable way"]
