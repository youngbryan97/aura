"""The whole-of-her arm of G12: which requests it asks, and what counts as a reply that broke."""
from __future__ import annotations

import json
from argparse import Namespace

import pytest

from tools import run_g12_whole as arm

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _a_cool_host(monkeypatch) -> None:
    """How warm the machine is that runs these is no part of them: on a warm one, every question asked here was rested before."""
    monkeypatch.setattr(arm, "held_back_for_heat", lambda: 0)


def _cases(n: int) -> list[dict[str, object]]:
    return [{"benchmark": benchmark, "id": f"{benchmark}-{at}", "group": f"task {at % 5}", "truth": "4", "request": f"{at}?"}
            for benchmark in ("math500", "ifbench", "bbeh") for at in range(n)]


def test_a_shorter_run_is_the_start_of_a_longer_one() -> None:
    cases = _cases(60)
    longer = arm.chosen(cases, math=20, ifbench=20, bbeh_per_task=3)
    shorter = arm.chosen(list(reversed(cases)), math=10, ifbench=10, bbeh_per_task=1)
    assert [case for case in longer if case in shorter] == shorter
    assert len(longer) == 20 + 20 + 3 * 5 and len({case["group"] for case in shorter if case["benchmark"] == "bbeh"}) == 5


ANSWERED = {"http_status": 200, "status": "cognitive_engine", "response": "The answer is 4.", "response_confidence": "high",
            "live_turn_contract": {"generation_stop_reason": "eos"}}


@pytest.mark.parametrize("payload", [
    ANSWERED, {**ANSWERED, "response_confidence": "degraded"}, {**ANSWERED, "live_turn_contract": None},
    # Settled by a solver: no generation, so there is no way for one to have stopped.
    {**ANSWERED, "live_turn_contract": {"foreground_model_generation_consumed": False}},
])
def test_an_answer_stands_whatever_it_says(payload: dict[str, object]) -> None:
    assert arm.what_broke(payload) == ""


@pytest.mark.parametrize("change", [
    {"error": "TimeoutError: no reply in the time she was given"}, {"http_status": 503}, {"response": "  "},
    {"response_confidence": "fallback", "status": "cognitive_engine_fallback_ladder"},
    {"live_turn_contract": {"surface": [{"generation_stop_reason": "deadline_exceeded"}]}},
    {"live_turn_contract": {"foreground_model_generation_consumed": True}},
    # LIVE 23 December 2026: a search of the web was empty. Her library's unsure passage was sent, and her model was never asked.
    {"status": "supporting_evidence_delivered", "response_confidence": "observed"}, {"status": "supporting_computation_unresolved"},
    # LIVE 23 December 2026: something to be written was taken for a picture, and she asked whether she might paint it.
    {"status": "bound_operation_group_observed", "response_confidence": "observed", "approval": {"required": True}},
    # The same day: something to be written was taken for work on the screen, and for a program to be built later.
    {"status": "approval_required", "response_confidence": "observed"}, {"status": "work_admitted", "response_confidence": "observed"},
    # LIVE 25 December 2026: a story was taken for work on the desktop, and what was sent was that it had been refused.
    {"status": "desktop_objective_failed", "delivery_state": "failed"},
])
def test_a_reply_that_is_no_answer_of_hers_broke(change: dict[str, object]) -> None:
    assert arm.what_broke({**ANSWERED, **change})


def test_a_record_of_hers_sent_in_place_of_her_reply_broke_and_one_sent_beside_it_did_not() -> None:
    from hashlib import sha256

    hers, listed = "First, the odd one is the brick.\n\nThe answer is: C", "2 jobs waiting to run, and nothing else queued:\n- one"
    record = {"delivery_payload_mutation_reason": "recorded_answer_replacement", "pre_mutation_response_sha256": sha256(hers.encode()).hexdigest()}
    # LIVE 24 December 2026: a puzzle was read as a question about her queue, and the list of it was all that was sent.
    assert arm.what_broke({**ANSWERED, "response": listed, "live_turn_contract": record})
    for beside in (f"{listed}\n\n{hers}", f"{hers}\n\n{listed}", hers):
        assert arm.what_broke({**ANSWERED, "response": beside, "live_turn_contract": record}) == ""
    # Another change to the text says nothing of a record sent instead.
    assert arm.what_broke({**ANSWERED, "response": listed, "live_turn_contract": {**record, "delivery_payload_mutation_reason": "terminal_answer_correction"}}) == ""


@pytest.mark.parametrize("sent", [{}, {"response": ""}, {"response_confidence": "fallback"}, {"response": "", "delivery_state": "failed"}])
def test_a_request_that_spent_every_token_is_wrong_and_did_not_break(sent: dict[str, object]) -> None:
    spent = {"receipt": {"generation_stop_reason": "max_tokens", "generated_tokens": 31163, "generation_max_tokens": 31163}}
    assert arm.what_broke({**ANSWERED, "live_turn_contract": spent, **sent}) == ""
    early = {"receipt": {"generation_stop_reason": "max_tokens", "generated_tokens": 900, "generation_max_tokens": 31163}}
    assert arm.what_broke({**ANSWERED, "live_turn_contract": early, **sent}), "stopped with most of her allowance left"
    # LIVE 23 December 2026: her app gave the end of a long answer 566 tokens, she used them, and the answer was withheld.
    her_apps_own = {"receipt": {"generation_stop_reason": "max_tokens", "generated_tokens": 566, "generation_max_tokens": 566}}
    assert arm.what_broke({**ANSWERED, "live_turn_contract": her_apps_own, **sent}), "stopped by a limit of her app's own"


def test_the_record_a_reply_carries_says_how_it_ended() -> None:
    from interface.routes.chat_turn_contract import (
        _build_live_turn_contract_payload_raw_surface_control_receipt as built,
    )

    receipt, _ = built({"live_mind_surface_control_receipt": {"generation_stop_reason": "eos", "ended_by_the_model": True}})
    assert receipt["generation_stop_reason"] == "eos" and receipt["ended_by_the_model"] is True


ASKING = {"math": 0, "ifbench": 0, "bbeh_per_task": 0, "base": "", "commit": "abc", "earlier": [], "ids": None, "again": [],
          "because": "", "stop_after": 3, "at_most": None, "asked_already": 0}


def test_a_copy_is_asked_so_many_and_each_row_says_how_many_it_could_remember(tmp_path, monkeypatch) -> None:
    """LIVE 23 December 2026: what one practice question said was kept as a fact about the person and came with the later ones."""
    cases = [{"benchmark": "math500", "id": str(at), "group": "", "truth": "4", "request": f"{at}?"} for at in range(5)]
    monkeypatch.setattr(arm, "every_request", lambda: cases)
    monkeypatch.setattr(arm, "her_reply", lambda *_: ANSWERED)
    args = {**ASKING, "output": tmp_path, "math": 5, "at_most": 2}
    assert [arm.ask(Namespace(**args)) for _ in range(3)] == [arm.MORE_TO_ASK, arm.MORE_TO_ASK, 0]
    assert arm.ask(Namespace(**args)) == 0, "nothing is left, and nothing is asked twice"
    rows = [json.loads(path.read_text()) for path in (tmp_path / "rows").glob("*.json")]
    assert sorted(row["asked_before_it"] for row in rows) == [0, 0, 0, 1, 1] and len({row["id"] for row in rows}) == 5


def test_only_what_broke_is_asked_again_and_it_is_kept(tmp_path, monkeypatch) -> None:
    replies = {"1?": [{"error": "OSError: refused"}, ANSWERED], "2?": [ANSWERED]}
    cases = [{"benchmark": "math500", "id": at, "group": "", "truth": "4", "request": f"{at}?"} for at in ("1", "2")]
    monkeypatch.setattr(arm, "every_request", lambda: cases)
    monkeypatch.setattr(arm, "her_reply", lambda _base, request, *_: replies[request].pop(0))
    args = Namespace(**{**ASKING, "output": tmp_path, "math": 2})
    assert arm.ask(args) == 0
    with pytest.raises(SystemExit):
        arm.ask(Namespace(**{**vars(args), "again": ["2"], "because": "def"}))
    assert arm.ask(Namespace(**{**vars(args), "again": ["1"], "because": "def"})) == 0
    kept = [json.loads(path.read_text()) for path in (tmp_path / "broken").glob("*.json")]
    assert [(row["id"], row["repaired_by"], bool(row["broke"])) for row in kept] == [("1", "def", True)]
    assert {json.loads(path.read_text())["broke"] for path in (tmp_path / "rows").glob("*.json")} == {""}


def test_what_broke_is_read_from_the_reply_and_not_from_the_mark_it_was_given(tmp_path) -> None:
    row = {"benchmark": "ifbench", "id": "1", "reply": "", "broke": "", "payload": {**ANSWERED, "response": ""}}
    (tmp_path / "1.json").write_text(json.dumps(row))
    assert arm.a_row(tmp_path / "1.json") == {**row, "broke": "nothing was sent"}


@pytest.mark.parametrize(("reply", "truth", "strict", "second"), [
    ("1779\n\n“He died in Hawaii in 1779.”\n\n“James Cook”, offline Wikipedia", "1779", True, True),
    ("He left in 1771.\n\nSo the answer is 1779.", "1779", True, True),
    ("fourteen\n\n“He exhibited fourteen.”\n\n“Robert Adams”", "14", False, True),
    ("Kathy Sykes\n\n“Sykes won.”\n\n“Kohn Award”", "Professor Kathy Sykes", False, True),
    # What she only quotes is no answer of hers, and a date without its day is a shorter answer that leaves a number out.
    ("Town Hall Square\n\n“It stands before the Town Hall in 1998.”\n\n“Raekoja plats”", "1998", False, False),
    ("May 2023\n\n“In May 2023 they left.”\n\n“Hillsong”", "May 10 2023", False, False),
    ("1903–04\n\n“He was its president during 1903–04.”\n\n“William B. Ittner”", "1903 to 1904", False, True),
    ("1903-05", "1903 to 1904", False, False),
    ("2010-12-05", "2010 to 2012", False, False),
    ("", "1779", False, False),
])
def test_a_short_answer_is_read_where_she_puts_it(reply: str, truth: str, strict: bool, second: bool) -> None:
    assert arm.earlier_right("simpleqa", reply, truth) == {"right": strict, "right_on_a_second_reading": second}


@pytest.mark.parametrize(("benchmark", "reply", "truth", "strict", "second"), [
    ("mmlu_pro", "So the answer is (C).", "C", True, True),
    ("mmlu_pro", "So the answer is **(C)**.", "C", False, True),
    ("mmlu_pro", "**Answer:** C", "C", False, True),
    ("mmlu_pro", "The answer is: C", "C", False, True),
    ("mmlu_pro", "It is C, I think.", "C", False, False),
    # The last answer is the one she gives, in either reading, so the second can also take a mark away.
    ("mmlu_pro", "At first the answer is C. Checked again, the answer is **D**.", "C", True, False),
    ("musr", "**ANSWER:** 2", "2", True, True),
    ("musr", "Probably the second one.", "2", False, False),
])
def test_bold_marks_do_not_hide_the_letter_she_gives(benchmark: str, reply: str, truth: str, strict: bool, second: bool) -> None:
    assert arm.earlier_right(benchmark, reply, truth) == {"right": strict, "right_on_a_second_reading": second}


def test_october_is_asked_from_the_half_nobody_opened_unless_its_own_questions_are_named(monkeypatch, tmp_path) -> None:
    halves = {part: [{"id": f"simpleqa:{part}{n}", "request": "?", "truth": "4", "group": "", "benchmark": "simpleqa", "half": part}
                     for n in range(9)] for part in ("development", "test")}
    monkeypatch.setattr(arm, "earlier_requests", lambda names, part: halves[part])
    (tmp_path / "ids").write_text("simpleqa:development3\nsimpleqa:development5\n")
    asking = {"earlier": ["simpleqa=4"], "ids": None}
    assert {case["half"] for case in arm._to_ask(Namespace(**asking))} == {"test"} and len(arm._to_ask(Namespace(**asking))) == 4
    again = arm._to_ask(Namespace(**{**asking, "ids": tmp_path / "ids"}))
    assert {case["id"] for case in again} == {"simpleqa:development3", "simpleqa:development5"}
    (tmp_path / "ids").write_text("simpleqa:test3")
    with pytest.raises(SystemExit):
        arm._to_ask(Namespace(**{**asking, "ids": tmp_path / "ids"}))


def test_a_question_asked_because_it_was_asked_before_is_marked_and_left_out_of_the_score(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(arm, "every_request", lambda: _cases(6))
    named = tmp_path / "ids"
    named.write_text("math500-1\nbbeh-4\n")
    args = Namespace(output=tmp_path, math=2, ifbench=0, bbeh_per_task=0, earlier=[], ids=named)
    asked = arm._to_ask(args)
    assert {case["id"]: case["half"] for case in asked} == {"math500-1": arm.AGAIN, "bbeh-4": arm.AGAIN}
    assert all("half" not in case for case in arm._to_ask(Namespace(**{**vars(args), "ids": None})))
    named.write_text("math500-9")
    with pytest.raises(SystemExit):
        arm._to_ask(args)


def test_a_planning_problem_is_unseen_only_where_it_was_never_asked_and_any_plan_that_works_is_right(monkeypatch, tmp_path):
    """Two blocks to be swapped over. A longer plan than the benchmark's own is as right, and one that breaks a rule is wrong."""
    from outside_bar import planbench

    problems = [{"id": f"blocksworld:{n}", "request": f"problem {n}", "group": "blocksworld", "truth": {"domain": "blocksworld", "instance_id": n}} for n in range(4)]
    monkeypatch.setattr(planbench, "tasks", lambda name: problems)
    kept = tmp_path / "before.json"
    kept.write_text('{"blocksworld": ["blocksworld:1", "blocksworld:3"]}', encoding="utf-8")
    monkeypatch.setattr(arm, "ASKED_BEFORE", kept)
    # A procedure of hers was proven on the third, so it is no more new to her than the two she was asked.
    monkeypatch.setattr("tools.induce_g09_procedures.problems", lambda kind, half: [{"problem": "problem 2"}])
    assert [case["id"] for case in arm.earlier_requests(["blocksworld"], "test")] == ["blocksworld:0"]
    assert [case["id"] for case in arm.earlier_requests(["blocksworld"], "development")] == ["blocksworld:1", "blocksworld:2", "blocksworld:3"]
    monkeypatch.setattr(planbench, "plan_reaches_goal", lambda plan, domain, number: ("stack", "a", "b") in {tuple(step) for step in plan})
    monkeypatch.setattr(planbench, "text_to_plan", lambda text, domain: [tuple(line.split()) for line in text.splitlines() if line.strip()])
    truth = problems[0]["truth"]
    assert arm.earlier_right("blocksworld", "unstack b a\nput-down b\npick-up a\nstack a b\n[PLAN END]", truth) == {"right": True}
    assert arm.earlier_right("blocksworld", "pick-up b\n[PLAN END]", truth) == {"right": False}


def test_the_planning_problems_asked_before_are_the_benchmarks_own():
    import json

    before = json.loads(arm.ASKED_BEFORE.read_text(encoding="utf-8"))
    assert set(before) == set(arm.PLANNING)
    assert all(len(set(ids)) == len(ids) >= 150 and all(one.startswith(f"{name}:") for one in ids) for name, ids in before.items())


def test_the_wait_grows_with_how_slowly_she_has_answered_of_late(tmp_path) -> None:
    (tmp_path / "rows").mkdir()

    def answered(name: str, tokens: int | None, seconds: float, broke: str = "") -> None:
        (tmp_path / "rows" / f"{name}.json").write_text(json.dumps(
            {"broke": broke, "seconds": seconds, "payload": {"live_turn_contract": {"generated_tokens": tokens}}}), encoding="utf-8")

    assert arm.how_long_to_wait(tmp_path) == arm.WILL_WAIT
    answered("quick", 20_000, 1_000)
    assert arm.how_long_to_wait(tmp_path) == arm.WILL_WAIT
    # What broke, and what no model wrote, say nothing of her rate.
    answered("cut off", 9_000, 2_700, "TimeoutError")
    answered("by a solver", None, 2_000)
    assert arm.how_long_to_wait(tmp_path) == arm.WILL_WAIT
    answered("slow", 22_000, 2_818)
    assert arm.WILL_WAIT < arm.how_long_to_wait(tmp_path) == pytest.approx(32_768 * 3_818 / 42_000 + 352)
    answered("very slow", 100, 2_000)
    answered("slower still", 100, 9_000)
    assert arm.how_long_to_wait(tmp_path) == arm.LONGEST_DECLARED_WAIT_S


def test_a_request_she_turned_away_as_busy_is_put_to_her_again(monkeypatch) -> None:
    said = [{"status": arm.STILL_BUSY}, {"status": arm.STILL_BUSY}, ANSWERED]
    sessions = []
    monkeypatch.setattr(arm.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(arm, "her_reply", lambda _base, _request, session, _wait: sessions.append(session) or said.pop(0))
    assert arm.once_she_is_free("http://her", "2+2?", 60.0) is ANSWERED
    assert len(set(sessions)) == 3
    # Where she stays busy for as long as she would have had, that is what is on record.
    said[:] = [{"status": arm.STILL_BUSY}]
    assert arm.once_she_is_free("http://her", "2+2?", 0.0) == {"status": arm.STILL_BUSY}


def test_the_host_is_left_to_cool_only_where_it_is_held_back_and_no_longer_than_that_takes(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(arm.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(arm.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    levels = [2, 2, 1, 0]
    monkeypatch.setattr(arm, "held_back_for_heat", lambda: levels.pop(0))
    assert arm.let_the_host_cool() == 2 * arm.REST_LOOKS_EVERY and not levels
    for lightly in (0, 1):
        levels[:] = [lightly]
        assert arm.let_the_host_cool() == 0.0
    monkeypatch.setattr(arm, "held_back_for_heat", lambda: 3)
    assert arm.REST_SECONDS <= arm.let_the_host_cool() < arm.REST_SECONDS + arm.REST_LOOKS_EVERY + 1


def test_a_host_that_cannot_say_is_not_waited_for(monkeypatch) -> None:
    monkeypatch.undo()

    def no_such_command(*_args, **_kwargs):
        raise FileNotFoundError("notifyutil")

    monkeypatch.setattr(arm.subprocess, "run", no_such_command)
    assert arm.held_back_for_heat() == 0
