#!/usr/bin/env python3
"""G12's second arm: the whole of her, asked the benchmark requests her model alone is asked, through the door a person uses.

One new conversation a request, the same text word for word, the same graders. Which requests, and in what order, comes from
a hash of each request's own id, fixed before any is asked: a run stopped early or carried on later has chosen nothing.

    run_g12_whole.py ask --output DIR [--math N] [--ifbench N] [--bbeh-per-task N] [--base URL]
    run_g12_whole.py ask --output DIR --earlier simpleqa=100 musr=40 [--ids FILE]
    run_g12_whole.py ask --output DIR --ids FILE
    run_g12_whole.py score --output DIR --alone-math DIR --alone-bbeh DIR [--grader DIR]

A row is written once. One that broke is moved to ``broken/`` by ``--again ID --because COMMIT``, which keeps it beside the
commit that repaired what broke it, and the request is asked again.

``--earlier`` asks the benchmarks October measured instead, from the half that was never opened. ``--ids`` names questions of the
other half, the ones October asked, to be asked again and marked as practice. Without ``--earlier`` it names questions of the three
benchmarks themselves that she was asked before this. They were not picked by the hash, so they are marked and the score leaves them out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.brain.llm.how_much_one_decode_may_write import MOST_WITH_NO_WINDOW_MEASURED  # noqa: E402
from core.runtime.response_policy import LONGEST_DECLARED_WAIT_S  # noqa: E402
from outside_bar.run import DELIVERY_POLL_SECONDS, _opened  # noqa: E402
from tools.g12_analysis import two_sided_mcnemar, wilson  # noqa: E402
from tools.run_g12_bbeh import load_cases, task_of  # noqa: E402
from tools.run_g12_ifbench import IFBENCH_SHA256  # noqa: E402
from tools.run_g12_math500 import INSTRUCTION, MATH500_SHA256, grade, last_boxed  # noqa: E402

BENCHMARKS = Path("~/.aura/benchmarks").expanduser()
#: What decides the order the requests are taken in. Fixed on 21 December 2026, before any was asked.
ORDER = "g12-whole-20261221"
#: What her own window sends with every message (interface/static/aura.js).
AS_HER_WINDOW = {"Content-Type": "application/json", "X-Aura-Surface": "desktop-ui",
                 "X-Aura-Desktop-Request": "same-origin", "X-Aura-Require-CognitiveEngine": "true"}
#: Seconds she is told the asker will wait: her model alone's 32,768 tokens at the 16 a second measured on this host, and
#: room for the rest of the turn. The runner itself waits a little longer than it says.
WILL_WAIT = 2400
RUNNER_WAITS = 2700
#: Where she has been slower than that of late, the wait is worked out from her last answers, as many as this. On 24 December 2026 the
#: host held itself to a third of its power for heat, she wrote 11 to 12 tokens a second, and an answer was cut off by this clock.
LAST_ANSWERS = 10
#: How long the host is left to cool between two questions at the most, and how often that is looked at. On 25 December 2026, held to 20 W
#: for ten hours by its own guard against heat, it was let go again after two minutes at rest.
REST_SECONDS, REST_LOOKS_EVERY = 300, 10
#: What her app says where it turns a request away because she is still at work on another.
STILL_BUSY = "foreground_busy"
#: How a command ends that asked as many as it was allowed and left some.
MORE_TO_ASK = 4
#: How sure her app says it was where what it sent is no answer of hers: a refusal of the lane, or another model's words.
NO_ANSWER_OF_HERS = frozenset({"failed", "failed_closed", "fallback", "startup_reply"})
#: What her app sends where it has no answer and stops there: what it found on the way, that a sum could not be done, that it waits
#: for a yes, or that it put the request in Work for later. Its own words are that the rest of the request is still open.
ENDED_WITH_THE_REQUEST_OPEN = frozenset({"supporting_evidence_delivered", "supporting_computation_unresolved", "approval_required", "work_admitted"})
#: How a generation stops when something outside it stopped it.
STOPPED_FROM_OUTSIDE = frozenset({"max_tokens", "length", "token_limit", "native_thinking_incomplete", "deadline_exceeded",
                                  "soft_cancelled", "sentinel_abort"})


def _pinned(path: Path, digest: str) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise SystemExit(f"{path} is not the pinned file")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def every_request() -> list[dict[str, Any]]:
    """Each request of the three benchmarks, worded as tools/run_g12_{math500,ifbench,bbeh}.py word it."""
    from tools.run_g09_organ import BBEH_SUFFIX

    asked = [{"benchmark": "math500", "id": p["unique_id"], "group": p["subject"], "truth": p["answer"],
              "request": f"{p['problem']}\n\n{INSTRUCTION}"}
             for p in _pinned(BENCHMARKS / "math500/test.jsonl", MATH500_SHA256)]
    asked += [{"benchmark": "ifbench", "id": str(p["key"]), "group": "", "truth": None, "request": p["prompt"]}
              for p in _pinned(BENCHMARKS / "ifbench-src/data/IFBench_test.jsonl", IFBENCH_SHA256)]
    examples, catalog = load_cases(BENCHMARKS / "g09/bbeh/mini/data.json")
    labels = task_of(BENCHMARKS / "g09/bbeh")
    for case in catalog.cases:
        example = examples[case.source_ordinal]
        asked.append({"benchmark": "bbeh", "id": case.id, "group": labels.get(example["input"], "unlabelled"),
                      "truth": example["target"], "request": f"{example['input']}\n\n{BBEH_SUFFIX}"})
    return asked


#: What October measured, by the loaders October used. Each has a half that was set aside and never opened.
HALVED = ("simpleqa", "mmlu_pro", "musr")
#: PlanBench has no half set aside. Its practice half is every problem that was asked of her before, listed on 22 December 2026 from
#: the saved rows of each run and the panel of outside_bar, and every problem a procedure of hers was proven on. The rest she has
#: never been asked.
PLANNING = ("blocksworld", "mystery_blocksworld")
ASKED_BEFORE = Path(__file__).with_name("g12_planning_asked_before.json")
#: The same puzzles made new for a run (tools/new_planning_puzzles.py), so that nobody can have met them.
NEW_PLANNING = tuple(f"{name}_new" for name in PLANNING)
EARLIER = (*HALVED, *PLANNING, *NEW_PLANNING)
#: How a question of the three benchmarks is marked when it is asked because she was asked it before, and not because of its place.
AGAIN = "asked before"


def earlier_requests(names: Iterable[str], part: str) -> list[dict[str, Any]]:
    """Each request of one half of those benchmarks, worded as October worded it."""
    from tools import run_general_reasoning, run_knowledge_with_corpus

    loaders = {"simpleqa": run_knowledge_with_corpus.tasks, **run_general_reasoning.LOADERS,
               **{name: partial(_planning, name) for name in PLANNING}, **{name: partial(_new, name) for name in NEW_PLANNING}}
    return [{**task, "benchmark": name, "half": part} for name in names for task in loaders[name](part)]


def _planning(name: str, part: str) -> list[dict[str, Any]]:
    from outside_bar import planbench
    from tools.induce_g09_procedures import problems

    before = set(json.loads(ASKED_BEFORE.read_text(encoding="utf-8"))[name])
    proven_on = {row["problem"] for row in problems(name, "development")}
    return [task for task in planbench.tasks(name)
            if (task["id"] in before or task["request"] in proven_on) == (part == "development")]


def _new(name: str, part: str) -> list[dict[str, Any]]:
    from tools.new_planning_puzzles import kept

    return kept(name.removesuffix("_new")) if part == "test" else []


def earlier_right(benchmark: str, reply: str, truth: Any) -> dict[str, bool]:
    """Whether a reply is right, by October's rule and, for SimpleQA, MMLU-Pro and MuSR, by a second reading.

    MMLU-Pro and MuSR ask for "the answer is (X)" and "ANSWER: (your answer here)" and are read by those words. Their second reading
    takes the same words with bold marks in them, or with a colon after "is".

    October's rule for SimpleQA reads the last line, where her model alone put its answer. The whole of her can put the answer first
    and its source after it, so the first line is read as well. The lines between them are what she quotes, and are not read. The second
    reading also takes a number written as a word, a span of years with its second written short ("1903–04" for "1903 to 1904"), and a
    shorter form of a name or a date that leaves out no number.
    """
    from tools.run_general_reasoning import correct
    from tools.run_knowledge_with_corpus import _words, grade

    if benchmark in PLANNING:
        from outside_bar.grade import grade as graded

        return {"right": graded(benchmark, reply, truth)[0]}
    if benchmark in NEW_PLANNING:
        from tools.new_planning_puzzles import right

        return {"right": right(reply, truth)}
    if benchmark != "simpleqa":
        strict = correct(benchmark, reply, truth)
        plain = re.sub(r"\banswer is\s*:\s*", "answer is ", re.sub(r"[*`_]+", "", reply))
        return {"right": strict, "right_on_a_second_reading": correct(benchmark, plain, truth)}
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    ends = list(dict.fromkeys((lines[0], lines[-1]))) if lines else []
    strict = any(grade(line, truth) == "correct" for line in ends)
    need, *said = ({_NUMBERS.get(word, word) for word in _words(_YEARS.sub(r"\1\2 \1\3", str(one)))} for one in (truth, *ends))
    shorter = any(one and (need <= one or one <= need and {w for w in need if w[0].isdigit()} <= one) for one in said)
    return {"right": strict, "right_on_a_second_reading": strict or shorter}


_YEARS = re.compile(r"(?<![\d-])([12]\d)(\d\d)\s?[-–/]\s?(\d\d)(?![\d/-])")
_NUMBERS = {word: str(value) for value, word in enumerate((
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
    "nineteen twenty").split())}


def _place(case: dict[str, Any]) -> str:
    return hashlib.sha256(f"{ORDER}:{case['benchmark']}:{case['id']}".encode()).hexdigest()


def chosen(cases: list[dict[str, Any]], *, math: int = 0, ifbench: int = 0, bbeh_per_task: int = 0,
           earlier: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
    """The first so many of each by their place in the order, all the benchmarks mixed."""
    room: dict[tuple[str, str], int] = defaultdict(int)
    taken = []
    for case in sorted(cases, key=_place):
        kind = (case["benchmark"], case["group"] if case["benchmark"] == "bbeh" else "")
        most = {"math500": math, "ifbench": ifbench, "bbeh": bbeh_per_task, **(earlier or {})}[case["benchmark"]]
        if room[kind] < most:
            room[kind] += 1
            taken.append(case)
    return taken


def how_long_to_wait(output: Path) -> float:
    """The seconds she is told: enough for her model's 32,768 tokens at the rate of her last answers, never fewer than WILL_WAIT and
    never more than her app lets an asker say."""
    tokens = seconds = 0.0
    paths = sorted((output / "rows").glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    counted = 0
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        written = ((row.get("payload") or {}).get("live_turn_contract") or {}).get("generated_tokens") or 0
        if written and not row["broke"]:
            tokens, seconds, counted = tokens + written, seconds + row["seconds"], counted + 1
        if counted == LAST_ANSWERS:
            break
    room = WILL_WAIT - 32_768 / 16
    return float(WILL_WAIT) if not tokens else min(LONGEST_DECLARED_WAIT_S, max(WILL_WAIT, 32_768 * seconds / tokens + room))


def her_reply(base: str, request: str, session: str, will_wait: float = WILL_WAIT) -> dict[str, Any]:
    """What her app sent, as her window reads it: at once, or from the delivery route once it is ready."""
    runner_waits = will_wait + RUNNER_WAITS - WILL_WAIT
    ends = time.monotonic() + runner_waits
    body = json.dumps({"message": request, "session_id": session, "will_wait_s": will_wait}).encode()
    status, said = _opened(urllib.request.Request(f"{base}/api/chat", data=body, headers=AS_HER_WINDOW), runner_waits)
    key = str(said.get("idempotency_key") or "")
    while status == 202 and key:
        if time.monotonic() >= ends:
            raise TimeoutError("no reply in the time she was given")
        time.sleep(DELIVERY_POLL_SECONDS)
        where = f"{base}/api/chat/delivery/{urllib.parse.quote(key)}?{urllib.parse.urlencode({'session_id': session})}"
        status, polled = _opened(urllib.request.Request(where, headers=AS_HER_WINDOW), max(1.0, ends - time.monotonic()))
        said = polled.get("result") if isinstance(polled.get("result"), dict) else polled
    return {"http_status": status, **said}


def held_back_for_heat() -> int:
    """How far macOS holds this host back for heat: 0 where it does not, 2 and more where it does so markedly. 0 on any other system."""
    try:
        said = subprocess.run(["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], capture_output=True, text=True, timeout=10, check=True).stdout
        return int(said.split()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0


def let_the_host_cool() -> float:
    """Wait, where the host is held back for heat, until it no longer is, and say for how many seconds that was. The guard holds it to a
    power at which it stays just too warm to be let go, so that without a rest it writes at half its rate for as long as it is asked."""
    if held_back_for_heat() < 2:
        return 0.0
    began = time.monotonic()
    while time.monotonic() - began < REST_SECONDS and held_back_for_heat() > 0:
        time.sleep(REST_LOOKS_EVERY)
    return time.monotonic() - began


def once_she_is_free(base: str, request: str, will_wait: float) -> dict[str, Any]:
    """Her reply, asked for again where she turned the request away unread because she was still at work on the last one.

    On 25 December 2026 a reply was cut off by the runner's clock while she went on writing it. The next two questions were refused
    as busy in under two minutes each, and both counted as broken though she had not been asked.
    """
    ends = time.monotonic() + will_wait
    while True:
        payload = her_reply(base, request, f"g12-{uuid.uuid4().hex[:16]}", will_wait)
        if payload.get("status") != STILL_BUSY or time.monotonic() >= ends:
            return payload
        time.sleep(DELIVERY_POLL_SECONDS)


def _stops(said: Any) -> set[str]:
    """Every way a generation is recorded to have stopped, wherever the reply's own record keeps it."""
    if isinstance(said, dict):
        here = {str(value).strip().lower() for key, value in said.items()
                if key in ("generation_stop_reason", "stop_reason", "termination") and value}
        return here.union(*(_stops(value) for value in said.values()))
    return set().union(*(_stops(value) for value in said)) if isinstance(said, list) else set()


def _spent_her_allowance(said: Any) -> bool:
    """Whether a generation is on record as having used the whole allowance. With no answer in it, that request is wrong,
    as it is for her model alone.

    Her app gives a generation what the window holds beyond the prompt, or a limit of its own, which is never above
    ``MOST_WITH_NO_WINDOW_MEASURED``. One of those stopped her short of the allowance. Until 23 December 2026 both counted as
    the whole of it, and a long answer her app had cut off at 566 tokens stood as a wrong one.
    """
    if isinstance(said, dict):
        allowed, used = said.get("generation_max_tokens"), said.get("generated_tokens")
        if (str(said.get("generation_stop_reason") or "").lower() in {"max_tokens", "hard_token_limit"}
                and allowed and used and int(used) >= int(allowed) > MOST_WITH_NO_WINDOW_MEASURED):
            return True
        return any(_spent_her_allowance(value) for value in said.values())
    return isinstance(said, list) and any(_spent_her_allowance(value) for value in said)


def _still_holds(sent: str, checksum: Any) -> bool:
    """Whether the text with this checksum stands whole at the start or at the end of what was sent."""
    breaks = [found.span() for found in re.finditer(r"\s*\n\s*", sent)]
    pieces = [sent, sent.strip(), *(sent[after:].strip() for _, after in breaks), *(sent[:before].strip() for before, _ in breaks)]
    return any(hashlib.sha256(piece.encode("utf-8")).hexdigest() == checksum for piece in pieces)


def what_broke(payload: dict[str, Any]) -> str:
    """What kept an answer of hers from being given, read from the reply's own record; empty where an answer was given.

    It is not told whether the answer is right, and it is the same for a right one.
    """
    if payload.get("error"):
        return str(payload["error"])
    record = payload.get("live_turn_contract")
    if _spent_her_allowance(record):
        return ""
    if int(payload.get("http_status") or 0) >= 400:
        return f"http {payload['http_status']}"
    if not str(payload.get("response") or "").strip():
        return "nothing was sent"
    sure = str(payload.get("response_confidence") or "").strip().lower()
    if sure in NO_ANSWER_OF_HERS:
        return f"no answer of hers: {payload.get('status') or sure}"
    if payload.get("delivery_state") == "failed":
        # On 25 December 2026 her app took a story for work on the desktop, was refused it, and sent that. This check did not ask for it,
        # and the question counted as answered until the next day.
        return f"her app's own record says the reply failed: {payload.get('status')}"
    if (isinstance(record, dict) and record.get("delivery_payload_mutation_reason") == "recorded_answer_replacement"
            and not _still_holds(str(payload["response"]), record.get("pre_mutation_response_sha256"))):
        # On 24 December 2026 "your task" in a puzzle was read as a question about her jobs, and the list of them went out in place of
        # her answer. Where a record was put before or after her words, her reply arrived.
        return "her app sent a record of its own in place of her reply"
    if payload.get("status") in ENDED_WITH_THE_REQUEST_OPEN:
        return f"her app ended the turn with the request open: {payload['status']}"
    if isinstance(approval := payload.get("approval"), dict) and approval.get("required"):
        return "her app ended the turn with the request open: it waits for a yes, and nobody is there to give one"
    stops = _stops(record)
    if stops & STOPPED_FROM_OUTSIDE:
        return f"stopped from outside: {', '.join(sorted(stops & STOPPED_FROM_OUTSIDE))}"
    if isinstance(record, dict) and record.get("foreground_model_generation_consumed") and not stops:
        return "its record does not say how it ended"
    return ""


def a_row(path: Path) -> dict[str, Any]:
    """A row as it was kept, with what broke it read again from her reply's own record."""
    row: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return {**row, "broke": what_broke(row["payload"])}


def asked_before() -> set[str]:
    """The requests the outside bar holds, which she was measured on in November and December, by the text of the question."""
    from outside_bar.panel import PANEL, every_task

    frozen = json.loads(PANEL.read_text(encoding="utf-8"))["domains"]
    return {every_task(domain)[task_id]["request"].rsplit("\n\n", 1)[0].strip()
            for domain in ("math500", "bbeh_mini") for part in ("panel", "pilot") for task_id in frozen[domain][part]}


def _row_path(output: Path, case: dict[str, Any]) -> Path:
    return output / "rows" / f"{case['benchmark']}-{hashlib.sha256(case['id'].encode()).hexdigest()[:24]}.json"


def _to_ask(args: argparse.Namespace) -> list[dict[str, Any]]:
    if not args.earlier and args.ids:
        wanted = set(args.ids.read_text(encoding="utf-8").split())
        named = [{**case, "half": AGAIN} for case in every_request() if case["id"] in wanted]
        if missing := wanted - {case["id"] for case in named}:
            raise SystemExit(f"{len(missing)} of those ids are in none of the three benchmarks")
        return sorted(named, key=_place)
    if not args.earlier:
        return chosen(every_request(), math=args.math, ifbench=args.ifbench, bbeh_per_task=args.bbeh_per_task)
    most = {name: int(count) for name, count in (one.split("=", 1) for one in args.earlier)}
    if unknown := most.keys() - set(EARLIER):
        raise SystemExit(f"not one of October's: {', '.join(sorted(unknown))}")
    if args.ids:
        wanted = set(args.ids.read_text(encoding="utf-8").split())
        cases = [case for case in earlier_requests(most, "development") if case["id"] in wanted]
        if missing := wanted - {case["id"] for case in cases}:
            raise SystemExit(f"{len(missing)} of those ids are not in the practice half")
        return chosen(cases, earlier=most)
    return chosen(earlier_requests(most, "test"), earlier=most)


def ask(args: argparse.Namespace) -> int:
    output = args.output.expanduser()
    (output / "rows").mkdir(parents=True, exist_ok=True)
    cases = _to_ask(args)
    if args.again:
        if not args.because:
            raise SystemExit("--again needs --because: the commit that repaired what broke it")
        (output / "broken").mkdir(exist_ok=True)
        for case in cases:
            path = _row_path(output, case)
            if case["id"] in args.again and path.exists():
                row = a_row(path)
                if not row["broke"]:
                    raise SystemExit(f"{case['id']} was answered; an answer is never asked for again")
                row["repaired_by"] = args.because
                (output / "broken" / f"{path.stem}-{int(row['began'])}.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
                path.unlink()
    pending = [case for case in cases if not _row_path(output, case).exists()]
    print(json.dumps({"requests": len(cases), "pending": len(pending)}), flush=True)
    in_a_row = 0
    for done, case in enumerate(pending[:args.at_most], 1):
        rested, will_wait = let_the_host_cool(), how_long_to_wait(output)
        began = time.time()
        try:
            payload = once_she_is_free(args.base, case["request"], will_wait)
        except (OSError, TimeoutError, ValueError) as exc:
            payload = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        row = {**{key: case[key] for key in ("benchmark", "id", "group", "half") if key in case}, "source_commit": args.commit, "began": began,
               # How many of the run's questions this copy of her had been asked before this one, and so could remember.
               "asked_before_it": args.asked_already + done - 1, "will_wait_s": round(will_wait), "rested_before_it_s": round(rested),
               "seconds": round(time.time() - began, 1), "request_sha256": hashlib.sha256(case["request"].encode()).hexdigest(),
               "reply": str(payload.get("response") or ""), "broke": what_broke(payload), "payload": payload}
        path = _row_path(output, case)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(row, indent=1), encoding="utf-8")
        temporary.replace(path)
        print(json.dumps({"done": done, "of": len(pending), "benchmark": case["benchmark"], "seconds": row["seconds"],
                          "broke": row["broke"]}), flush=True)
        in_a_row = in_a_row + 1 if row["broke"] else 0
        if in_a_row >= args.stop_after:
            print(json.dumps({"stopped": f"{in_a_row} in a row broke"}), flush=True)
            return 3
    return MORE_TO_ASK if args.at_most is not None and len(pending) > args.at_most else 0


def score(args: argparse.Namespace) -> int:
    """Both arms on the requests both answered, by the graders the model-alone runs use. IFBench is written out for AllenAI's."""
    sys.path.insert(0, str(args.grader.expanduser()))
    from grading.grader import grade_answer

    from tools.run_g09_organ import grade_bbeh

    output = args.output.expanduser()
    truth = {(case["benchmark"], case["id"]): case for case in every_request()}
    alone = {"math500": (args.alone_math, "unique_id"), "bbeh": (args.alone_bbeh, "id")}
    before = asked_before()
    result: dict[str, Any] = {}
    rows = [a_row(path) for path in sorted((output / "rows").glob("*.json"))]
    rows = [row for row in rows if row.get("half") != AGAIN]
    for benchmark, (directory, key) in alone.items():
        hers = {}
        for row in rows:
            if row["benchmark"] == benchmark and not row["broke"]:
                want = truth[benchmark, row["id"]]["truth"]
                hers[row["id"]] = (grade(grade_answer, last_boxed(row["reply"]), want, seconds=30)[0] if benchmark == "math500"
                                   else bool(grade_bbeh(row["reply"], want)[0]))
        saved = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.expanduser().glob("rows/*.json"))]
        base = {str(row[key]): bool(row["correct"]) for row in saved}
        both = sorted(hers.keys() & base.keys())
        gained, lost = sum(hers[i] and not base[i] for i in both), sum(base[i] and not hers[i] for i in both)
        new = [i for i in hers if truth[benchmark, i]["request"].rsplit("\n\n", 1)[0].strip() not in before]
        result[benchmark] = {
            "answered": len(hers), "right": sum(hers.values()), "interval": wilson(sum(hers.values()), len(hers)),
            "never_asked_before": len(new), "never_asked_before_right": sum(hers[i] for i in new),
            "broke_and_open": sum(row["benchmark"] == benchmark and bool(row["broke"]) for row in rows), "paired": len(both),
            "whole_right": sum(hers[i] for i in both), "alone_right": sum(base[i] for i in both),
            "only_whole": gained, "only_alone": lost, "p": two_sided_mcnemar(gained, lost)}
    # AllenAI's grader reads a request file and a reply file, and wants a reply for every request in the first.
    given = {row["id"]: row["reply"] for row in rows if row["benchmark"] == "ifbench" and not row["broke"]}
    source = [p for p in _pinned(BENCHMARKS / "ifbench-src/data/IFBench_test.jsonl", IFBENCH_SHA256) if str(p["key"]) in given]
    for name, lines in (("ifbench_requests", source),
                        ("ifbench_responses", [{"prompt": p["prompt"], "response": given[str(p["key"])]} for p in source])):
        (output / f"{name}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    (output / "score.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


def score_earlier(args: argparse.Namespace) -> int:
    """What she got of October's benchmarks, each half by itself, and how many of her answers no model had a part in."""
    rows = [a_row(path) for path in sorted((args.output.expanduser() / "rows").glob("*.json"))]
    result: dict[str, Any] = {}
    for name in EARLIER:
        for part in ("test", "development"):
            mine = [row for row in rows if row["benchmark"] == name and row.get("half") == part]
            if not mine:
                continue
            truth = {case["id"]: case["truth"] for case in earlier_requests([name], part)}
            answered = [(row, earlier_right(name, row["reply"], truth[row["id"]])) for row in mine if not row["broke"]]
            alone = [right for row, right in answered if (row["payload"].get("live_turn_contract") or {}).get("model_generation_used") is False]
            result[f"{name}, {'never opened' if part == 'test' else 'practice'}"] = {
                "answered": len(answered), "broke_and_open": len(mine) - len(answered), "with_no_model": len(alone),
                **{key: {"right": sum(right[key] for _row, right in answered), "with_no_model": sum(right[key] for right in alone),
                         "interval": wilson(sum(right[key] for _row, right in answered), len(answered))}
                   for key in (answered[0][1] if answered else ())}}
    (args.output.expanduser() / "score_earlier.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    asking = parts.add_parser("ask")
    asking.add_argument("--output", type=Path, required=True)
    asking.add_argument("--math", type=int, default=100)
    asking.add_argument("--ifbench", type=int, default=100)
    asking.add_argument("--bbeh-per-task", type=int, default=2)
    asking.add_argument("--earlier", nargs="*", default=[], metavar="NAME=N", help=f"October's benchmarks: {', '.join(EARLIER)}")
    asking.add_argument("--ids", type=Path, help="these questions, which she was asked before")
    asking.add_argument("--base", default="http://127.0.0.1:8123")
    asking.add_argument("--commit", required=True, help="the commit the copy being asked was started from")
    asking.add_argument("--again", nargs="*", default=[], help="ids of rows that broke, to be asked again")
    asking.add_argument("--because", default="", help="the commit that repaired what broke them")
    asking.add_argument("--at-most", type=int, help=f"ask this many and end with {MORE_TO_ASK} where more are left, so that a copy "
                        "of her that remembers none of them can be asked the next")
    asking.add_argument("--asked-already", type=int, default=0, help="questions this copy was asked by an earlier command")
    asking.add_argument("--stop-after", type=int, default=3, help="breaks in a row that end the run")
    scoring = parts.add_parser("score")
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--alone-math", type=Path, required=True)
    scoring.add_argument("--alone-bbeh", type=Path, required=True)
    scoring.add_argument("--grader", type=Path, default=BENCHMARKS / "math500")
    scoring_earlier = parts.add_parser("score-earlier")
    scoring_earlier.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return {"ask": ask, "score": score, "score-earlier": score_earlier}[args.part](args)


if __name__ == "__main__":
    raise SystemExit(main())
