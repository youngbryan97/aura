"""The tool that marks G12's published answers again."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys

import pytest

from tools import gpqa_diamond
from tools import mark_g12_answers as marker
from tools import run_g12_whole as asked

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("said", "right", "strict"), [
    (r"So \boxed{\frac{1}{2}}", True, True), (r"So \boxed{ \frac{1} {2} }", True, True), (r"So \boxed{0.5}", True, False),
    (r"So \boxed{3}", False, False), ("It is one half.", False, False),
])
def test_a_strict_mark_wants_the_key_as_it_is_written(monkeypatch, said, right, strict):
    monkeypatch.setattr(asked, "grade", lambda _by, given, truth, seconds: (given is not None and (
        given.replace(" ", "") == truth or (given, truth) == ("0.5", r"\frac{1}{2}")), ""))
    assert marker.marks_for("math500", said, r"\frac{1}{2}") == {"right": right, "right_strict": strict}


@pytest.mark.parametrize(("said", "truth", "right", "strict"), [
    ("The answer is: (A)", "A", True, False), ("The answer is: (A)", "(A)", True, True), ("The answer is: 3.0", "3", True, False),
    ("The answer is: Yes, No", "yes, no", True, True), ("The answer is: B", "A", False, False),
])
def test_bbeh_is_marked_by_its_authors_rule_and_strictly_beside_it(said, truth, right, strict):
    assert marker.marks_for("bbeh", said, truth) == {"right": right, "right_strict": strict}


def test_a_file_that_differs_from_the_one_the_scores_were_taken_on_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(marker, "FILES", {"one": {"a.txt": hashlib.sha256(b"as it was").hexdigest()}, "two": {"b.txt": "0" * 64}})
    (tmp_path / "a.txt").write_bytes(b"as it was")
    assert marker.not_the_same(tmp_path, ["one"]) == []
    assert marker.not_the_same(tmp_path, ["one", "two"]) == ["b.txt"]
    (tmp_path / "a.txt").write_bytes(b"changed since")
    assert marker.not_the_same(tmp_path, ["one"]) == ["a.txt"]


def test_the_files_the_runners_pin_are_pinned_the_same_here():
    assert marker.FILES["math500"] == {"math500/test.jsonl": asked.MATH500_SHA256}
    assert marker.FILES["ifbench"] == {"ifbench-src/data/IFBench_test.jsonl": asked.IFBENCH_SHA256}


@pytest.mark.parametrize(("published", "leaves", "differs"), [(True, 0, []), (False, 1, ["bbeh q1: right"])])
def test_a_published_mark_that_does_not_come_out_again_is_named(monkeypatch, tmp_path, capsys, published, leaves, differs):
    line = {"benchmark": "bbeh", "id": "q1", "question": "drawn", "reply": "The answer is: 3", "right": published, "broke": ""}
    broken = {**line, "id": "q2", "reply": "", "broke": "nothing was sent"}
    (tmp_path / "answers.jsonl").write_text("\n".join(map(json.dumps, (line, broken))), encoding="utf-8")
    monkeypatch.setattr(marker, "not_the_same", lambda *_given: [])
    monkeypatch.setattr(marker, "keys_of", lambda _names: {("bbeh", "q1"): "3"})
    monkeypatch.setattr(sys, "argv", ["mark", str(tmp_path / "answers.jsonl")])
    assert marker.main() == leaves
    told = json.loads(capsys.readouterr().out)
    assert told["counts"] == {"bbeh, drawn": {"answers": 1, "right": 1, "right_strict": 1}}
    assert told["marks_that_differ_from_the_published_ones"] == differs


@pytest.mark.parametrize(("said", "right", "second"), [
    ("It melts first.\n\nAnswer: B", True, True), ("answer: $b$", True, True), ("**Answer: B**", True, True), ("Answer: **B**", False, True),
    ("Answer: C", False, False), ("B", False, False),
])
def test_gpqa_is_marked_by_its_published_rule_and_by_a_looser_one_beside_it(said, right, second):
    assert marker.marks_for("gpqa", said, "B") == {"right": right, "right_on_a_second_reading": second}


def test_gpqas_keys_follow_the_published_order_of_the_options(monkeypatch, tmp_path):
    rows = [{"Record ID": f"r{n}", "Question": f"Which of these is {n}?", "Correct Answer": f"the {n} itself", "Incorrect Answer 1": "more",
             "Incorrect Answer 2": "less", "Incorrect Answer 3": "none", "High-level domain": "Physics"} for n in range(3)]
    (tmp_path / "gpqa").mkdir()
    with (tmp_path / gpqa_diamond.WHERE).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(asked, "BENCHMARKS", tmp_path)
    keys = marker.keys_of(["gpqa"])
    draw = random.Random(0)
    assert keys == {("gpqa", f"gpqa:r{n}"): "ABCD"[draw.sample(range(4), 4).index(0)] for n in range(3)}
    for case, row in zip(gpqa_diamond.tasks(tmp_path), rows, strict=True):
        assert f"{case['truth']}) {row['Correct Answer']}" in case["request"].splitlines()
