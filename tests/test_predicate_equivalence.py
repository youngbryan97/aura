"""Exercise source membership and replay of finite predicate readings."""
import hashlib
import json

import pytest

from core.reasoning import predicate_equivalence
from core.reasoning.predicate_equivalence import check_predicate_readings


def test_equal_counts_can_hide_different_members():
    candidates = (
        ("(x % 3 == 0) and (not (x > -2))", frozenset({-6, -3})),
        ("x == -6 or x == 4", frozenset({-6, 4})),
        ("-6 <= x < -2 and x % 3 == 0", frozenset({-3, -6})),
        ("x ** 2 == 49", frozenset({-7, 7})),
    )
    proof = check_predicate_readings(-7, 7, candidates)
    assert proof["classes"] == [[0, 2], [1], [3]]
    assert proof["counts"] == [2, 2, 2, 2]
    assert proof["witness"] == -7
    assert check_predicate_readings(-7, 7, candidates[:3])["witness"] == -3
    first, second, third, _ = proof["readings"]
    assert first["membership_sha256"] == third["membership_sha256"] != second["membership_sha256"]
    assert first["program_sha256"] != third["program_sha256"]
    assert json.loads(json.dumps(proof)) == check_predicate_readings(-7, 7, candidates)
    digest = proof.pop("evidence_sha256")
    assert digest == hashlib.sha256(json.dumps(proof, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_equivalent_readings_and_short_circuiting():
    members = frozenset(range(13))
    candidates = (("x == 0 or 12 // x > 0", members), ("0 <= x <= 12", members))
    proof = check_predicate_readings(-15, 15, candidates)
    assert proof["classes"] == [[0, 1]]
    assert proof["counts"] == [13, 13]
    assert proof["witness"] is None


def test_empty_result_is_a_checked_count_and_witness_can_be_zero():
    empty = ("x != x", frozenset())
    proof = check_predicate_readings(0, 0, (empty, ("x == 0", frozenset({0}))))
    assert proof["counts"] == [0, 1]
    assert proof["witness"] == 0
    assert check_predicate_readings(0, 511, (empty,) * 4)["classes"] == [[0, 1, 2, 3]]
    assert check_predicate_readings(0, 127, (empty,) * 16)["counts"] == [0] * 16


@pytest.mark.parametrize("candidate", [
    ("x == 1", frozenset({2})),
    ("x == 1", frozenset({1, 3})),
    ("x == 1", frozenset({True})),
    ("x == 1", frozenset({1.0})),
    ("x == 1", {1}),
    ("x == 1",),
    ["x == 1", frozenset({1})],
    (None, frozenset()),
    ("x == 1 # ignored clause", frozenset({1})),
    ("x == 1" + " " * 4096, frozenset({1})),
    ("x % 2", frozenset({1})),
    ("y == 1", frozenset({1})),
    ("abs(x) == 1", frozenset({1})),
    ("1 // (2 - x) > 0", frozenset({1})),
    ("(x ** 64) ** 64 == 0", frozenset({0})),
])
def test_no_receipt_for_invalid_readings_or_unfinished_work(candidate):
    with pytest.raises(ValueError):
        check_predicate_readings(0, 2, (("x == 1", frozenset({1})), candidate))


@pytest.mark.parametrize("low, high, size", [
    (False, 0, 1), (0, 1.0, 1), (1, 0, 1), (1 << 4096, 1 << 4096, 1),
    (0, 0, 0), (0, 0, 17), (0, 512, 1), (0, 128, 16),
])
def test_domain_and_combined_work_limits(low, high, size):
    with pytest.raises(ValueError):
        check_predicate_readings(low, high, (("x != x", frozenset()),) * size)


def test_exhaustion_cannot_keep_a_partial_result(monkeypatch):
    candidate = ("x == 0", frozenset({0}))
    budget = check_predicate_readings(0, 5, (candidate,))["work"]
    monkeypatch.setattr(predicate_equivalence, "ENOUGH_STEPS", budget)
    with pytest.raises(ValueError, match="entire domain"):
        check_predicate_readings(0, 5, (candidate, candidate))
