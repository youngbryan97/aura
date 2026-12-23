"""The judge of the test with other nouns, on answers made up here. None of the outside problems are in this file."""

from __future__ import annotations

from math import comb

import pytest

from core.subject.new_nouns import STRUCTURES, answer_given, check_set, judge_nouns, paired_low


@pytest.mark.parametrize(
    ("reply", "answer", "right"),
    [
        ("Working it through...\n\n**Answer: the froe**", "froe", True),
        ("The adze comes after the froe.\nAdze", "froe", False),
        ("It ends 1,240 metres out.", 1240, True),
        ("So 12 + 8 = 20", 20, False),  # three numbers are not one answer
        ("20 crates.", ["20", "twenty"], True),
        ("Yes, it has to be.", "yes", True),
        ("Yes and no.", "yes", False),
        ("The last gauge is wrong.", "right", False),
        ("2.5", "2", False),
        ("", "froe", False),
        ("Froebel", "froe", False),
    ],
)
def test_the_last_line_is_read_for_one_answer(reply: str, answer: object, right: bool) -> None:
    assert answer_given(reply, answer) is right


@pytest.mark.parametrize("sign", ["-", "\u2212", "\u2013"])
def test_a_minus_is_a_minus_however_it_is_typeset(sign: str) -> None:
    assert answer_given(f"Taking the second from the first:\n{sign}12", "-12")
    assert answer_given("-12", f"{sign}12")
    assert not answer_given(f"{sign}12", "12") and not answer_given("12", f"{sign}12")


def _triples(count: int = 40) -> list[dict]:
    return [
        {
            "structure": STRUCTURES[n % 10],
            "familiar": {"problem": "p", "answer": f"red{n}"},
            "foreign": {"problem": "q", "answer": f"tarn{n}"},
            "changed": {"problem": "r", "answer": f"sill{n}"},
        }
        for n in range(count)
    ]


def _all_right(triples: list[dict]) -> dict[str, str]:
    return {f"{n}:{v}": t[v]["answer"] for n, t in enumerate(triples) for v in ("familiar", "foreign", "changed")}


def test_one_who_reasons_holds() -> None:
    triples = _triples()
    verdict = judge_nouns(triples, _all_right(triples), {}, margin=0.15)
    assert verdict["holds"], verdict
    assert verdict["by_structure"]["order"] == {"familiar": 4, "foreign": 4, "changed": 4, "of": 4}


def test_one_who_only_knows_the_subject_does_not() -> None:
    triples = _triples()
    replies = _all_right(triples) | {f"{n}:foreign": "I am not sure" for n in range(20)}
    verdict = judge_nouns(triples, replies, {}, margin=0.15)
    assert verdict["each"] == [False, True] and verdict["kept"]["lost"] == 20


def test_one_whose_answer_does_not_follow_the_change_does_not() -> None:
    triples = _triples()
    replies = _all_right(triples) | {f"{n}:changed": f"tarn{n}" for n in range(40)}
    assert judge_nouns(triples, replies, {}, margin=0.15)["each"] == [True, False]


def test_a_triple_whose_key_nobody_else_reaches_is_out_before_she_is_asked() -> None:
    triples = _triples(3)
    triples[1]["changed"]["answer"] = "tarn1"
    worked = _all_right(triples) | {"2:foreign": "something else"}
    out = check_set(triples, worked)
    assert set(out) == {"1", "2"} and "does not change" in out["1"][0]
    verdict = judge_nouns(triples, _all_right(triples), out, margin=0.15)
    assert verdict["triples"] == 1 and verdict["left_out"] == 2


@pytest.mark.parametrize(("gained", "lost"), [(0.0, 0.15), (0.05, 0.20), (0.15, 0.30)])
def test_a_drop_as_large_as_the_margin_is_seldom_called_kept(gained: float, lost: float) -> None:
    """Every outcome of 80 triples, weighed by its chance where the true drop is the margin itself."""
    count, wrongly = 80, 0.0
    for up in range(count + 1):
        for down in range(count + 1 - up):
            chance = comb(count, up) * comb(count - up, down) * gained**up * lost**down * (1 - gained - lost) ** (count - up - down)
            if chance > 1e-12 and paired_low(up, down, count, 2.326) > -0.15:
                wrongly += chance
    assert wrongly < 0.015


def test_the_paired_bound_moves_the_right_way() -> None:
    assert paired_low(0, 20, 40, 2.326) < -0.5 < paired_low(0, 5, 40, 2.326) < paired_low(0, 0, 40, 2.326) < 0
    assert paired_low(12, 2, 50, 2.326) < paired_low(12, 2, 50, 1.645) < 0.2
