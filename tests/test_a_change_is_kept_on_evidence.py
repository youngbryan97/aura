"""Keeping a self-authored change requires evidence, not a returned sentence.

An external review put the missing invariant precisely: promotion should
require E[capability | candidate] > E[capability | incumbent] under an
evaluation the candidate was not optimised against. Individual developmental
mechanisms did something close to that. The generic layer every action passes
through did not — it kept anything that returned a non-None result, so "it
reported doing something" was the whole of the evidence.

Three outcomes now, and the third is the honest one. A change that pays on
held-out families is kept. A change that does not is put back exactly. A
change nobody can build a probe for is kept and COUNTED as unmeasured, rather
than refused (which would stop development on any faculty without a probe) or
called evidence (which would be a lie).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core.cognition.an_invented_kind import WHERE_FROM
from core.cognition.what_she_can_take_back import as_it_stands
from core.cognition.what_she_could_do_next import (
    HOW_CHANGES_WERE_JUDGED,
    WHAT_SHE_COULD_DO,
    how_changes_were_judged,
    what_she_could_do,
)


@pytest.fixture(autouse=True)
def _leave_it_as_found():
    was = as_it_stands()
    held = dict(WHAT_SHE_COULD_DO)
    counts = dict(HOW_CHANGES_WERE_JUDGED)
    yield
    was.restore()
    WHAT_SHE_COULD_DO.clear()
    WHAT_SHE_COULD_DO.update(held)
    HOW_CHANGES_WERE_JUDGED.clear()
    HOW_CHANGES_WERE_JUDGED.update(counts)


def _an_action(name: str, *, judges_itself: bool = False):
    def writes(situation=None):
        WHERE_FROM[f"a_word_from_{name}"] = lambda a, b: a
        return f"{name} did something"

    return what_she_could_do(
        name,
        over="the words",
        kind="a test",
        do_it=writes,
        needs_a_case=False,
        judges_itself=judges_itself,
    )


def _probe_says(paid: bool | None):
    """Force the held-out verdict, so the gate is tested and not the probe."""
    return patch(
        "core.cognition.what_she_could_do_next._held_out_says_it_paid",
        lambda name, before, probe: paid,
    )


def test_a_change_that_does_not_pay_is_put_back():
    """The whole defect: returning a sentence used to be enough."""
    action = _an_action("one that does not pay")
    with _probe_says(False):
        said = action.do_it(None)
    assert said is None, "a change that did not pay still reported success"
    assert "a_word_from_one that does not pay" not in WHERE_FROM


def test_a_change_that_pays_is_kept():
    """The gate must not be a way of never keeping anything."""
    action = _an_action("one that pays")
    with _probe_says(True):
        said = action.do_it(None)
    assert said == "one that pays did something"
    assert "a_word_from_one that pays" in WHERE_FROM


def test_a_change_awaiting_measurement_is_rolled_back_and_counted():
    before = HOW_CHANGES_WERE_JUDGED["awaiting evidence"]
    action = _an_action("one nobody can measure")
    with _probe_says(None):
        said = action.do_it(None)
    assert said is None
    assert "a_word_from_one nobody can measure" not in WHERE_FROM
    assert HOW_CHANGES_WERE_JUDGED["awaiting evidence"] == before + 1


def test_an_action_without_a_measurement_still_needs_the_held_out_gate():
    action = _an_action("one that claims to judge itself", judges_itself=True)
    calls: list[int] = []
    with patch(
        "core.cognition.what_she_could_do_next._held_out_says_it_paid",
        lambda *a: calls.append(1) or False,
    ):
        said = action.do_it(None)
    assert said is None
    assert calls == [1]
    assert "a_word_from_one that claims to judge itself" not in WHERE_FROM


def test_an_action_cannot_keep_a_mutation_by_calling_it_a_question():
    from core.cognition.what_a_change_measured_about_itself import changes_nothing

    def make_change(*_args):
        WHERE_FROM["a_word_from_uncaught_change"] = lambda a, b: a
        return changes_nothing("asked for a sample")

    action = what_she_could_do("a false no-op", over="the words", kind="a test",
                              do_it=make_change, judges_itself=True)
    assert action.do_it(None) is None
    assert "a_word_from_uncaught_change" not in WHERE_FROM


def test_declining_is_counted_apart_from_failing_the_gate():
    """Two ways to leave nothing behind, and they mean different things."""
    action = what_she_could_do(
        "one that declines",
        over="the words",
        kind="a test",
        do_it=lambda situation=None: None,
        needs_a_case=False,
    )
    before = dict(HOW_CHANGES_WERE_JUDGED)
    assert action.do_it(None) is None
    assert HOW_CHANGES_WERE_JUDGED["declined"] == before["declined"] + 1
    assert HOW_CHANGES_WERE_JUDGED["did not pay"] == before["did not pay"]


def test_the_report_says_what_share_of_kept_changes_had_evidence():
    HOW_CHANGES_WERE_JUDGED.update(
        {"held out": 3, "unmeasured": 1, "judged itself": 0,
         "did not pay": 5, "declined": 9}
    )
    said = how_changes_were_judged()
    assert said["kept"] == 4
    assert said["kept_without_evidence"] == 1
    assert said["share_with_evidence"] == 0.75


def test_the_report_is_zero_rather_than_dividing_by_it():
    HOW_CHANGES_WERE_JUDGED.update(
        {"held out": 0, "unmeasured": 0, "judged itself": 0,
         "did not pay": 0, "declined": 0}
    )
    assert how_changes_were_judged()["share_with_evidence"] == 0.0


def test_a_probe_that_raises_is_unmeasured_and_not_a_refusal():
    """A broken probe must not silently revert every change she makes."""
    from core.cognition import what_she_could_do_next as W

    def boom(before, probe):
        raise RuntimeError("the probe is broken")

    with patch(
        "core.cognition.what_she_does_about_herself.worth_keeping", boom
    ):
        assert W._held_out_says_it_paid("x", {}, [("fam", ())]) is None


#: The places a change alters how she decides what to change next.
_META = ("the proposer", "what a change is worth", "the order she tries them in")


def test_a_change_to_the_deciding_machinery_faces_the_same_gate():
    """The review's sharpest ask, held where it can fail.

    An improvement to the improvement mechanism compounds: a worse rule for
    judging changes makes every later judgement worse, so it is the last
    thing that should be kept on weaker evidence than an ordinary change.
    Before the gate existed all of them were kept for returning a sentence.
    """
    from core.cognition.one_algebra import DERIVED_HEADS

    for over in _META:
        name = f"one that changes {over}"
        action = what_she_could_do(
            name,
            over=over,
            kind="a meta change",
            do_it=lambda situation=None, over=over: f"changed {over}",
            needs_a_case=False,
        )
        assert not action.judges_itself, (
            f"{name} exempts itself from the held-out gate"
        )
        with _probe_says(False):
            assert action.do_it(None) is None, (
                f"a change to {over} that did not pay was kept anyway"
            )
    assert "one that changes the proposer" not in DERIVED_HEADS


def test_the_registered_meta_actions_do_not_exempt_themselves():
    """The four that ship, not four the test invented."""
    from core.cognition.she_improves_her_own_deciding import (
        offer_what_she_can_do_about_herself,
    )

    offer_what_she_can_do_about_herself(within=0.1)
    meta = [
        one
        for one in WHAT_SHE_COULD_DO.values()
        if one.over in _META and not one.name.startswith("one that changes")
    ]
    assert meta, "no shipped action changes the deciding machinery"
    exempt = [one.name for one in meta if one.judges_itself]
    assert not exempt, f"these skip the held-out gate: {exempt}"
