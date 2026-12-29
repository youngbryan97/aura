"""Closure was passing on a periphery of width zero.

Both campaigns reported `closed: true` with `periphery_width: 0` and every loss
at exactly 1.0. Four hundred numbers were read and every one of them was the
same on every frame, so the comparison the criterion is about never happened —
and its absence read exactly like a pass, because a core with nothing outside
it has a leak of 0.0 and so does a genuinely closed one.

The walk spent its whole budget inside the first subtree it sorted into, which
is why the four hundred were constants: attributes are walked in name order and
the kernel's own configuration fills the cap before a phase, an organ or a
service is reached. The budget is per source now.
"""

from __future__ import annotations

from core.subject.closure import MAX_PERIPHERY, ClosureReport, _numbers, periphery_matrix


def _report(**kwargs) -> ClosureReport:
    base = dict(
        loss_core=1.0,
        loss_core_and_periphery=1.0,
        loss_shuffled_periphery=1.0,
        leak=0.0,
        shuffled_leak=0.0,
        leak_over_shuffle=0.0,
        periphery_width=0,
    )
    base.update(kwargs)
    return ClosureReport(**base)


def test_a_periphery_of_width_zero_is_not_a_closed_core() -> None:
    report = _report()
    assert not report.measured
    assert not report.closed, "closure passed on a comparison that never happened"
    assert "never compared" in report.as_dict()["why_not_measured"]


def test_a_core_the_periphery_cannot_improve_on_is_closed_within_a_named_margin() -> None:
    # A leak of exactly zero, an upper bound under the margin, and a gate shown to
    # find a planted leak no larger: closed, and decisively so. The rule of 25
    # October morning called this not decisive because the leak was below the
    # resolution, which was backwards.
    report = _report(periphery_width=12, leak=0.0, leak_lower=-0.002, leak_upper=0.004,
                     smallest_leak_resolved=0.008, margin=0.01)
    assert report.measured
    assert report.verdict == "CLOSED_WITHIN_MARGIN"
    assert report.closed and report.decisive
    assert report.as_dict()["why_not_measured"] == ""


def test_without_a_margin_closure_cannot_be_claimed() -> None:
    report = _report(periphery_width=12, leak=0.0, leak_lower=-0.002, leak_upper=0.004,
                     smallest_leak_resolved=0.008)
    assert report.verdict == "UNRESOLVED"
    assert "margin" in report.as_dict()["why_unresolved"]


def test_a_gate_that_cannot_resolve_the_margin_cannot_close() -> None:
    report = _report(periphery_width=12, leak=0.0, leak_lower=-0.002, leak_upper=0.004,
                     smallest_leak_resolved=0.05, margin=0.01)
    assert report.verdict == "UNRESOLVED"


def test_a_resolution_at_or_below_zero_is_no_certificate() -> None:
    """The carrier of 26 October read closed on a resolution of -0.0014, which `<= margin` let through."""
    for resolution in (-0.0014, 0.0, float("nan"), float("-inf")):
        report = _report(periphery_width=12, leak=0.0, leak_lower=-0.002, leak_upper=0.004,
                         smallest_leak_resolved=resolution, margin=0.01)
        assert report.verdict == "UNRESOLVED", resolution


def test_a_plant_found_only_by_one_fold_does_not_set_the_resolution(monkeypatch) -> None:
    """A planted leak read open by one fold, with its pooled leak below zero, shows no reach."""
    import numpy as np

    import core.subject.closure as closure

    calls = []

    def scored(*args, **kwargs):
        calls.append(1)
        # The width search is wide enough at once; every plant after it is read
        # open by one fold with its pooled leak below zero.
        if len(calls) == 1:
            return {"leak": 0.05, "leak_lower": 0.04, "floor_high": 0.0}
        return {"leak": -0.002, "leak_lower": -0.004, "floor_high": 0.0}

    monkeypatch.setattr(closure, "_scored", scored)
    monkeypatch.setattr(closure, "_opens", lambda reading: True)
    rng = np.random.default_rng(0)
    now, env, nxt, outside = rng.normal(size=(40, 3)), rng.normal(size=(40, 1)), rng.normal(size=(40, 3)), rng.normal(size=(40, 2))
    result = closure._resolution(now, env, nxt, outside, seed=0, draws=1)
    assert result["smallest_leak_resolved"] is None
    assert result["detected"] is False


def test_a_leak_inside_its_own_shuffled_floor_is_not_open() -> None:
    report = _report(periphery_width=12, leak=0.01, shuffled_leak=0.02, floor_high=0.04,
                     leak_lower=-0.01, leak_upper=0.03)
    assert report.verdict == "UNRESOLVED"


def test_a_real_leak_is_open() -> None:
    report = _report(periphery_width=12, leak=0.20, shuffled_leak=0.02, floor_high=0.05,
                     leak_lower=0.12, leak_upper=0.28, margin=0.5, smallest_leak_resolved=0.01)
    assert report.measured
    assert report.verdict == "OPEN"
    assert not report.closed and report.decisive


def test_one_open_fold_keeps_the_core_from_closing() -> None:
    report = _report(periphery_width=12, leak=0.003, leak_lower=-0.001, leak_upper=0.006,
                     smallest_leak_resolved=0.008, margin=0.01, leaking_folds=1)
    assert report.verdict == "OPEN"


class _Deep:
    def __init__(self) -> None:
        for index in range(600):
            setattr(self, f"a{index:04d}", float(index))


class _Other:
    def __init__(self) -> None:
        self.z_moves = 1.0


def test_one_subtree_cannot_spend_the_whole_budget() -> None:
    """The kernel's own constants used to fill four hundred slots alone."""
    out: dict[str, float] = {}
    share = MAX_PERIPHERY // 2
    _numbers(_Deep(), "deep", out, ceiling=share)
    assert len(out) <= share
    _numbers(_Other(), "other", out, ceiling=MAX_PERIPHERY)
    assert "other.z_moves" in out, "the second source never got a slot"


def test_a_missing_key_reads_as_zero_rather_than_dropping_the_frame() -> None:
    matrix, names = periphery_matrix([{"a": 1.0}, {"a": 2.0, "b": 3.0}])
    assert names == ("a", "b")
    assert matrix.shape == (2, 2)
    assert matrix[0, 1] == 0.0


def test_the_cap_covers_what_the_machine_carries() -> None:
    """It was 400 when the walk was exhausted at 2,758, and 16,000 when a campaign on 29 December 2026 read 19,949 at its
    160th turn and was still finding 33 more a turn, about 94,000 by its end.

    A bound on cost rather than on what may be looked at. What stops one
    organ's array from swamping the core is the per-source ceiling, and this
    only stops the walk being unbounded.
    """
    assert MAX_PERIPHERY > 94_000


def test_hitting_the_cap_is_still_reported() -> None:
    """A larger machine must be able to say the walk stopped early."""
    from core.subject.closure import coverage

    row = coverage()
    assert "hit_the_cap" in row
    assert "numbers_read" in row
