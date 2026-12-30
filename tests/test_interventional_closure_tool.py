"""The interventional closure tool's own rules: what a swap carries, and what the verdict says."""
from __future__ import annotations

import inspect
from collections import Counter, OrderedDict, defaultdict, namedtuple

import pytest

from tools import run_interventional_closure
from tools.run_interventional_closure import (
    aligned,
    donor_offsets,
    failed_since,
    in_shard,
    periods_in_phase,
    verdict_of,
)

pytestmark = pytest.mark.unit


def test_a_swap_carries_state_and_leaves_the_receivers_instants():
    donor = {"level": 0.9, "last_update": 1_790_000_100.0, "inner": (("nested",), {"seen_at": 1_790_000_200.0, "n": 4})}
    receiver = {"level": 0.1, "last_update": 1_790_000_000.0, "inner": (("nested",), {"seen_at": 1_790_000_050.0, "n": 2})}
    swapped = aligned(donor, receiver)
    assert swapped["level"] == 0.9
    assert swapped["last_update"] == 1_790_000_000.0
    assert swapped["inner"][1]["n"] == 4
    assert swapped["inner"][1]["seen_at"] == 1_790_000_050.0


def test_a_swap_hands_each_owner_the_kind_of_container_it_gave():
    """An owner that reorders or counts in its own dict stopped the run when the swap returned a plain one."""
    Pair = namedtuple("Pair", "holder held")
    donor = {
        "ordered": OrderedDict([(3, {"seen_at": 1_790_000_200.0, "n": 4}), (5, {"n": 1})]),
        "grouped": defaultdict(list, {"a": [1]}),
        "counted": Counter("aab"),
        "pair": Pair("x", {"n": 2}),
    }
    receiver = {
        "ordered": OrderedDict([(3, {"seen_at": 1_790_000_050.0, "n": 2})]),
        "grouped": defaultdict(list, {"a": [9]}),
        "counted": Counter("b"),
        "pair": Pair("y", {"n": 7}),
    }
    swapped = aligned(donor, receiver)
    assert {name: type(held) for name, held in swapped.items()} == {name: type(held) for name, held in donor.items()}
    assert swapped["ordered"] == OrderedDict([(3, {"seen_at": 1_790_000_050.0, "n": 4}), (5, {"n": 1})])
    swapped["ordered"].move_to_end(3)
    assert list(swapped["ordered"]) == [5, 3]
    swapped["grouped"]["new"].append(1)
    assert swapped["pair"].held == {"n": 2}
    # The saved moments are used again for every other swap, so neither may change.
    assert list(donor["ordered"]) == [3, 5]
    assert donor["ordered"][3]["seen_at"] == 1_790_000_200.0
    assert "new" not in donor["grouped"] and list(receiver["ordered"]) == [3]


def test_a_monotonic_reading_is_the_receivers_too():
    assert aligned({"last_update_monotonic": 900.0}, {"last_update_monotonic": 100.0}) == {"last_update_monotonic": 100.0}


def test_the_verdict_names_residue_as_unresolved_never_closed():
    assert verdict_of([], [], decided=True) == "CLOSED"
    assert verdict_of(["belief_authority"], [], decided=True) == "OPEN"
    assert verdict_of([], [{"after": "x", "anchor": 0, "drift": 0.1}], decided=True) == "UNRESOLVED"
    assert verdict_of([], [], decided=False) == "UNRESOLVED"


def test_donors_one_anchor_and_half_the_bank_away():
    assert donor_offsets("1,half", 8) == [1, 4]
    assert donor_offsets("half", 6) == [3]
    assert donor_offsets("0,8,1", 8) == [1]


def test_no_cycle_shorter_than_the_spacing_hides_behind_the_donors():
    """Seed 23's one donor sat 48 turns away, in phase with every cycle of 2, 3, 4, 6, 8 or 12 turns.

    Six messages are 48 turns when a message comes every eighth turn, which is how
    the discourse tracker's cycle hid there. Anchors 13 turns apart with donors one
    anchor and half the bank away leave no cycle up to 12 turns in phase.
    """
    assert periods_in_phase([3], 16, 12) == [2, 3, 4, 6, 8, 12]
    assert periods_in_phase(donor_offsets("1,half", 8), 13, 12) == []


def test_shards_split_the_swaps_without_overlap_or_gap():
    names = [f"module:core.part_{i}:_state" for i in range(200)]
    shards = [[name for name in names if in_shard(name, f"{k}/5")] for k in range(5)]
    assert sorted(sum(shards, [])) == sorted(names)
    assert all(shards)
    assert all(in_shard(name, "0/1") for name in names)


def test_a_process_with_one_more_module_leaves_no_swap_to_nobody():
    """The five shards of 28 December numbered the swaps each for itself, and one had loaded a module the others had not."""
    names = [f"module:core.part_{i}:_state" for i in range(200)]
    lists = [names[:40] + ["module:core.late:_state"] + names[40:] if k == 1 else names for k in range(5)]
    tried = [name for k, listed in enumerate(lists) for name in listed if in_shard(name, f"{k}/5")]
    assert sorted(set(tried) & set(names)) == sorted(names)
    assert len(tried) == len(set(tried))


def test_anchors_thirteen_and_fourteen_apart_hide_no_period() -> None:
    """Anchors 13 apart hid every period 13 divides; 13 and 14 in turn hide none (external audit, 27 October)."""
    from tools.run_interventional_closure import (
        anchor_turns,
        donor_distances,
        periods_hidden,
        spacing_pattern,
    )

    even = anchor_turns(spacing_pattern("13"), 8)
    assert periods_hidden(donor_distances(even, [1, 4]), 120) == [13]
    turns = anchor_turns(spacing_pattern("13,14"), 8)
    assert turns == [13, 27, 40, 54, 67, 81, 94, 108]
    distances = donor_distances(turns, [1, 4])
    assert {13, 14, 54} <= set(distances)
    assert periods_hidden(distances, max(distances)) == []


def test_the_bank_takes_its_anchors_on_the_pattern() -> None:
    import asyncio
    from types import SimpleNamespace

    from core.subject.v25_runtime import collect_anchor_bank

    class Frame:
        def vector(self):
            return [0.0]

    taken: list[int] = []
    turn = {"n": 0}

    async def turn_once(condition):
        turn["n"] += 1
        return [Frame()]

    def snapshot():
        taken.append(turn["n"])
        return turn["n"]

    runtime = SimpleNamespace(turn_once=turn_once, snapshot=snapshot)
    asyncio.run(collect_anchor_bank(runtime, ["a", "b"], rounds=28, history_turns=2, spacings=[13, 14]))
    assert taken == [13, 27, 40, 54]


def test_a_part_with_one_field_swapped_still_takes_away_what_an_arm_added():
    """The swap built a plain dict, which cannot say what the part lacked, so an added field stayed for the next arm."""
    from types import SimpleNamespace

    from core.subject.interchange import with_one_changed
    from core.subject.snapshot import _organ_state, _restore_organ

    part = SimpleNamespace(count=1, level=0.5)
    saved = _organ_state(part)
    swapped = with_one_changed(saved, "level", 0.9)
    part.note = "from the last arm"
    _restore_organ(part, swapped)
    assert vars(part) == {"count": 1, "level": 0.9}
    assert saved["level"] == 0.5


def test_the_report_names_the_steps_that_failed_while_a_swap_was_measured():
    """A step cut off in one roll and not in its twin can make the two differ, and the report used not to name it."""
    before = {"heartbeat": 2, "substrate": 1}
    now = {"substrate": 1, "SlowPhase": 1, "heartbeat": 5}
    assert failed_since(before, now) == {"SlowPhase": 1, "heartbeat": 3}
    # What failed while the machine warmed up isn't put down to a swap.
    assert failed_since(now, dict(now)) == {}
    assert failed_since({}, {}) == {}


def test_a_failed_step_is_reported_and_decides_nothing():
    """The rule was fixed before the readings: a swap that moves the core reads open, whatever else went on."""
    source = inspect.getsource(run_interventional_closure.main)
    judged = source[source.index("verdict = verdict_of("):].split("\n", 1)[0]
    assert "failed" not in judged
    assert "failed" not in inspect.signature(verdict_of).parameters
    assert '"failed_phases": failed_since(failed_before, runtime.failures)' in source
