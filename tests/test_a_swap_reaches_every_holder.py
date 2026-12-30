"""A part swapped in from another moment is in every place that keeps it, and the closure test sees that it is.

On seed 71 (28 December) 19 of the 189 swaps that had something to swap changed nothing: the part was kept by a service
as well as by its module, and the restore wrote the service's copy over the swap. They had counted as swaps that moved
nothing.
"""

from __future__ import annotations

import sys
import threading
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from core.subject import as_imported, interchange, snapshot, snapshot_services
from core.subject.copies import identical
from core.subject.interchange import (
    Swapped,
    live_parts,
    made_late,
    one_name_each,
    part_now,
    parts_kept_by,
)
from core.subject.snapshot import (
    _module_state,
    _organ_state,
    _restore_module_state,
    _restore_organ,
    _service_state,
)
from tools.read_closure_parts import both, together
from tools.run_interventional_closure import (
    hybrid_snapshot,
    never_took,
    spilled,
    verdict_of,
    wrote_into_core,
)

pytestmark = pytest.mark.unit

UNIT = "module:core._body_probe:_BODY"


class Body:
    def __init__(self) -> None:
        self.fatigue = 0.1


class Mind:
    """A service that keeps the module's body as a field, as Aura's being runtime does."""

    def __init__(self, body: Body) -> None:
        self.body = body
        self.mood = 0.5


class Runtime:
    ORGAN_FIELDS = ()

    def __init__(self) -> None:
        self.kernel, self.organs, self.empty_at_calibration = SimpleNamespace(_phases=[]), None, frozenset()

    def snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(
            module_state=_module_state({"core._body_probe:_BODY"}), services=_service_state(), phases={}, organs={}
        )

    def restore(self, saved: SimpleNamespace) -> None:
        # Modules and then services, as the real one.
        _restore_module_state(saved.module_state)
        for name, fields in saved.services.items():
            _restore_organ(snapshot._built_services()[name], fields)


@pytest.fixture
def two_moments(monkeypatch):
    module = types.ModuleType("core._body_probe")
    Body.__module__ = module.__name__
    module._BODY = Body()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    mind = Mind(module._BODY)
    for place in (snapshot, snapshot_services, interchange):
        if hasattr(place, "_built_services"):
            monkeypatch.setattr(place, "_built_services", lambda: {"mind": mind})
    runtime = Runtime()
    here = runtime.snapshot()
    module._BODY.fatigue, mind.mood = 0.9, 0.2
    there = runtime.snapshot()
    # The hybrid the tool builds is a copy with one part replaced.
    monkeypatch.setattr("dataclasses.replace", lambda saved, **new: SimpleNamespace(**{**vars(saved), **new}))
    parts = live_parts(runtime, [here, there])
    kept = {name: parts_kept_by(part, frozenset(map(id, parts.values()))) for name, part in parts.items()}
    return runtime, module._BODY, mind, here, there, kept


def test_a_modules_part_that_a_service_keeps_too_is_swapped(two_moments):
    runtime, body, mind, here, there, kept = two_moments
    hybrid = hybrid_snapshot(here, there, UNIT, None, kept[UNIT])
    runtime.restore(hybrid)
    assert body.fatigue == 0.1, "written over by the service's copy: the fault this guards against"
    Swapped(hybrid, (UNIT,), kept).restore(runtime)
    assert body.fatigue == 0.9 and mind.body is body and mind.mood == 0.5


def test_a_service_is_swapped_without_the_part_it_keeps(two_moments):
    runtime, body, mind, here, there, kept = two_moments
    assert kept["mind"] == {("body",)}
    Swapped(hybrid_snapshot(here, there, "mind", None, kept["mind"]), ("mind",), kept).restore(runtime)
    assert mind.mood == 0.2 and body.fatigue == 0.1
    assert hybrid_snapshot(here, there, "mind", "body", kept["mind"]) is None, "the body is swapped under its own name"


def test_whether_a_swap_took_is_read_off_the_part(two_moments):
    runtime, body, mind, here, there, kept = two_moments
    stood = []
    for moment in (here, Swapped(hybrid_snapshot(here, there, UNIT, None, kept[UNIT]), (UNIT,), kept)):
        runtime.restore(moment) if moment is here else moment.restore(runtime)
        stood.append((part_now(runtime, UNIT, None, kept[UNIT]), part_now(runtime, "mind", None, kept["mind"])))
    assert not identical(stood[0][0], stood[1][0])
    assert identical(stood[0][1], stood[1][1]), "the service itself was not swapped"


@dataclass(frozen=True)
class Reading:
    novelty: float
    seen: int


def test_a_value_that_refuses_to_be_written_into_is_replaced(two_moments, monkeypatch):
    runtime = two_moments[0]
    module = types.ModuleType("core._reading_probe")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(Reading, "__module__", module.__name__)
    key = "core._reading_probe:_last"
    moments = []
    for reading in (Reading(0.1, 1), Reading(0.7, 2)):
        module._last = reading
        moments.append(SimpleNamespace(module_state=_module_state({key}), services={}, phases={}, organs={}))
    here, there = moments
    mine, theirs = here.module_state[key][0], there.module_state[key][0]
    swapped = Swapped(hybrid_snapshot(here, there, f"module:{key}", None), (f"module:{key}",), {})
    swapped.restore(runtime)
    assert module._last == Reading(0.7, 2) and mine == Reading(0.1, 1) and theirs == Reading(0.7, 2)
    runtime.restore(here)
    assert module._last is mine, "an untouched roll has its own back"


def test_an_object_in_two_fields_of_a_part_takes_the_swap_made_under_one(monkeypatch):
    # The later field is restored last, with this moment's copy of the same object.
    shared = Body()
    shared.lock = threading.Lock()  # kept by reference, and so taken apart field by field
    mind = SimpleNamespace(dreams=shared, pulse=shared, mood=0.5)
    for place in (snapshot, snapshot_services, interchange):
        if hasattr(place, "_built_services"):
            monkeypatch.setattr(place, "_built_services", lambda: {"mind": mind})
    runtime = Runtime()
    here = runtime.snapshot()
    shared.fatigue = 0.9
    there = runtime.snapshot()
    monkeypatch.setattr("dataclasses.replace", lambda saved, **new: SimpleNamespace(**{**vars(saved), **new}))
    hybrid = hybrid_snapshot(here, there, "mind", "dreams")
    Swapped(hybrid, ("mind",), {}).restore(runtime)
    assert shared.fatigue == 0.1, "written over by the other field: the fault this guards against"
    Swapped(hybrid, ("mind",), {}, (("mind", "dreams"),)).restore(runtime)
    assert shared.fatigue == 0.9 and mind.pulse is shared


def test_what_a_held_part_keeps_is_not_offered_as_something_outside(monkeypatch):
    from core.subject import carrier_reads, whole_state

    shared = Body()
    mind = SimpleNamespace(dreams=SimpleNamespace(host=shared, journal=1.0), pulse=SimpleNamespace(host=shared))
    for place in (snapshot, whole_state):
        monkeypatch.setattr(place, "_built_services", lambda: {"mind": mind})
    held = (carrier_reads.Held("mind", "pulse", "G"),)
    monkeypatch.setattr(carrier_reads, "HELD", held)
    monkeypatch.setattr(whole_state, "HELD", held)
    inside = whole_state.inside_held(SimpleNamespace(_phases=[]))
    assert id(shared) in inside and id(mind.dreams) not in inside
    mind.dreams.lock = threading.Lock()
    assert parts_kept_by(mind, inside) >= {("dreams", "host")}


def test_what_is_on_disk_and_what_a_layer_keeps_are_parts_too():
    def moment(rows: str, tick: int) -> dict:
        entries = {
            "/root/data/notes.jsonl": ("file", (tick, 0), rows),
            "/root/data/wants.json": ("file", (tick, 0), rows),
            f"/root/memory/episodic/mem-{tick:08x}.json": ("file", (tick, 0), rows),
        }
        return {"module_state": {}, "services": {}, "phases": {}, "organs": {}, "stores": {"root": "/root", "entries": entries},
                "layers": {"bridge": {"tick": tick}}, "singletons": {"budget": {"left": tick}}}

    @dataclass
    class Moment:
        module_state: dict
        services: dict
        phases: dict
        organs: dict
        stores: dict
        layers: dict
        singletons: dict

    here, there = Moment(**moment("one", 1)), Moment(**moment("two", 2))
    assert interchange.shelves([here, there]) == ["data/notes.jsonl", "data/wants.json", "memory/episodic/"]
    given = interchange.on_disk(hybrid_snapshot(here, there, "stores", "data/notes.jsonl").stores)
    assert given["/root/data/notes.jsonl"] == ("file", "two") and given["/root/data/wants.json"] == ("file", "one")
    # A collection is taken whole: its records of this moment go, and those of the other come.
    records = interchange.on_disk(hybrid_snapshot(here, there, "stores", "memory/episodic/").stores, "memory/episodic/")
    assert records == {"/root/memory/episodic/mem-00000002.json": ("file", "two")}
    again = Moment(**moment("one", 1) | {"stores": {"root": "/root", "entries": {
        name: (kind, (9, 9), held) for name, (kind, _, held) in here.stores["entries"].items()}}})
    assert hybrid_snapshot(here, again, "stores", "data/notes.jsonl") is None, "written at another time, and the same"
    assert hybrid_snapshot(here, there, "layer:bridge", None).layers == {"bridge": {"tick": 2}}
    given = hybrid_snapshot(here, there, "singleton:budget", None)
    assert given.singletons == {"budget": {"left": 2}} and given.layers is here.layers and given.stores is here.stores


def test_one_object_under_two_names_is_one_part_and_a_held_name_comes_first():
    one, two = Body(), Body()
    parts = {"loop": one, "LoopPhase": one, "organ:world": two, "module:w": two}
    assert one_name_each(parts, lambda name: name == "LoopPhase") == {
        "loop": "LoopPhase", "LoopPhase": "LoopPhase", "organ:world": "organ:world", "module:w": "organ:world",
    }


def test_a_part_kept_inside_one_that_is_taken_apart_is_found_and_left_alone():
    inner = Body()
    engine = SimpleNamespace(lock=threading.Lock(), body=inner, gain=0.3)
    owner = SimpleNamespace(engine=engine, level=1.0)
    kept = parts_kept_by(owner, frozenset({id(inner)}))
    assert kept == {("engine", "body")}
    mine = _organ_state(owner)
    inner.fatigue, engine.gain = 0.9, 0.8
    given = interchange.less_other_parts(_organ_state(owner), mine, kept)
    assert given["engine"][1]["gain"] == 0.8 and given["engine"][1]["body"].fatigue == 0.1


class Reporter:
    """A plain object that keeps a part with a name of its own, as the integrator's reporter keeps who matters to Aura."""

    def __init__(self, body: Body) -> None:
        self.body, self.said = body, 0


def test_a_part_kept_by_a_plain_object_inside_is_left_alone_too(two_moments):
    runtime, body, mind, _here, _there, _kept = two_moments
    del mind.body
    mind.reporter, mind.desk = Reporter(body), {"second": Reporter(body)}
    body.fatigue = 0.1
    here = runtime.snapshot()
    body.fatigue, mind.reporter.said, mind.desk["second"].said = 0.9, 5, 6
    there = runtime.snapshot()
    parts = live_parts(runtime, [here, there])
    kept = {name: parts_kept_by(part, frozenset(map(id, parts.values()))) for name, part in parts.items()}
    assert kept["mind"] == {("reporter", "body"), ("desk", "second", "body")}

    Swapped(hybrid_snapshot(here, there, "mind", None, kept["mind"]), ("mind",), kept).restore(runtime)
    assert (mind.reporter.said, mind.desk["second"].said, body.fatigue) == (5, 6, 0.1)
    assert mind.reporter.body is body and mind.desk["second"].body is body
    Swapped(hybrid_snapshot(here, there, "mind", "reporter", kept["mind"]), ("mind",), kept, (("mind", "reporter"),)).restore(runtime)
    assert (mind.reporter.said, mind.desk["second"].said, body.fatigue) == (5, 0, 0.1)
    # Both swapped together: the body keeps its own swap, in whichever order the two are written.
    for order in (("mind", UNIT), (UNIT, "mind")):
        both = hybrid_snapshot(hybrid_snapshot(here, there, "mind", None, kept["mind"]), there, UNIT, None, kept[UNIT])
        Swapped(both, order, kept).restore(runtime)
        assert (mind.reporter.said, body.fatigue) == (5, 0.9)


def test_a_cycle_of_objects_ends():
    one, two, body = Reporter(None), Reporter(None), Body()
    one.body, two.body, two.last = two, one, body
    assert parts_kept_by(SimpleNamespace(first=one), frozenset({id(body)})) == {("first", "body", "last")}


def test_a_swap_that_the_restore_wrote_into_the_core_is_told_apart():
    untouched = {"state.a": "1", "state.b": "1", "state.c": "1"}
    assert spilled([untouched, untouched], [{**untouched, "state.a": "2"}] * 2) == ["state.a"]
    assert spilled([untouched, {**untouched, "state.b": "9"}], [{**untouched, "state.b": "2"}] * 2) == [], "it doesn't stand still untouched"
    assert spilled([untouched], [untouched]) == []
    rows = {"a": {"spilled": ["state.a"]}, "b": {"spilled": []}, "c": {}}
    assert wrote_into_core(rows) == ["a"] and verdict_of([], [], True, wrote_into_core(rows)) == "UNRESOLVED"


def test_a_part_no_swap_changed_leaves_the_question_open():
    rows = {"a": {"tested": 4, "took": 0}, "b": {"tested": 4, "took": 4}, "c": {"tested": 0, "took": 0}, "d": {"tested": 2, "took": None}}
    assert never_took(rows) == ["a"]
    assert verdict_of([], [], True, never_took(rows)) == "UNRESOLVED"
    assert verdict_of([], [], True, []) == "CLOSED"


def test_a_part_made_on_first_use_is_tried_by_every_process_that_has_it(monkeypatch):
    runtime = SimpleNamespace(empty_at_calibration=frozenset({"core.a:_BUS"}))
    monkeypatch.setitem(as_imported._WATCH.born, "core.b", (frozenset(), {}))
    assert made_late(runtime, "module:core.a:_BUS") and made_late(runtime, "module:core.b:_GRAPH")
    assert not made_late(runtime, "module:core.c:_LEDGER") and not made_late(runtime, "mind")

    row = {"tested": 2, "took": 2, "moved_k": 1, "moved_held": 0, "max_k": 0.1, "held_keys": ["x"]}
    more = {**row, "moved_k": 0, "moved_held": 2, "max_k": 0.0, "held_keys": ["y"]}
    shard = {"enumerated_swaps": ["module:core.a:_BUS"], "moves_k_star": ["module:core.a:_BUS"], "residue": [], "verdict": "OPEN"}
    whole = together([
        {**shard, "results": {"module:core.a:_BUS": row}, "reached_outside": {"module:core.a:_BUS": {"z|n": 1}}},
        {**shard, "results": {"module:core.a:_BUS": more}, "reached_outside": {"module:core.a:_BUS": {"z|n": 2}}},
    ])
    assert whole["moved"]["module:core.a:_BUS"] == {
        "tested": 4, "took": 4, "moved_k": 1, "moved_held": 2, "max_k": 0.1, "held_keys": ["x", "y"], "spilled": [],
    }
    assert whole["never_took"] == [] and whole["mixed_objects"] == []
    assert together([{**shard, "moves_k_star": [], "results": {}, "mixed_objects": {"Topic": 3}}])["mixed_objects"] == ["Topic"]


def test_joined_shards_add_up_the_steps_that_failed():
    """A shard from before the count has none to give, and the joined report says so and doesn't read it as zero."""
    row = {"tested": 2, "took": 2, "moved_k": 0, "moved_held": 0, "max_k": 0.0, "held_keys": [], "spilled": []}
    shard = {"verdict": "CLOSED", "moves_k_star": [], "residue": [], "enumerated_swaps": ["made_on_use"], "tried_swaps": ["made_on_use"]}
    one = {**shard, "results": {"made_on_use": {**row, "failed_phases": {"SlowPhase": 1}}}, "failed_phases": {"SlowPhase": 1, "heartbeat": 1}}
    two = {**shard, "results": {"made_on_use": row}, "failed_phases": {"SlowPhase": 2}}
    whole = together([one, two])
    assert whole["failed_phases"] == {"SlowPhase": 3, "heartbeat": 1}
    assert both(one["results"]["made_on_use"], row)["failed_phases"] == {"SlowPhase": 1}
    assert "failed_phases" not in both(row, row)
    older = {name: held for name, held in two.items() if name != "failed_phases"}
    assert together([one, older])["failed_phases"] is None
