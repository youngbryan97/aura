"""The maintenance test, on made systems whose answer is known, and the switch that stops one process of hers."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from core.subject.maintenance import AGAIN, judge_maintenance, moments_needed, spread_of
from tools.run_maintenance import her_processes, without

MOMENTS, TURNS = 24, 12
DOMAINS = {"heat": slice(0, 2), "food": slice(2, 4), "talk": slice(4, 6)}
WORKERS = ("stove", "larder", "scribe")


def _live(stopped: str, moment: int, *, coupled: bool) -> tuple[np.ndarray, np.ndarray]:
    """A house that cools and empties. The stove heats while there is food, the larder fills while there is heat."""
    draw = np.random.default_rng(moment)
    heat, food = 1.0 + 0.1 * draw.standard_normal(2), 1.0 + 0.1 * draw.standard_normal(2)
    rows, work = [], []
    for _ in range(TURNS):
        talk, noise = draw.standard_normal(2), 0.05 * draw.standard_normal((2, 2))
        stove = np.zeros(2) if stopped == "stove" else 0.3 * (np.clip(food, 0.0, 1.0) if coupled else np.ones(2))
        larder = np.zeros(2) if stopped == "larder" else 0.3 * (np.clip(heat, 0.0, 1.0) if coupled else np.ones(2))
        scribe = 0.0 if stopped == "scribe" else 0.2
        heat, food = 0.7 * heat + stove + noise[0], 0.7 * food + larder + noise[1]
        rows.append(np.concatenate([heat, food, talk]))
        work.append([np.abs(stove).mean(), np.abs(larder).mean(), scribe])
    return np.asarray(rows), np.asarray(work)


def _run(*, coupled: bool) -> dict:
    readings, work = {}, {}
    for stopped in ("", AGAIN, *WORKERS):
        lives = [_live(stopped, moment, coupled=coupled) for moment in range(MOMENTS)]
        readings[stopped], work[stopped] = (np.asarray(part) for part in zip(*lives, strict=True))
    return judge_maintenance(readings, work, DOMAINS, WORKERS)


def test_two_that_keep_each_other_are_found_and_the_scribe_is_not() -> None:
    said = _run(coupled=True)
    assert said["measured"] and said["holds"]
    assert set(said["keeps"]) == {"stove", "larder"}
    assert said["lasts_without"] == ["scribe"]
    assert said["keep_each_other"] == ["larder", "stove"]
    assert said["kept_by_none"] == ["talk"]


def test_two_that_only_keep_the_house_do_not_keep_each_other() -> None:
    said = _run(coupled=False)
    assert said["holds"]
    assert set(said["keeps"]["stove"]) == {"heat"} and set(said["keeps"]["larder"]) == {"food"}
    assert said["keep_each_other"] == [] and said["keeps_going"] == {}


def test_a_system_that_lasts_as_well_without_them_does_not_pass() -> None:
    lives = np.random.default_rng(3).standard_normal((MOMENTS, TURNS, 6))
    work = np.ones((MOMENTS, TURNS, 3))
    every = ("", AGAIN, *WORKERS)
    said = judge_maintenance(dict.fromkeys(every, lives), dict.fromkeys(every, work), DOMAINS, WORKERS)
    assert said["measured"] and not said["holds"]
    assert said["lasts_without"] == list(WORKERS)


def test_a_domain_that_only_stops_moving_is_counted_apart() -> None:
    lives = np.random.default_rng(4).uniform(-1.0, 1.0, (MOMENTS, TURNS, 6))
    held = lives.copy()
    held[:, :, 4:] = 0.0
    work = np.ones((MOMENTS, TURNS, 3))
    said = judge_maintenance({"": lives, AGAIN: lives, "scribe": held}, {"": work, AGAIN: work, "scribe": work}, DOMAINS, WORKERS)
    assert said["stands_still_without"] == {"scribe": ["talk"]}
    assert not said["holds"]


def test_copies_that_differ_with_nothing_stopped_measure_nothing() -> None:
    lives = np.random.default_rng(5).uniform(-1.0, 1.0, (MOMENTS, TURNS, 6))
    work = np.ones((MOMENTS, TURNS, 3))
    said = judge_maintenance({"": lives, AGAIN: lives + 9.0, "scribe": lives}, dict.fromkeys(("", AGAIN, "scribe"), work), DOMAINS, WORKERS)
    assert not said["measured"] and not said["holds"] and said["why"]


def test_a_range_is_never_taken_from_one_moment() -> None:
    lives, work = np.zeros((2, TURNS, 6)), np.zeros((2, TURNS, 3))
    with pytest.raises(ValueError):
        judge_maintenance({"": lives, "scribe": lives}, {"": work, "scribe": work}, DOMAINS, WORKERS)


def test_a_reading_that_never_moves_divides_nothing_by_nothing() -> None:
    assert spread_of(np.asarray([[1.0, 2.0], [1.0, 4.0]])).tolist() == [1.0, 1.0]


class _Phase:
    def __init__(self) -> None:
        self.ran = 0

    async def execute(self, state, objective=None):
        self.ran += 1
        return state


class Feeling(_Phase):
    pass


class Planning(_Phase):
    pass


class _Mesh:
    def __init__(self) -> None:
        self.ticks = 0

    def _tick(self) -> None:
        self.ticks += 1


class _Runtime(SimpleNamespace):
    async def _consciousness_tick(self) -> None:
        self.beats += 1

    async def _integrate_substrate(self, _frame: int) -> None:
        self.flows += 1

    def _step_ontogeny(self, _reading) -> None:
        self.grew += 1


def _runtime() -> _Runtime:
    organism = SimpleNamespace(bridge=SimpleNamespace(neural_mesh=_Mesh()), consciousness=None, world_model=None)
    return _Runtime(kernel=SimpleNamespace(_phases=[Feeling(), Planning()]), organism=organism, beats=0, flows=0, grew=0)


async def _a_turn(runtime: _Runtime) -> tuple[int, ...]:
    from core.subject.steppable import step_once

    for phase in runtime.kernel._phases:
        await phase.execute(None, objective="")
    await step_once(runtime.organism, 0, seconds=0.1)
    await runtime._integrate_substrate(0)
    await runtime._consciousness_tick()
    runtime._step_ontogeny(None)
    feeling, planning = runtime.kernel._phases
    return feeling.ran, planning.ran, runtime.organism.bridge.neural_mesh.ticks, runtime.flows, runtime.beats, runtime.grew


def test_the_list_is_read_from_what_runs() -> None:
    assert set(her_processes(_runtime())) == {"Feeling", "Planning", "NeuralMesh", "substrate", "heartbeat", "ontogeny"}


@pytest.mark.parametrize("place, process", enumerate(("Feeling", "Planning", "NeuralMesh", "substrate", "heartbeat", "ontogeny")))
def test_one_is_stopped_and_only_that_one_and_it_runs_again_after(place: int, process: str) -> None:
    runtime = _runtime()
    with without(runtime, process):
        during = asyncio.run(_a_turn(runtime))
    after = asyncio.run(_a_turn(runtime))
    assert during == tuple(0 if i == place else 1 for i in range(6))
    assert after == tuple(count + 1 for count in during)


def test_a_process_she_does_not_have_is_refused() -> None:
    with pytest.raises(KeyError), without(_runtime(), "Knitting"):
        pass


def test_too_few_moments_to_find_anything_is_said_and_is_no_verdict() -> None:
    """Four moments could never pass the bar, and a run of four once reported that nothing of hers keeps her going."""
    readings, work = {}, {}
    for stopped in ("", AGAIN, *WORKERS):
        lives = [_live(stopped, moment, coupled=True) for moment in range(4)]
        readings[stopped], work[stopped] = (np.asarray(part) for part in zip(*lives, strict=True))
    said = judge_maintenance(readings, work, DOMAINS, WORKERS)
    assert not said["measured"] and not said["holds"]
    assert str(moments_needed(12, 0.01)) in said["why"]


def test_the_fewest_moments_are_the_ones_that_could_pass() -> None:
    fewest = moments_needed(420, 0.01)
    assert 0.5**fewest <= 0.01 / 420 < 0.5 ** (fewest - 1)
