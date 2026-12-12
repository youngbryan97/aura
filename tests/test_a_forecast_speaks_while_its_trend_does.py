"""A forecast of her own memory holds her back for as long as the trend it was made from bears it out, and no longer
(core/autonomic/allostasis.py).

LIVE 12 December 2026 eight processes gathering her lessons began, her process tree was foretold to cross its red line,
and they ended. The last crossing time stood and counted down: "conserving: red-line crossing forecast in 30min", 29, 28,
with her tree far under the line, and her metabolism, which begins her practice, deferred to it each minute."""
from __future__ import annotations

import random

import pytest

from core.autonomic.allostasis import AllostasisEngine, VitalSpec

pytestmark = pytest.mark.unit

RED = 38_000.0


def _minutes(tmp_path, shape, *, seed: int, minutes: int = 110) -> tuple[AllostasisEngine, list[tuple[int, float, str]]]:
    """Each minute of a run whose process tree takes ``shape``: the minute, the tree's size and the tier it left her in."""
    rng, clock = random.Random(seed), [0.0]
    engine = AllostasisEngine(
        specs=(VitalSpec("process_tree_rss_mb", "process-tree memory", "MB", amber=30_000.0, red=RED, setpoint=22_000.0,
                         min_meaningful_slope=1024.0 / 3600.0),),
        now_fn=lambda: clock[0], data_dir=tmp_path / str(seed), significance_alpha=0.05)
    seen = []
    for minute in range(minutes):
        clock[0] = 1e6 + minute * 60
        size = shape(minute, rng)
        seen.append((minute, size, engine.ingest({"process_tree_rss_mb": size}).tier.name))
    return engine, seen


def _lessons_that_come_and_go(minute: int, rng: random.Random) -> float:
    return 19_000 + min(minute, 20) * 350 + rng.choice((0, 0, 3_500)) + rng.uniform(-400, 400)


def _growth_that_goes_on(minute: int, rng: random.Random) -> float:
    return 20_000 + minute * 260 + rng.uniform(-900, 900)


def test_growth_that_has_stopped_runs_down_to_no_crisis(tmp_path) -> None:
    held = 0
    for seed in range(40):
        _engine, seen = _minutes(tmp_path, _lessons_that_come_and_go, seed=seed)
        after = [tier for minute, _size, tier in seen if minute > 30]
        assert "PROTECTING" not in after, f"seed {seed}: a countdown nobody revised ran out"
        held += after.count("CONSERVING")
    # 33 minutes of 3,160 before, 18 of them as if the line were about to be crossed.
    assert held <= 12


def test_growth_that_goes_on_is_met_as_it_was(tmp_path) -> None:
    for seed in range(8):
        _engine, seen = _minutes(tmp_path, _growth_that_goes_on, seed=seed)
        first = next(minute for minute, size, tier in seen if tier == "PROTECTING")
        crossed = next((minute for minute, size, _tier in seen if size >= RED), 110)
        assert first <= crossed, f"seed {seed}: protected at {first}, the line crossed at {crossed}"


def test_one_not_borne_out_is_still_scored_and_speaks_again_if_its_trend_returns(tmp_path) -> None:
    engine, _seen = _minutes(tmp_path, _growth_that_goes_on, seed=1, minutes=40)
    (forecast,) = [f for f in engine._open_forecasts.values() if f.threshold_name == "red"]
    now = engine._now()
    assert forecast in engine._current_forecasts(now)
    trends, engine._trend_pass = engine._trend_pass, lambda _now: {}
    engine._refresh_forecasts(now)
    assert forecast.not_borne_out_since == now and engine._nearest_crisis(now) == (None, None)
    assert forecast in engine._open_forecasts.values() and forecast.status == "open", "it was let off being scored"
    engine._trend_pass = trends
    engine._refresh_forecasts(now)
    assert not forecast.not_borne_out_since and engine._nearest_crisis(now)[0] is forecast


def test_a_model_loading_with_a_forecast_open_lets_the_forecast_go(tmp_path) -> None:
    """LIVE 12 December 2026, 20:11 UTC: the outcome was given twice over to the method that ends a forecast, so a model
    let go while one was open failed her metabolism's beat."""
    engine, _seen = _minutes(tmp_path, _growth_that_goes_on, seed=1, minutes=40)
    still_open = list(engine._open_forecasts.values())
    assert still_open
    engine.ingest({"process_tree_rss_mb": 30_000.0, "model_load_active": True}, at=engine._now() + 60)
    assert not engine._open_forecasts
    assert {forecast.status for forecast in still_open} == {"superseded"}
