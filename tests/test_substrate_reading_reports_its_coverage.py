"""A dead substrate must not read the same as a calm one.

CP126 (high), core/brain/latent_bridge.py: "Partial and total substrate
failures collapse to healthy defaults. Missing services and many errors
return biologically plausible defaults, anti-trap absence is only debug
logged, and viability lookup failure is silently ignored; the output carries
no degraded flag, missing-channel list, uncertainty, freshness, or receipt."

The defaults are plausible on purpose — a caller needs a number to sample
with. What was wrong is that nothing downstream could tell "she is settled"
from "nothing is reporting", and inference temperature, top_p and token
budget are derived from exactly that difference.

Writing the provenance surfaced a second, larger defect. A single
try/except wrapped every channel read, so the FIRST failing service silently
skipped all the rest: one unavailable homeostasis engine blanked phi, free
energy, neurochemistry, affect, active inference and the causal vector, and
the result was still handed back as an ordinary substrate state. Each
channel now has its own guard.
"""
from __future__ import annotations

import pytest

from core.brain import latent_bridge as lb


class TestOneFailingChannelDoesNotBlankTheRest:
    """The larger defect: a shared try/except made the first failure fatal
    to every later read."""

    def test_a_raising_first_channel_leaves_the_others_readable(self, monkeypatch):
        from core.container import ServiceContainer

        real_get = ServiceContainer.get.__func__

        def _get(cls, name, default="_SENTINEL"):
            if name in ("homeostasis_engine", "homeostatic_engine"):
                raise RuntimeError("homeostasis is down")
            return real_get(cls, name, default)

        monkeypatch.setattr(ServiceContainer, "get", classmethod(_get))
        reading = lb._read_substrate_detailed()
        # It must still return a usable reading rather than aborting.
        assert set(reading.values) == set(lb.DEFAULT_SUBSTRATE_STATE)
        assert "vitality" not in reading.sourced

    def test_each_channel_is_guarded_separately(self):
        import inspect

        source = inspect.getsource(lb._read_substrate_detailed)
        # One guard helper, applied per channel.
        assert source.count("_channel(") >= 8


class TestTheReadingCarriesItsProvenance:
    def test_defaulted_channels_are_named(self):
        reading = lb._read_substrate_detailed()
        assert set(reading.sourced).isdisjoint(reading.defaulted)
        assert set(reading.sourced) | set(reading.defaulted) >= set(lb.DEFAULT_SUBSTRATE_STATE)

    def test_a_fully_unsourced_read_is_degraded(self, monkeypatch):
        from core.container import ServiceContainer

        monkeypatch.setattr(
            ServiceContainer, "get", classmethod(lambda cls, name, default=None: None),
        )
        reading = lb._read_substrate_detailed()
        assert reading.coverage == 0.0
        assert reading.degraded is True

    def test_coverage_is_a_fraction(self):
        assert 0.0 <= lb._read_substrate_detailed().coverage <= 1.0

    def test_the_reading_is_stamped(self):
        assert lb._read_substrate_detailed().read_at > 0

    def test_the_receipt_is_serializable(self):
        payload = lb._read_substrate_detailed().to_dict()
        assert payload["schema"] == "aura.substrate_reading.v1"
        assert set(payload) >= {"coverage", "degraded", "sourced", "defaulted", "read_at"}


class TestValuesStayUsable:
    """Reporting degradation must not stop the caller getting numbers —
    inference still has to pick a temperature."""

    def test_every_channel_has_a_value(self):
        values = lb._read_substrate_detailed().values
        assert set(values) == set(lb.DEFAULT_SUBSTRATE_STATE)
        assert all(isinstance(v, float) for v in values.values())

    def test_the_legacy_accessor_is_unchanged(self):
        """Existing callers take a plain dict and must keep working."""
        plain = lb._read_substrate()
        assert isinstance(plain, dict)
        assert set(plain) == set(lb.DEFAULT_SUBSTRATE_STATE)

    def test_inference_params_still_compute(self):
        params = lb.current_inference_params()
        assert params["temperature"] > 0
        assert params["max_tokens"] > 0


def test_selected_phi_moves_sampling_and_an_observed_zero_is_not_a_missing_sample(monkeypatch):
    from core.consciousness.phi_core import PhiCore, PhiResult
    from core.container import ServiceContainer

    engine = PhiCore()
    services = {"phi_core": engine}
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: services.get(name, default)))
    assert "phi" in lb._read_substrate_detailed().defaulted
    for measured in (0.0, 0.42):
        engine._last_result = PhiResult(measured, [0], [1], measured, [measured], 64)
        reading = lb._read_substrate_detailed()
        assert reading.sourced == {"phi"}
        assert reading.values["phi"] == lb._read_substrate_legacy()["phi"] == measured
        assert lb.compute_inference_params().top_p == pytest.approx(0.95 - 0.2 * measured)
    engine._last_result = None
    assert "phi" in lb._read_substrate_detailed().defaulted


def test_expired_phi_remains_readable_as_telemetry_without_steering(monkeypatch):
    from dataclasses import replace
    from time import time

    from core.consciousness.phi_core import PHI_CONTROL_FRESHNESS_S, PhiCore, PhiResult
    from core.container import ServiceContainer

    engine = PhiCore()
    monkeypatch.setattr(ServiceContainer, "get",
                        classmethod(lambda cls, name, default=None: engine if name == "phi_core" else default))
    measured = PhiResult(0.6, [0], [1], 0.6, [0.6], 64)
    for invalid in (replace(measured, computed_at=time() - PHI_CONTROL_FRESHNESS_S - 1),
                    replace(measured, computed_at=time() + 60),
                    replace(measured, tpm_n_samples=0)):
        engine._last_result = invalid
        assert "phi" in lb._read_substrate_detailed().defaulted
        assert lb.compute_inference_params().top_p == pytest.approx(0.95)
        assert engine.current_phi == 0.6


def test_each_field_requires_its_own_finite_reading(monkeypatch):
    from types import SimpleNamespace

    from core.being.causal_self_state import CausalSelfVector, CausalSignal
    from core.container import ServiceContainer

    services = {
        "phi_core": SimpleNamespace(measured_phi=float("nan")),
        "free_energy_engine": SimpleNamespace(current=SimpleNamespace(arousal=0.0, free_energy=0.0)),
        "affect_engine": SimpleNamespace(get_snapshot=lambda: {"emotions": {"curiosity": 0.34}}),
        "neurochemical_system": SimpleNamespace(get_snapshot=lambda: {
            "serotonin": {"level": 0.5, "effective": 0.87}, "cortisol": {"effective": float("inf")},
        }),
        "spiking_active_inference": SimpleNamespace(snapshot=lambda: {"status": "idle"}),
        "being_runtime": SimpleNamespace(_last_causal_self_vector=CausalSelfVector({
            "verification_need": CausalSignal("verification_need", 0.75, "test", 1.0),
            "metabolic_budget": CausalSignal("metabolic_budget", 0.05, "test", 0.0, status="unobserved"),
        })),
    }
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: services.get(name, default)))
    reading = lb._read_substrate_detailed()
    assert {key: reading.values[key] for key in reading.sourced} == {
        "free_energy": 0.0, "arousal": 0.0, "curiosity": 0.34, "serotonin": 0.87, "causal_verification_need": 0.75,
    }
    assert all(reading.values[key] == lb.DEFAULT_SUBSTRATE_STATE[key] for key in reading.defaulted)
