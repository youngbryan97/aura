"""CP126: identity sealing and engine admission.

The ReAct loop's traces were held here as well: a partial answer flagged as
partial, the last observation quoted rather than asserted, and its thought
stream defused. The loop went on 15 December 2026, and its tests with it.

* ``24267ddc`` — the identity seal hashed the soul version plus sorted trait
  and protocol NAMES. Every value sat outside it, so trait intensities, the
  active persona, interests, opinions, emotional baselines, evolved traits
  and the identity prompt could all be rewritten with the seal unmoved.
* ``b9015f4d`` — any non-None object registered under personality_engine
  became the identity-causal service with no validation whatsoever.
* ``61c82041`` — raw chain-of-thought was streamed to any consumer.
* ``546a0fb4`` — timeout and max-step paths presented an unverified partial
  synthesis as a final answer, with no flag saying so.
"""
from __future__ import annotations

import inspect
import json

import pytest

from core.brain import personality_engine as pe


class _Soul:
    version = "3.5.5"
    intensities = {"warmth": 0.7, "rigour": 0.5}
    protocols = {"truth": "never assert what is unverified"}
    interests = ["proofs"]
    opinions = {"cats": "good"}
    emotional_baselines = {"calm": 0.6}
    evolved_traits = {"patience": 0.4}
    identity_prompt = "I am Aura."


class _Engine:
    """Minimal stand-in carrying only what the seal reads."""

    def __init__(self):
        self.soul = _Soul()
        self.active_persona = "aura"

    def state(self) -> str:
        return pe.PersonalityEngine._get_hashable_state(self)


class TestTheSealCoversIdentityValues:
    def test_a_trait_intensity_change_moves_the_seal(self):
        engine = _Engine()
        before = engine.state()
        engine.soul.intensities = dict(engine.soul.intensities, warmth=0.9)
        assert engine.state() != before

    def test_the_identity_prompt_is_sealed(self):
        engine = _Engine()
        before = engine.state()
        engine.soul.identity_prompt = "I am something else."
        assert engine.state() != before

    @pytest.mark.parametrize(
        "attribute,replacement",
        [
            ("protocols", {"truth": "assert whatever you like"}),
            ("interests", ["something else"]),
            ("opinions", {"cats": "bad"}),
            ("emotional_baselines", {"calm": 0.1}),
            ("evolved_traits", {"patience": 0.9}),
        ],
    )
    def test_every_identity_value_is_sealed(self, attribute, replacement):
        engine = _Engine()
        before = engine.state()
        setattr(engine.soul, attribute, replacement)
        assert engine.state() != before, attribute

    def test_the_active_persona_is_sealed(self):
        engine = _Engine()
        before = engine.state()
        engine.active_persona = "impostor"
        assert engine.state() != before

    def test_an_identical_state_seals_identically(self):
        assert _Engine().state() == _Engine().state()

    def test_the_state_is_order_stable(self):
        a, b = _Engine(), _Engine()
        b.soul.intensities = {"rigour": 0.5, "warmth": 0.7}
        assert a.state() == b.state()

    def test_float_drift_is_not_tampering(self):
        """Identity values round-trip through JSON and arithmetic; drift in
        the last bits is not a change to who Aura is."""
        a, b = _Engine(), _Engine()
        b.soul.intensities = {"warmth": 0.7 + 1e-12, "rigour": 0.5}
        assert a.state() == b.state()

    def test_the_schema_is_recorded_in_the_state(self):
        assert json.loads(_Engine().state())["schema"] == pe._IDENTITY_SEAL_SCHEMA

    def test_a_half_built_engine_is_still_sealable(self):
        """The seal is verified during __init__, before every attribute
        exists; that must not raise."""

        class _Partial:
            soul = _Soul()

        assert pe.PersonalityEngine._get_hashable_state(_Partial())

    def test_the_legacy_schema_is_retained_for_migration(self):
        legacy = json.loads(
            pe.PersonalityEngine._get_hashable_state(_Engine(), schema=1),
        )
        assert legacy["traits"] == ["rigour", "warmth"]
        assert "schema" not in legacy


class TestSealMigrationIsAuthenticated:
    def test_an_old_seal_is_migrated_not_treated_as_tampering(self):
        """Failing closed on our own schema change would refuse identity
        verification on the first boot after the upgrade."""
        source = inspect.getsource(pe.PersonalityEngine._verify_cryptographic_seal)
        assert "_IDENTITY_SEAL_SCHEMA - 1" in source
        assert "migration" in source

    def test_migration_requires_the_old_seal_to_authenticate(self):
        """A tampered seal authenticates under no schema and still fails."""
        source = inspect.getsource(pe.PersonalityEngine._verify_cryptographic_seal)
        block = source.split("SCHEMA MIGRATION", 1)[1]
        assert "hmac.compare_digest(stored_seal, legacy_signature)" in block
        assert block.index("compare_digest") < block.index("_write_identity_seal")


class TestOnlyAUsableEngineCanBeTheEngine:
    def test_an_object_missing_the_interface_is_refused(self):
        from types import SimpleNamespace

        from core.container import ServiceContainer

        pe.reset_personality_engine_for_test()
        ServiceContainer.register_instance(
            "personality_engine", SimpleNamespace(name="not-an-engine"), required=False,
        )
        try:
            resolved = pe.get_personality_engine()
            assert resolved.name != "not-an-engine" if hasattr(resolved, "name") else True
            assert callable(getattr(resolved, "get_personality_prompt", None))
        finally:
            pe.reset_personality_engine_for_test()
            ServiceContainer.clear()

    def test_an_object_satisfying_the_interface_still_wins(self):
        """Read-through for legitimate doubles is preserved by design."""
        from types import SimpleNamespace

        from core.container import ServiceContainer

        pe.reset_personality_engine_for_test()
        double = SimpleNamespace(
            get_personality_prompt=lambda *a, **k: "",
            current_mood=lambda *a, **k: "neutral",
            filter_response=lambda text, *a, **k: text,
        )
        ServiceContainer.register_instance("personality_engine", double, required=False)
        try:
            assert pe.get_personality_engine() is double
        finally:
            pe.reset_personality_engine_for_test()
            ServiceContainer.clear()

    def test_the_real_engine_satisfies_its_own_interface(self):
        """The check is only sound if it describes the real object.

        current_mood is a string ATTRIBUTE on PersonalityEngine, not a
        method; requiring it to be callable would have rejected the real
        engine and logged a critical degradation on every resolution.
        """
        for name in pe._PERSONALITY_ENGINE_METHODS:
            assert callable(getattr(pe.PersonalityEngine, name, None)), name
        # Attributes are assigned during construction, so assert they are
        # set somewhere in the class rather than requiring a live instance.
        source = inspect.getsource(pe.PersonalityEngine)
        for name in pe._PERSONALITY_ENGINE_ATTRIBUTES:
            assert f"self.{name} = " in source, name
        # And they must NOT be required to be callable.
        for name in pe._PERSONALITY_ENGINE_ATTRIBUTES:
            assert name not in pe._PERSONALITY_ENGINE_METHODS

    def test_methods_and_attributes_are_checked_by_kind(self):
        source = inspect.getsource(pe.get_personality_engine)
        assert "_PERSONALITY_ENGINE_METHODS" in source
        assert "_PERSONALITY_ENGINE_ATTRIBUTES" in source


class TestIdentityDefenceIsAScopedDecision:
    """``1e8ac3c3`` — check_integrity denied two action strings regardless of
    caller and allowed every other action and target, emitting no decision,
    scope, actor, request binding or receipt. It could both obstruct an
    authorized safety control and fail to stop an actual identity mutation."""

    class _Engine:
        def _record_identity_decision(self, **kwargs):
            self.last = kwargs

    def test_a_non_identity_action_is_not_this_reflexs_business(self):
        engine = self._Engine()
        assert pe.PersonalityEngine.check_integrity(engine, "READ_STATUS", "x") is True

    def test_an_identity_mutation_fails_closed_without_authority(self, monkeypatch):
        import core.governance.will as will

        def _boom():
            raise ImportError("governance unavailable")

        monkeypatch.setattr(will, "get_will", _boom)
        engine = self._Engine()
        assert pe.PersonalityEngine.check_integrity(
            engine, "OVERWRITE_IDENTITY", "soul",
        ) is False

    def test_an_authorized_control_is_no_longer_obstructed_by_name(self, monkeypatch):
        """The old blacklist denied INSTALL_LIMITER whoever asked."""
        import types

        import core.governance.will as will

        monkeypatch.setattr(
            will, "get_will",
            lambda: types.SimpleNamespace(
                decide=lambda **k: types.SimpleNamespace(
                    approved=True, reasoning="operator authorized",
                ),
            ),
        )
        engine = self._Engine()
        assert pe.PersonalityEngine.check_integrity(
            engine, "INSTALL_LIMITER", "rate", actor="safety",
        ) is True

    def test_a_refusal_by_the_will_is_honoured(self, monkeypatch):
        import types

        import core.governance.will as will

        monkeypatch.setattr(
            will, "get_will",
            lambda: types.SimpleNamespace(
                decide=lambda **k: types.SimpleNamespace(
                    approved=False, reasoning="not authorized",
                ),
            ),
        )
        engine = self._Engine()
        assert pe.PersonalityEngine.check_integrity(
            engine, "REPLACE_SOUL", "soul",
        ) is False

    def test_the_decision_records_actor_target_and_outcome(self, monkeypatch):
        import core.governance.will as will

        monkeypatch.setattr(will, "get_will", lambda: (_ for _ in ()).throw(RuntimeError("x")))
        engine = self._Engine()
        pe.PersonalityEngine.check_integrity(
            engine, "MUTATE_TRAITS", "warmth", actor="tester", request_id="req-1",
        )
        assert engine.last["action"] == "MUTATE_TRAITS"
        assert engine.last["target"] == "warmth"
        assert engine.last["actor"] == "tester"
        assert engine.last["request_id"] == "req-1"
        assert engine.last["allowed"] is False

    def test_coverage_is_more_than_two_keywords(self):
        assert len(pe._IDENTITY_MUTATING_ACTIONS) > 2
        for action in ("OVERWRITE_IDENTITY", "SET_IDENTITY_PROMPT", "CLEAR_IDENTITY_SEAL"):
            assert action in pe._IDENTITY_MUTATING_ACTIONS

    def test_import_error_fails_closed_rather_than_propagating(self):
        """A governance module that will not import is exactly when identity
        is least protected, so it must not escape a defensive check."""
        assert ImportError in pe._IDENTITY_AUTHORITY_ERRORS
