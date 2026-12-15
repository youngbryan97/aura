"""Grassmann states cross the process boundary, or Φ has no activation grounding.

The blocker this closes, stated exactly. ``_maybe_record_phi_residual`` resolved
PhiCore with ``ServiceContainer.has("phi_core")`` — an in-process lookup — while
generation runs in the MLX worker subprocess (``ctx.Process(target=
_mlx_worker_loop, ...)`` in mlx_client.py). The hook and the thing it feeds have
never shared a process, so the lookup was False on every token and the
activation-grounded complex read, on a boot with three hooks installed and seven
real generations:

    residual_stream_grassmann (insufficient_history:0/50 grassmann transitions)

Zero. Not "not enough yet" — none, ever, which is why no activation-grounded
live Φ has existed.

The fix mirrors ``_substrate_mem``, the shared array already passed
parent→worker for steering, in reverse. It is cheap because the Grassmann
encoder does the expensive part in the worker: ~5120 floats in, one byte out.
"""

from __future__ import annotations

import multiprocessing as mp
from types import SimpleNamespace

import pytest

from core.consciousness.phi_residual_channel import (
    RING_SLOTS,
    begin_stream,
    create_channel,
    drain,
    publish_state,
)


@pytest.fixture
def channel():
    return create_channel(mp.get_context("spawn"))


class TestTheRingCarriesStates:
    def test_what_is_published_is_drained(self, channel):
        for value in (0, 7, 42, 255):
            publish_state(channel, value)
        states, cursor = drain(channel, 0)
        assert states == [0, 7, 42, 255]
        assert cursor == 4

    def test_draining_twice_yields_nothing_the_second_time(self, channel):
        publish_state(channel, 5)
        _, cursor = drain(channel, 0)
        assert drain(channel, cursor) == ([], cursor)

    def test_new_states_arrive_incrementally(self, channel):
        publish_state(channel, 1)
        _, cursor = drain(channel, 0)
        publish_state(channel, 2)
        states, _ = drain(channel, cursor)
        assert states == [2]

    def test_states_are_masked_to_a_byte(self, channel):
        publish_state(channel, 300)
        states, _ = drain(channel, 0)
        assert states == [300 & 0xFF]


class TestItFailsSoftly:
    """A telemetry sample is never worth a generation."""

    def test_no_channel_publishes_nothing_and_raises_nothing(self):
        assert publish_state(None, 5) is False
        assert drain(None, 0) == ([], 0)

    def test_a_broken_channel_does_not_raise_into_the_forward_pass(self):
        class _Hostile:
            def __getitem__(self, _index):
                raise OSError("shared memory gone")

            def __setitem__(self, _index, _value):
                raise OSError("shared memory gone")

        assert publish_state(_Hostile(), 5) is False
        assert drain(_Hostile(), 0) == ([], 0)


class TestWrapping:
    def test_a_wrapped_ring_keeps_the_most_recent_states(self, channel):
        for value in range(RING_SLOTS + 50):
            publish_state(channel, value % 256)
        states, cursor = drain(channel, 0)
        assert len(states) == RING_SLOTS
        assert cursor == RING_SLOTS + 50
        # The newest survive; a gap widens the interval on Φ rather than
        # invalidating it, and blocking decode to guarantee delivery would not
        # be a trade worth making.
        assert states[-1] == (RING_SLOTS + 49) % 256

    def test_a_slot_overwritten_during_read_does_not_advance_the_cursor(self, channel):
        from core.consciousness.phi_residual_channel import _FIRST_SLOT

        publish_state(channel, 123)

        class _Overwrites:
            def __getitem__(self, index):
                if index == _FIRST_SLOT and channel[0] == 1:
                    for _ in range(RING_SLOTS):
                        publish_state(channel, 4)
                return channel[index]

        assert drain(_Overwrites(), 0) == ([], 0)
        assert drain(channel, 0) == ([4] * RING_SLOTS, RING_SLOTS + 1)

    def test_a_new_basis_opened_during_read_leaves_the_previous_cursor_untouched(self, channel):
        from core.consciousness.phi_residual_channel import _FIRST_SLOT

        begin_stream(channel, 12)
        publish_state(channel, 1)
        publish_state(channel, 2)
        _, cursor = drain(channel, 0)
        publish_state(channel, 3)

        class _Replaces:
            def __getitem__(self, index):
                if index == _FIRST_SLOT + 2:
                    begin_stream(channel, 8)
                    for value in (4, 5, 6):
                        publish_state(channel, value)
                return channel[index]

        assert drain(_Replaces(), cursor) == ([], cursor)
        assert drain(channel, 0) == ([4, 5, 6], 3)


class TestPhiCoreConsumesIt:
    def test_drained_states_become_grassmann_history(self, channel):
        from core.consciousness.phi_core import PhiCore

        core = PhiCore()
        assert len(core._grassmann_state_history) == 0
        for index in range(60):
            publish_state(channel, (index * 13) % 256)

        taken = core.drain_worker_residuals(channel)
        assert taken == 60
        assert len(core._grassmann_state_history) == 60
        assert core._grassmann_state_visits.sum() > 0

    def test_a_second_drain_does_not_double_count(self, channel):
        from core.consciousness.phi_core import PhiCore

        core = PhiCore()
        for index in range(10):
            publish_state(channel, index)
        core.drain_worker_residuals(channel)
        assert core.drain_worker_residuals(channel) == 0
        assert len(core._grassmann_state_history) == 10

    def test_a_restarted_encoder_replaces_the_old_basis(self, channel):
        from core.consciousness.phi_core import PhiCore

        core = PhiCore()
        begin_stream(channel, 12)
        for value in (1, 2, 3):
            publish_state(channel, value)
        assert core.drain_worker_residuals(channel) == 3
        begin_stream(channel, 12)
        assert core.drain_worker_residuals(channel) == 0
        assert core.grassmann_history_depth() == 0
        publish_state(channel, 4)
        assert core.drain_worker_residuals(channel) == 1
        assert list(core._grassmann_state_history) == [4]
        assert core.get_status()["grassmann_worker_layer"] == 12

    def test_the_estimate_uses_the_worker_width_and_actual_transition_count(self, channel, monkeypatch):
        from core.consciousness.phi_core import MIN_HISTORY_FOR_TPM, PhiCore

        monkeypatch.setenv("AURA_GRASSMANN_ANCHORS", "8")
        core = PhiCore()
        begin_stream(channel, 12, encoder_width=16)
        for index in range(MIN_HISTORY_FOR_TPM):
            publish_state(channel, index * 13 % 256)
        assert core.drain_worker_residuals(channel) == MIN_HISTORY_FOR_TPM
        assert core.compute_grassmann_residual_phi() is None
        assert core._history_shortfall(core._grassmann_state_history, "grassmann") == (
            f"insufficient_history:{MIN_HISTORY_FOR_TPM - 1}/{MIN_HISTORY_FOR_TPM} grassmann transitions"
        )
        publish_state(channel, 113)
        core.drain_worker_residuals(channel)
        result = core.compute_grassmann_residual_phi()
        assert result is not None
        assert result.tpm_n_samples == MIN_HISTORY_FOR_TPM
        assert result.encoder_width == result.population_size == 16
        assert result.encoder_width_selection == "exploratory_post_hoc"
        assert core.get_status()["grassmann_worker_encoder_width"] == 16

        begin_stream(channel, 12)
        for index in range(MIN_HISTORY_FOR_TPM + 1):
            publish_state(channel, index)
        core.drain_worker_residuals(channel)
        result = core.compute_grassmann_residual_phi()
        assert result is not None and result.encoder_width is None
        assert result.provenance()["encoder_width_selection"] == "unrecorded"

    def test_wrap_does_not_pair_the_last_old_state_with_a_later_state(self, channel):
        from core.consciousness.phi_core import PhiCore

        core = PhiCore()
        begin_stream(channel, 12)
        publish_state(channel, 11)
        assert core.drain_worker_residuals(channel) == 1
        for _ in range(RING_SLOTS + 1):
            publish_state(channel, 5)
        assert core.drain_worker_residuals(channel) == RING_SLOTS
        assert set(core._grassmann_state_history) == {5}
        assert core._grassmann_state_visits[11] == 1.0

    def test_no_channel_is_not_an_error(self):
        from core.consciousness.phi_core import PhiCore

        assert PhiCore().drain_worker_residuals(None) == 0

    def test_the_locator_is_quiet_when_no_worker_is_up(self):
        from core.consciousness.phi_core import PhiCore

        assert PhiCore()._locate_worker_residual_channel() is None

    def test_auxiliary_worker_wakeup_does_not_replace_the_selected_series(self, channel, monkeypatch):
        from core.brain.llm import mlx_client
        from core.consciousness.phi_core import PhiCore
        from core.container import ServiceContainer

        auxiliary = create_channel(mp.get_context("spawn"))
        main_client = SimpleNamespace(_phi_residual_mem=channel)
        other_client = SimpleNamespace(_phi_residual_mem=auxiliary)
        monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: main_client if name == "mlx_client" else default)
        monkeypatch.setattr(mlx_client, "clients_snapshot", lambda: [("auxiliary", other_client)])
        core = PhiCore()
        begin_stream(channel, 12)
        begin_stream(auxiliary, 8)
        publish_state(auxiliary, 44)
        assert core.drain_live_worker_residuals(notified_by=auxiliary) == 1

        for value in (1, 2, 3):
            publish_state(channel, value)
        assert core.drain_live_worker_residuals() == 3
        publish_state(auxiliary, 45)
        assert core.drain_live_worker_residuals(notified_by=auxiliary) == 0
        publish_state(channel, 4)
        assert core.drain_live_worker_residuals(notified_by=channel) == 1
        assert list(core._grassmann_state_history) == [1, 2, 3, 4]


class TestTheWiringIsActuallyPresent:
    """A channel nothing passes across the fork changes nothing."""

    def test_the_client_allocates_the_ring(self):
        import inspect

        from core.brain.llm import mlx_client

        source = inspect.getsource(mlx_client)
        assert "_phi_residual_mem" in source
        assert "create_channel" in source

    def test_the_worker_accepts_it_and_hands_it_to_the_hooks(self):
        import inspect

        from core.brain.llm import mlx_worker

        # Follow the parameter rather than grepping one function body for the
        # attribute name. The attachment moved into its own helper once, and a
        # text match on the loop reported the channel unwired while it was
        # working.
        assert (
            "phi_residual_mem"
            in inspect.signature(mlx_worker._mlx_worker_loop).parameters
        )
        assert (
            "phi_residual_mem"
            in inspect.signature(mlx_worker._attach_affective_steering).parameters
        )
        assert (
            "phi_residual_mem"
            in inspect.signature(mlx_worker._finish_affective_attachment).parameters
        )

    def test_only_one_layer_publishes_temporal_samples(self, channel):
        """A transition never crosses between separately encoded layers."""
        from core.brain.llm import mlx_worker

        class _Hook:
            def __init__(self, layer):
                self.phi = SimpleNamespace(channel=None, layer_idx=layer)

        class _Engine:
            _model_attached = True

            def __init__(self):
                self._hooks = [_Hook(4), _Hook(12), _Hook(8)]

            def is_active(self):
                return True

            def start_substrate_sync(self, shared_state=None):
                pass

        engine = _Engine()
        mlx_worker._finish_affective_attachment(
            engine, substrate_mem=None, phi_residual_mem=channel,
            steering_active_flag=None,
        )
        assert [hook.phi.layer_idx for hook in engine._hooks if hook.phi.channel is channel] == [12]
        assert [hook.phi.layer_idx for hook in engine._hooks if hook.phi.enabled] == [12]

    def test_the_attach_actually_calls_the_finisher(self, monkeypatch):
        """The two halves are joined by a call, so make the call happen."""
        from core.brain.llm import mlx_worker

        seen = {}

        def _spy(engine, **kwargs):
            seen.update(kwargs)
            return True

        monkeypatch.setattr(mlx_worker, "_finish_affective_attachment", _spy)
        channel = object()

        class _Engine:
            _model_attached = True
            _hooks = [object()]
            _alpha = 1.0

            def attach(self, *args, **kwargs):
                pass

            def is_active(self):
                return True

        monkeypatch.setattr(
            "core.consciousness.affective_steering.get_steering_engine",
            lambda: _Engine(),
        )
        mlx_worker._attach_affective_steering(
            object(), object(), None, channel, None, model_path=None
        )
        assert seen.get("phi_residual_mem") is channel

    def test_the_hook_publishes_rather_than_looking_up_a_local_phi_core(self):
        import inspect

        from core.consciousness.phi_residual_sampler import PhiResidualSampler

        source = inspect.getsource(PhiResidualSampler.maybe_record)
        assert "publish_state" in source
        assert "self.encode(" in source

    def test_compute_phi_drains_before_it_measures(self):
        import inspect

        from core.consciousness.phi_core import PhiCore

        assert "drain_live_worker_residuals" in inspect.getsource(PhiCore.compute_phi)
