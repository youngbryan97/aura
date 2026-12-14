"""A loop pointed at someone's screen is the most invasive thing here.

Companion mode keeps looking so that "what do you think of this?" is answered
from something she saw thirty seconds ago instead of from a capture that
starts when the question ends. That latency win is real and so is the cost:
continuous observation of a person's desktop.

The rules that make it acceptable are structural, and these tests drive them:

  * incognito and password managers are NEVER CAPTURED — not captured and
    discarded, not captured and redacted. The screen read does not happen;
  * the suppression that stops her speaking unprompted stops her looking
    unprompted, because reading someone's screen is not the lesser act;
  * a private window does not even leak through the RECEIPT — a skip record
    naming "Chase Bank — Private" has published the thing the skip protected;
  * an unavailable permission check means no observation. An unreachable
    authority is not permission.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.perception.ambient_presence import (
    AmbientPresence,
    PresenceMode,
    ScreenContext,
    SkipReason,
    _proactivity_suppressed,
    is_private_context,
)

#: Captured at import, before the autouse fixture replaces the module
#: attribute — reloading the module to reach it instead broke module identity
#: for every other test in the file.
_REAL_SUPPRESSION_CHECK = _proactivity_suppressed


@pytest.fixture
def presence():
    instance = AmbientPresence()
    instance.set_mode(PresenceMode.BUBBLE)
    return instance


@pytest.fixture(autouse=True)
def _allow_proactivity(monkeypatch):
    monkeypatch.setattr(
        "core.perception.ambient_presence._proactivity_suppressed", lambda: False
    )


def _with_context(presence, app, title, *, text="some screen text"):
    async def _context():
        return ScreenContext(app=app, title=title)

    async def _read():
        _read.called = True
        return text

    _read.called = False
    presence._current_context = _context
    presence._read_screen_text = _read
    return _read


# ───────────────────────────────────────────────── private is never read


@pytest.mark.parametrize(
    "app,title",
    [
        ("Google Chrome", "Chase Bank — Incognito"),
        ("Google Chrome", "New Incognito Tab"),
        ("Safari", "Private Browsing"),
        ("Microsoft Edge", "InPrivate — news"),
        ("1Password", "Personal vault"),
        ("Bitwarden", "My Vault"),
        ("Keychain Access", "login"),
        ("Firefox", "Private Window — mail"),
        ("Terminal", "password reset instructions"),
    ],
)
def test_a_private_window_is_never_captured(presence, app, title):
    reader = _with_context(presence, app, title)

    result = asyncio.run(presence.tick())

    assert result.observed is False
    assert result.skip_reason is SkipReason.PRIVATE_WINDOW
    assert reader.called is False, (
        f"the screen was READ for {app} | {title}; refusing after reading is "
        "not refusing"
    )


def test_a_private_window_does_not_leak_through_the_receipt(presence):
    _with_context(presence, "Google Chrome", "Chase Bank Login — Incognito")

    payload = asyncio.run(presence.tick()).to_dict()

    assert "Chase" not in str(payload), (
        "the skip record published the title it existed to protect"
    )
    assert payload["title"] == ""
    assert payload["skip_reason"] == "private_window"


def test_the_skip_is_counted_so_the_rule_is_visible(presence):
    _with_context(presence, "1Password", "vault")
    asyncio.run(presence.tick())

    assert presence.state()["private_windows_skipped"] == 1


def test_an_ordinary_window_is_read(presence):
    reader = _with_context(presence, "Google Chrome", "GitHub — aura")

    result = asyncio.run(presence.tick())

    assert result.observed is True
    assert reader.called is True
    assert result.characters > 0


def test_production_context_read_preserves_atomic_app_title_and_receipt(
    presence, monkeypatch
):
    from core.capabilities import host_automation
    from core.capabilities.host_automation import AutomationReceipt

    class _Host:
        async def get_frontmost_window_context(self):
            return AutomationReceipt(
                action="get_frontmost_window_context",
                target="frontmost_window",
                adapter="applescript",
                success=True,
                result="Google Chrome|GitHub - aura",
                duration_ms=3.5,
                receipt_id="context-receipt",
            )

    monkeypatch.setattr(host_automation, "get_host_automation", lambda: _Host())

    context = asyncio.run(presence._current_context())

    assert context is not None
    assert context.app == "Google Chrome"
    assert context.title == "GitHub - aura"
    assert context.adapter == "applescript"
    assert context.receipt_id == "context-receipt"
    assert context.duration_ms == 3.5


def test_production_context_preserves_app_when_frontmost_window_has_no_title(
    presence, monkeypatch
):
    from core.capabilities import host_automation
    from core.capabilities.host_automation import AutomationReceipt

    class _Host:
        async def get_frontmost_window_context(self):
            return AutomationReceipt(
                action="get_frontmost_window_context",
                target="frontmost_window",
                adapter="applescript",
                success=True,
                result="Finder|",
                receipt_id="titleless-context",
            )

    monkeypatch.setattr(host_automation, "get_host_automation", lambda: _Host())

    context = asyncio.run(presence._current_context())

    assert context is not None
    assert context.app == "Finder"
    assert context.title == ""
    assert context.receipt_id == "titleless-context"


def test_app_only_private_surface_is_blocked_on_the_production_context_path(
    presence, monkeypatch
):
    from core.capabilities import host_automation
    from core.capabilities.host_automation import AutomationReceipt

    class _Host:
        async def get_frontmost_window_context(self):
            return AutomationReceipt(
                action="get_frontmost_window_context",
                target="frontmost_window",
                adapter="applescript",
                success=True,
                result="1Password|Personal",
                receipt_id="private-context",
            )

    async def _read():
        _read.called = True
        return "must never be captured"

    _read.called = False
    monkeypatch.setattr(host_automation, "get_host_automation", lambda: _Host())
    presence._read_screen_text = _read

    result = asyncio.run(presence.tick())

    assert result.skip_reason is SkipReason.PRIVATE_WINDOW
    assert _read.called is False
    assert result.context is not None
    assert result.context.receipt_id == "private-context"


def test_successful_observation_retains_end_to_end_capture_provenance(presence):
    from core.capabilities.host_automation import AutomationReceipt
    from core.perception.observation_evidence import get_observation_memory

    memory = get_observation_memory()
    memory.clear()

    async def _context():
        return ScreenContext(
            app="Terminal",
            title="pytest",
            adapter="applescript",
            receipt_id="context-123",
            duration_ms=2.5,
        )

    async def _read():
        return AutomationReceipt(
            action="get_screen_text",
            target="screen",
            adapter="accessibility",
            success=True,
            result="pytest: 12 passed",
            duration_ms=8.75,
            receipt_id="capture-456",
            evidence={"capture_receipt_id": "frame-789", "capture_adapter": "screencapture"},
        )

    presence._current_context = _context
    presence._read_screen_text = _read

    result = asyncio.run(presence.tick())

    assert result.observed is True
    assert result.capture_adapter == "accessibility"
    assert result.capture_receipt_id == "capture-456"
    payload = result.to_dict()
    assert payload["context_receipt_id"] == "context-123"
    assert payload["capture_receipt_id"] == "capture-456"
    assert presence.state()["observation_provenance"] == {
        "context": {
            "adapter": "applescript",
            "receipt_id": "context-123",
            "duration_ms": 2.5,
        },
        "capture": {
            "adapter": "accessibility",
            "receipt_id": "capture-456",
            "duration_ms": 8.75,
            "frame_receipt_id": "frame-789",
            "frame_adapter": "screencapture",
        },
        "drawn_by_her": False,
    }
    latest = memory.latest()
    assert latest is not None
    assert latest.detail == presence.state()["observation_provenance"]


def test_a_window_that_closes_during_capture_does_not_stop_the_next_observation(presence, monkeypatch):
    from types import SimpleNamespace

    from core.perception.observation_evidence import get_observation_memory

    memory = get_observation_memory()
    memory.clear()
    windows = iter((ScreenContext(app="Editor", title="Closing", owner_pid=81505),
                    ScreenContext(app="Editor", title="Next", owner_pid=81506)))

    def process(pid):
        if pid == 81505:
            return None
        return SimpleNamespace(ancestor_pids=(1,))

    async def context():
        return next(windows)

    async def read():
        return "Project text"

    async def tick_twice():
        first = await presence.tick()
        assert first.skip_reason is SkipReason.NO_FOREGROUND and not first.observed
        assert memory.latest() is None
        second = await presence.tick()
        assert second.observed and second.context.title == "Next"

    monkeypatch.setattr("core.runtime.resource_observation.get_resource_observer",
                        lambda: SimpleNamespace(process=process))
    presence._current_context = context
    presence._read_screen_text = read
    asyncio.run(tick_twice())


def test_failed_capture_receipt_records_no_observation(presence):
    from core.capabilities.host_automation import AutomationReceipt
    from core.perception.observation_evidence import get_observation_memory

    memory = get_observation_memory()
    memory.clear()
    _with_context(presence, "Terminal", "pytest")

    async def _failed():
        return AutomationReceipt(
            action="get_screen_text",
            target="screen",
            adapter="accessibility",
            success=False,
            error="AX permission unavailable",
        )

    presence._read_screen_text = _failed

    result = asyncio.run(presence.tick())

    assert result.skip_reason is SkipReason.CAPTURE_FAILED
    assert "AX permission" in result.detail
    assert memory.latest() is None


def test_malformed_receipt_duration_cannot_crash_perception(presence):
    from core.capabilities.host_automation import AutomationReceipt

    _with_context(presence, "Terminal", "pytest")

    async def _read():
        receipt = AutomationReceipt(
            action="get_screen_text",
            target="screen",
            adapter="accessibility",
            success=True,
            result="still valid evidence",
        )
        receipt.duration_ms = "not-a-number"
        return receipt

    presence._read_screen_text = _read

    result = asyncio.run(presence.tick())

    assert result.observed is True
    assert result.capture_duration_ms == 0.0


def test_run_uses_runtime_pressure_cadence(presence, monkeypatch):
    delays: list[float] = []

    async def _tick():
        return SimpleNamespace(observed=False)

    async def _sleep(delay):
        delays.append(delay)
        raise asyncio.CancelledError

    presence.tick = _tick
    monkeypatch.setattr(
        presence,
        "_compute_budget",
        lambda _interval: SimpleNamespace(
            effective_hz=0.1,
            interval_s=10.0,
            reason="foreground_active",
            foreground_active=True,
        ),
    )
    monkeypatch.setattr(asyncio, "sleep", _sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(presence.run(interval_s=6.0))

    assert delays == [10.0]
    assert presence.state()["cadence"]["reason"] == "foreground_active"


def test_run_survives_background_policy_failure_at_bounded_backoff(
    presence, monkeypatch
):
    delays: list[float] = []

    async def _sleep(delay):
        delays.append(delay)
        raise asyncio.CancelledError

    monkeypatch.setattr(
        presence,
        "_compute_budget",
        lambda _interval: (_ for _ in ()).throw(RuntimeError("policy unavailable")),
    )
    monkeypatch.setattr(asyncio, "sleep", _sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(presence.run(interval_s=6.0))

    assert delays == [12.0]


def test_a_process_exit_invalidates_the_foreground_and_the_loop_observes_again(presence, monkeypatch):
    from core.runtime.background_policy import ConstitutiveComputeBudget
    from core.runtime.resource_psutil import NoSuchProcess

    _with_context(presence, "Editor", "First window")
    assert asyncio.run(presence.tick()).observed
    steady = ConstitutiveComputeBudget("ambient_presence", 1 / 6, 1 / 6, 6, "nominal", False)
    budgets = iter((None, steady))
    sleeps = []

    def compute_budget(_interval):
        reading = next(budgets)
        if reading is None:
            raise NoSuchProcess(123)
        return reading

    async def sleep(delay):
        sleeps.append(delay)
        if len(sleeps) == 1:
            assert not presence.state()["foreground_context_current"]
            assert presence.fresh_observation_for("what is on my screen?") is None
            _with_context(presence, "Other editor", "Next window")
        else:
            presence.stop()

    async def quiet(_result):
        return None

    monkeypatch.setattr(presence, "_compute_budget", compute_budget)
    monkeypatch.setattr(presence, "_consider_speaking", quiet)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    asyncio.run(presence.run(interval_s=6.0))
    assert sleeps == [6.0, 6.0]
    assert presence.state()["foreground_context_current"]


def test_the_public_predicate_matches_the_loop():
    """Other surfaces must be able to apply the same rule."""
    assert is_private_context("Safari", "Private Browsing") is True
    assert is_private_context("Google Chrome", "GitHub") is False


# ──────────────────────────────── looking is governed like speaking


def test_suppressed_proactivity_stops_her_looking(presence, monkeypatch):
    monkeypatch.setattr(
        "core.perception.ambient_presence._proactivity_suppressed", lambda: True
    )
    reader = _with_context(presence, "Google Chrome", "GitHub")

    result = asyncio.run(presence.tick())

    assert result.skip_reason is SkipReason.SUPPRESSED
    assert reader.called is False


def test_the_gate_this_loop_asks_actually_exists():
    """The gate must be REACHABLE, not merely fail-closed when it is not.

    This is the test that was missing while the loop was dead. The original
    version deleted the symbol with ``raising=False`` and asserted the check
    returned True — which it did, but it did so because the import target had
    never existed, not because the deletion worked. A fail-closed assertion
    passes identically whether the gate is present or absent, so on its own
    it proves nothing about wiring.

    Importing the real name here is the half that has teeth: it fails if the
    gate moves or is renamed, which is exactly how this broke.
    """
    from core.brain.initiative_engine import proactivity_suppressed_now

    assert callable(proactivity_suppressed_now)


def test_the_gate_is_not_stuck_shut(monkeypatch):
    """A gate that always says "suppressed" is a dead subsystem, not a safe one.

    The whole organ skipped every tick for its entire life because the gate
    answered True unconditionally. Fail-closed is right; fail-closed-ALWAYS is
    an outage that looks like a policy. With an orchestrator that permits
    speech, the answer must be False and she must actually observe.
    """
    from core.container import ServiceContainer

    class _PermittingOrchestrator:
        _suppress_unsolicited_proactivity_until = 0.0

    monkeypatch.setattr(
        ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _PermittingOrchestrator() if name == "orchestrator" else default
            )
        ),
    )

    assert _REAL_SUPPRESSION_CHECK() is False


def test_an_unavailable_permission_check_means_no_observation(monkeypatch):
    """Fail closed. An unreachable authority is not permission.

    Paired with the two tests above so that "returns True" is only accepted
    as correct once the gate has been shown to exist and to be capable of
    returning False.
    """
    from core.container import ServiceContainer

    def _explode(name, default=None):
        raise RuntimeError("container unavailable")

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(_explode))

    assert _REAL_SUPPRESSION_CHECK() is True


def test_hidden_means_hidden(presence):
    reader = _with_context(presence, "Google Chrome", "GitHub")
    presence.hide()

    result = asyncio.run(presence.tick())

    assert result.skip_reason is SkipReason.HIDDEN
    assert reader.called is False


# ─────────────────────────────────────────── cheap when nothing changed


def test_an_unchanged_window_is_not_re_read(presence):
    reader = _with_context(presence, "Google Chrome", "GitHub — aura")
    assert asyncio.run(presence.tick()).observed is True
    reader.called = False

    second = asyncio.run(presence.tick())

    assert second.skip_reason is SkipReason.UNCHANGED
    assert reader.called is False, "an idle machine paid for a capture"


def test_moving_to_a_new_window_costs_one_capture(presence):
    _with_context(presence, "Google Chrome", "GitHub")
    asyncio.run(presence.tick())
    reader = _with_context(presence, "Slack", "general")

    result = asyncio.run(presence.tick())

    assert result.observed is True
    assert reader.called is True


def test_a_stale_context_is_re_read_even_unchanged(presence, monkeypatch):
    """A long document being scrolled is one window and different content."""
    _with_context(presence, "Preview", "spec.pdf")
    asyncio.run(presence.tick())

    monkeypatch.setattr("core.perception.ambient_presence._RESTALE_AFTER_S", 0.0)
    reader = _with_context(presence, "Preview", "spec.pdf")

    assert asyncio.run(presence.tick()).observed is True
    assert reader.called is True


# ────────────────────────────────────────────────── she stays quiet


def test_she_does_not_speak_while_suppressed(presence, monkeypatch):
    monkeypatch.setattr(
        "core.perception.ambient_presence._proactivity_suppressed", lambda: True
    )

    assert presence.offer_utterance("I noticed something") is False
    assert presence.state()["has_utterance"] is False


def test_a_commentary_she_was_asked_for_is_not_unprompted_speech(presence, monkeypatch):
    """The quiet window is about her volunteering something, not about answering.

    The check sat above the split and applied to both, so a commentary a
    person asked to watch disappeared whenever the control could not confirm
    permission they had already given — and it fails closed, so one moment
    without an orchestrator silenced the whole run.
    """
    monkeypatch.setattr(
        "core.perception.ambient_presence._proactivity_suppressed", lambda: True
    )

    assert presence.offer_utterance("Going up", requested=True) is True
    assert presence.state()["has_utterance"] is True


def test_she_does_not_speak_while_hidden(presence):
    presence.hide()
    assert presence.offer_utterance("I noticed something") is False


def test_not_even_a_commentary_she_was_asked_for_while_hidden(presence):
    """There is no surface to speak to."""
    presence.hide()
    assert presence.offer_utterance("Going up", requested=True) is False


def test_an_accepted_utterance_reaches_the_bubble(presence):
    assert presence.offer_utterance("That test name contradicts its assertion.")
    state = presence.state()
    assert state["has_utterance"] is True
    assert "contradicts" in state["utterance"]


def test_a_dismissed_message_does_not_come_back(presence):
    presence.offer_utterance("something")
    presence.clear_utterance()

    assert presence.state()["has_utterance"] is False


def test_hiding_her_drops_the_queued_thought(presence):
    """Otherwise it appears the instant she is unhidden, which is not hiding."""
    presence.offer_utterance("something")
    presence.hide()

    assert presence.state()["has_utterance"] is False


def test_an_empty_utterance_is_not_an_utterance(presence):
    assert presence.offer_utterance("   ") is False


# ──────────────────────────────────────────── the latency payoff


def test_recall_answers_from_what_she_already_saw(presence):
    from core.perception.observation_evidence import get_observation_memory

    get_observation_memory().clear()
    _with_context(
        presence,
        "Google Chrome",
        "GitHub — aura",
        text="pull request #412: fix the retry budget in mlx_worker",
    )
    asyncio.run(presence.tick())

    recalled = presence.recall_for("what was that pull request about?")

    assert "retry budget" in recalled, (
        "the observation was taken but not retained, so a question would "
        "force a fresh capture — which is the latency this exists to remove"
    )


def test_recall_is_empty_rather_than_wrong_when_she_has_not_looked(presence):
    from core.perception.observation_evidence import get_observation_memory

    get_observation_memory().clear()

    assert presence.recall_for("what is on my screen?") == ""


def test_the_bubble_can_be_moved(presence):
    assert presence.move_bubble(120.0, 480.0) == (120.0, 480.0)
    assert presence.state()["bubble_position"] == [120.0, 480.0]


# ───────────────────────────────── the loop, the voice, and the surface


def test_the_loop_backs_off_instead_of_spinning_on_a_broken_capture(presence, monkeypatch):
    """A revoked accessibility permission must not become a hot loop."""
    sleeps = []

    async def _boom():
        raise RuntimeError("accessibility permission revoked")

    async def _sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= 4:
            presence.stop()

    monkeypatch.setattr(presence, "tick", _boom)
    monkeypatch.setattr(asyncio, "sleep", _sleep)

    asyncio.run(presence.run(interval_s=2.0))

    assert sleeps == sorted(sleeps), f"delay did not grow: {sleeps}"
    assert max(sleeps) <= 300.0, "back-off is unbounded"


def test_timed_out_tick_cannot_leave_the_prior_foreground_current(presence, monkeypatch):
    from core.perception.ambient_presence import ScreenContext

    presence._foreground_context = ScreenContext(app="Terminal", title="Prior document")

    async def timed_out():
        raise TimeoutError

    async def stop_after_cycle(_seconds):
        presence.stop()

    monkeypatch.setattr(presence, "tick", timed_out)
    monkeypatch.setattr(asyncio, "sleep", stop_after_cycle)
    asyncio.run(presence.run())
    assert presence._foreground_context is None
    assert presence._last_skip is not None and presence._last_skip[:2] == ("capture_failed", "TimeoutError")


def test_a_waiting_message_is_not_replaced(presence, monkeypatch):
    """A person who has not read the last one does not get a stream."""
    presence.offer_utterance("the first thing")

    async def _would_speak(*_args, **_kwargs):
        raise AssertionError("she spoke over an unread message")

    monkeypatch.setattr("core.together.remarks.remark_in_a_with", _would_speak)
    monkeypatch.setattr("core.together.taking_it_up.the_person_she_is_with", lambda: "person:bryan")
    _with_context(presence, "Terminal", "pytest")

    asyncio.run(presence._consider_speaking(asyncio.run(presence.tick())))
    assert presence.state()["utterance"] == "the first thing"


def test_a_simultaneous_offer_cannot_replace_a_landed_message(presence):
    assert presence.offer_utterance("a request already being narrated", requested=True)
    assert not presence.offer_utterance("a slower remark finishing later")
    assert presence.state()["utterance"] == "a request already being narrated"


class TestNoCannedRemark:
    """Silence, not a line written for her, when her own voice is not available."""

    def test_no_canned_fallback_when_her_voice_is_unavailable(self, monkeypatch):
        """Silence beats "I noticed an error on your screen!".

        A canned line interrupts and carries no information, and a person
        cannot tell it from a real observation until after being interrupted.
        """
        from core.perception import ambient_utterance

        class _Observation:
            capture = "Traceback (most recent call last): ValueError somewhere"
            source = "Terminal"

        monkeypatch.setattr("core.runtime.service_access.resolve_inference_gate", lambda default=None: default)
        monkeypatch.setattr("core.brain.llm_health_router.a_person_is_waiting_for_her_model", lambda: False)

        assert asyncio.run(ambient_utterance.compose_at_the_desk(_Observation())) == ""


class TestTheLatencyPayoff:
    """A question about the screen answered from what she already saw."""

    def test_a_recent_observation_answers_without_a_new_capture(self, presence):
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(
            presence, "Google Chrome", "GitHub", text="PR #412 fix the retry budget"
        )
        asyncio.run(presence.tick())

        observation = presence.fresh_observation_for("what's on my screen?")

        assert observation is not None
        assert "retry budget" in observation.capture

    def test_another_screen_reader_does_not_inherit_the_ambient_foreground_context(self, presence):
        from core.perception.observation_evidence import (
            Observation,
            ObservationKind,
            get_observation_memory,
        )

        memory = get_observation_memory()
        memory.clear()
        _with_context(presence, "Terminal", "calibration", text="the ambient reading")
        assert asyncio.run(presence.tick()).observed
        assert presence.fresh_observation_for("what is on the screen?") is not None

        memory.record(Observation(ObservationKind.SCREEN_TEXT, "another window's reading", source="Terminal"))
        assert presence.fresh_observation_for("what is on the screen?") is None

    def test_process_change_is_new_even_if_the_title_is_the_same(self, presence):
        import os
        from dataclasses import replace

        _with_context(presence, "Terminal", "calibration", text="first process")
        assert asyncio.run(presence.tick()).observed
        _with_context(presence, "Terminal", "calibration", text="second process")
        read_context = presence._current_context

        async def new_owner():
            return replace(await read_context(), owner_pid=os.getpid())

        presence._current_context = new_owner
        assert asyncio.run(presence.tick()).observed
        observation = presence.fresh_observation_for("what is on the screen?")
        assert observation is not None and observation.capture == "second process"

    def test_a_stale_observation_is_refused_so_the_caller_captures(self, presence):
        """Answering about NOW with a fact about THEN is answering wrong."""
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(presence, "Google Chrome", "GitHub", text="something")
        asyncio.run(presence.tick())

        assert presence.fresh_observation_for("what's on screen?", max_age_s=0.0) is None

    def test_a_public_observation_is_not_reused_after_switching_to_private(
        self, presence
    ):
        """Private is not read, and an older public screen is not called current."""
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(
            presence,
            "Google Chrome",
            "GitHub",
            text="public pull request content",
        )
        assert asyncio.run(presence.tick()).observed is True

        private_reader = _with_context(
            presence,
            "Google Chrome",
            "Bank account - Incognito",
            text="must never be captured",
        )
        private_tick = asyncio.run(presence.tick())

        assert private_tick.skip_reason is SkipReason.PRIVATE_WINDOW
        assert private_reader.called is False
        assert presence.fresh_observation_for("what is on my screen?") is None
        state = presence.state()
        assert state["foreground_private"] is True
        assert "Bank" not in str(state)

    def test_hiding_invalidates_current_screen_fast_recall(self, presence):
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(presence, "Terminal", "zsh", text="current terminal")
        assert asyncio.run(presence.tick()).observed is True

        presence.hide()

        assert presence.fresh_observation_for("what is on my screen?") is None

    def test_unknown_foreground_invalidates_current_screen_fast_recall(self, presence):
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(presence, "Terminal", "zsh", text="current terminal")
        assert asyncio.run(presence.tick()).observed is True

        async def _unknown():
            presence._context_lookup_failure = "frontmost-window provider failed"
            return None

        presence._current_context = _unknown
        assert asyncio.run(presence.tick()).skip_reason is SkipReason.CAPTURE_FAILED
        assert presence.fresh_observation_for("what is on my screen?") is None

    def test_the_reframed_observation_follows_the_new_question(self, presence):
        """Ambient captures carry no request; the question supplies the shape."""
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(
            presence, "Terminal", "zsh", text="line one\nline two\nline three"
        )
        asyncio.run(presence.tick())

        describe = presence.fresh_observation_for("what do you see?")
        quote = presence.fresh_observation_for("read me the exact text word for word")

        assert describe.for_reasoning() != quote.for_reasoning(), (
            "the same frame was produced for 'describe it' and 'quote it'"
        )

    def test_reframing_does_not_mutate_the_stored_observation(self, presence):
        from core.perception.observation_evidence import (
            ObservationKind,
            get_observation_memory,
        )

        get_observation_memory().clear()
        _with_context(presence, "Terminal", "zsh", text="content")
        asyncio.run(presence.tick())

        presence.fresh_observation_for("a question")
        stored = get_observation_memory().latest(ObservationKind.SCREEN_TEXT)

        assert stored.request == "", (
            "the stored ambient observation was rewritten by a reader, so the "
            "next question would inherit the previous question's shape"
        )

    def test_no_observation_returns_none_rather_than_an_empty_one(self, presence):
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()

        assert presence.fresh_observation_for("anything") is None


class TestThePrivacyRuleHoldsForEveryCaller:
    """A privacy rule enforced in one caller is a rule with a hole in it."""

    @pytest.fixture(autouse=True)
    def _deterministic_python_foreground_probe(self, monkeypatch):
        """Exercise injected metadata independently of a live resident app."""

        from core.security import screen_capture_policy

        monkeypatch.setattr(screen_capture_policy.sys, "platform", "test")

    def test_the_skill_itself_refuses_a_private_foreground(self, monkeypatch):
        from core.skills.computer_use import ComputerUseSkill

        monkeypatch.setattr(
            "core.senses.screen_context.frontmost_window_hint",
            lambda: ("Google Chrome", "Chase Bank — Incognito"),
        )
        captured = {"called": False}

        def _never(self):
            captured["called"] = True
            return "SCREEN CONTENTS"

        monkeypatch.setattr(ComputerUseSkill, "_read_screen_text_macos", _never)

        result = ComputerUseSkill.__new__(ComputerUseSkill).read_screen_text()

        assert "refused" in result
        assert captured["called"] is False, (
            "an explicit screen read captured a private window; the rule only "
            "held in the ambient loop"
        )

    def test_the_refusal_does_not_name_the_private_window(self, monkeypatch):
        from core.skills.computer_use import ComputerUseSkill

        monkeypatch.setattr(
            "core.senses.screen_context.frontmost_window_hint",
            lambda: ("Google Chrome", "Chase Bank — Incognito"),
        )

        result = ComputerUseSkill.__new__(ComputerUseSkill).read_screen_text()

        assert "Chase" not in result

    def test_an_ordinary_foreground_is_still_read(self, monkeypatch):
        from core.skills.computer_use import ComputerUseSkill

        monkeypatch.setattr(
            "core.senses.screen_context.frontmost_window_hint",
            lambda: ("Terminal", "zsh"),
        )
        monkeypatch.setattr(
            ComputerUseSkill, "_read_screen_text_macos", lambda self: "SCREEN"
        )

        assert ComputerUseSkill.__new__(ComputerUseSkill).read_screen_text() == "SCREEN"

    def test_an_unknown_foreground_blocks_even_an_explicit_request(
        self, monkeypatch
    ):
        """Intent cannot prove that an unidentified foreground is non-private."""
        from core.skills.computer_use import ComputerUseSkill

        monkeypatch.setattr(
            "core.senses.screen_context.frontmost_window_hint", lambda: ("", "")
        )
        monkeypatch.setattr(
            ComputerUseSkill, "_read_screen_text_macos", lambda self: "SCREEN"
        )

        result = ComputerUseSkill.__new__(ComputerUseSkill).read_screen_text()

        assert "refused" in result
        assert result != "SCREEN"


class TestTheFastPathIsCausalInTheAnswerLane:
    """Retaining observations changes nothing unless the answer path reads them."""

    def _skill(self):
        from core.skills.desktop_task import DesktopTaskSkill

        return DesktopTaskSkill.__new__(DesktopTaskSkill)

    def _params(self, objective, steps=()):
        from core.skills.desktop_task import DesktopTaskParams

        return DesktopTaskParams(objective=objective, steps=list(steps))

    def test_a_screen_question_is_answered_from_a_recent_observation(
        self, presence, monkeypatch
    ):
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(presence, "Terminal", "zsh", text="pytest: 3 failed, 12 passed")
        asyncio.run(presence.tick())
        monkeypatch.setattr(
            "core.perception.ambient_presence.get_ambient_presence", lambda: presence
        )

        answer = self._skill()._ambient_answer(
            "what's on my screen?", self._params("what's on my screen?")
        )

        assert answer is not None
        assert answer["captured_now"] is False
        assert "3 failed" in answer["observation"]
        assert answer["observation_age_s"] is not None, (
            "an answer from a moment ago must carry its age, or it reads as a "
            "reading of this instant"
        )

    def test_a_request_with_an_action_still_captures(self, presence, monkeypatch):
        """The screen is about to change; a cached reading is the wrong one."""
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        _with_context(presence, "Terminal", "zsh", text="anything")
        asyncio.run(presence.tick())
        monkeypatch.setattr(
            "core.perception.ambient_presence.get_ambient_presence", lambda: presence
        )

        objective = "click the run button and tell me what's on my screen"
        assert self._skill()._ambient_answer(objective, self._params(objective)) is None

    def test_an_explicit_plan_is_never_short_circuited(self, presence, monkeypatch):
        from core.perception.observation_evidence import get_observation_memory
        from core.skills.desktop_task import DesktopTaskStep

        get_observation_memory().clear()
        _with_context(presence, "Terminal", "zsh", text="anything")
        asyncio.run(presence.tick())
        monkeypatch.setattr(
            "core.perception.ambient_presence.get_ambient_presence", lambda: presence
        )

        params = self._params(
            "what's on my screen?",
            steps=[
                DesktopTaskStep(
                    action="read_screen_text", target="", reason="r", expect="e"
                )
            ],
        )
        assert self._skill()._ambient_answer("what's on my screen?", params) is None

    def test_a_non_observation_objective_is_untouched(self, presence, monkeypatch):
        monkeypatch.setattr(
            "core.perception.ambient_presence.get_ambient_presence", lambda: presence
        )
        objective = "open Safari and go to github.com"
        assert self._skill()._ambient_answer(objective, self._params(objective)) is None

    def test_no_recent_observation_falls_through_to_a_real_capture(
        self, presence, monkeypatch
    ):
        """None is the pre-ambient behaviour, so the fast path is always safe."""
        from core.perception.observation_evidence import get_observation_memory

        get_observation_memory().clear()
        monkeypatch.setattr(
            "core.perception.ambient_presence.get_ambient_presence", lambda: presence
        )

        assert (
            self._skill()._ambient_answer(
                "what's on my screen?", self._params("what's on my screen?")
            )
            is None
        )

    def test_a_broken_ambient_organ_falls_through_rather_than_failing(self, monkeypatch):
        def _boom():
            raise RuntimeError("ambient organ gone")

        monkeypatch.setattr(
            "core.perception.ambient_presence.get_ambient_presence", _boom
        )

        assert (
            self._skill()._ambient_answer(
                "what's on my screen?", self._params("what's on my screen?")
            )
            is None
        )


def test_a_private_window_in_front_supersedes_the_reading_of_the_window_before_it(presence, monkeypatch):
    """LIVE 17 November 2026, 08:30: with a private window in front, her turn was given her screen sense's last
    reading, of the Reddit page in front before it, and her reply began "I can see what you're looking at". Her newest
    observation is now that a private window is in front and nothing was read; its name is not kept, and it is
    recorded once while it stays in front."""
    from core.perception import observation_evidence

    memory = observation_evidence.ObservationMemory()
    monkeypatch.setattr(observation_evidence, "_MEMORY", memory)

    _with_context(presence, "Google Chrome", "r/cognitivescience — a post", text="A post about memory and control")
    assert asyncio.run(presence.tick()).observed is True
    assert memory.sensory_brief(), "the public page was read"

    _with_context(presence, "Google Chrome", "Chase Bank — Incognito")
    asyncio.run(presence.tick())
    asyncio.run(presence.tick())

    assert memory.sensory_brief() == "", "the page before the private window is not given as the screen"
    declined = [item for item in memory.recent() if item.is_empty]
    assert len(declined) == 1 and "Chase" not in str(declined[0].__dict__)

    _with_context(presence, "Google Chrome", "GitHub — aura", text="Pull requests")
    asyncio.run(presence.tick())
    assert "Pull requests" in memory.sensory_brief()


def test_a_private_window_her_capture_refused_supersedes_the_reading_before_it(presence, monkeypatch):
    """LIVE 17 November 2026, 08:44: a private Chrome window carries its page's title ("Example Domain"), so her
    screen sense tried the read and the capture's admission refused it as a private foreground. That refusal kept
    nothing, and her turn was given her reading of her own window from a moment before, as the screen."""
    from core.perception import observation_evidence
    from core.security import screen_capture_policy as policy

    memory = observation_evidence.ObservationMemory()
    monkeypatch.setattr(observation_evidence, "_MEMORY", memory)
    _with_context(presence, "Aura", "Aura Zenith", text="LIVE NEURAL FEED")
    assert asyncio.run(presence.tick()).observed is True and memory.sensory_brief()

    refused = policy.ScreenCaptureAdmission(allowed=False, reason=policy.ScreenCaptureDenial.PRIVATE_FOREGROUND,
                                            authority="browser_accessibility_titles")

    async def _context():
        return ScreenContext(app="Google Chrome", title="Example Domain")

    async def _read():
        return SimpleNamespace(success=False, error="private content is visible",
                               evidence={"capture_admission": refused.to_receipt()})

    presence._current_context, presence._read_screen_text = _context, _read
    result = asyncio.run(presence.tick())
    assert result.skip_reason is SkipReason.PRIVACY_DEFERRED
    assert memory.sensory_brief() == ""


@pytest.mark.asyncio
async def test_concurrent_private_foreground_invalidates_capture_before_publication(presence, monkeypatch):
    from core.perception import observation_evidence

    memory = observation_evidence.ObservationMemory()
    monkeypatch.setattr(observation_evidence, "_MEMORY", memory)
    capturing = asyncio.Event()
    finish = asyncio.Event()

    async def old_read():
        capturing.set()
        await finish.wait()
        return "Old public page"

    _with_context(presence, "Google Chrome", "Public")
    presence._read_screen_text = old_read
    first = asyncio.create_task(presence.tick())
    await capturing.wait()
    _with_context(presence, "Google Chrome", "Incognito")
    assert (await presence.tick()).skip_reason is SkipReason.PRIVATE_WINDOW
    finish.set()
    assert not (await first).observed
    assert not memory.sensory_brief()
    assert all(item.is_empty for item in memory.recent())
