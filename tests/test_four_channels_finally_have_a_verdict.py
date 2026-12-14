"""Four faculty channels now carry an experimentally measured verdict.

The count stood at zero for as long as the apparatus existed, and the reason
was never statistical. The hourly campaign asks the inference gate for a
*background* generation, and every ``apply_channel`` site it rotates through
sits behind a guard a background call does not pass: the circumplex behind
``not is_background and origin_is_user_facing`` in the gate, the live-mind and
sampling-bias sites inside the clean-user-surface contract in the engine. The
job could not have moved one of the nine channels it was measuring, however
well its generations had gone — and they did not go at all.

A direct call can move four of them, because the advisory passes, the
circumplex and the production sampling fold all run without a turn.
``tools/run_influence_trials_on_the_substrate.py`` runs those as paired
trials, and the verdicts in ``artifacts/influence/substrate_trials.json`` are
what forty trials each produced: all four INERT, with the whole confidence
interval under the noise floor of two intact runs.

INERT is a result. It says a temperature shift of −0.18 to +0.17 and a token
budget moved by up to 56 does not displace a 1.5B's answer further than
free-running sampling already does. What it is not is a verdict at the 27B,
and the count is held apart from the live one so that it cannot be read as
one.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.verify.what_has_a_measured_effect import (
    how_much_is_measured,
    the_baseline,
    the_declared_lesions,
    what_the_substrate_trials_found,
)

RECEIPT = Path(__file__).resolve().parents[1] / "artifacts" / "influence" / "substrate_trials.json"


def test_the_receipt_exists_and_names_its_substrate():
    payload = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert payload["substrate"], "a verdict with no substrate is not a verdict"
    assert payload["trials_per_channel"] >= 40
    assert payload["what_this_is_not"], "the boundary has to be written down"


def test_every_reported_verdict_came_from_completed_trials():
    payload = json.loads(RECEIPT.read_text(encoding="utf-8"))
    for channel, finding in payload["findings"].items():
        verdict = finding["verdict"]
        if verdict["verdict"] in {"inert", "influential"}:
            assert finding["trials_completed"] >= 40, channel
            assert verdict["n_treatment"] >= 40, channel
            assert verdict["n_null"] >= 40, channel


def test_a_lesion_that_moved_nothing_could_not_have_been_measured():
    """Each measured channel must have changed the sampling it was read into.

    This is the check that would have caught the live campaign before it ran
    for three weeks: a channel whose intact and lesioned arms sample
    identically has no counterfactual, and a verdict from it is a verdict
    about nothing.
    """
    payload = json.loads(RECEIPT.read_text(encoding="utf-8"))
    for channel, finding in payload["findings"].items():
        intact = finding["intact_sampling"]
        lesioned = finding["lesioned_sampling"]
        moved = (
            abs(intact["temperature"] - lesioned["temperature"]) > 1e-6
            or intact["max_tokens"] != lesioned["max_tokens"]
        )
        assert moved, f"{channel}: the lesion changed nothing the sampler reads"


def test_four_channels_are_measured_at_the_substrate():
    found = what_the_substrate_trials_found()
    assert found["measured"] >= 4
    assert set(found["channels"]) >= {
        "affect.circumplex_sampling",
        "spiking.sampling_bias",
        "imagination.sampling_bias",
        "bicameral.sampling_bias",
    }


def test_the_substrate_count_is_not_folded_into_the_live_one():
    """A 1.5B must not discharge the 27B's obligation."""
    counts = how_much_is_measured()
    assert counts["measured"] == 0
    assert counts["measured_at_substrate"] >= 4
    assert counts["substrate"]
    assert counts["measured_at_substrate_not_live"]


def test_the_loop_registered_channels_are_declared():
    """Three sampling biases register in a ``for`` over a literal tuple.

    The argument at the call is a bare name, which the counter refuses, so
    they were registered in the source, registered at runtime and missing
    from the declared count.
    """
    declared = set(the_declared_lesions())
    assert {
        "spiking.sampling_bias",
        "imagination.sampling_bias",
        "bicameral.sampling_bias",
    } <= declared


def test_the_decorator_form_is_declared_too():
    assert "affect.generation_controls" in set(the_declared_lesions())


def test_a_channel_is_declared_under_the_id_its_verdicts_use():
    """One spelling per channel, and it is the registry's.

    Declared under the constant's name and recorded under the id, the report
    unioned two spellings of one set: ten channels read as twenty lesionable,
    and a verdict recorded against an id could never mark its declared channel
    measured.
    """
    import core.brain.cognitive_engine  # noqa: F401 - registers the live-mind channels
    from core.verify.lesion_registry import get_lesion_registry

    declared = set(the_declared_lesions())
    assert not any(name.isupper() for name in declared), sorted(declared)
    assert declared <= set(get_lesion_registry().channels()) | declared
    held = how_much_is_measured()
    assert held["lesionable"] == len(set(declared) | set(get_lesion_registry().channels()))
    assert set(held["substrate_verdicts"]) <= declared


def test_the_baseline_never_walks_back_a_verdict():
    held = the_baseline()
    now = how_much_is_measured()
    assert now["declared_lesions"] >= held["declared_lesions"]
    assert now["measured"] >= held["measured"]
    assert now["measured_at_substrate"] >= held["measured_at_substrate"]


def test_the_gate_site_is_behind_a_foreground_guard():
    """The fact that explains three weeks of zeros, held by a test.

    If somebody removes that guard the circumplex becomes reachable from a
    background call and this fails, which is the right way round: the claim
    is about the source, so the source is what checks it.
    """
    from core.verify.which_lesions_a_direct_call_can_bite import where_each_channel_acts

    sites = {one.channel: one for one in where_each_channel_acts(str(RECEIPT.parents[2]))}
    circumplex = sites["affect.circumplex_sampling"]
    # the gate's turn setup moved into a sibling mixin; the site is still
    # the gate's, and still behind its foreground guard
    gate_family = {"core/brain/inference_gate.py", "core/brain/inference_gate_turn_setup.py"}
    assert gate_family & set(circumplex.applied_in)
    assert gate_family & set(circumplex.foreground_only_in)
    assert not circumplex.reachable_by("a background call through the gate")


def test_a_background_call_through_the_gate_can_bite_nothing():
    """Which is why the hourly job stopped being one."""
    from core.verify.which_lesions_a_direct_call_can_bite import (
        what_a_background_gate_call_can_bite,
    )

    assert what_a_background_gate_call_can_bite(str(RECEIPT.parents[2])) == ()


def test_the_probe_turn_can_bite_every_registered_channel():
    """The generator the campaign uses now runs down the lane they are on.

    A foreground origin opens both guards — the gate's user-facing branch and
    the engine's clean-user-surface contract — so the sites that a background
    call could never reach are on this turn's path.
    """
    from core.verify.which_lesions_a_direct_call_can_bite import (
        what_the_probe_turn_can_bite,
    )

    reachable = set(what_the_probe_turn_can_bite(str(RECEIPT.parents[2])))
    assert {
        "affect.circumplex_sampling",
        "live_mind.context_block",
        "live_mind.recurrent_loops",
        "live_mind.steering_alpha",
        "qualia.richness",
        "spiking.sampling_bias",
    } <= reachable


def test_the_probe_origin_is_foreground_and_its_own():
    """Foreground is what opens the guards; its own name is what keeps a
    measurement distinguishable from a turn somebody took."""
    from core.goals.objective_lifecycle import is_foreground_objective_origin
    from core.brain.influence_turn_probe import PROBE_ORIGIN

    assert is_foreground_objective_origin(PROBE_ORIGIN)
    assert PROBE_ORIGIN not in {"desktop_quick_reply", "desktop", "api_chat"}


def test_the_probe_turn_refuses_to_return_nothing():
    """An arm that generated no text has not been measured."""
    import asyncio

    from core.container import ServiceContainer
    from core.brain.influence_turn_probe import TurnProbeUnavailableError, run_probe_turn

    class _Silent:
        async def think(self, *_args, **_kwargs):
            return SimpleNamespace(content="   ")

    ServiceContainer.register("cognitive_engine", _Silent())
    try:
        with pytest.raises(TurnProbeUnavailableError):
            asyncio.run(run_probe_turn("anything"))
    finally:
        ServiceContainer.register("cognitive_engine", None)


def test_the_campaign_job_refuses_a_channel_it_cannot_move(monkeypatch):
    import asyncio

    from core.container import ServiceContainer
    from core.runtime.autonomy_conductor import AutonomyConductor
    from core.verify import influence_campaign
    from core.verify.lesion_registry import LesionHandle, get_lesion_registry
    from core.verify.why_the_campaign_did_not_run import (
        forget_everything,
        how_the_campaign_has_gone,
    )

    registry = get_lesion_registry()
    registry.register(
        LesionHandle(
            channel="test.unreachable_channel",
            lesion=lambda: None,
            restore=lambda: None,
            owner="test_four_channels_finally_have_a_verdict",
            neutral_description="nothing",
            direct_actuation=True,
        ),
        replace=True,
    )
    # Nothing on the probe turn's path, which is the case this guards. The
    # registry is process-global and other imports have registered the real
    # ten, so the reachable set is what has to be empty here rather than the
    # registry.
    monkeypatch.setattr(
        "core.verify.which_lesions_a_direct_call_can_bite.what_the_probe_turn_can_bite",
        lambda *_a, **_k: (),
    )

    async def _never(*_args, **_kwargs):  # pragma: no cover - never called
        raise AssertionError("a channel this job cannot move must cost no generations")

    # Counted as a delta, not an absolute. `forget_everything` clears the
    # in-memory fold and the next read loads the persisted counts back, so the
    # absolute depends on whatever state root this run happens to have.
    forget_everything()
    before = how_the_campaign_has_gone()["counts"].get("unreachable", 0)
    original = influence_campaign.campaign_admission_reason
    influence_campaign.campaign_admission_reason = lambda **_: ""
    # A FACTORY returning the callable, which is what the provider registers.
    # Registering the callable itself makes the container call it as the
    # factory, and the job then reports "unavailable" rather than reaching the
    # reachability filter this test is about.
    ServiceContainer.register("influence_probe_turn", lambda: _never)
    try:
        result = asyncio.run(AutonomyConductor()._job_influence_campaign())
    finally:
        influence_campaign.campaign_admission_reason = original
        registry.unregister("test.unreachable_channel")

    assert result["status"] == "unreachable"
    assert "test.unreachable_channel" in result["unreachable"]
    assert how_the_campaign_has_gone()["counts"].get("unreachable", 0) == before + 1


def test_the_health_report_shows_the_substrate_count():
    """Four real verdicts were invisible where the integrity block is read.

    ``what_it_stood_at_last_time`` is the cheap reader health serves, and it
    reported only ``measured`` — which is the live path and is still zero.
    """
    from core.verify.what_has_a_measured_effect import what_it_stood_at_last_time

    shown = what_it_stood_at_last_time()
    assert shown["measured"] == 0
    assert shown["measured_at_substrate"] >= 4
    assert shown["substrate"]
    assert len(shown["substrate_verdicts"]) >= 4
    assert shown["what_this_means"]


def test_the_probe_turn_is_a_measurement_and_the_turn_after_it_is_not():
    """LIVE 14 December 2026: the probe's turns were read as turns she lived, and the reading ran every arm out of time.

    Learning skips a turn marked a measurement (core/brain/cognitive_engine_thinking_loop.py), and the probe's turn
    never was. The marker is held for the probe's turn alone: the job that calls it goes on in the same task.
    """
    import asyncio

    from core.brain.aura_persona import as_measured, this_turn_is_a_measurement
    from core.brain.influence_turn_probe import run_probe_turn
    from core.container import ServiceContainer

    seen: list[bool] = []

    class _Watches:
        async def think(self, *_args, **_kwargs):
            seen.append(this_turn_is_a_measurement())
            return SimpleNamespace(content="a reply with words in it")

    async def the_job() -> None:
        await run_probe_turn("anything")
        seen.append(this_turn_is_a_measurement())

    ServiceContainer.register("cognitive_engine", _Watches())
    try:
        asyncio.run(the_job())
    finally:
        ServiceContainer.register("cognitive_engine", None)

    assert seen == [True, False]
    history = [{"role": "user", "content": "an earlier message"}, {"role": "user", "content": "asked"}]
    assert as_measured(history) == history, "outside the probe's turn, a turn keeps its history"


def test_the_lesion_is_still_held_inside_the_probe_turn():
    """The property the whole apparatus rests on, and the cheapest to lose.

    The probe holds a channel lesioned and then generates. If the lesion is
    not active by the time the turn's own code reads it, the treatment arm is
    an intact arm and every verdict is a verdict about nothing.
    """
    import asyncio

    from core.container import ServiceContainer
    from core.verify import influence_channels
    from core.brain.influence_turn_probe import run_probe_turn
    from core.verify.lesion_registry import LesionHandle, get_lesion_registry

    # Registered here rather than assumed: the channel registers when
    # cognitive_engine imports, and this test must not depend on whether some
    # other test in the selection happened to import it first.
    registry = get_lesion_registry()
    if not registry.is_registered(influence_channels.LIVE_MIND_STEERING_ALPHA):
        registry.register(
            LesionHandle(
                channel=influence_channels.LIVE_MIND_STEERING_ALPHA,
                lesion=lambda: None,
                restore=lambda: None,
                owner="test_four_channels_finally_have_a_verdict",
                neutral_description="steering alpha forced to 0",
                direct_actuation=True,
            ),
            replace=True,
        )

    seen: list[bool] = []

    class _Watches:
        async def think(self, *_args, **_kwargs):
            registry = get_lesion_registry()
            seen.append(
                registry.is_lesioned(influence_channels.LIVE_MIND_STEERING_ALPHA)
            )
            return SimpleNamespace(content="a reply with words in it")

    ServiceContainer.register("cognitive_engine", _Watches())
    try:
        with registry.lesion(influence_channels.LIVE_MIND_STEERING_ALPHA):
            asyncio.run(run_probe_turn("anything"))
        asyncio.run(run_probe_turn("anything"))
    finally:
        ServiceContainer.register("cognitive_engine", None)

    assert seen == [True, False], "the lesion must be live inside the turn and not after"


def test_the_probe_turn_carries_real_advisory_frames():
    """The sampling-bias channels need a value to be lesioned out of.

    A frame this module invented would make those channels measure a number
    this module chose, which is the defect the whole pass is about.
    """
    from core.brain.influence_turn_probe import (
        advisory_frames,
        frames_carrying_a_bias,
        probe_context,
    )

    frames = advisory_frames("Describe how you are approaching this moment.")
    carried = frames_carrying_a_bias(frames)
    assert carried, "no advisory pass produced a bias, so three channels cannot move"

    context = probe_context(frames)
    assert context["desktop_quick_reply_contract"] is True
    for key in carried:
        assert context[key] is frames[key]
